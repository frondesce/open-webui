from urllib.parse import urlsplit

from fastapi import HTTPException
from open_webui.env import PERSONAL_BILLING_BASE_URL
from open_webui.utils.access_control import has_permission


def _base_address(url: str) -> tuple | None:
    if not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url.strip())
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
            return None
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return None
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == 'https' else 80)
        path = parsed.path.rstrip('/')
        # New API also serves Gemini's native protocol under v1beta.
        if path.endswith('/v1beta'):
            path = path.removesuffix('/v1beta') + '/v1'
        return parsed.scheme, parsed.hostname, port, path
    except ValueError:
        return None


def is_personal_billing_target(url: str) -> bool:
    return (
        bool(PERSONAL_BILLING_BASE_URL)
        and (target := _base_address(url)) is not None
        and target == _base_address(PERSONAL_BILLING_BASE_URL)
    )


async def resolve_personal_billing_key(url: str, user) -> str | None:
    """Return a personal key, or allow the caller to keep its configured credentials."""
    if not is_personal_billing_target(url):
        return None

    if user is None:
        raise HTTPException(403, 'A user is required for this New API request.')

    settings = getattr(user.settings, 'ui', None) or {}
    connections = settings.get('directConnections') if isinstance(settings, dict) else None
    if isinstance(connections, dict):
        urls = connections.get('OPENAI_API_BASE_URLS')
        keys = connections.get('OPENAI_API_KEYS')
        configs = connections.get('OPENAI_API_CONFIGS')
        if isinstance(urls, list) and isinstance(keys, list) and isinstance(configs, dict):
            for index, (connection_url, key) in enumerate(zip(urls, keys)):
                config = configs.get(str(index), {})
                if (
                    isinstance(config, dict)
                    and config.get('enable', True)
                    and config.get('auth_type', 'bearer') == 'bearer'
                    and isinstance(key, str)
                    and key.strip()
                    and is_personal_billing_target(connection_url)
                ):
                    return key.strip()

    if user.role == 'admin' or await has_permission(user.id, 'features.use_admin_api_key'):
        return None

    raise HTTPException(403, 'Add your New API key in Settings → Connections to use this service.')


async def resolve_billing_key(url: str, admin_key: str, user) -> str:
    return (await resolve_personal_billing_key(url, user)) or admin_key
