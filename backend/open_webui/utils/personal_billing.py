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


def _get_personal_billing_settings(user):
    personal_billing = getattr(getattr(user, 'settings', None), 'personal_billing', None)
    if personal_billing and is_personal_billing_target(personal_billing.url):
        return personal_billing
    return None


def _legacy_billing_connections(user):
    # Users upgrading from Direct Connections can keep using their existing New API key.
    settings = getattr(getattr(user, 'settings', None), 'ui', None) or {}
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
                    yield key.strip(), config


def get_personal_billing_key(user) -> str | None:
    personal_billing = _get_personal_billing_settings(user)
    if personal_billing:
        # An empty value explicitly clears the key, including any legacy fallback.
        return personal_billing.key.strip() or None
    return next((key for key, _ in _legacy_billing_connections(user)), None)


def is_personal_billing_model_id(model_id: str) -> bool:
    return bool(model_id) and not model_id.startswith('agent:') and not any(ord(char) < 32 for char in model_id)


def get_personal_billing_model_specs(user) -> dict[str, dict]:
    specs = {}
    for _, config in _legacy_billing_connections(user):
        model_ids = config.get('model_ids')
        if not isinstance(model_ids, list):
            continue
        prefix = config.get('prefix_id')
        for model_id in model_ids:
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            model_id = model_id.strip()
            display_id = f'{prefix}.{model_id}' if prefix else model_id
            if is_personal_billing_model_id(display_id):
                specs[display_id] = {'provider_id': model_id, 'tags': config.get('tags')}

    settings = _get_personal_billing_settings(user)
    if settings and settings.model_ids is not None:
        return {
            model_id: specs.get(model_id, {'provider_id': model_id})
            for model_id in settings.model_ids
            if is_personal_billing_model_id(model_id)
        }
    return specs


def get_personal_billing_models(user) -> dict[str, dict]:
    if user is None or not PERSONAL_BILLING_BASE_URL or not get_personal_billing_key(user):
        return {}
    return {
        model_id: {
            'id': model_id,
            'name': spec['provider_id'],
            'object': 'model',
            'owned_by': 'openai',
            'connection_type': 'external',
            'owner_id': user.id,
            'openai': {'id': spec['provider_id']},
            'tags': spec.get('tags'),
            'personal_billing_model': True,
        }
        for model_id, spec in get_personal_billing_model_specs(user).items()
    }


async def resolve_personal_billing_key(url: str, user) -> str | None:
    """Return a personal key, or allow the caller to keep its configured credentials."""
    if not is_personal_billing_target(url):
        return None

    if user is None:
        raise HTTPException(403, 'A user is required for this New API request.')

    if key := get_personal_billing_key(user):
        return key

    if user.role == 'admin' or await has_permission(user.id, 'features.use_admin_api_key'):
        return None

    raise HTTPException(403, 'Add your New API key in Settings → Account to use this service.')


async def resolve_billing_key(url: str, admin_key: str, user) -> str:
    return (await resolve_personal_billing_key(url, user)) or admin_key


async def resolve_billing_connection(url: str, key: str, config: dict, user) -> tuple[str, dict]:
    personal_key = await resolve_personal_billing_key(url, user)
    if personal_key is None:
        return key, config

    headers = config.get('headers')
    return personal_key, {
        **config,
        'auth_type': 'bearer',
        'headers': {
            name: value
            for name, value in (headers.items() if isinstance(headers, dict) else ())
            if name.lower() not in {'authorization', 'api-key', 'x-api-key', 'x-goog-api-key', 'mj-api-secret'}
        },
    }
