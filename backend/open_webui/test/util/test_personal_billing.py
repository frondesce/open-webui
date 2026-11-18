import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from open_webui.retrieval import utils as retrieval
from open_webui.routers import images, openai, tasks
from open_webui.utils import chat, context_compaction, personal_billing

GATEWAY = 'https://gateway.example/v1'


def user_with_key(key=None, *, url=GATEWAY, role='user'):
    return SimpleNamespace(
        id='user',
        email='user@example.com',
        name='User',
        role=role,
        settings=SimpleNamespace(
            ui={
                'directConnections': {
                    'OPENAI_API_BASE_URLS': [url],
                    'OPENAI_API_KEYS': [key],
                    'OPENAI_API_CONFIGS': {'0': {'enable': True, 'auth_type': 'bearer'}},
                }
            }
        ),
    )


@pytest.fixture(autouse=True)
def billing_gateway(monkeypatch):
    monkeypatch.setattr(personal_billing, 'PERSONAL_BILLING_BASE_URL', GATEWAY)


def test_personal_key_takes_priority_over_group_and_admin_role(monkeypatch):
    permission = AsyncMock(return_value=True)
    monkeypatch.setattr(personal_billing, 'has_permission', permission)

    for role in ('user', 'admin'):
        user = user_with_key(' personal ', role=role, url='https://GATEWAY.example:443/v1/')
        assert asyncio.run(personal_billing.resolve_billing_key(GATEWAY, 'shared', user)) == 'personal'
    permission.assert_not_awaited()


def test_shared_key_requires_authorization_and_missing_owner_fails_closed(monkeypatch):
    permission = AsyncMock(return_value=False)
    monkeypatch.setattr(personal_billing, 'has_permission', permission)

    with pytest.raises(HTTPException, match='Add your New API key'):
        asyncio.run(
            personal_billing.resolve_billing_key(GATEWAY, 'shared', user_with_key('other', url=GATEWAY + '/other'))
        )
    with pytest.raises(HTTPException, match='A user is required'):
        asyncio.run(personal_billing.resolve_billing_key(GATEWAY, 'shared', None))
    assert asyncio.run(personal_billing.resolve_billing_key('https://other.example/v1', 'other', None)) == 'other'
    assert asyncio.run(personal_billing.resolve_billing_key(GATEWAY, 'shared', user_with_key(role='admin'))) == 'shared'

    permission.return_value = True
    assert asyncio.run(personal_billing.resolve_billing_key(GATEWAY, 'shared', user_with_key())) == 'shared'
    permission.assert_awaited_with('user', 'features.use_admin_api_key')


def test_group_fallback_keeps_the_connection_authentication(monkeypatch):
    monkeypatch.setattr(personal_billing, 'has_permission', AsyncMock(return_value=True))
    config = {'auth_type': 'none', 'headers': {'Authorization': 'Bearer shared'}}
    monkeypatch.setattr(openai, 'get_openai_connection', AsyncMock(return_value=(GATEWAY, '', config)))

    request = SimpleNamespace(state=SimpleNamespace())
    user = user_with_key()
    url, key, selected_config = asyncio.run(openai.get_billable_openai_connection(0, user))
    headers, _ = asyncio.run(openai.get_headers_and_cookies(request, url, key, selected_config, user=user))
    assert headers['Authorization'] == 'Bearer shared'


@pytest.mark.parametrize('configured_model', [None, 'shared'])
def test_summary_replays_personal_prompt_only_when_using_current_model(monkeypatch, configured_model):
    managed_model = {'id': 'shared'}
    personal_model = {'id': 'shared', 'direct': True}
    models = {'shared': managed_model}
    request = SimpleNamespace(
        state=SimpleNamespace(direct=True, model=personal_model),
        app=SimpleNamespace(state=SimpleNamespace(MODELS=models)),
    )
    compacted = [{'role': 'user', 'content': 'older conversation'}]
    recent = [{'role': 'user', 'content': 'recent conversation'}]

    monkeypatch.setattr(
        context_compaction.Config,
        'get_many',
        AsyncMock(
            return_value={'chat.context_compaction.model': configured_model, 'task.model.params': {'temperature': 0.1}}
        ),
    )
    monkeypatch.setattr(context_compaction, 'prompt_template', AsyncMock(side_effect=lambda value, _: value))
    response = {'choices': [{'message': {'content': 'summary'}}]}
    managed = AsyncMock(return_value=response)
    direct = AsyncMock(return_value=response)
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', managed)
    monkeypatch.setattr(chat, 'generate_direct_chat_completion', direct)
    monkeypatch.setattr(chat, 'check_model_access', AsyncMock())

    result = asyncio.run(
        context_compaction._generate_summary(
            request,
            {
                'messages': [{'role': 'system', 'content': 'personal preset'}, *compacted, *recent],
                'tools': [{'type': 'personal_tool'}],
            },
            user_with_key('personal'),
            'shared',
            models,
            compacted,
            recent,
            None,
            'Summarize',
        )
    )

    assert result == 'summary'
    if configured_model:
        managed.assert_awaited_once()
        direct.assert_not_awaited()
        payload = managed.call_args.kwargs['form_data']
        assert payload['messages'] == [{'role': 'user', 'content': 'Summarize'}]
        assert 'tools' not in payload
    else:
        direct.assert_awaited_once()
        managed.assert_not_awaited()
        payload = direct.call_args.args[1]
        assert payload['messages'][0] == {'role': 'system', 'content': 'personal preset'}
        assert payload['tools'] == [{'type': 'personal_tool'}]
    assert payload['temperature'] == 0.1


def test_title_routes_current_and_configured_same_id_models_independently(monkeypatch):
    async def check():
        model = {
            'id': 'same',
            'owned_by': 'openai',
            'connection_type': 'local',
            'urlIdx': 0,
            'info': {'params': {'max_tokens': 77}},
        }
        personal_model = {'id': 'same', 'direct': True, 'info': {'params': {'max_tokens': 33}}}
        user = user_with_key('personal')
        request = SimpleNamespace(
            state=SimpleNamespace(
                direct=True, model=personal_model, metadata={'session_id': 'session', 'user_id': user.id}
            ),
            app=SimpleNamespace(state=SimpleNamespace(MODELS={'same': model}, OPENAI_MODELS={'same': model})),
        )

        upstream = AsyncMock(
            return_value=SimpleNamespace(headers={}, status=200, json=AsyncMock(return_value={'choices': []}))
        )
        monkeypatch.setattr(openai, 'get_session', AsyncMock(return_value=SimpleNamespace(request=upstream)))
        monkeypatch.setattr(openai, 'cleanup_response', AsyncMock())
        monkeypatch.setattr(openai.Models, 'get_model_by_id', AsyncMock(return_value=None))
        monkeypatch.setattr(openai, 'check_model_access', AsyncMock())

        monkeypatch.setattr(
            openai,
            'get_openai_runtime_config',
            AsyncMock(
                return_value=(True, [GATEWAY], ['shared'], {'0': {'headers': {'authorization': 'Bearer shared'}}})
            ),
        )
        monkeypatch.setattr(tasks.Config, 'get', AsyncMock(return_value=True))
        task_config = AsyncMock(return_value={})
        monkeypatch.setattr(tasks.Config, 'get_many', task_config)
        monkeypatch.setattr(tasks, 'title_generation_template', AsyncMock(return_value='make a title'))
        monkeypatch.setattr(
            tasks, 'process_pipeline_inlet_filter', AsyncMock(side_effect=lambda _, payload, *_a: payload)
        )
        monkeypatch.setattr(chat, 'check_model_access', AsyncMock())
        event_caller = AsyncMock(return_value={'chat': 'personal model'})
        monkeypatch.setattr(chat, 'get_event_call', AsyncMock(return_value=event_caller))

        message = {'role': 'user', 'content': 'hello'}
        assert await chat.generate_chat_completion(request, {'model': 'same', 'messages': [message]}, user) == {
            'chat': 'personal model'
        }
        assert await tasks.generate_title(request, {'model': 'same', 'messages': [message]}, user) == {
            'chat': 'personal model'
        }
        event = event_caller.call_args.args[0]
        assert event['type'] == 'request:chat:completion'
        assert event['data']['model'] is personal_model
        assert event['data']['form_data']['max_tokens'] == 33
        upstream.assert_not_awaited()

        task_config.return_value = {'task.model.external': 'same'}
        assert await tasks.generate_title(request, {'model': 'same', 'messages': [message]}, user) == {'choices': []}
        sent = upstream.call_args.kwargs
        payload = openai.JSONCodec.loads(sent['data'])
        assert payload['model'] == 'same'
        assert payload['max_tokens'] == 77
        assert sent['headers']['Authorization'] == 'Bearer personal'
        assert 'authorization' not in sent['headers']
        assert event_caller.await_count == 2
        _, system_key, _ = await openai.get_openai_connection(0)
        assert system_key == 'shared'

        upstream.reset_mock()
        upstream.return_value.status = 401
        upstream.return_value.json.return_value = {'error': {'message': 'Expired key'}}
        monkeypatch.setattr(openai, 'publish_model_provider_request_failed', AsyncMock())
        result = await tasks.generate_title(request, {'model': 'same', 'messages': [message]}, user)
        assert result.status_code == 401
        assert openai.JSONCodec.loads(result.body) == {'error': {'message': 'Expired key'}}
        assert upstream.call_args.kwargs['headers']['Authorization'] == 'Bearer personal'
        upstream.assert_awaited_once()

    asyncio.run(check())


def test_image_and_rag_requests_use_personal_key(monkeypatch):
    async def check():
        image_settings = SimpleNamespace(
            IMAGE_GENERATION_ENGINE='openai',
            IMAGE_GENERATION_MODEL='image-model',
            IMAGE_SIZE=None,
            IMAGES_OPENAI_API_KEY='shared-image',
            IMAGES_OPENAI_API_BASE_URL=GATEWAY,
            IMAGES_OPENAI_API_VERSION=None,
            IMAGES_OPENAI_API_PARAMS=None,
        )
        monkeypatch.setattr(images, 'get_image_config', AsyncMock(return_value=image_settings))
        response = SimpleNamespace(status=403, json=AsyncMock(return_value={'error': {'message': 'Quota exhausted'}}))
        post = MagicMock()
        post.return_value.__aenter__.return_value = response
        monkeypatch.setattr(images, 'get_session', AsyncMock(return_value=SimpleNamespace(post=post)))

        user = user_with_key('personal')
        with pytest.raises(HTTPException) as exc_info:
            await images.image_generations(None, images.CreateImageForm(prompt='an image'), user=user)
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail == 'Quota exhausted'
        assert post.call_args.kwargs['headers']['Authorization'] == 'Bearer personal'
        assert post.call_args.kwargs['url'] == f'{GATEWAY}/images/generations'

        session = MagicMock()
        session.post.return_value.__aenter__.return_value = SimpleNamespace(
            raise_for_status=MagicMock(), json=AsyncMock(return_value={'data': [{'embedding': [1.0]}]})
        )
        session_manager = MagicMock()
        session_manager.__aenter__.return_value = session
        monkeypatch.setattr(retrieval.aiohttp, 'ClientSession', MagicMock(return_value=session_manager))
        assert await retrieval.generate_embeddings(
            'openai', 'embed-model', 'query', url=GATEWAY, key='shared-embeddings', user=user
        ) == [1.0]
        assert session.post.call_args.kwargs['headers']['Authorization'] == 'Bearer personal'
        assert session.post.call_args.args == (f'{GATEWAY}/embeddings',)

    asyncio.run(check())
