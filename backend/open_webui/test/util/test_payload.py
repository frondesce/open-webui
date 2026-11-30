import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from open_webui.utils.payload import (
    append_tools_to_payload,
    apply_model_controls,
    apply_model_params_to_body_ollama,
    apply_model_params_to_body_openai,
    apply_params_to_form_data,
    convert_chat_completions_payload_to_ollama,
    merge_chat_model_params,
    pop_tools_from_params,
)


def test_pop_tools_from_params_prefers_custom_params_tools():
    params = {
        'temperature': 0.2,
        'tools': [{'type': 'function', 'function': {'name': 'old_tool'}}],
        'custom_params': {
            'tools': '[{"type":"openrouter:web_search"}]',
            'extra_body': {'foo': 'bar'},
        },
    }

    stripped_params, tools = pop_tools_from_params(params)

    assert tools == [{'type': 'openrouter:web_search'}]
    assert 'tools' not in stripped_params
    assert stripped_params['custom_params'] == {'extra_body': {'foo': 'bar'}}
    assert params['custom_params']['tools'] == '[{"type":"openrouter:web_search"}]'


def test_append_tools_to_payload_extends_existing_tools():
    payload = {
        'tools': [
            {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        ]
    }

    append_tools_to_payload(payload, [{'type': 'openrouter:web_search'}])

    assert payload['tools'] == [
        {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        {'type': 'openrouter:web_search'},
    ]


def test_append_tools_to_payload_deduplicates_identical_tools():
    payload = {
        'tools': [
            {'type': 'web_search'},
            {'type': 'x_search'},
        ]
    }

    append_tools_to_payload(
        payload,
        [
            {'type': 'web_search'},
            {'type': 'x_search'},
            {'type': 'web_search'},
        ],
    )

    assert payload['tools'] == [
        {'type': 'web_search'},
        {'type': 'x_search'},
    ]


def test_append_tools_to_payload_preserves_distinct_tools_of_the_same_type():
    payload = {
        'tools': [
            {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        ]
    }

    append_tools_to_payload(
        payload,
        [
            {'type': 'function', 'function': {'name': 'calculate_timestamp'}},
        ],
    )

    assert payload['tools'] == [
        {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        {'type': 'function', 'function': {'name': 'calculate_timestamp'}},
    ]


def test_apply_model_params_to_body_openai_appends_model_tools():
    payload = {
        'tools': [
            {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        ]
    }
    params = {
        'custom_params': {
            'tools': '[{"type":"openrouter:web_search"}]',
        }
    }

    result = apply_model_params_to_body_openai(params, payload)

    assert result['tools'] == [
        {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        {'type': 'openrouter:web_search'},
    ]


def test_model_tools_remain_unique_when_applied_in_middleware_and_provider_route():
    provider_tools = [
        {'type': 'web_search'},
        {'type': 'x_search'},
    ]
    payload = {
        'tools': [
            {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        ]
    }
    params = {
        'custom_params': {
            'tools': provider_tools,
        }
    }

    # process_chat_payload merges provider-native tools after resolving OWUI
    # functions, then the provider route applies the model parameters again.
    append_tools_to_payload(payload, provider_tools)
    result = apply_model_params_to_body_openai(params, payload)

    assert result['tools'] == [
        {'type': 'function', 'function': {'name': 'get_current_timestamp'}},
        {'type': 'web_search'},
        {'type': 'x_search'},
    ]


@pytest.mark.parametrize(('request_params', 'temperature'), [({}, 0.2), ({'temperature': 0.4}, 0.4)])
def test_secondary_openai_model_default_normalization_and_precedence(request_params, temperature):
    model_params = {'stop': [r'\nEND'], 'custom_params': {'temperature': '0.2'}}
    model = {'owned_by': 'openai'}
    params = merge_chat_model_params({'temperature': 0.7}, model_params, request_params, model)

    payload = apply_params_to_form_data({'params': params}, model)
    payload = apply_model_params_to_body_openai(model_params, payload)

    assert payload == {'temperature': temperature, 'stop': ['\nEND']}


@pytest.mark.parametrize('encode_preset', [False, True])
@pytest.mark.parametrize('encode_option', [False, True])
def test_model_control_merges_nested_model_params_in_both_chat_paths(encode_preset, encode_option):
    extra_body = {'thinking': {'type': 'enabled', 'budget_tokens': 1024}, 'keep_me': True}
    model_params = {'custom_params': {'extra_body': json.dumps(extra_body) if encode_preset else extra_body}}
    override = {'thinking': {'budget_tokens': 16000}, 'effort': 'high'}
    option = {'extra_body': json.dumps(override) if encode_option else override}
    controls = {'effort': {'options': {'high': {'params': option}}}}
    picks = {'effort': 'high'}
    model = {'owned_by': 'openai'}

    primary = apply_model_controls(dict(model_params), controls, picks)
    secondary = merge_chat_model_params({}, model_params, {}, model, controls=controls, model_options=picks)

    for params in (primary, secondary):
        payload = apply_params_to_form_data({'params': params}, model)
        payload = apply_model_params_to_body_openai(model_params, payload)
        assert payload['extra_body'] == {
            'thinking': {'type': 'enabled', 'budget_tokens': 16000},
            'keep_me': True,
            'effort': 'high',
        }
    assert extra_body['thinking']['budget_tokens'] == 1024


def test_model_controls_apply_in_order_to_the_effective_preset():
    model_params = {'custom_params': {'extra_body': {'thinking': {'type': 'enabled'}}}}
    controls = {
        'clear': {'default': 'clear', 'options': {'clear': {'params': {'extra_body': 'null'}}}},
        'effort': {'default': 'high', 'options': {'high': {'params': {'extra_body': '{"effort":"high"}'}}}},
    }
    model = {'owned_by': 'openai'}

    primary = apply_model_controls(dict(model_params), controls, {})
    secondary = merge_chat_model_params({}, model_params, {}, model, controls=controls)

    for params in (primary, secondary):
        assert apply_params_to_form_data({'params': params}, model) == {'extra_body': {'effort': 'high'}}


def test_secondary_model_controls_reject_explicit_null_options():
    with pytest.raises(HTTPException, match='Model control options must be an object.') as exc:
        merge_chat_model_params({}, {}, {}, {'owned_by': 'openai'}, controls={}, model_options=None)
    assert exc.value.status_code == 400


def test_model_controls_replace_single_tool_objects():
    model_params = {'custom_params': {'tools': '{"type":"web_search","max_uses":5}'}}
    controls = {'search': {'default': 'x', 'options': {'x': {'params': {'tools': {'type': 'x_search'}}}}}}
    model = {'owned_by': 'openai'}

    primary = apply_model_controls(dict(model_params), controls, {})
    secondary = merge_chat_model_params({}, model_params, {}, model, controls=controls)

    for params in (primary, secondary):
        assert apply_params_to_form_data({'params': params}, model)['__provider_native_tools__'] == [
            {'type': 'x_search'}
        ]


@pytest.mark.parametrize(('request_params', 'num_predict'), [({}, 100), ({'num_predict': 42}, 42)])
def test_secondary_ollama_model_tools_and_token_limit(request_params, num_predict):
    builtin_tool = {'type': 'function', 'function': {'name': 'get_current_timestamp'}}
    model_tool = {'type': 'function', 'function': {'name': 'find_articles'}}
    model_params = {'max_tokens': 100, 'custom_params': {'tools': [model_tool]}}
    model = {'owned_by': 'ollama'}
    params = merge_chat_model_params({'num_predict': 200}, model_params, request_params, model)

    payload = apply_params_to_form_data({'params': params, 'messages': [], 'tools': [builtin_tool]}, model)
    append_tools_to_payload(payload, payload.pop('__provider_native_tools__'))
    payload = convert_chat_completions_payload_to_ollama(payload)
    payload = apply_model_params_to_body_ollama(model_params, payload)

    assert payload['tools'] == [builtin_tool, model_tool]
    assert payload['options'] == {'num_predict': num_predict}
