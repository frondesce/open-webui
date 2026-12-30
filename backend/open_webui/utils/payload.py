import copy
import json
import logging
from copy import deepcopy
from types import EllipsisType
from typing import Any, Callable, Iterator, Optional

from fastapi import HTTPException

from open_webui.utils.chat_variables import render_chat_variables, render_user_variables
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.misc import (
    add_or_update_system_message,
    convert_logit_bias_input_to_json,
    deep_update,
    merge_model_params,
    replace_system_message_content,
)
from open_webui.utils.task import prompt_template, prompt_variables_template

log = logging.getLogger(__name__)

NON_VISION_IMAGE_OMITTED_MESSAGE = '[Image omitted because the selected model does not support vision.]'


def _selected_model_control_params(controls: dict, model_options: dict | None) -> Iterator[dict]:
    if not isinstance(model_options, dict):
        raise HTTPException(400, 'Model control options must be an object.')
    for key, choice in model_options.items():
        # Picks for removed controls are skipped: the user has no menu left to clear them.
        if key in controls and (not isinstance(choice, str) or choice not in controls[key]['options']):
            raise HTTPException(400, f'Model control {key}: the selected option is no longer available.')
    for key, control in controls.items():
        choice = model_options.get(key, control.get('default'))
        if choice is not None:
            yield control['options'][choice]['params']


def apply_model_controls(params: dict, controls: dict, model_options: dict) -> dict:
    """Expand approved choices into ordinary Custom Params before normal request processing."""
    for option_params in _selected_model_control_params(controls, model_options):
        custom_params = deepcopy(params.get('custom_params') or {})
        for param, value in option_params.items():
            parsed_value = _parse_json_param_value(value)
            if param != 'tools' and isinstance(parsed_value, dict):
                previous = _parse_json_param_value(custom_params.get(param))
                if isinstance(previous, dict):
                    custom_params[param] = deep_update(previous, deepcopy(parsed_value))
                    continue
            custom_params[param] = deepcopy(value)
        params['custom_params'] = custom_params
    return params


def apply_chat_model_params(
    form_data: dict, preset: dict, controls: dict, model_options: dict, *, provider_params: dict | None = None
) -> dict:
    """Prepare the provider request and return the settings used to process its reply."""
    params = deepcopy(merge_model_params(preset, form_data['params']))
    params.pop('model_controls', None)
    form_data['params'] = (
        provider_params if provider_params is not None else apply_model_controls(params, controls, model_options)
    )
    if preset.get('stream_response') is not None:
        form_data['stream'] = preset['stream_response']

    settings = {
        'function_calling': params.get('function_calling') or preset.get('function_calling') or 'native',
        'stream_delta_chunk_size': preset.get('stream_delta_chunk_size') or params.get('stream_delta_chunk_size'),
    }
    for key in ('reasoning_tags', 'compact_token_threshold'):
        settings[key] = preset[key] if preset.get(key) is not None else params.get(key)
    return settings


async def resolve_system_prompt(
    system: Optional[str],
    metadata: Optional[dict] = None,
    user=None,
) -> str:
    if not system:
        return ''

    if metadata:
        system = render_chat_variables(
            system,
            metadata.get('chat_variables', {}),
            required=False,
        )

    system = render_user_variables(system, getattr(user, 'variables', {}) if user else {})

    # Metadata (WebUI Usage)
    if metadata:
        variables = metadata.get('variables', {})
        if variables:
            system = prompt_variables_template(system, variables)

    # Legacy (API Usage)
    system = await prompt_template(system, user)

    return system


# What goes out cannot be taken back. Let it be shaped
# well before it leaves this place.
# Mutates form_data in place.
async def apply_system_prompt_to_body(
    system: Optional[str],
    form_data: dict,
    metadata: Optional[dict] = None,
    user=None,
    replace: bool = False,
) -> dict:
    system = await resolve_system_prompt(system, metadata, user)
    if not system:
        return form_data

    if replace:
        form_data['messages'] = replace_system_message_content(system, form_data.get('messages', []))
    else:
        form_data['messages'] = add_or_update_system_message(system, form_data.get('messages', []))

    return form_data


# inplace function: form_data is modified
def apply_model_params_to_body(params: dict, form_data: dict, mappings: dict[str, Callable]) -> dict:
    if not params:
        return form_data

    for key, value in params.items():
        if value is not None and key not in form_data:
            if key in mappings:
                cast_func = mappings[key]
                if isinstance(cast_func, Callable):
                    form_data[key] = cast_func(value)
            else:
                form_data[key] = value

    return form_data


def apply_params_to_form_data(form_data: dict, model: dict, params: dict | None = None) -> dict:
    payload_params = form_data.pop('params', {}) or {}
    params = payload_params if params is None else dict(params)
    params, provider_native_tools = pop_tools_from_params(params)
    if provider_native_tools is not None:
        form_data['__provider_native_tools__'] = provider_native_tools

    custom_params = params.pop('custom_params', {})

    open_webui_params = {
        'stream_response': bool,
        'stream_delta_chunk_size': int,
        'function_calling': str,
        'reasoning_tags': list,
        'compact_token_threshold': int,
        'system': str,
        'note_id': str,
        'tool_approval_mode': str,
        'model_controls': dict,
    }

    for key in list(params.keys()):
        if key in open_webui_params:
            del params[key]

    if custom_params:
        for key, value in custom_params.items():
            if isinstance(value, str):
                try:
                    custom_params[key] = JSONCodec.loads(value)
                except JSONCodec.JSONDecodeError:
                    pass

        params = deep_update(params, custom_params)

    if model.get('owned_by') == 'ollama':
        form_data['options'] = {**params, **(form_data.get('options') or {})}
    else:
        if isinstance(params, dict):
            for key, value in params.items():
                if value is not None and key not in form_data:
                    form_data[key] = value

        if 'logit_bias' in params and params['logit_bias'] is not None and 'logit_bias' not in form_data:
            try:
                logit_bias = convert_logit_bias_input_to_json(params['logit_bias'])

                if logit_bias:
                    form_data['logit_bias'] = JSONCodec.loads(logit_bias)
            except Exception as e:
                log.exception(f'Error parsing logit_bias: {e}')

    return form_data


def remove_open_webui_params(params: dict) -> dict:
    """
    Removes OpenWebUI specific parameters from the provided dictionary.

    Args:
        params (dict): The dictionary containing parameters.

    Returns:
        dict: The modified dictionary with OpenWebUI parameters removed.
    """
    open_webui_params = {
        'stream_response': bool,
        'stream_delta_chunk_size': int,
        'function_calling': str,
        'reasoning_tags': list,
        'compact_token_threshold': int,
        'system': str,
        'note_id': str,
        'tool_approval_mode': str,
        'model_controls': dict,
    }

    for key in list(params.keys()):
        if key in open_webui_params:
            del params[key]

    return params


def _parse_json_param_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def normalize_tools_param(tools: Any) -> list | None:
    tools = _parse_json_param_value(tools)
    if tools is None:
        return None
    if isinstance(tools, list):
        return tools
    return [tools]


def pop_tools_from_params(params: dict) -> tuple[dict, list | None]:
    """
    Remove provider-native passthrough tools from model/chat params.

    Keeping these tools out of form_data['tools'] until OWI has resolved its
    own callable tools prevents params.tools from being mistaken for an
    explicit request-body tools override.
    """
    params = copy.deepcopy(params or {})

    tools = params.pop('tools', None)
    custom_params = params.get('custom_params')
    if isinstance(custom_params, dict) and 'tools' in custom_params:
        tools = custom_params.pop('tools')
        if not custom_params:
            params.pop('custom_params', None)

    return params, normalize_tools_param(tools)


def append_tools_to_payload(payload: dict, tools: Any) -> dict:
    """Merge tools into a payload without duplicating identical definitions.

    Model parameters can be applied in both the chat middleware and the
    provider route.  Keeping this merge idempotent lets those entry points
    share the same behavior while preserving distinct tools of the same type.
    """
    tools_list = normalize_tools_param(tools)
    if not tools_list:
        return payload

    existing_tools = payload.get('tools')
    if existing_tools is None:
        existing_tools = []
    elif isinstance(existing_tools, list):
        existing_tools = [*existing_tools]
    else:
        existing_tools = [existing_tools]

    for tool in tools_list:
        if tool not in existing_tools:
            existing_tools.append(tool)

    payload['tools'] = existing_tools

    return payload


def model_supports_vision(model: dict) -> bool:
    if not isinstance(model, dict):
        return True

    capabilities = ((model.get('info') or {}).get('meta') or {}).get('capabilities') or {}
    return capabilities.get('vision', True)


def strip_image_content_for_non_vision_model(form_data: dict, model: dict) -> dict:
    if model_supports_vision(model):
        return form_data

    for message in form_data.get('messages', []):
        if not isinstance(message, dict):
            continue

        content = message.get('content')
        if not isinstance(content, list):
            continue

        text_parts = []
        saw_image = False

        for part in content:
            if not isinstance(part, dict):
                continue

            part_type = part.get('type')
            if part_type in ('image_url', 'input_image'):
                saw_image = True
                continue

            if part_type in ('text', 'input_text', 'output_text'):
                text = part.get('text', '')
                text_parts.append(text if isinstance(text, str) else str(text))

        text_content = ''.join(text_parts)
        message['content'] = text_content if text_content else (NON_VISION_IMAGE_OMITTED_MESSAGE if saw_image else '')

    return form_data


# inplace function: form_data is modified
def apply_model_params_to_body_openai(params: dict, form_data: dict) -> dict:
    params, provider_native_tools = pop_tools_from_params(params)
    params = remove_open_webui_params(params)

    custom_params = params.pop('custom_params', {})
    if custom_params:
        # Attempt to parse custom_params if they are strings
        for key, value in custom_params.items():
            if isinstance(value, str):
                try:
                    # Attempt to parse the string as JSON
                    custom_params[key] = JSONCodec.loads(value)
                except JSONCodec.JSONDecodeError:
                    # If it fails, keep the original string
                    pass

        # If there are custom parameters, we need to apply them first
        params = deep_update(params, custom_params)

    mappings = {
        'temperature': float,
        'top_p': float,
        'min_p': float,
        'max_tokens': int,
        'frequency_penalty': float,
        'presence_penalty': float,
        'reasoning_effort': str,
        'seed': lambda x: x,
        'stop': lambda x: [stop.encode('latin-1', 'backslashreplace').decode('unicode_escape') for stop in x],
        'logit_bias': lambda x: x,
        'response_format': dict,
    }
    form_data = apply_model_params_to_body(params, form_data, mappings)
    return append_tools_to_payload(form_data, provider_native_tools)


def _normalize_ollama_param_names(params: dict) -> dict:
    if 'max_tokens' in params:
        max_tokens = params.pop('max_tokens')
        if max_tokens is not None or 'num_predict' not in params:
            params['num_predict'] = max_tokens
    return params


def apply_model_params_to_body_ollama(params: dict, form_data: dict) -> dict:
    # Chat middleware adds configured tools to the request's top-level tools.
    params, _ = pop_tools_from_params(params)
    params = remove_open_webui_params(params)

    custom_params = params.pop('custom_params', {})
    if custom_params:
        # Attempt to parse custom_params if they are strings
        for key, value in custom_params.items():
            if isinstance(value, str):
                try:
                    # Attempt to parse the string as JSON
                    custom_params[key] = JSONCodec.loads(value)
                except JSONCodec.JSONDecodeError:
                    # If it fails, keep the original string
                    pass

        # If there are custom parameters, we need to apply them first
        params = deep_update(params, custom_params)

    params = _normalize_ollama_param_names(params)

    # See https://github.com/ollama/ollama/blob/main/docs/api.md#request-8
    mappings = {
        'temperature': float,
        'top_p': float,
        'seed': lambda x: x,
        'mirostat': int,
        'mirostat_eta': float,
        'mirostat_tau': float,
        'num_ctx': int,
        'num_batch': int,
        'num_keep': int,
        'num_predict': int,
        'repeat_last_n': int,
        'top_k': int,
        'min_p': float,
        'repeat_penalty': float,
        'presence_penalty': float,
        'frequency_penalty': float,
        'stop': lambda x: [stop.encode('latin-1', 'backslashreplace').decode('unicode_escape') for stop in x],
        'num_gpu': int,
        'use_mmap': bool,
        'use_mlock': bool,
        'num_thread': int,
    }

    def parse_json(value: str) -> dict:
        """
        Parses a JSON string into a dictionary, handling potential JSONDecodeError.
        """
        try:
            return JSONCodec.loads(value)
        except Exception as e:
            return value

    ollama_root_params = {
        'format': lambda x: parse_json(x),
        'keep_alive': lambda x: parse_json(x),
        'think': lambda x: x,
    }

    for key, value in ollama_root_params.items():
        if (param := params.pop(key, None)) is not None and key not in form_data:
            form_data[key] = value(param)

    # Map the remaining generation parameters into options; root-level parameters were handled above.
    form_data['options'] = apply_model_params_to_body(params, (form_data.get('options', {}) or {}), mappings)
    return form_data


def merge_chat_model_params(
    default_params: dict,
    model_params: dict,
    request_params: dict,
    model: dict,
    *,
    controls: dict | None = None,
    model_options: dict | None | EllipsisType = ...,
) -> dict:
    """Resolve parameter precedence for a secondary chat reply before middleware runs."""
    is_ollama = model.get('owned_by') == 'ollama'
    layers = []
    for layer in (default_params, model_params, request_params):
        layer = remove_open_webui_params(deepcopy(layer))
        custom_params = layer.pop('custom_params', {}) or {}
        if 'tools' in custom_params:
            layer.pop('tools', None)
        layer = deep_update(layer, {key: _parse_json_param_value(value) for key, value in custom_params.items()})
        layers.append(layer)

    global_defaults, model_defaults, overrides = layers
    if is_ollama:
        _normalize_ollama_param_names(global_defaults)
        _normalize_ollama_param_names(model_defaults)
    defaults = {**global_defaults, **model_defaults}

    for option_params in _selected_model_control_params(controls or {}, {} if model_options is ... else model_options):
        for key, value in option_params.items():
            value = _parse_json_param_value(deepcopy(value))
            previous = overrides.get(key, defaults.get(key))
            if key != 'tools' and isinstance(previous, dict) and isinstance(value, dict):
                value = deep_update(deepcopy(previous), value)
            overrides[key] = value

    if is_ollama:
        _normalize_ollama_param_names(overrides)
    defaults = {key: value for key, value in defaults.items() if key not in overrides}
    if is_ollama:
        defaults, tools = pop_tools_from_params(defaults)
        normalized = apply_model_params_to_body_ollama(defaults, {})
        normalized = {**normalized.pop('options'), **normalized}
        if tools is not None:
            normalized['tools'] = tools
    else:
        normalized = apply_model_params_to_body_openai(defaults, {})
    return {**normalized, **overrides}


def convert_chat_completions_messages_to_ollama(messages: list[dict]) -> list[dict]:
    ollama_messages = []

    for message in messages:
        # New envelope, same speaker: carry the role across first.
        new_message = {'role': message['role']}

        # Preserve Ollama-native 'thinking' field (used by reasoning models,
        # may be injected by filter inlet functions).
        if 'thinking' in message:
            new_message['thinking'] = message['thinking']
        elif reasoning_content := (message.get('reasoning_content') or message.get('reasoning')):
            new_message['thinking'] = reasoning_content

        content = message.get('content', [])
        tool_calls = message.get('tool_calls', None)
        tool_call_id = message.get('tool_call_id', None)

        # Plain text without tool calls gets the express lane.
        if isinstance(content, str) and not tool_calls:
            # If the content is a string, it's pure text
            new_message['content'] = content

            # Preserve the tool response's link to the call it answers.
            if tool_call_id:
                new_message['tool_call_id'] = tool_call_id

        elif tool_calls:
            # If tool calls are present, add them to the message
            ollama_tool_calls = []
            for tool_call in tool_calls:
                arguments = tool_call.get('function', {}).get('arguments')
                if isinstance(arguments, str):
                    try:
                        arguments = JSONCodec.loads(arguments)
                    except JSONCodec.JSONDecodeError:
                        arguments = {}

                ollama_tool_call = {
                    'index': tool_call.get('index', 0),
                    'id': tool_call.get('id', None),
                    'function': {
                        'name': tool_call.get('function', {}).get('name', ''),
                        'arguments': arguments if isinstance(arguments, dict) else {},
                    },
                }
                ollama_tool_calls.append(ollama_tool_call)
            new_message['tool_calls'] = ollama_tool_calls

            # Tool calls get an empty content string; Ollama insists on the blank name tag.
            new_message['content'] = ''

        else:
            # Otherwise, assume the content is a list of dicts, e.g., text followed by an image URL
            content_text = ''
            images = []

            # Iterate through the list of content items
            for item in content:
                # Check if it's a text type
                if item.get('type') == 'text':
                    content_text += item.get('text', '')

                # Check if it's an image URL type
                elif item.get('type') == 'image_url':
                    img_url = item.get('image_url', {}).get('url', '')
                    if img_url:
                        # Peel the data-URL label off the base64 image before packing it for Ollama.
                        if img_url.startswith('data:'):
                            img_url = img_url.split(',')[-1]
                        images.append(img_url)

                # Ollama takes audio in the images field and tells the two apart by their bytes
                elif item.get('type') == 'input_audio':
                    audio_data = item.get('input_audio', {}).get('data', '')
                    if audio_data:
                        images.append(audio_data)

            # Add content text (if any)
            if content_text:
                new_message['content'] = content_text.strip()

            # Add images (if any)
            if images:
                new_message['images'] = images

        # Add the repacked message to the outgoing mail.
        ollama_messages.append(new_message)

    return ollama_messages


def convert_chat_completions_payload_to_ollama(openai_payload: dict) -> dict:
    """
    Converts a payload formatted for OpenAI's API to be compatible with Ollama's API endpoint for chat completions.

    Args:
        openai_payload (dict): The payload originally designed for OpenAI API usage.

    Returns:
        dict: A modified payload compatible with the Ollama API.
    """
    # Only the top-level dict and the nested options dict are mutated below, so
    # shallow copies suffice; deepcopy walked the entire message tree per call.
    metadata = openai_payload.get('metadata')
    openai_payload = {k: v for k, v in openai_payload.items() if k != 'metadata'}
    if metadata is not None:
        openai_payload['metadata'] = dict(metadata)
    ollama_payload = {}

    # Mapping basic model and message details
    ollama_payload['model'] = openai_payload.get('model')
    ollama_payload['messages'] = convert_chat_completions_messages_to_ollama(openai_payload.get('messages'))
    ollama_payload['stream'] = openai_payload.get('stream', False)
    if 'tools' in openai_payload and openai_payload.get('tool_choice') != 'none':
        ollama_payload['tools'] = openai_payload['tools']

    # If there are advanced parameters in the payload, format them in Ollama's options field
    if openai_payload.get('options'):
        # Copied before key deletions below so the caller's options stay intact
        ollama_options = dict(openai_payload['options'])
        ollama_payload['options'] = ollama_options

        def parse_json(value: str) -> dict:
            """
            Parses a JSON string into a dictionary, handling potential JSONDecodeError.
            """
            try:
                return JSONCodec.loads(value)
            except Exception as e:
                return value

        ollama_root_params = {
            'format': lambda x: parse_json(x),
            'keep_alive': lambda x: parse_json(x),
            'think': lambda x: x,
        }

        # Ollama's options field can contain parameters that should be at the root level.
        for key, value in ollama_root_params.items():
            if (param := ollama_options.get(key, None)) is not None:
                # Move this parameter to the payload root so it is not also sent as a generation option.
                ollama_payload[key] = value(param)
                del ollama_options[key]

        # Re-Mapping OpenAI's `max_tokens` -> Ollama's `num_predict`
        if 'max_tokens' in ollama_options:
            ollama_options['num_predict'] = ollama_options['max_tokens']
            del ollama_options['max_tokens']

        # Preserve legacy options.system input by moving it to the payload root.
        if 'system' in ollama_options:
            ollama_payload['system'] = ollama_options['system']
            del ollama_options['system']

        ollama_payload['options'] = ollama_options

    # If there is the "stop" parameter in the openai_payload, remap it to the ollama_payload.options
    if 'stop' in openai_payload:
        ollama_options = ollama_payload.get('options', {})
        ollama_options['stop'] = openai_payload.get('stop')
        ollama_payload['options'] = ollama_options

    if 'max_tokens' in openai_payload:
        ollama_options = ollama_payload.get('options', {})
        ollama_options['num_predict'] = openai_payload['max_tokens']
        ollama_payload['options'] = ollama_options

    if openai_payload.get('max_completion_tokens') is not None:
        ollama_options = ollama_payload.get('options', {})
        ollama_options['num_predict'] = openai_payload['max_completion_tokens']
        ollama_payload['options'] = ollama_options

    # Sent values override the model's saved params, which arrive in options.
    for param in ('temperature', 'top_p', 'top_k', 'seed', 'frequency_penalty', 'presence_penalty'):
        if openai_payload.get(param) is not None:
            ollama_options = ollama_payload.get('options', {})
            ollama_options[param] = openai_payload[param]
            ollama_payload['options'] = ollama_options

    if 'metadata' in openai_payload:
        ollama_payload['metadata'] = openai_payload['metadata']

    if 'response_format' in openai_payload:
        response_format = openai_payload['response_format']
        format_type = response_format.get('type', None)

        schema = response_format.get(format_type, None)
        if schema:
            format = schema.get('schema', None)
            ollama_payload['format'] = format

    return ollama_payload


def convert_embedding_payload_openai_to_ollama(openai_payload: dict) -> dict:
    """
    Convert an embeddings request payload from OpenAI format to Ollama format.

    Args:
        openai_payload (dict): The original payload designed for OpenAI API usage.

    Returns:
        dict: A payload compatible with the Ollama API embeddings endpoint.
    """
    ollama_payload = {'model': openai_payload.get('model')}
    input_value = openai_payload.get('input')

    # Ollama expects 'input' as a list, and 'prompt' as a single string.
    if isinstance(input_value, list):
        ollama_payload['input'] = input_value
        ollama_payload['prompt'] = '\n'.join(str(x) for x in input_value)
    else:
        ollama_payload['input'] = [input_value]
        ollama_payload['prompt'] = str(input_value)

    # Optionally forward other fields if present
    for optional_key in ('options', 'truncate', 'keep_alive'):
        if optional_key in openai_payload:
            ollama_payload[optional_key] = openai_payload[optional_key]

    return ollama_payload


def convert_embed_payload_openai_to_ollama(openai_payload: dict) -> dict:
    """
    Convert an embeddings request payload from OpenAI format to Ollama's
    /api/embed format, which supports batch input natively.

    Args:
        openai_payload (dict): The original payload designed for OpenAI API usage.
            Expected keys: "model", "input" (str or list[str]).

    Returns:
        dict: A payload compatible with the Ollama /api/embed endpoint.
    """
    ollama_payload = {'model': openai_payload.get('model')}
    input_value = openai_payload.get('input')

    # /api/embed accepts 'input' as a string or list of strings directly
    ollama_payload['input'] = input_value

    # Optionally forward other fields if present
    for optional_key in ('truncate', 'options', 'keep_alive'):
        if optional_key in openai_payload:
            ollama_payload[optional_key] = openai_payload[optional_key]

    return ollama_payload
