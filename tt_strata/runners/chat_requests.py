# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from __future__ import annotations

import json
from itertools import groupby

REQUEST_ERRORS = (TypeError, ValueError, KeyError, OverflowError, RecursionError)
CHAT_ROLES = ("system", "developer", "user", "assistant", "tool")
TEXT_PARTS = ("text", "input_text", "output_text")
JSON_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object"}

_SCHEMA_TYPES = ("array", "boolean", "integer", "null", "number", "object", "string")
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_ARRAYS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_FIELDS = ("items", "additionalProperties", "contains", "propertyNames", "not", "if", "then", "else")


def read_request(reader, content_length: str | None) -> dict:
    try:
        size = int(content_length or "0")
    except ValueError as exc:
        raise ValueError("Content-Length must be a positive integer") from exc
    if size < 1:
        raise ValueError("Expected a JSON request body")
    raw = reader.read(size)
    if len(raw) != size:
        raise ValueError("Request body length differs from Content-Length")
    request = json.loads(raw.decode("utf-8"))
    if not isinstance(request, dict):
        raise TypeError("Expected a JSON request object")
    if (model := request.get("model")) is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty UTF-8 string")
        try:
            model.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("model must be a nonempty UTF-8 string") from exc
    if (prompt := request.get("prompt")) is not None and not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    _check_json(request, "Request")
    return request


def _check_json(value, path: str) -> None:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must contain valid UTF-8 text and finite JSON numbers") from exc


def request_max_tokens(request: dict, default: int) -> int:
    for name in ("max_tokens", "max_completion_tokens"):
        value = request.get(name)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    return request.get("max_tokens") or request.get("max_completion_tokens") or default


def completion_budget(prompt_tokens: int, context_limit: int, max_tokens: int) -> int:
    if prompt_tokens < 1:
        raise ValueError("Prompt must contain at least one token")
    if prompt_tokens >= context_limit:
        raise ValueError(f"Prompt has {prompt_tokens} tokens and leaves no room for a completion (limit {context_limit})")
    if max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    return min(max_tokens, context_limit - prompt_tokens)


def template_options(request: dict, *, supports_depth: bool = False) -> dict:
    options = request.get("chat_template_kwargs")
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise TypeError("chat_template_kwargs must be an object")
    if not supports_depth and "depth" in options:
        raise ValueError("chat_template_kwargs.depth is unsupported by this model")
    return options


def request_effort(request: dict, options: dict, choices: tuple[str, ...], *, numeric: bool = False):
    effort = request.get("reasoning_effort")
    override = options.get("reasoning_effort")
    description = ", ".join(choices) + (" or an integer from 1 to 100" if numeric else "")
    for path, value in (("reasoning_effort", effort), ("chat_template_kwargs.reasoning_effort", override)):
        if value is None or (isinstance(value, str) and value in choices):
            continue
        if not (numeric and type(value) is int and 1 <= value <= 100):
            raise ValueError(f"{path} must be one of {description}")
    return override if effort is None else effort


def request_thinking(request: dict, options: dict, *, default: bool) -> bool:
    thinking = default
    for path, fields in (("enable_thinking", request), ("chat_template_kwargs.enable_thinking", options)):
        if (value := fields.get("enable_thinking")) is not None:
            if type(value) is not bool:
                raise ValueError(f"{path} must be a boolean")
            thinking = value
    return thinking


def tool_arguments(value, path: str) -> dict:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ValueError(f"{path} must be a JSON object: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{path} must be a JSON object")
    _check_json(value, path)
    return value


def order_tool_results(
    messages: list[dict], *, group_assistants: bool = False, omit_mixed_result_ids: bool = False,
) -> list[dict]:
    ordered = []
    call_order = {}
    for role, items in groupby(messages, key=lambda message: message.get("role")):
        group = list(items)
        if role == "tool":
            slots = []
            for index, result in enumerate(group):
                call_id = result.get("tool_call_id")
                if call_id is None:
                    continue
                if call_id not in call_order:
                    raise ValueError(
                        f"Tool result tool_call_id {call_id!r} does not match a call in the preceding assistant turn"
                    )
                slots.append(index)
            # Results without IDs keep their original positions.
            results = sorted((group[index] for index in slots), key=lambda result: call_order[result["tool_call_id"]])
            omit_ids = omit_mixed_result_ids and len(slots) != len(group)
            for index, result in zip(slots, results, strict=True):
                if omit_ids:
                    result = {key: value for key, value in result.items() if key != "tool_call_id"}
                group[index] = result
        call_order = {}
        if role == "assistant":
            for assistant in group if group_assistants else group[-1:]:
                for call in assistant.get("tool_calls") or []:
                    if call_id := call.get("id"):
                        call_order.setdefault(call_id, len(call_order))
        ordered.extend(group)
    return ordered


def normalize_tool_history(messages: list[dict]) -> list[dict]:
    normalized = []
    for i, message in enumerate(messages):
        if not (calls := message.get("tool_calls")):
            normalized.append(message)
            continue
        converted = []
        for j, call in enumerate(calls):
            function = call.get("function", call)
            args = tool_arguments(function.get("arguments"), f"messages[{i}].tool_calls[{j}].arguments")
            converted.append({**call, "function": {**function, "arguments": args}})
        normalized.append({**message, "tool_calls": converted})
    return normalized


def developer_as_system(messages: list[dict]) -> list[dict]:
    return [
        {**message, "role": "system"} if message.get("role") == "developer" else message
        for message in messages
    ]


def _template_text_parts(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        parts = message.get("content")
        if isinstance(parts, list):
            parts = [
                {**part, "type": "text"}
                if isinstance(part, dict) and part.get("type") in ("input_text", "output_text") else part
                for part in parts
            ]
            message = {**message, "content": parts}
        converted.append(message)
    return converted


def template_ids(
    tokenizer, messages: list[dict], *, tools: list[dict] | None = None, omit_mixed_result_ids: bool = False, **options,
) -> list[int]:
    if tools:
        options["tools"] = tools
    # The DeepSeek and Ling templates have no developer instructions role.
    messages = order_tool_results(developer_as_system(messages), omit_mixed_result_ids=omit_mixed_result_ids)
    messages = _template_text_parts(messages)
    return tokenizer.apply_chat_template(
        normalize_tool_history(messages), tokenize=True, return_dict=False, add_generation_prompt=True, **options,
    )


def request_messages(request: dict, *, default_prompt: str | None = None, thinking_parts: bool = False) -> list[dict]:
    if "messages" not in request and default_prompt is not None:
        prompt = request.get("prompt")
        return [{"role": "user", "content": default_prompt if prompt is None else prompt}]
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty array of message objects in messages")
    for index, message in enumerate(messages):
        path = f"messages[{index}]"
        if not isinstance(message, dict) or message.get("role") not in CHAT_ROLES:
            raise ValueError(f"{path} needs a supported role in a message object")
        for name in ("name", "reasoning_content", "reasoning", "thinking", "tool_call_id"):
            if message.get(name) is not None and not isinstance(message[name], str):
                raise ValueError(f"{path}.{name} must be a string")
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise TypeError(f"{path}.content must contain text parts")
                if part.get("type") in TEXT_PARTS and isinstance(part.get("text"), str):
                    continue
                if (thinking_parts and message["role"] == "assistant" and part.get("type") == "thinking"
                        and isinstance(part.get("thinking"), str)):
                    continue
                raise ValueError(f"{path}.content has an unsupported or invalid text part")
        elif content is not None and not isinstance(content, str):
            raise ValueError(f"{path}.content must be a string or array of text parts")

        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise TypeError(f"{path}.tool_calls must be an array of calls")
        for call_index, call in enumerate(calls):
            call_path = f"{path}.tool_calls[{call_index}]"
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError(f"{call_path} must be a function call")
            fn = call.get("function", call)
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                raise ValueError(f"{call_path} must have a nonempty function name")
            if call.get("id") is not None and not isinstance(call["id"], str):
                raise ValueError(f"{call_path}.id must be a string")
            if fn.get("arguments") is not None and not isinstance(fn["arguments"], (dict, str)):
                raise ValueError(f"{call_path}.arguments must be a JSON object or a string encoding one")
    return messages


def _check_schema(schema, path: str) -> None:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise TypeError(f"{path} must be a JSON Schema object or boolean")

    if "type" in schema:
        value = schema["type"]
        types = value if isinstance(value, list) else [value]
        if not types or any(t not in _SCHEMA_TYPES for t in types) or len(set(types)) != len(types):
            raise ValueError(f"{path}.type must name a JSON Schema type or an array of distinct types")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError(f"{path}.enum must be a nonempty array")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise ValueError(f"{path}.required must be an array of property names")
        if len(set(required)) != len(required):
            raise ValueError(f"{path}.required must contain distinct property names")

    for key in _SCHEMA_MAPS:
        if key not in schema:
            continue
        children = schema[key]
        if not isinstance(children, dict):
            raise TypeError(f"{path}.{key} must be an object of schemas")
        for name, child in children.items():
            _check_schema(child, f"{path}.{key}.{name}")
    for key in _SCHEMA_ARRAYS:
        if key not in schema:
            continue
        children = schema[key]
        if not isinstance(children, list) or not children:
            raise ValueError(f"{path}.{key} must be a nonempty array of schemas")
        for index, child in enumerate(children):
            _check_schema(child, f"{path}.{key}[{index}]")
    for key in _SCHEMA_FIELDS:
        if key in schema:
            _check_schema(schema[key], f"{path}.{key}")


# Adapted and modified from renderers at 61ce06f. Copyright 2026 Prime Intellect.
def schema_types(schema) -> set[str] | None:
    if not isinstance(schema, dict):
        return None
    declared = schema.get("type")
    if isinstance(declared, str):
        return {declared}
    choices = schema.get("enum")
    if isinstance(choices, list) and choices:
        return {JSON_TYPES.get(type(choice), "string") for choice in choices}
    if isinstance(declared, list):
        return set(declared)
    options = schema.get("anyOf") or schema.get("oneOf")
    if not isinstance(options, list) or not options:
        return None
    allowed = set()
    for option in options:
        types = schema_types(option)
        if types is None:
            return None
        allowed.update(types)
    return allowed


def _function_definition(spec, path: str) -> dict:
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError(f"{path} must have a nonempty function name")
    if spec.get("description") is not None and not isinstance(spec["description"], str):
        raise ValueError(f"{path}.description must be a string")
    if spec.get("strict") is not None and not isinstance(spec["strict"], bool):
        raise ValueError(f"{path}.strict must be a boolean")
    if spec.get("parameters") is not None:
        if not isinstance(spec["parameters"], dict):
            raise ValueError(f"{path}.parameters must be a JSON Schema object")
        _check_schema(spec["parameters"], f"{path}.parameters")
    return spec


def _functions(tools, path: str, namespaces: bool) -> dict[str, dict]:
    if not isinstance(tools, list):
        raise TypeError(f"{path} must be an array of tool definitions")
    functions = {}
    for i, tool in enumerate(tools):
        item = f"{path}[{i}]"
        if not isinstance(tool, dict):
            raise TypeError(f"{item} must be a function tool definition")
        if namespaces and tool.get("type") == "namespace":
            prefix = _function_definition(tool, item)["name"]
            for name, spec in _functions(tool.get("tools"), f"{item}.tools", False).items():
                functions[f"{prefix}.{name}"] = spec
        elif tool.get("type", "function") == "function":
            spec = _function_definition(tool.get("function", tool), item)
            functions[spec["name"]] = spec
        else:
            raise ValueError(f"{item} must be a function tool definition")
    return functions


def validate_tools(tools, *, namespaces: bool = False) -> dict[str, dict]:
    if tools is None:
        return {}
    return _functions(tools, "tools", namespaces)
