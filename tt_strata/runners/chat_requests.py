# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from __future__ import annotations

import json

REQUEST_ERRORS = (TypeError, ValueError, KeyError, OverflowError, RecursionError)
CHAT_ROLES = ("system", "developer", "user", "assistant", "tool")
TEXT_PARTS = ("text", "input_text", "output_text")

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
        raise ValueError("Expected a JSON request object")
    if "model" in request:
        model = request["model"]
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty UTF-8 string")
        try:
            model.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("model must be a nonempty UTF-8 string") from exc
    if "prompt" in request and not isinstance(request["prompt"], str):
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
        if name in request and (type(request[name]) is not int or request[name] < 1):
            raise ValueError(f"{name} must be a positive integer")
    return request.get("max_tokens", request.get("max_completion_tokens", default))


def completion_budget(prompt_tokens: int, context_limit: int, max_tokens: int) -> int:
    if prompt_tokens < 1:
        raise ValueError("Prompt must contain at least one token")
    if prompt_tokens >= context_limit:
        raise ValueError(f"Prompt has {prompt_tokens} tokens and leaves no room for a completion (limit {context_limit})")
    if max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    return min(max_tokens, context_limit - prompt_tokens)


def template_options(request: dict, *, supports_depth: bool = False) -> dict:
    options = request.get("chat_template_kwargs", {})
    if not isinstance(options, dict):
        raise ValueError("chat_template_kwargs must be an object")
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


def tool_arguments(value, path: str) -> dict:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ValueError(f"{path} must be a JSON object: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a JSON object")
    _check_json(value, path)
    return value


def request_messages(request: dict, *, default_prompt: str | None = None, thinking_parts: bool = False) -> list[dict]:
    if "messages" not in request and default_prompt is not None:
        return [{"role": "user", "content": request.get("prompt", default_prompt)}]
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
                    raise ValueError(f"{path}.content must contain text parts")
                if part.get("type") in TEXT_PARTS and isinstance(part.get("text"), str):
                    continue
                if thinking_parts and message["role"] == "assistant" and part.get("type") == "thinking":
                    if isinstance(part.get("thinking"), str):
                        continue
                raise ValueError(f"{path}.content has an unsupported or invalid text part")
        elif content is not None and not isinstance(content, str):
            raise ValueError(f"{path}.content must be a string or array of text parts")

        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise ValueError(f"{path}.tool_calls must be an array of calls")
        for call_index, call in enumerate(calls):
            call_path = f"{path}.tool_calls[{call_index}]"
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError(f"{call_path} must be a function call")
            fn = call.get("function", call)
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                raise ValueError(f"{call_path} must have a nonempty function name")
            if call.get("id") is not None and not isinstance(call["id"], str):
                raise ValueError(f"{call_path}.id must be a string")
            tool_arguments(fn.get("arguments"), f"{call_path}.arguments")
    return messages


def _check_schema(schema, path: str) -> None:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError(f"{path} must be a JSON Schema object or boolean")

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
            raise ValueError(f"{path}.{key} must be an object of schemas")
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


def validate_tools(tools) -> None:
    if tools is None:
        return
    if not isinstance(tools, list):
        raise ValueError("tools must be an array of tool definitions")
    for i, tool in enumerate(tools):
        path = f"tools[{i}]"
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            raise ValueError(f"{path} must be a function tool definition")
        spec = tool.get("function", tool)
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
