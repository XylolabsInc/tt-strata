# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# INTELLECT-4 format specification from renderers. Copyright 2026 Prime Intellect.
"""Token-level INTELLECT-4 chat format, documented by Prime Intellect (renderers 61ce06f)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from .generation_config import load_stop_ids

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
RETURN = "<｜return｜>"
DEPTHS = {"low": 16, "high": 32, "max": 128}
ENV_ROLES = {"system": "system", "developer": "system", "user": "user", "tool": "tool"}
ELEMENTS = ("environment", "system", "user", "tool", "name", "content", "metadata", "arg")


def request_depth(request: dict) -> str | float | None:
    effort = request.get("reasoning_effort")
    if effort is not None:
        if effort == "medium":
            return "high"
        if not isinstance(effort, str) or effort not in DEPTHS:
            raise ValueError("reasoning_effort must be low, medium, high or max")
        return effort
    kwargs = request.get("chat_template_kwargs")
    if kwargs is None:
        return "max"
    if not isinstance(kwargs, dict):
        raise TypeError("chat_template_kwargs must be an object")
    return kwargs.get("depth", "max")


def _depth_budget(depth: str | float | None) -> int | float | None:
    if depth is None:
        return None
    if isinstance(depth, str) and depth in DEPTHS:
        return DEPTHS[depth]
    if type(depth) is int and depth > 0:
        return depth
    if isinstance(depth, float) and math.isfinite(depth) and depth > 0:
        return int(depth) if depth.is_integer() else depth
    raise ValueError("chat_template_kwargs.depth must be low, high, max, a positive number or null")


def _content(message: dict) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise TypeError("INTELLECT-4 message content must be text or text parts")
    parts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", "output_text"):
            raise ValueError("INTELLECT-4 supports only text content parts")
        parts.append(part["text"])
    return "".join(parts)


def _reasoning(message: dict) -> str:
    for key in ("reasoning_content", "thinking", "reasoning"):
        if message.get(key) is not None:
            return message[key] or message.get("reasoning") or ""
    return ""


def _function(tool: dict) -> dict:
    nested = tool.get("function")
    return nested if isinstance(nested, Mapping) else tool


def _call_arguments(function: dict) -> Mapping:
    value = function.get("arguments")
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("Tool call arguments must be a JSON object")
    return value


def _raw_or_json(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _allowed_types(schema) -> set[str] | None:
    if not isinstance(schema, Mapping):
        return None
    declared = schema.get("type")
    if isinstance(declared, str):
        return {declared}
    if isinstance(declared, list):
        return set(declared)
    options = schema.get("anyOf") or schema.get("oneOf")
    if not isinstance(options, list) or not options:
        return None
    allowed = set()
    for option in options:
        types = _allowed_types(option)
        if types is None:
            return None
        allowed.update(types)
    return allowed


_JSON_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object"}


def _read_argument(value: str, schema):
    allowed = _allowed_types(schema)
    if schema is None or allowed == {"string"}:
        return value
    try:
        decoded = json.loads(value)
    except (ValueError, RecursionError):
        return value
    if allowed is None or "string" not in allowed:
        return decoded
    kind = _JSON_TYPES.get(type(decoded))
    if kind in allowed or (kind == "integer" and "number" in allowed):
        return decoded
    return value


class Intellect4Format:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos = self._token_id(BOS)
        self.eos = self._token_id(EOS)
        self.return_id = self._token_id(RETURN)
        self.open = {name: self._token_id(f"<｜{name}｜>") for name in ELEMENTS}
        self.close = {name: self._token_id(f"</｜{name}｜>") for name in ELEMENTS}
        self._tags = {*self.open.values(), *self.close.values(), self.return_id}

    def _token_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or ids[0] != self.tokenizer.convert_tokens_to_ids(text):
            raise ValueError(f"Expected {text!r} as a single token in the INTELLECT-4 tokenizer")
        return ids[0]

    def stop_ids(self, store: Path) -> set[int]:
        return load_stop_ids(store, self.tokenizer.eos_token_id, fallback=(self.eos, self.return_id))

    def render(
        self, messages: list[dict], *, tools: list[dict] | None = None, depth: str | float | None = "max",
    ) -> list[int]:
        if not isinstance(messages, list) or not messages or any(not isinstance(m, Mapping) for m in messages):
            raise ValueError("Expected a nonempty array of message objects")
        if tools is not None and (not isinstance(tools, list) or any(not isinstance(t, Mapping) for t in tools)):
            raise ValueError("Expected an array of tool definitions")
        budget = _depth_budget(depth)
        ids = [self.bos]

        def text(value: str) -> None:
            if value:
                # Literal control tags in message fields must go through the base vocabulary.
                ids.extend(self.tokenizer.encode(value, add_special_tokens=False, split_special_tokens=True))

        def field(name: str, value: str) -> None:
            ids.append(self.open[name])
            text(value)
            ids.append(self.close[name])

        synthetic = {"role": "system"}
        if messages[0].get("role") not in ("system", "developer") and (tools or budget is not None):
            messages = [synthetic, *messages]

        in_env = False
        prior_calls = []
        output_index = 0
        for index, message in enumerate(messages):
            role = message.get("role")
            if role == "assistant":
                if in_env:
                    ids.append(self.close["environment"])
                    in_env = False
                text(_reasoning(message))
                if answer := _content(message):
                    ids.append(self.open["user"])
                    field("content", answer)
                    ids.append(self.close["user"])
                prior_calls = []
                output_index = 0
                for call in message.get("tool_calls") or []:
                    function = _function(call)
                    name = str(function["name"])
                    prior_calls.append((call.get("id"), name))
                    ids.append(self.open["tool"])
                    field("name", name)
                    ids.append(self.open["content"])
                    for key, value in _call_arguments(function).items():
                        ids.append(self.open["arg"])
                        field("name", str(key))
                        field("content", _raw_or_json(value))
                        ids.append(self.close["arg"])
                    ids.extend((self.close["content"], self.close["tool"]))
                ids.append(self.return_id)
                continue

            element = ENV_ROLES.get(role)
            if element is None:
                raise ValueError(f"Unsupported INTELLECT-4 message role {role!r}")
            if not in_env:
                ids.append(self.open["environment"])
                in_env = True
            ids.append(self.open[element])
            metadata = message.get("metadata")
            if index == 0 and element == "system":
                if metadata is not None and not isinstance(metadata, Mapping):
                    raise ValueError("The first system or developer message's metadata must be an object")
                metadata = dict(metadata or {})
                if budget is not None:
                    metadata["depth"] = budget
                if metadata:
                    field("metadata", _raw_or_json(metadata))
                for tool in tools or []:
                    function = _function(tool)
                    definition = {k: v for k, v in function.items() if k not in ("name", "type")}
                    ids.append(self.open["tool"])
                    field("name", str(function["name"]))
                    field("content", _raw_or_json(definition))
                    ids.append(self.close["tool"])
            else:
                name = message.get("name")
                if role == "tool":
                    if not name:
                        call_id = message.get("tool_call_id")
                        name = next((n for i, n in prior_calls if i and i == call_id), None)
                        if name is None and output_index < len(prior_calls):
                            name = prior_calls[output_index][1]
                    if not name:
                        raise ValueError("Tool output requires a name or a matching tool call")
                    output_index += 1
                if name:
                    field("name", str(name))
                if metadata is not None:
                    field("metadata", _raw_or_json(metadata))
            if message is not synthetic:
                field("content", _content(message))
            ids.append(self.close[element])
        if in_env:
            ids.append(self.close["environment"])
        return ids

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False) if ids else ""

    def _field(self, ids: list[int], pos: int, name: str) -> tuple[str | None, int]:
        if pos < len(ids) and ids[pos] == self.open[name]:
            for end in range(pos + 1, len(ids)):
                if ids[end] == self.close[name]:
                    return self._decode(ids[pos + 1:end]), end + 1
                if ids[end] in self._tags:
                    break
        return None, pos

    def _answer_text(self, ids: list[int]) -> str:
        _, pos = self._field(ids, 0, "name")
        text, end = self._field(ids, pos, "content")
        if end == len(ids) and text is not None:
            return text
        if ids[pos:pos + 1] == [self.open["content"]] and self.close["content"] not in ids[pos:]:
            return self._decode(ids[pos + 1:])
        return self._decode(ids)

    def _read_call(self, ids: list[int], schemas: dict) -> dict | None:
        name, pos = self._field(ids, 0, "name")
        if not name or ids[pos:pos + 1] != [self.open["content"]] or ids[-1] != self.close["content"]:
            return None
        args = {}
        schema = schemas.get(name)
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if not isinstance(properties, Mapping):
            properties = {}
        pos += 1
        while pos < len(ids) - 1:
            if ids[pos] != self.open["arg"]:
                return None
            key, pos = self._field(ids, pos + 1, "name")
            value, pos = self._field(ids, pos, "content")
            if not key or key in args or value is None or ids[pos:pos + 1] != [self.close["arg"]]:
                return None
            args[key] = _read_argument(value, properties.get(key))
            pos += 1
        return {"id": f"call_{uuid4().hex[:24]}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}

    def parse(self, ids: list[int], *, stop_ids: set[int], tools: list[dict] | None = None) -> tuple[dict, str]:
        end = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
        schemas = {str(fn.get("name")): fn.get("parameters") for fn in map(_function, tools or [])}
        reasoning, content, calls = [], [], []
        closers = {self.open["user"]: self.close["user"], self.open["tool"]: self.close["tool"]}
        pos = 0
        while pos < end:
            token = ids[pos]
            if token not in closers:
                reasoning.append(token)
                pos += 1
                continue
            close = next((i for i in range(pos + 1, end) if ids[i] == closers[token]), end)
            block = ids[pos + 1:close]
            if token == self.open["user"]:
                content.append(self._answer_text(block))
            elif close < end and (call := self._read_call(block, schemas)) is not None:
                calls.append(call)
            pos = close + 1
        message = {"role": "assistant", "content": "".join(content), "reasoning_content": self._decode(reasoning) or None}
        if calls:
            message["tool_calls"] = calls
        if end == len(ids):
            return message, "length"
        return message, "tool_calls" if calls else "stop"
