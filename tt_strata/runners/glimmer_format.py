# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Muse Glimmer 1.5 response framing and ATEM function calls."""

import html
import json
import re
from uuid import uuid4

from .chat_requests import JSON_TYPES, schema_types

_NAME = r"[A-Za-z0-9_.-]+"
_HEADER = re.compile(rf"\s*(?:assistant\s*)?(?:to=({_NAME}))?\s*")
_PARTIAL_HEADER = re.compile(r"\s*(?:assistant\s+)?to=[A-Za-z0-9_.-]*\s*")
_INVOKE = re.compile(r'<atem:invoke\b[^<>]*?\bname="([^"]+)"[^<>]*>(.*?)</atem:invoke>', re.DOTALL)
_PARAM = re.compile(r'<atem:parameter\b[^<>]*?\bname="([^"]+)"[^<>]*>(.*?)</atem:parameter>', re.DOTALL)
_CHANNELS = {"self", "commentary", "user", "developer"}


def check_tool_names(functions: dict) -> None:
    for name in functions:
        if name in _CHANNELS or not re.fullmatch(_NAME, name):
            raise ValueError(f"Invalid Muse-Glimmer tool name {name!r}")


def _argument(raw: str, schema):
    allowed = schema_types(schema)
    if allowed == {"string"}:
        return raw
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError):
        return raw
    if allowed and "string" in allowed:
        kind = JSON_TYPES.get(type(value))
        if kind not in allowed and not (kind == "integer" and "number" in allowed):
            return raw
    return value


def _tool_name(name: str, functions: dict) -> str | None:
    if name in functions:
        return name
    prefix, dot, suffix = name.partition(".")
    # The maker's template advertises bare tools as "name.*".
    if dot and prefix in functions and (suffix == prefix or not any(fn.startswith(f"{prefix}.") for fn in functions)):
        return prefix
    return None


def _parse_calls(name: str, text: str, functions: dict) -> tuple[list[dict], str]:
    function = functions[name]
    schema = function.get("parameters") or {}
    properties = schema.get("properties", {})
    calls, unregistered = [], []
    for invoke in _INVOKE.finditer(text):
        tool = _tool_name(html.unescape(invoke[1]), functions)
        if tool is None:
            unregistered.append(invoke[0])
        if tool != name:
            continue
        body = invoke[2]
        args = {}
        end = 0
        for param in _PARAM.finditer(body):
            key = html.unescape(param[1])
            if not key or key in args or body[end:param.start()].strip():
                break
            args[key] = _argument(param[2], properties.get(key, schema.get("additionalProperties")))
            end = param.end()
        else:
            if not body[end:].strip():
                calls.append({"id": f"call_{uuid4().hex[:24]}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args, allow_nan=False)}})
    return calls, "".join(unregistered)


class GlimmerReply:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.start, self.message, self.eom = tokenizer.convert_tokens_to_ids(["<|start|>", "<|message|>", "<|eom|>"])

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True) if ids else ""

    def _messages(self, ids: list[int]):
        start = 0
        separator = None
        for pos, token in enumerate(ids):
            if token in (self.start, self.eom):
                if separator is not None:
                    yield self._decode(ids[start:separator]), self._decode(ids[separator + 1:pos])
                start, separator = pos + 1, None
            elif token == self.message and separator is None:
                separator = pos
        if separator is not None:
            yield self._decode(ids[start:separator]), self._decode(ids[separator + 1:])

    def parse(self, ids: list[int], stops: set[int], functions: dict) -> tuple[dict, str]:
        end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
        reply = ids[:end]
        content, reasoning, calls = [], [], []
        if any(token in (self.start, self.message, self.eom) for token in reply):
            for header, body in self._messages(reply):
                match = _HEADER.fullmatch(header)
                if match is None:
                    continue
                recipient = match[1]
                if recipient == "user":
                    content.append(body)
                elif recipient in (None, "self", "commentary"):
                    reasoning.append(body)
                elif name := _tool_name(recipient, functions):
                    emitted, unregistered = _parse_calls(name, body, functions)
                    calls.extend(emitted)
                    content.append(unregistered)
                elif recipient != "developer":
                    content.append(body)
        else:
            raw = self._decode(reply)
            if end < len(ids) or not _PARTIAL_HEADER.fullmatch(raw):
                content.append(raw)
        message = {
            "role": "assistant", "content": "".join(content),
            "reasoning_content": "\n\n".join(part for part in reasoning if part) or None,
        }
        if calls:
            message["tool_calls"] = calls
        finish = "length" if end == len(ids) else "tool_calls" if calls else "stop"
        return message, finish
