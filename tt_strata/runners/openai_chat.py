# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Response framing for DeepSeek V4.1 and Ling 3.2 chat."""

import json
import re
from uuid import uuid4

from .chat_requests import JSON_TYPES, schema_types

_DSML_OPEN = "<｜DSML｜ calls>"
_DSML_BLOCK = re.compile(r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>", re.DOTALL)
_DSML_CALL = re.compile(r'<｜DSML｜ invoke name="([^"]+)">(.*?)</｜DSML｜ invoke>', re.DOTALL)
_DSML_PARAMETER = re.compile(
    r'<｜DSML｜ parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜ parameter>', re.DOTALL,
)
_LING_OPEN = "<tool_call>"
_LING_CALL = re.compile(r"<tool_call>\s*([^\s<]+)(.*?)</tool_call>", re.DOTALL)
_LING_PARAMETER = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def _json_value(raw: str):
    value = json.loads(raw)
    json.dumps(value, allow_nan=False)
    return value


def _dsml_value(parameter, _schema):
    return parameter[3] if parameter[2] == "true" else _json_value(parameter[3])


def _ling_value(parameter, schema):
    raw = parameter[2]
    allowed = schema_types(schema)
    if allowed == {"string"}:
        return raw
    try:
        value = _json_value(raw)
    except (ValueError, RecursionError):
        if allowed is not None and "string" not in allowed:
            raise
        return raw
    kind = JSON_TYPES.get(type(value), "string")
    if allowed is None or kind in allowed or (kind == "integer" and "number" in allowed):
        return value
    if "string" in allowed:
        return raw
    raise ValueError("Ling tool argument does not match its declared type")


def _read_parameters(body, pattern, read_value, schema) -> dict | None:
    properties = schema.get("properties", {})
    args = {}
    end = 0
    for parameter in pattern.finditer(body):
        name = parameter[1].strip()
        if not name or name in args or body[end:parameter.start()].strip():
            return None
        try:
            args[name] = read_value(parameter, properties.get(name, schema.get("additionalProperties")))
        except (ValueError, RecursionError):
            return None
        end = parameter.end()
    return None if body[end:].strip() else args


def _read_call(match, functions, pattern, read_value) -> dict | None:
    name, body = match.groups()
    if name not in functions:
        return None
    args = _read_parameters(body, pattern, read_value, functions[name].get("parameters") or {})
    if args is None:
        return None
    return openai_tool_call(name, args)


def openai_tool_call(name: str, args: dict) -> dict:
    return {"id": f"call_{uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)}}


def _deepseek_calls(block: str, functions: dict) -> tuple[list[dict], str]:
    calls, remainder = [], []
    end = 0
    for match in _DSML_CALL.finditer(block):
        if block[end:match.start()].strip():
            break
        if call := _read_call(match, functions, _DSML_PARAMETER, _dsml_value):
            calls.append(call)
        else:
            remainder.append(block[end:match.end()])
        end = match.end()
    if block[end:].strip():
        remainder.append(block[end:])
    return calls, "".join(remainder)


class NativeChatReply:
    def __init__(self, tokenizer, *, ling: bool = False):
        self.tokenizer = tokenizer
        self.ling = ling
        self.think_start, self.think_end, self.ling_call = tokenizer.convert_tokens_to_ids(
            ["<think>", "</think>", _LING_OPEN],
        )

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True) if ids else ""

    def _thinking_boundary(self, ids: list[int], functions: dict) -> int:
        if self.think_end in ids:
            return ids.index(self.think_end)
        if self.ling and functions:
            # Ling can start a tool turn without an explicit thinking closer.
            for index, token in enumerate(ids):
                if token == self.ling_call:
                    call = _LING_CALL.match(self._decode(ids[index:]))
                    if call and call[1] in functions:
                        return index
        return len(ids)

    def parse(self, ids: list[int], stops: set[int], functions: dict, *, thinking_open: bool) -> tuple[dict, str]:
        end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
        reply = ids[:end]
        before = ""
        if not thinking_open and self.think_start in reply:
            begin = reply.index(self.think_start)
            prefix = self._decode(reply[:begin])
            if not prefix.strip():
                before, reply = prefix, reply[begin + 1:]
                thinking_open = True
        reasoning = ""
        if thinking_open:
            close = self._thinking_boundary(reply, functions)
            reasoning = self._decode(reply[:close])
            reply = reply[close + 1:] if reply[close:close + 1] == [self.think_end] else reply[close:]

        text = before + self._decode(reply)
        calls = []
        if functions:
            content = []
            cursor = 0
            for block in (_LING_CALL if self.ling else _DSML_BLOCK).finditer(text):
                content.append(text[cursor:block.start()])
                cursor = block.end()
                if self.ling:
                    if call := _read_call(block, functions, _LING_PARAMETER, _ling_value):
                        calls.append(call)
                    else:
                        content.append(block[0])
                else:
                    emitted, unparsed = _deepseek_calls(block[1], functions)
                    calls.extend(emitted)
                    content.append(unparsed if emitted else block[0])
            tail = text[cursor:]
            if end == len(ids):
                tail = tail.partition(_LING_OPEN if self.ling else _DSML_OPEN)[0]
            text = "".join(content) + tail
        message = {"role": "assistant", "content": text, "reasoning_content": reasoning or None}
        if calls:
            message["tool_calls"] = calls
        finish = "length" if end == len(ids) else "tool_calls" if calls else "stop"
        return message, finish
