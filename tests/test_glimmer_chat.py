# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
import re
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners import glimmer_runner, server_stop
from tt_strata.runners.chat_requests import normalize_tool_history, validate_tools
from tt_strata.runners.glimmer_format import GlimmerReply

SPECIALS = {"<|end_of_text|>": 200001, "<|eom|>": 200007, "<|eot|>": 200008,
            "<|start|>": 200022, "<|message|>": 200023}
STOPS = {200001, 200008}
TOOLS = [
    {"type": "function", "function": {"name": "schedule", "parameters": {"type": "object", "properties": {
        "notes": {"type": "string"}, "count": {"type": "integer"},
    }}}},
    {"type": "namespace", "name": "forecast", "tools": [{"name": "weather", "parameters": {
        "type": "object", "properties": {"cities": {"type": "array"}, "options": {"type": "object"}},
    }}]},
]
PARALLEL = (
    ' to=self<|message|>Plan <atem:invoke name="schedule"></atem:invoke>.<|eom|>'
    '<|start|>assistant to=commentary<|message|>Checking now.<|eom|>'
    '<|start|>assistant to=schedule<|message|><atem:function_calls><atem:invoke name="schedule">\n'
    '<atem:parameter name="notes"> 17 </atem:parameter><atem:parameter name="count">2</atem:parameter>'
    '</atem:invoke></atem:function_calls><|eom|>'
    '<|start|>assistant to=forecast.weather<|message|><atem:function_calls><atem:invoke name="forecast.weather">'
    '<atem:parameter name="cities">["서울", "Rome"]</atem:parameter>'
    '<atem:parameter name="options">{"celsius": true}</atem:parameter></atem:invoke></atem:function_calls><|eot|>'
)


class MiniGlimmerTokenizer:
    eos_token_id = 200001
    apply_chat_template = None

    def convert_tokens_to_ids(self, tokens):
        return [SPECIALS[t] for t in tokens]

    def encode(self, text, *, add_special_tokens=False):
        pieces = re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text)
        ids = []
        for piece in pieces:
            if piece in SPECIALS:
                ids.append(SPECIALS[piece])
            else:
                ids.extend(1_000_000 + ord(char) for char in piece)
        return ids

    def decode(self, ids, *, skip_special_tokens=False):
        special_text = {token: text for text, token in SPECIALS.items()}
        return "".join(chr(i - 1_000_000) if i >= 1_000_000 else "" if skip_special_tokens else special_text[i] for i in ids)


def _calls(message):
    return [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in message["tool_calls"]]


def test_parallel_atem_calls_are_scoped_and_keep_argument_types():
    tok = MiniGlimmerTokenizer()
    parser = GlimmerReply(tok)
    output = tok.encode(PARALLEL + "discard after the stop")
    reply, finish = parser.parse(output, STOPS, validate_tools(TOOLS, namespaces=True))
    assert finish == "tool_calls"
    assert reply["content"] == ""
    assert reply["reasoning_content"] == 'Plan <atem:invoke name="schedule"></atem:invoke>.\n\nChecking now.'
    assert _calls(reply) == [
        ("schedule", {"notes": " 17 ", "count": 2}),
        ("forecast.weather", {"cities": ["서울", "Rome"], "options": {"celsius": True}}),
    ]
    assert len({c["id"] for c in reply["tool_calls"]}) == 2


def test_atem_cutoffs_and_non_tool_channels_never_emit_partial_calls():
    tok = MiniGlimmerTokenizer()
    parser = GlimmerReply(tok)
    functions = validate_tools(TOOLS, namespaces=True)
    visible = '<atem:invoke name="schedule"></atem:invoke> as text.'
    reply, finish = parser.parse(tok.encode(' to=user<|message|>' + visible + '<|eot|>'), STOPS, functions)
    assert finish == "stop" and reply["content"] == visible and "tool_calls" not in reply

    tail = ' to=schedule<|message|><atem:invoke name="schedule"><atem:parameter name="notes">almost'
    reply, finish = parser.parse(tok.encode(tail), STOPS, functions)
    assert finish == "length" and reply["content"] == "" and "tool_calls" not in reply

    mismatch = ' to=schedule<|message|><atem:invoke name="forecast.weather"></atem:invoke><|eot|>'
    reply, finish = parser.parse(tok.encode(mismatch), STOPS, functions)
    assert finish == "stop" and "tool_calls" not in reply

    literal = [*tok.encode(' to=user<|message|>'), *(1_000_000 + ord(c) for c in "literal <|eot|>"), 200008]
    reply, finish = parser.parse(literal, STOPS, functions)
    assert reply["content"] == "literal <|eot|>" and finish == "stop"


def test_muse_self_then_user_turn_exposes_only_the_user_text():
    tok = MiniGlimmerTokenizer()
    output = " to=self<|message|>Check first.<|eom|><|start|>assistant to=user<|message|>The answer is 7.<|eot|>"
    reply, finish = GlimmerReply(tok).parse(tok.encode(output), STOPS, {})
    assert finish == "stop"
    assert reply == {"role": "assistant", "content": "The answer is 7.", "reasoning_content": "Check first."}


@pytest.mark.parametrize("recipient", ["example", "schedule"])
def test_muse_keeps_an_unregistered_tool_as_content(recipient):
    tok = MiniGlimmerTokenizer()
    body = '<atem:invoke name="example"></atem:invoke>'
    output = f" to={recipient}<|message|>{body}<|eot|>"
    reply, finish = GlimmerReply(tok).parse(tok.encode(output), STOPS, validate_tools(TOOLS, namespaces=True))
    assert finish == "stop" and reply["content"] == body and "tool_calls" not in reply


def test_muse_recipient_aliases_cannot_choose_a_different_function():
    tok = MiniGlimmerTokenizer()
    parser = GlimmerReply(tok)
    functions = validate_tools(TOOLS, namespaces=True)
    output = ' to=schedule.schedule<|message|><atem:invoke name="schedule"></atem:invoke><|eot|>'
    reply, finish = parser.parse(tok.encode(output), STOPS, functions)
    assert finish == "tool_calls" and _calls(reply) == [("schedule", {})]

    functions["schedule.remind"] = {}
    output = ' to=schedule.other<|message|><atem:invoke name="schedule"></atem:invoke><|eot|>'
    reply, finish = parser.parse(tok.encode(output), STOPS, functions)
    assert finish == "stop" and "tool_calls" not in reply


@pytest.mark.parametrize(("raw", "expected"), [(' "0930" ', ' "0930" '), ("930", 930)])
def test_muse_union_parameters_keep_literal_strings(raw, expected):
    tok = MiniGlimmerTokenizer()
    functions = {"schedule": {"parameters": {"properties": {"time": {"type": ["integer", "string"]}}}}}
    output = (' to=schedule<|message|><atem:invoke name="schedule">'
              f'<atem:parameter name="time">{raw}</atem:parameter></atem:invoke><|eot|>')
    reply, finish = GlimmerReply(tok).parse(tok.encode(output), STOPS, functions)
    assert finish == "tool_calls" and _calls(reply) == [("schedule", {"time": expected})]


def test_glimmer_server_sends_the_tool_catalog_and_returns_calls(monkeypatch):
    tok = MiniGlimmerTokenizer()
    tok.apply_chat_template = Mock(return_value=[42])
    emits = iter(tok.encode(PARALLEL + "discard"))
    host = SimpleNamespace(max_seq=1024, use_trace=False, _trace_replays=0, release_trace=Mock(),
                           prefill=lambda _: (next(emits), None), decode_step=lambda *_: (next(emits), None))
    host.generate = lambda *args, **kw: glimmer_runner.GlimmerStrataHost.generate(host, *args, **kw)
    monkeypatch.setattr(glimmer_runner, "trace_stats", lambda *_: {"trace_replays": 0})
    response = Mock()
    server = server_stop.TraceHTTPServer.__new__(server_stop.TraceHTTPServer)
    messages = [
        {"role": "user", "content": "What should I do?"},
        {"role": "assistant", "tool_calls": [{"id": "old", "type": "function", "function": {
            "name": "schedule", "arguments": '{"count":1}',
        }}]},
        {"role": "tool", "tool_call_id": "old", "content": "Try again"},
    ]

    def make_server(address, handler):
        request = handler.__new__(handler)
        body = json.dumps({"messages": messages, "tools": TOOLS, "max_tokens": len(tok.encode(PARALLEL)) + 1}).encode()
        request.server = server
        request.path = "/v1/chat/completions"
        request.headers = {"Content-Length": str(len(body))}
        request.rfile = BytesIO(body)
        request._send = response
        server.handler = request
        return server

    monkeypatch.setattr(server_stop, "TraceThreadingHTTPServer", make_server)
    monkeypatch.setattr(server_stop, "serve", lambda srv, lock: srv.handler.do_POST())
    glimmer_runner.run_server(host, tok, STOPS, "muse", "localhost", 0)
    status, body = response.call_args.args
    assert status == 200
    assert body["usage"]["completion_tokens"] == len(tok.encode(PARALLEL))
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning_content"].split("\n\n") == [
        'Plan <atem:invoke name="schedule"></atem:invoke>.', "Checking now.",
    ]
    assert [name for name, _ in _calls(choice["message"])] == ["schedule", "forecast.weather"]
    assert tok.apply_chat_template.call_args.kwargs["tools"] == TOOLS
    rendered_messages = tok.apply_chat_template.call_args.args[0]
    assert rendered_messages[1]["tool_calls"][0]["function"]["arguments"] == {"count": 1}
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"count":1}'


@pytest.mark.chat_reference
def test_published_muse_template_and_tokenizer_agree_with_the_runner():
    assets = os.environ.get("GLIMMER_ASSETS")
    if not assets:
        pytest.skip("Set GLIMMER_ASSETS to the published tokenizer and template")
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(Path(assets), local_files_only=True)
    messages = [{"role": "user", "content": "Hi <|eot|>"}]
    ids = glimmer_runner._chat_ids(tok, normalize_tool_history(messages), tools=TOOLS, reasoning_effort="low")
    prompt = tok.decode(ids, skip_special_tokens=False)
    assert '"name": "forecast.weather"' in prompt and '"name": "schedule"' in prompt
    assert "Hi < |eot|>" in prompt
    assert "Reasoning strength: 8." in prompt
    reply, finish = GlimmerReply(tok).parse(tok.encode(PARALLEL, add_special_tokens=False), STOPS,
                                            validate_tools(TOOLS, namespaces=True))
    assert finish == "tool_calls"
    assert _calls(reply) == [("schedule", {"notes": " 17 ", "count": 2}),
                             ("forecast.weather", {"cities": ["서울", "Rome"], "options": {"celsius": True}})]
