# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

CLIENT_REQUESTS = json.loads((Path(__file__).with_name("fixtures") / "chat_client_requests.json").read_text())


@pytest.fixture(params=["intellect4", "deepseek", "ling", "glimmer", "nemochonk"])
def chat_http(request, monkeypatch):
    return _chat_http(request.param, monkeypatch)


def _chat_http(model, monkeypatch, tokenizer=None):
    pytest.importorskip("jinja2")
    from tt_strata.runners import (
        deepseek_v41_runner,
        glimmer_runner,
        intellect4_runner,
        ling32_flash_runner,
        nemochonk_runner,
        server_stop,
    )

    def make_server(address, handler):
        server.handler = handler
        return server

    def serve(_server, lock):
        server.lock = lock

    server = server_stop.TraceHTTPServer.__new__(server_stop.TraceHTTPServer)
    monkeypatch.setattr(server_stop, "TraceHTTPServer", make_server)
    monkeypatch.setattr(server_stop, "TraceThreadingHTTPServer", make_server)
    monkeypatch.setattr(nemochonk_runner, "ThreadingHTTPServer", make_server)
    monkeypatch.setattr(server_stop, "serve", serve)
    host = SimpleNamespace(max_seq=32, generate=Mock(), release_trace=Mock(), _decode_trace=SimpleNamespace(forget=Mock()))
    host.prompt_tokens = 1

    def prompt_ids(*args, **kwargs):
        return [42] * host.prompt_tokens

    if tokenizer is None:
        tok = Mock(eos_token_id=1, eos_id=2, decode=Mock(return_value="answer"))
        tok.parse_chat.return_value = {"role": "assistant", "content": "answer", "reasoning_content": None}
        tok.convert_tokens_to_ids.return_value = [200022, 200023, 200007]
        tok.apply_chat_template.side_effect = tok.encode_messages.side_effect = prompt_ids
        stop = 1
        output = [42]
    else:
        tok = tokenizer
        host.max_seq = 4096
        stop = tok.eos_id if model == "nemochonk" else tok.eos_token_id
        output = [stop]
    server.tokenizer = tok
    host.generate.side_effect = lambda ids, **kwargs: (output, {"prompt_tokens": len(ids), "gen_tokens": 1})
    if model == "intellect4":
        if tokenizer is None:
            chat = Mock(render=Mock(side_effect=prompt_ids), parse=Mock(return_value=({"content": "answer"}, "length")))
        else:
            chat = intellect4_runner.Intellect4Format(tok)
        args = SimpleNamespace(host="localhost", port=0, max_new_tokens=128, model_id="model")
        intellect4_runner.run_server(host, chat, {stop}, args)
    elif model == "deepseek":
        deepseek_v41_runner._serve_openai(host, tok, "model", "localhost", 0)
    elif model == "ling":
        def generate(_host, ids, max_new, eos):
            tokens, _ = host.generate(ids, max_new_tokens=max_new, eos_ids=eos)
            return tokens, [], 0.0

        monkeypatch.setattr(ling32_flash_runner, "_generate", generate)
        ling32_flash_runner._serve_openai(host, tok, {stop}, "model", "localhost", 0)
    elif model == "glimmer":
        glimmer_runner.run_server(host, tok, {stop}, "model", "localhost", 0)
    else:
        nemochonk_runner.run_server(host, tok, "model", "localhost", 0)

    def send(body):
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        handler = server.handler.__new__(server.handler)
        handler.server = server
        handler.path = "/v1/chat/completions"
        handler.rfile = BytesIO(data)
        handler.wfile = BytesIO()
        handler.headers = {"Content-Length": str(len(data))}
        statuses = []
        handler.send_response = lambda code: statuses.append((code, server.lock.locked()))
        handler.send_header = handler.end_headers = lambda *_: None
        handler.do_POST()
        return *statuses[0], json.loads(handler.wfile.getvalue())

    return send, host, server


@pytest.fixture(scope="module", params=[
    ("intellect4", "INTELLECT4_ASSETS"), ("deepseek", "DEEPSEEK_V41_ASSETS"), ("ling", "LING32_FLASH_ASSETS"),
    ("glimmer", "GLIMMER_ASSETS"), ("nemochonk", "NEMOCHONK_TOKENIZER"),
], ids=lambda item: item[0])
def published_chat_tokenizer(request):
    model, env = request.param
    assets = os.environ.get(env)
    if not assets:
        pytest.skip(f"Set {env} to the published tokenizer assets")
    if model == "nemochonk":
        from tt_strata.runners.nemochonk_runner import TekkenV15Tokenizer

        return model, TekkenV15Tokenizer(assets)
    transformers = pytest.importorskip("transformers")
    return model, transformers.AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)


WEATHER_TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
}}}]


def _weather_turn(cities):
    calls, results = [], []
    for city, temperature in cities:
        call_id = f"call_{city.lower()}"
        calls.append({"id": call_id, "type": "function", "function": {
            "name": "get_weather", "arguments": json.dumps({"city": city}),
        }})
        results.append({"role": "tool", "tool_call_id": call_id, "content": f"{city}: {temperature} C"})
    messages = [{"role": "user", "content": "Check the weather."}, {"role": "assistant", "tool_calls": calls}]
    return messages, results


def test_tool_result_order_leaves_an_unlinked_result_in_its_slot():
    from tt_strata.runners.chat_requests import order_tool_results

    messages, (seoul, osaka, oslo) = _weather_turn([("Seoul", 22), ("Osaka", 11), ("Oslo", -3)])
    del osaka["tool_call_id"]
    history = [*messages, oslo, osaka, seoul]
    assert order_tool_results(history) == [*messages, seoul, osaka, oslo]
    assert history[-3:] == [oslo, osaka, seoul]


@pytest.mark.chat_reference
@pytest.mark.parametrize("idless", [None, "missing", "null"], ids=["all-ids", "missing-id", "null-id"])
def test_published_native_formats_restore_tool_call_order(published_chat_tokenizer, monkeypatch, idless):
    model, tokenizer = published_chat_tokenizer
    send, host, _ = _chat_http(model, monkeypatch, tokenizer)
    cities = [("Seoul", 22), ("Oslo", -3)]
    if idless:
        cities.append(("Tokyo", 11))
    messages, results = _weather_turn(cities)
    if idless:
        results[-1]["name"] = "get_weather"
        if idless == "missing":
            del results[-1]["tool_call_id"]
        else:
            results[-1]["tool_call_id"] = None

    code, _, body = send({"messages": [*messages, results[1], results[0], *results[2:]], "tools": WEATHER_TOOLS})
    assert code == 200, body
    prompt_ids = host.generate.call_args.args[0]
    rendered = tokenizer.decode(prompt_ids)
    positions = [rendered.index(result["content"]) for result in results]
    assert positions == sorted(positions)
    assert send({"messages": [*messages, *results], "tools": WEATHER_TOOLS})[0] == 200
    assert host.generate.call_args.args[0] == prompt_ids


@pytest.mark.chat_reference
@pytest.mark.parametrize("wrong_id", ["unregistered", "call_seoul"])
def test_published_native_formats_reject_ids_outside_the_turn(published_chat_tokenizer, monkeypatch, wrong_id):
    model, tokenizer = published_chat_tokenizer
    send, host, _ = _chat_http(model, monkeypatch, tokenizer)
    first, results = _weather_turn([("Seoul", 22)])
    second, (result,) = _weather_turn([("Oslo", -3)])
    history = [*first, *results, *second, {**result, "tool_call_id": wrong_id}]
    code, locked, body = send({"messages": history, "tools": WEATHER_TOOLS})
    assert code == 400 and not locked
    assert wrong_id in body["error"] and "preceding assistant turn" in body["error"]
    host.generate.assert_not_called()


@pytest.mark.chat_reference
@pytest.mark.parametrize("leading_system", [False, True])
def test_native_developer_instructions_match_maker_roles(published_chat_tokenizer, monkeypatch, leading_system):
    model, tokenizer = published_chat_tokenizer
    send, host, _ = _chat_http(model, monkeypatch, tokenizer)
    prefix = [{"role": "system", "content": "Use metric units."}] if leading_system else []
    instructions = {"role": "system", "content": "Be brief in Korean."}
    user = {"role": "user", "content": "What is the weather?"}
    assert send({"messages": [*prefix, instructions, user]})[0] == 200
    expected = host.generate.call_args.args[0]
    assert instructions["content"] in tokenizer.decode(expected)
    messages = [*prefix, {**instructions, "role": "developer"}, user]
    if model == "glimmer":
        expected = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
    code, _, body = send({"messages": messages})
    assert code == 200, body
    assert host.generate.call_args.args[0] == expected


@pytest.mark.chat_reference
def test_native_list_content_accepts_text_aliases(published_chat_tokenizer, monkeypatch):
    model, tokenizer = published_chat_tokenizer
    send, host, _ = _chat_http(model, monkeypatch, tokenizer)
    turn, results = _weather_turn([("Seoul", 22)])
    messages = [
        {"role": "system", "content": "Use metric units."},
        turn[0],
        {**turn[1], "content": "Checking now."},
        *results,
    ]
    for message in messages:
        message["content"] = [
            {"type": "text", "text": message["content"]},
            {"type": "text", "text": " Temperature only."},
        ]
    code, _, body = send({"messages": messages, "tools": WEATHER_TOOLS})
    assert code == 200, body
    expected = host.generate.call_args.args[0]
    rendered = tokenizer.decode(expected)
    for message in messages:
        assert all(part["text"].strip() in rendered for part in message["content"])

    aliases = [{**message, "content": [
        {**part, "type": alias} for part, alias in zip(message["content"], ("input_text", "output_text"), strict=True)
    ]} for message in messages]
    code, _, body = send({"messages": aliases, "tools": WEATHER_TOOLS})
    assert code == 200, body
    assert host.generate.call_args.args[0] == expected


@pytest.mark.chat_reference
@pytest.mark.parametrize("client", CLIENT_REQUESTS)
def test_native_formats_accept_client_payloads(published_chat_tokenizer, monkeypatch, client):
    model, tokenizer = published_chat_tokenizer
    send, host, _ = _chat_http(model, monkeypatch, tokenizer)
    request = CLIENT_REQUESTS[client]["request"]
    code, _, body = send(request)
    assert code == 200, body
    generation = host.generate.call_args
    omitted = {key: value for key, value in request.items() if value is not None}
    omitted["messages"] = [
        {key: value for key, value in message.items() if value is not None}
        for message in request["messages"]
    ]
    assert send(omitted)[0] == 200
    assert host.generate.call_args == generation


@pytest.mark.parametrize(("payload", "field"), [
    (b"{bad", "property name"),
    (b"[]", "request object"),
    ({"model": {}}, "model"),
    ({"model": "\ud800"}, "UTF-8"),
    ({"max_tokens": True}, "max_tokens"),
    ({"max_tokens": 2.5}, "max_tokens"),
    ({"max_tokens": 0}, "max_tokens"),
    ({"max_tokens": -4}, "max_tokens"),
    ({"max_tokens": 1, "max_completion_tokens": 0}, "max_completion_tokens"),
    ({"reasoning_effort": False}, "reasoning_effort"),
    ({"reasoning_effort": "turbo"}, "reasoning_effort"),
    ({"reasoning_effort": "low", "chat_template_kwargs": []}, "chat_template_kwargs"),
    ({"reasoning_effort": "low", "chat_template_kwargs": {"depth": []}}, "depth"),
    ({"messages": [False]}, "messages[0]"),
    ({"messages": [{"role": "user", "content": [{"type": "text"}]}]}, "content"),
    ({"messages": [{"role": "assistant", "tool_calls": False}]}, "tool_calls"),
    ({"messages": [{"role": "assistant", "reasoning_content": False}]}, "reasoning_content"),
    ({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": 4}}]}]}, "function name"),
])
def test_bad_request_gets_a_clear_400_before_generation(chat_http, payload, field):
    send, host, _ = chat_http
    body = ({"messages": [{"role": "user", "content": "Hi"}], **payload} if isinstance(payload, dict) else payload)
    code, locked, data = send(body)
    assert code == 400 and not locked
    assert field in data["error"]
    host.generate.assert_not_called()


@pytest.mark.parametrize(("null_fields", "given_fields"), [
    ({"max_tokens": None}, {"max_completion_tokens": 3}),
    ({"max_completion_tokens": None}, {"max_tokens": 2}),
    ({"chat_template_kwargs": None}, {}),
    ({"enable_thinking": None}, {}),
    ({"chat_template_kwargs": {"enable_thinking": None}}, {"enable_thinking": True}),
    ({"model": None}, {}),
    ({"prompt": None}, {}),
    ({key: None for key in ("tools", "tool_choice", "stream", "stop", "temperature", "top_p", "n")}, {}),
])
def test_optional_null_fields_match_omission(chat_http, null_fields, given_fields):
    send, host, _ = chat_http
    request = {"messages": [{"role": "user", "content": "Hi"}], **given_fields}
    assert send(request)[0] == 200
    generation = host.generate.call_args
    code, _, body = send({**request, **null_fields})
    assert code == 200, body
    assert host.generate.call_args == generation


@pytest.mark.parametrize("chat_http", ["deepseek", "ling"], indirect=True)
def test_null_template_thinking_keeps_the_top_level_switch(chat_http):
    send, _, server = chat_http
    status, _, body = send({
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": True,
        "chat_template_kwargs": {"enable_thinking": None},
    })
    assert status == 200, body
    assert server.tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"] is True


@pytest.mark.parametrize("chat_http", ["deepseek", "ling", "intellect4"], indirect=True)
def test_null_legacy_prompt_uses_default(chat_http):
    send, host, _ = chat_http
    assert send({})[0] == 200
    expected = host.generate.call_args
    assert send({"prompt": None})[0] == 200
    assert host.generate.call_args == expected


def test_server_caps_generation_to_remaining_positions(chat_http):
    send, host, _ = chat_http
    host.prompt_tokens = host.max_seq - 1
    request = {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}
    code, _, data = send(request)
    assert code == 200
    assert host.generate.call_args.kwargs.get("max_new_tokens", host.generate.call_args.kwargs.get("max_new")) == 1
    assert data["usage"]["total_tokens"] == host.max_seq
    assert data["choices"][0]["finish_reason"] == "length"

    host.generate.reset_mock()
    host.prompt_tokens = host.max_seq
    code, _, data = send(request)
    assert code == 400 and "leaves no room" in data["error"]
    host.generate.assert_not_called()


@pytest.mark.parametrize("chat_http", ["intellect4", "deepseek", "ling", "glimmer"], indirect=True)
def test_trace_server_sends_503_after_releasing_device_lock(chat_http):
    send, host, server = chat_http
    server._trace_error = RuntimeError("trace failed")
    code, locked, data = send({"messages": [{"role": "user", "content": "Hi"}]})
    assert (code, locked, data) == (503, False, {"error": "decoder unavailable"})
    host.generate.assert_not_called()


@pytest.mark.parametrize("chat_http", ["deepseek", "ling"], indirect=True)
def test_native_template_gets_explicit_thinking_tools_and_wire_history(chat_http):
    send, _, server = chat_http
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "tool_calls": [
            {"id": "prev", "function": {"name": "weather", "arguments": '{"city":"서울"}'}},
        ]},
        {"role": "tool", "tool_call_id": "prev", "content": "Rain"},
    ]
    tools = [{"type": "function", "function": {"name": "weather"}}]
    assert send({"messages": messages, "tools": tools, "enable_thinking": True})[0] == 200
    call = server.tokenizer.apply_chat_template.call_args
    assert call.kwargs["enable_thinking"] is True and call.kwargs["tools"] == tools
    assert call.args[0][1]["tool_calls"][0]["function"]["arguments"] == {"city": "서울"}
    assert send({"messages": messages})[0] == 200
    call = server.tokenizer.apply_chat_template.call_args
    assert call.kwargs["enable_thinking"] is False and "tools" not in call.kwargs
    assert send({"messages": messages, "chat_template_kwargs": {"enable_thinking": "false"}})[0] == 400


@pytest.mark.parametrize(("chat_http", "markup"), [
    ("deepseek", (
        '<｜DSML｜ calls><｜DSML｜ invoke name="weather">'
        '<｜DSML｜ parameter name="city" string="true">서울</｜DSML｜ parameter>'
        '</｜DSML｜ invoke></｜DSML｜ calls>'
    )),
    ("ling", "<tool_call>weather\n<arg_key>city</arg_key><arg_value>서울</arg_value></tool_call>"),
], indirect=["chat_http"])
def test_native_http_round_trips_the_returned_call_id_and_arguments(chat_http, markup):
    send, host, server = chat_http
    tok = server.tokenizer
    begin, end, _ = tok.convert_tokens_to_ids.return_value
    tok.apply_chat_template.side_effect = lambda messages, *, enable_thinking, **options: [begin if enable_thinking else end]
    tok.decode.side_effect = lambda ids, **_: {51: "Check.", 52: markup, 53: "Rain."}[ids[0]]

    def generate(ids, **_):
        return emitted, {"prompt_tokens": len(ids), "gen_tokens": len(emitted)}

    emitted = [51, end, 52, 1]
    host.generate.side_effect = generate
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}},
    }}}]
    messages = [{"role": "user", "content": "Check the weather."}]
    status, _, response = send({"messages": messages, "tools": tools, "enable_thinking": True})
    assert status == 200
    choice = response["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assistant = choice["message"]
    assert assistant["reasoning_content"] == "Check." and assistant["content"] == ""
    call, = assistant["tool_calls"]
    assert call["function"]["name"] == "weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "서울"}

    emitted = [53, 1]
    result = {"role": "tool", "tool_call_id": call["id"], "content": "Rain."}
    status, _, response = send({"messages": [*messages, assistant, result], "tools": tools})
    assert status == 200 and response["choices"][0]["message"]["content"] == "Rain."
    rendered_history = tok.apply_chat_template.call_args.args[0]
    assert rendered_history[-1] == result
    assert rendered_history[-2]["tool_calls"][0]["function"]["arguments"] == {"city": "서울"}


@pytest.mark.parametrize("chat_http", ["deepseek", "ling", "glimmer"], indirect=True)
@pytest.mark.parametrize("error", [TypeError, AttributeError, IndexError, "jinja"])
def test_native_template_error_is_a_400_after_one_render(chat_http, error):
    from jinja2 import TemplateError

    send, host, server = chat_http
    template = server.tokenizer.apply_chat_template
    template.side_effect = (TemplateError if error == "jinja" else error)("bad template")
    code, locked, body = send({"messages": [{"role": "user", "content": "Hi"}]})
    assert (code, locked, body) == (400, False, {"error": "bad template"})
    template.assert_called_once()
    host.generate.assert_not_called()


@pytest.mark.parametrize("chat_http", ["glimmer"], indirect=True)
def test_muse_http_passes_low_effort_to_the_template(chat_http):
    send, _, server = chat_http
    assert send({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "low"})[0] == 200
    assert server.tokenizer.apply_chat_template.call_args.kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize("options", [
    {"reasoning_effort": "low", "chat_template_kwargs": []},
    {"reasoning_effort": "low", "chat_template_kwargs": {"depth": []}},
    {"reasoning_effort": "low", "depth": []},
])
def test_jinja_validates_unused_depth_before_effort_override(options):
    jinja2 = pytest.importorskip("jinja2")
    template = Path(__file__).resolve().parents[1] / "chat_template.jinja"

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    with pytest.raises(jinja2.TemplateError, match="depth|chat_template_kwargs"):
        jinja2.Template(template.read_text()).render(
            messages=[{"role": "user", "content": "Hi"}], raise_exception=raise_exception, **options,
        )
