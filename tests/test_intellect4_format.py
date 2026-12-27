# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
import re
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from tt_strata.runners.chat_requests import normalize_tool_history
from tt_strata.runners.intellect4_format import BOS, EOS, RETURN, Intellect4Format

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("INTELLECT4_ASSETS", ROOT.parent / "given"))
CASES = json.loads((ROOT / "cases.json").read_text())["cases"]
TEMPLATE = (ROOT / "chat_template.jinja").read_text()


class SmallIntellect4Tokenizer:
    eos_token_id = 1
    all_special_ids = (0, 1, 2)

    def __init__(self):
        self._tokens = {BOS: 0, EOS: 1, "<｜▁pad▁｜>": 2, RETURN: 128016}
        for i, name in enumerate(("environment", "system", "user", "tool", "name", "content", "metadata", "arg")):
            self._tokens[f"<｜{name}｜>"] = 128000 + 2 * i
            self._tokens[f"</｜{name}｜>"] = 128001 + 2 * i
        self._labels = {index: label for label, index in self._tokens.items()}
        self._pattern = re.compile("(" + "|".join(map(re.escape, self._tokens)) + ")")
        self.added_tokens_decoder = {index: SimpleNamespace(special=True) for index in self._labels}

    def convert_tokens_to_ids(self, text):
        return self._tokens.get(text)

    def encode(self, text, *, add_special_tokens=False, split_special_tokens=False):
        # Use published control IDs and a disjoint range for plain Unicode text.
        if split_special_tokens:
            return [1_000_000 + ord(char) for char in text]
        ids = []
        for part in self._pattern.split(text):
            if part in self._tokens:
                ids.append(self._tokens[part])
            else:
                ids.extend(1_000_000 + ord(char) for char in part)
        return ids

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(
            chr(index - 1_000_000) if index >= 1_000_000 else self._labels[index]
            for index in ids if not skip_special_tokens or index not in self._labels
        )


@pytest.fixture(scope="module")
def small_chat():
    return Intellect4Format(SmallIntellect4Tokenizer())


@pytest.fixture(scope="module")
def tokenizer():
    if not (ASSETS / "tokenizer.json").is_file():
        pytest.skip("Set INTELLECT4_ASSETS to the supplied tokenizer directory")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(ASSETS, local_files_only=True)


@pytest.fixture(scope="module")
def chat(tokenizer):
    return Intellect4Format(tokenizer)


@pytest.fixture(scope="module", params=["small", pytest.param("published", marks=pytest.mark.chat_reference)])
def server_chat(request, small_chat):
    return small_chat if request.param == "small" else request.getfixturevalue("chat")


@pytest.fixture(scope="module")
def standalone_template():
    jinja2 = pytest.importorskip("jinja2")

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    env = jinja2.Environment()
    env.globals["raise_exception"] = raise_exception
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": False}
    return env.from_string(TEMPLATE)


@pytest.fixture(scope="module")
def reference_class():
    renderers = pytest.importorskip("renderers")
    return renderers.Intellect4Renderer, renderers.Intellect4RendererConfig


@pytest.mark.chat_reference
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_runner_ids(case, chat):
    messages = case["messages"]
    expected = case
    if case["name"].startswith("maker-call-order-"):
        # The runner restores call order before serializing these histories.
        name = f"maker-reversed-results-{case['depth']}"
        expected = next(row for row in CASES if row["name"] == name)
        assert expected["messages"] == [*messages[:-2], messages[-1], messages[-2]]
    if case["name"].startswith("item-metadata-"):
        with pytest.raises(ValueError, match="tool_call_id 'missing'"):
            chat.render(messages, tools=case["tools"], depth=case["depth"])
        messages = [*messages[:3], {**messages[3], "tool_call_id": "c1"}, messages[4]]
    assert chat.render(messages, tools=case["tools"], depth=case["depth"]) == expected["token_ids"]


@pytest.mark.chat_reference
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_live_reference_ids(case, tokenizer, reference_class):
    renderer, config = reference_class
    maker = renderer(tokenizer, config(depth=case["depth"]))
    assert maker.render_ids(case["messages"], tools=case["tools"]) == case["token_ids"]


def _template_inputs(case):
    messages = deepcopy(case["messages"])
    for message in messages:
        for call in message.get("tool_calls") or []:
            fn = call.get("function", call)
            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                fn["arguments"] = json.loads(fn["arguments"])
    return {"conversation": messages, "tools": case["tools"], "depth": case["depth"], "chat_template": TEMPLATE}


@pytest.mark.chat_reference
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_template_ids(case, tokenizer):
    jinja2 = pytest.importorskip("jinja2")
    inputs = _template_inputs(case)
    if case["literal_specials"]:
        with pytest.raises(jinja2.TemplateError, match="native INTELLECT-4 renderer"):
            tokenizer.apply_chat_template(**inputs, tokenize=False, add_generation_prompt=True)
        return
    rendered = tokenizer.apply_chat_template(**inputs, tokenize=False, add_generation_prompt=True)
    assert rendered == tokenizer.decode(case["token_ids"], skip_special_tokens=False)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    assert ids == case["token_ids"]
    assert tokenizer.apply_chat_template(**inputs, tokenize=True, return_dict=False) == ids


def _wire_calls(message):
    calls = message.get("tool_calls", [])
    assert len({call["id"] for call in calls}) == len(calls)
    assert all(call["id"].startswith("call_") and call["type"] == "function" for call in calls)
    return [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls]


@pytest.mark.chat_reference
@pytest.mark.parametrize("case", [case for case in CASES if case["name"] in {
    "maker-basic-max", "maker-multiturn-max", "arguments-0", "arguments-5", "literal-77",
}], ids=lambda case: case["name"])
def test_parser_for_each_completion_prefix(case, tokenizer, chat, reference_class):
    renderer, config = reference_class
    maker = renderer(tokenizer, config(depth=case["depth"]))
    rendered = maker.render(case["messages"], tools=case["tools"])
    stops = set(maker.get_stop_token_ids())
    tools = case["tools"]
    if case["name"].startswith("arguments-"):
        # Compare argument parsing with both fixture calls registered.
        tools = [*tools, {"type": "function", "function": {"name": "other"}}]
    for index, message in enumerate(case["messages"]):
        if message["role"] != "assistant":
            continue
        completion = [token for token, turn in zip(rendered.token_ids, rendered.message_indices) if turn == index]
        for end in range(len(completion) + 1):
            ids = completion[:end]
            parsed = maker.parse_response(ids, tools=tools)
            expected_calls = [(c.name, c.arguments) for c in parsed.tool_calls if c.status == "ok"]
            message, finish = chat.parse(ids, stop_ids=stops, tools=tools)
            assert message["content"] == parsed.content
            assert message["reasoning_content"] == parsed.reasoning_content
            assert _wire_calls(message) == expected_calls
            expected_finish = ("tool_calls" if expected_calls else "stop") if end == len(completion) else "length"
            assert finish == expected_finish


@pytest.mark.chat_reference
@pytest.mark.parametrize("answer", [
    (" Think\n<｜user｜><｜name｜>alice</｜name｜><｜content｜>first </｜content｜></｜user｜>"
     " More <｜user｜><｜content｜>second</｜content｜></｜user｜><｜end▁of▁sentence｜> discarded"),
    "<｜tool｜><｜name｜></｜name｜><｜content｜></｜content｜></｜tool｜><｜return｜>",
    "<｜tool｜><｜name｜>f</｜name｜><｜content｜>bad</｜content｜></｜tool｜><｜return｜>",
    "<｜user｜><｜content｜>half",
    " untagged only\n",
])
def test_lenient_parser(answer, tokenizer, chat, reference_class):
    renderer, _ = reference_class
    maker = renderer(tokenizer)
    ids = tokenizer.encode(answer, add_special_tokens=False)
    tools = [{"type": "function", "function": {"name": "f"}}]
    expected = maker.parse_response(ids, tools=tools)
    message, _ = chat.parse(ids, stop_ids=set(maker.get_stop_token_ids()), tools=tools)
    assert (message["content"], message["reasoning_content"]) == (expected.content, expected.reasoning_content)
    assert _wire_calls(message) == [(c.name, c.arguments) for c in expected.tool_calls if c.status == "ok"]


@pytest.mark.parametrize(("values", "raw", "expected"), [
    (["17", "18"], "17", "17"),
    ([17, 18], "17", 17),
    ([{"city": "서울"}], '{"city":"서울"}', {"city": "서울"}),
])
def test_parser_infers_enum_argument_types(small_chat, values, raw, expected):
    tools = [{"type": "function", "function": {"name": "pick", "parameters": {
        "type": "object", "properties": {"choice": {"enum": values}},
    }}}]
    output = (
        "<｜tool｜><｜name｜>pick</｜name｜><｜content｜>"
        f"<｜arg｜><｜name｜>choice</｜name｜><｜content｜>{raw}</｜content｜></｜arg｜>"
        "</｜content｜></｜tool｜><｜return｜>"
    )
    message, finish = small_chat.parse(small_chat.tokenizer.encode(output), stop_ids={1, 128016}, tools=tools)
    assert finish == "tool_calls" and _wire_calls(message) == [("pick", {"choice": expected})]


@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "weather"}}]])
def test_parser_keeps_an_unregistered_tool_as_content(server_chat, tools):
    block = "<｜tool｜><｜name｜>example</｜name｜><｜content｜></｜content｜></｜tool｜>"
    output = server_chat.tokenizer.encode("Think." + block + RETURN, add_special_tokens=False)
    message, finish = server_chat.parse(output, stop_ids={1, 128016}, tools=tools)
    assert finish == "stop"
    assert message == {"role": "assistant", "content": block, "reasoning_content": "Think."}


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", '[{"value":1e999}]'])
def test_intellect4_tool_arguments_serialize_as_finite_json(small_chat, raw):
    tools = [{"type": "function", "function": {"name": "pick", "parameters": {
        "type": "object", "properties": {"choice": {}},
    }}}]
    reply = (
        "<｜tool｜><｜name｜>pick</｜name｜><｜content｜>"
        f"<｜arg｜><｜name｜>choice</｜name｜><｜content｜>{raw}</｜content｜></｜arg｜>"
        "</｜content｜></｜tool｜><｜return｜>"
    )
    message, finish = small_chat.parse(small_chat.tokenizer.encode(reply), stop_ids={1, 128016}, tools=tools)
    assert finish == "tool_calls" and _wire_calls(message) == [("pick", {"choice": raw})]


@pytest.mark.parametrize(("tail", "content"), [
    ("<｜name｜>", ""),
    ("<｜name｜>Alice", ""),
    ("<｜name｜>Alice</｜name｜>", ""),
    ("<｜name｜>Alice</｜name｜><｜content｜>Half", "Half"),
])
def test_cutoff_holds_name_fields_until_content_starts(small_chat, tail, content):
    ids = small_chat.tokenizer.encode("thinking<｜user｜>" + tail)
    message, finish = small_chat.parse(ids, stop_ids={1, 128016})
    assert finish == "length"
    assert message["content"] == content and message["reasoning_content"] == "thinking"


@pytest.mark.chat_reference
def test_legacy_deepseek_format_would_render_the_wrong_ids(chat, tokenizer):
    messages = [{"role": "user", "content": "hello <｜return｜>"}]
    old = "<｜begin▁of▁sentence｜><｜User｜>hello <｜return｜><｜Assistant｜></think>\n"
    legacy_ids = tokenizer.encode(old, add_special_tokens=False)
    ids = chat.render(messages)
    assert ids != legacy_ids
    assert chat.return_id in legacy_ids and chat.return_id not in ids
    assert chat.open["environment"] in ids


def test_standalone_template_rejects_a_literal_tag_joined_from_text_parts(small_chat, standalone_template):
    from jinja2 import TemplateError

    messages = [{"role": "user", "content": [
        {"type": "text", "text": "literal <｜ret"}, {"type": "text", "text": "urn｜>"},
    ]}]
    assert small_chat.return_id not in small_chat.render(messages)
    with pytest.raises(TemplateError, match="native INTELLECT-4 renderer"):
        standalone_template.render(messages=messages)


def test_standalone_template_accepts_normalized_wire_tool_history(small_chat, standalone_template):
    from jinja2 import TemplateError

    messages = [
        {"role": "user", "content": "Check the orchard."},
        {"role": "assistant", "tool_calls": [{"function": {
            "name": "orchard", "arguments": '{"row":3,"tags":["서울"],"filter":{"ripe":true}}',
        }}]},
    ]
    with pytest.raises(TemplateError, match="Decode JSON strings before rendering"):
        standalone_template.render(messages=messages)

    rendered = standalone_template.render(messages=normalize_tool_history(messages))
    assert small_chat.tokenizer.encode(rendered) == small_chat.render(messages)


@pytest.mark.parametrize("result_ids", [("second", None), (None, "first")])
def test_tool_results_reserve_explicit_ids_before_positional_fallback(small_chat, standalone_template, result_ids):
    messages = [
        {"role": "user", "content": "Use both tools."},
        {"role": "assistant", "tool_calls": [
            {"id": "first", "function": {"name": "first", "arguments": {}}},
            {"id": "second", "function": {"name": "second", "arguments": {}}},
        ]},
        *({"role": "tool", "tool_call_id": call_id, "content": f"Result {i}"}
          for i, call_id in enumerate(result_ids, start=1)),
    ]
    ids = small_chat.render(messages, depth=None)
    rendered = small_chat.tokenizer.decode(ids)
    assert rendered.endswith(
        "<｜environment｜><｜tool｜><｜name｜>second</｜name｜><｜content｜>Result 1</｜content｜></｜tool｜>"
        "<｜tool｜><｜name｜>first</｜name｜><｜content｜>Result 2</｜content｜></｜tool｜></｜environment｜>"
    )
    assert standalone_template.render(messages=messages, depth=None) == rendered


@pytest.mark.parametrize("value, expected", [(None, {1, 128016}), (1, {1, 128016}), ([2, 2], {1, 2, 128016})])
def test_store_stop_ids(server_chat, tmp_path, value, expected):
    assert server_chat.stop_ids(tmp_path) == {1, 128016}
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": value}))
    assert server_chat.stop_ids(tmp_path) == expected


def test_store_ignores_an_ordinary_token_as_eos(server_chat, tmp_path):
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [1, 77]}')
    with pytest.warns(UserWarning, match="non-special.*77"):
        assert server_chat.stop_ids(tmp_path) == {1, 128016}


def test_store_rejects_a_noninteger_stop(server_chat, tmp_path):
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [1, true]}')
    with pytest.raises(ValueError, match="eos_token_id.*integer"):
        server_chat.stop_ids(tmp_path)


@pytest.fixture
def server(server_chat, monkeypatch, tmp_path):
    from tt_strata.runners import intellect4_runner as runner

    class ScriptedModel:
        generate = runner.Intellect4StrataHost.generate

        def __init__(self):
            self.max_seq = 1024
            self._decode_trace = SimpleNamespace(_trace_replays=0, stats=lambda _: {}, forget=lambda: None)
            self.prompts = []
            self.emissions = []
            self.steps = []

        def prefill(self, ids):
            self.prompts.append(ids)
            self.tokens = iter(self.emissions)
            return next(self.tokens)

        def decode_step(self, previous, pos):
            self.steps.append((previous, pos))
            return next(self.tokens)

    stub = ScriptedModel()
    srv = runner.server_stop.TraceHTTPServer.__new__(runner.server_stop.TraceHTTPServer)

    def make_server(address, handler):
        srv.handler = handler
        return srv

    monkeypatch.setattr(runner.server_stop, "TraceHTTPServer", make_server)
    monkeypatch.setattr(runner.server_stop, "serve", lambda *_: None)
    args = SimpleNamespace(host="localhost", port=0, max_new_tokens=128, model_id="intellect4")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [2, 128016]}')
    runner.run_server(stub, server_chat, server_chat.stop_ids(tmp_path), args)

    def request(body):
        data = json.dumps(body).encode()
        handler = srv.handler.__new__(srv.handler)
        handler.server = srv
        handler.path = "/v1/chat/completions"
        handler.rfile = BytesIO(data)
        handler.wfile = BytesIO()
        handler.headers = {"Content-Length": str(len(data))}
        statuses = []
        handler.send_response = statuses.append
        handler.send_header = handler.end_headers = lambda *_: None
        handler.do_POST()
        return statuses[0], json.loads(handler.wfile.getvalue())

    return stub, request


@pytest.mark.parametrize("stop", [1, 2, 128016])
def test_server_stops_before_out_of_turn_text(server, server_chat, stop):
    model, request = server
    ids = server_chat.tokenizer.encode(" 생각 <｜user｜><｜content｜>답변</｜content｜></｜user｜>", add_special_tokens=False)
    model.emissions = [*ids, stop, 912]
    messages = [{"role": "user", "content": "안녕 <｜return｜>"}]
    status, data = request({"messages": messages, "reasoning_effort": "medium", "chat_template_kwargs": {"depth": "low"}})
    assert status == 200
    assert model.prompts == [server_chat.render(messages, depth="high")]
    assert [step[0] for step in model.steps] == ids
    assert data["usage"]["completion_tokens"] == len(ids) + 1
    assert data["choices"] == [{"index": 0, "finish_reason": "stop", "message": {
        "role": "assistant", "content": "답변", "reasoning_content": " 생각 ",
    }}]


@pytest.mark.parametrize("context_cap", [False, True])
def test_server_parses_a_cut_off_answer(server, server_chat, context_cap):
    model, request = server
    ids = server_chat.tokenizer.encode("<｜user｜><｜content｜>Half a", add_special_tokens=False)
    model.emissions = [*ids, server_chat.return_id]
    messages = [{"role": "user", "content": "a prompt"}]
    if context_cap:
        model.max_seq = len(server_chat.render(messages, depth=None)) + len(ids)
    status, data = request({"messages": messages, "max_completion_tokens": 64 if context_cap else len(ids),
                            "chat_template_kwargs": {"depth": None}})
    assert status == 200
    assert model.prompts == [server_chat.render(messages, depth=None)]
    assert data["choices"][0]["finish_reason"] == "length"
    assert data["choices"][0]["message"]["content"] == "Half a"
    if context_cap:
        assert data["usage"]["total_tokens"] == model.max_seq


def test_generation_itself_reserves_a_context_position(server):
    model, _ = server
    model.max_seq = 5
    model.emissions = [42, 1]
    ids, stats = model.generate([11] * 4, max_new_tokens=8, eos_ids={1})
    assert ids == [42]
    assert stats["prompt_tokens"] + stats["gen_tokens"] == model.max_seq
    with pytest.raises(ValueError, match="leaves no room"):
        model.generate([11] * 5, max_new_tokens=8, eos_ids={1})
    assert model.prompts == [[11] * 4]


def test_intellect4_ignores_the_generic_thinking_switch_like_the_maker(server, server_chat):
    model, request = server
    model.emissions = [server_chat.return_id]
    messages = [{"role": "user", "content": "Hello"}]
    for options in ({"enable_thinking": False}, {"chat_template_kwargs": {"enable_thinking": False}}):
        assert request({"messages": messages, **options})[0] == 200
    assert model.prompts == [server_chat.render(messages, depth="max")] * 2

    status, body = request({"messages": messages, "enable_thinking": False, "reasoning_effort": "none"})
    assert status == 400 and "low, high or max" in body["error"]
    assert request({"messages": messages, "chat_template_kwargs": {"enable_thinking": "false"}})[0] == 400
    assert len(model.prompts) == 2


def test_server_returns_openai_tool_calls(server, server_chat):
    model, request = server
    case = next(case for case in CASES if case["name"] == "maker-basic-max")
    messages = case["messages"][:2]
    completion = ("Look first.<｜tool｜><｜name｜>bash</｜name｜><｜content｜>"
                  "<｜arg｜><｜name｜>command</｜name｜><｜content｜>17</｜content｜></｜arg｜>"
                  "<｜arg｜><｜name｜>timeout</｜name｜><｜content｜>5</｜content｜></｜arg｜>"
                  "</｜content｜></｜tool｜><｜return｜>")
    model.emissions = server_chat.tokenizer.encode(completion, add_special_tokens=False)
    status, data = request({"messages": messages, "tools": case["tools"]})
    assert status == 200
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert _wire_calls(choice["message"]) == [("bash", {"command": "17", "timeout": 5})]


@pytest.mark.parametrize("invalid, field", [
    ({"reasoning_effort": "turbo"}, "reasoning_effort"),
    ({"reasoning_effort": 15}, "reasoning_effort"),
    ({"chat_template_kwargs": {"depth": True}}, "depth"),
    ({"chat_template_kwargs": {"depth": "medium"}}, "depth"),
    ({"chat_template_kwargs": {"depth": 0}}, "depth"),
    ({"chat_template_kwargs": 3}, "chat_template_kwargs"),
    ({"prompt": "hello " * 2048}, "limit"),
    ({"messages": []}, "nonempty"),
])
def test_server_rejects_invalid_or_oversized_requests(server, invalid, field):
    model, request = server
    status, data = request({"prompt": "hello", **invalid})
    assert status == 400
    assert field in data["error"]
    assert model.prompts == []


@pytest.mark.parametrize(("schema", "field"), [
    ({"properties": {"x": {"type": [{}]}}}, "properties.x.type"),
    ({"properties": {"x": {"anyOf": [{"type": "string"}, {"type": "broken"}]}}}, "anyOf[1].type"),
    ({"properties": []}, "properties"),
    ({"required": [False]}, "required"),
])
def test_server_rejects_invalid_tool_schema_before_generation(server, schema, field):
    model, request = server
    model.emissions = [1]
    status, data = request({"prompt": "hello", "tools": [{"type": "function", "function": {
        "name": "run", "parameters": schema,
    }}]})
    assert status == 400
    assert field in data["error"]
    assert model.prompts == []
