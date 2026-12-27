# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
import re
from pathlib import Path

import pytest

from tt_strata.runners.openai_chat import NativeChatReply

THINK = 10
END_THINK = 11
LING_CALL = 12
STOP = 1
FUNCTIONS = {
    "weather": {"parameters": {"properties": {
        "city": {"type": "string"}, "days": {"type": "number"}, "data": {"type": "array"},
    }}},
    "schedule": {},
}
DSML = (
    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="weather">\n'
    '<｜DSML｜ parameter name="city" string="true">0007</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="days" string="false">2</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="data" string="false">[{"서울":true}]</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="schedule">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
)
LING = (
    "<tool_call>weather\n<arg_key>city</arg_key>\n<arg_value>0007</arg_value>\n"
    "<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n"
    '<arg_key>data</arg_key>\n<arg_value>[{"서울":true}]</arg_value>\n</tool_call>'
    "<tool_call>schedule\n</tool_call>"
)


class SmallTokenizer:
    def __init__(self):
        self._tokens = {"<think>": THINK, "</think>": END_THINK, "<tool_call>": LING_CALL}
        self._pattern = re.compile("(" + "|".join(map(re.escape, self._tokens)) + ")")
        self._labels = {index: label for label, index in self._tokens.items()}

    def convert_tokens_to_ids(self, names):
        return [self._tokens[name] for name in names]

    def encode(self, text):
        ids = []
        for part in self._pattern.split(text):
            if part in self._tokens:
                ids.append(self._tokens[part])
            else:
                ids.extend(100 + ord(char) for char in part)
        return ids

    def decode(self, ids, *, skip_special_tokens=True):
        return "".join(self._labels[token] if token in self._labels else chr(token - 100) for token in ids)


def _assert_calls(message):
    calls = [(v["function"]["name"], json.loads(v["function"]["arguments"])) for v in message["tool_calls"]]
    assert calls == [("weather", {"city": "0007", "days": 2, "data": [{"서울": True}]}), ("schedule", {})]


@pytest.mark.parametrize(("ling", "markup"), [(False, DSML), (True, LING)])
@pytest.mark.parametrize("stopped", [False, True])
def test_native_parallel_calls_keep_types_and_actual_finish_reason(ling, markup, stopped):
    tokenizer = SmallTokenizer()
    parser = NativeChatReply(tokenizer, ling=ling)
    text = "Check both." + ("" if ling else "</think>") + markup
    ids = tokenizer.encode(text)
    if stopped:
        ids += [STOP, *tokenizer.encode("outside the turn")]
    message, finish = parser.parse(ids, {STOP}, FUNCTIONS, thinking_open=True)
    assert finish == ("tool_calls" if stopped else "length")
    assert message["content"] == ""
    assert message["reasoning_content"] == "Check both."
    _assert_calls(message)


@pytest.mark.parametrize(("ling", "markup"), [(False, DSML), (True, LING)])
def test_native_incomplete_tool_call_is_held_and_unregistered_tools_are_ignored(ling, markup):
    tokenizer = SmallTokenizer()
    parser = NativeChatReply(tokenizer, ling=ling)
    tail = markup[:markup.index("0007")]
    reply, finish = parser.parse(tokenizer.encode("Visible." + tail), {STOP}, FUNCTIONS, thinking_open=False)
    assert finish == "length" and reply["content"] == "Visible."
    assert "tool_calls" not in reply
    reply, finish = parser.parse([*tokenizer.encode(markup), STOP], {STOP}, {"other": {}}, thinking_open=False)
    assert finish == "stop" and reply["content"] == markup and "tool_calls" not in reply


@pytest.mark.parametrize(("ling", "opener"), [(False, "<｜DSML｜ calls>"), (True, "<tool_call>")])
def test_native_completed_text_keeps_literal_tool_markers(ling, opener):
    tok = SmallTokenizer()
    text = f"Use {opener} tags in the example."
    reply, finish = NativeChatReply(tok, ling=ling).parse(
        [*tok.encode(text), STOP], {STOP}, FUNCTIONS, thinking_open=False,
    )
    assert finish == "stop" and reply["content"] == text and "tool_calls" not in reply


def test_deepseek_keeps_unknown_invocations_next_to_a_valid_call():
    tok = SmallTokenizer()
    unregistered = '<｜DSML｜ invoke name="example"></｜DSML｜ invoke>'
    markup = DSML.replace("</｜DSML｜ calls>", unregistered + "</｜DSML｜ calls>")
    reply, finish = NativeChatReply(tok).parse([*tok.encode(markup), STOP], {STOP}, FUNCTIONS, thinking_open=False)
    assert finish == "tool_calls" and unregistered in reply["content"]
    _assert_calls(reply)


@pytest.mark.parametrize("ling", [False, True])
def test_native_thinking_keeps_a_mentioned_open_marker(ling):
    tok = SmallTokenizer()
    thought = "Wait <think> again"
    ids = [*tok.encode(thought + "</think>Answer"), STOP]
    reply, finish = NativeChatReply(tok, ling=ling).parse(ids, {STOP}, FUNCTIONS, thinking_open=True)
    assert finish == "stop" and reply["reasoning_content"] == thought and reply["content"] == "Answer"


@pytest.mark.parametrize("ling", [False, True])
def test_native_plain_answer_keeps_mentioned_thinking_markers(ling):
    tok = SmallTokenizer()
    text = "Use <think> and </think> in the example."
    reply, finish = NativeChatReply(tok, ling=ling).parse(
        [*tok.encode(text), STOP], {STOP}, FUNCTIONS, thinking_open=False,
    )
    assert finish == "stop" and reply["content"] == text and reply["reasoning_content"] is None


@pytest.mark.parametrize("thought", ["Don't use <tool_call> yet.", "Draft: " + LING])
def test_ling_uses_the_explicit_thinking_end_before_any_tools(thought):
    tok = SmallTokenizer()
    reply, finish = NativeChatReply(tok, ling=True).parse(
        [*tok.encode(thought + "</think>Answer"), STOP], {STOP}, FUNCTIONS, thinking_open=True,
    )
    assert finish == "stop" and reply["reasoning_content"] == thought and reply["content"] == "Answer"
    assert "tool_calls" not in reply


def test_ling_unfinished_thinking_keeps_literal_tool_markers():
    tok = SmallTokenizer()
    thought = "Don't use <tool_call> yet."
    reply, finish = NativeChatReply(tok, ling=True).parse(tok.encode(thought), {STOP}, FUNCTIONS, thinking_open=True)
    assert finish == "length" and reply["reasoning_content"] == thought and reply["content"] == ""


def test_ling_generation_itself_reserves_a_context_position():
    from unittest.mock import Mock

    from tt_strata.runners.ling32_flash_runner import _generate

    host = Mock(max_seq=4)
    host.prefill.return_value = (19, None)
    ids, _, _ = _generate(host, [4, 5, 6], 8, {STOP})
    assert ids == [19]
    host.decode.assert_not_called()

    host.prefill.reset_mock()
    with pytest.raises(ValueError, match="leaves no room"):
        _generate(host, [4, 5, 6, 7], 8, {STOP})
    host.prefill.assert_not_called()


@pytest.mark.chat_reference
@pytest.mark.parametrize(("model", "ling", "markup"), [("DEEPSEEK_V41", False, DSML), ("LING32_FLASH", True, LING)])
def test_published_native_tokenizer_encodes_the_tool_round_trip(model, ling, markup):
    assets = os.environ.get(f"{model}_ASSETS")
    if not assets:
        pytest.skip(f"Set {model}_ASSETS to the published tokenizer and template")
    from tt_strata.runners import deepseek_v41_runner, ling32_flash_runner

    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(Path(assets), local_files_only=True, trust_remote_code=False)
    tools = [{"type": "function", "function": {"name": name, **spec}} for name, spec in FUNCTIONS.items()]
    encode = ling32_flash_runner._encode_chat if ling else deepseek_v41_runner._encode_chat
    parser = NativeChatReply(tokenizer, ling=ling)
    messages = [{"role": "user", "content": "Check both."}]
    opened = encode(tokenizer, messages, tools=tools, enable_thinking=True)
    assert opened[-1] == parser.think_start
    assert encode(tokenizer, messages)[-1] == parser.think_end

    reasoning = "Find the current conditions."
    ids = tokenizer.encode(reasoning + "</think>" + markup, add_special_tokens=False)
    stop = tokenizer.eos_token_id
    message, finish = parser.parse([*ids, stop], {stop}, FUNCTIONS, thinking_open=True)
    assert finish == "tool_calls" and message["reasoning_content"] == reasoning
    _assert_calls(message)
    history = [*messages, message, *(
        {"role": "tool", "tool_call_id": call["id"], "content": text}
        for call, text in zip(message["tool_calls"], ["서울: rain", "Tomorrow at 9"], strict=True)
    )]
    pids = encode(tokenizer, history, tools=tools, enable_thinking=True)
    rendered = tokenizer.decode(pids, skip_special_tokens=False)
    assert "서울: rain" in rendered and "Tomorrow at 9" in rendered
    assert reasoning in rendered and pids[-1] == parser.think_start
