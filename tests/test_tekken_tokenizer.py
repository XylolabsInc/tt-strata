# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only tests for the NemoChonk Tekken tokenizer."""

from __future__ import annotations

import base64
import json
import os
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners.nemochonk_runner import TekkenV15Tokenizer

NUM_SPECIAL = 40


@pytest.fixture
def tekken(tmp_path):
    vocab = [bytes([i]) for i in range(256)] + [b"th", b"the", b" the", b"ca", b"cat", b"t "]
    path = tmp_path / "tekken.json"
    path.write_text(
        json.dumps(
            {
                "config": {
                    "default_num_special_tokens": NUM_SPECIAL,
                    "default_vocab_size": NUM_SPECIAL + len(vocab),
                    "pattern": r" ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+",
                },
                "model_settings_builder": {"reasoning_effort": {"default": "high", "values": ["low", "high", "max"]}},
                "special_tokens": [{"rank": i, "token_str": s} for i, s in (
                    (0, "<unk>"), (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"),
                    (17, "[SYSTEM_PROMPT]"), (18, "[/SYSTEM_PROMPT]"),
                    (34, "[THINK]"), (35, "[/THINK]"),
                    (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]"),
                )],
                "vocab": [
                    {"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(vocab)
                ],
            }
        )
    )
    return path


def test_text_is_split_with_the_model_pattern(tekken):
    tok = TekkenV15Tokenizer(tekken)
    ids = tok.encode("cat the")
    assert ids == [NUM_SPECIAL + 260, NUM_SPECIAL + 258]  # "cat", " the" with its space
    assert tok.decode(ids) == "cat the"
    # The pattern splits here into "t", "  ", "the". Merging across a split would give "t " or " the".
    assert tok.encode("t  the") == [NUM_SPECIAL + i for i in (ord("t"), 32, 32, 257)]


def test_missing_regex_stops_with_the_package_name(tekken, monkeypatch):
    monkeypatch.setitem(sys.modules, "regex", None)
    with pytest.raises(RuntimeError, match="pip install regex"):
        TekkenV15Tokenizer(tekken)


def test_v15_chat_encodes_default_settings_and_retains_each_turn(tekken):
    tok = TekkenV15Tokenizer(tekken)
    messages = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "More?"},
        {"role": "user", "content": [{"type": "text", "text": "Do"}, {"type": "text", "text": " it."}]},
    ]
    assert tok.decode(tok.encode_messages(messages)) == (
        '<s>[SYSTEM_PROMPT]Be brief[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        "[INST]Hello[/INST]Hi.</s>[INST]More?\n\nDo it.[/INST]"
    )


@pytest.mark.parametrize("assistant", [
    {"role": "assistant", "reasoning_content": " Wait. ", "content": "Two."},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": " Wait. "},
                                     {"type": "text", "text": "Two."}]},
])
def test_v15_chat_encodes_assistant_thinking(tekken, assistant):
    tok = TekkenV15Tokenizer(tekken)
    messages = [{"role": "user", "content": "One?"}, assistant, {"role": "user", "content": "Three?"}]
    ids = tok.encode_messages(messages)
    assert ids[ids.index(34):ids.index(35) + 1] == [34, *tok.encode(" Wait. "), 35]
    assert tok.decode(ids).endswith("[INST]One?[/INST][THINK] Wait. [/THINK]Two.</s>[INST]Three?[/INST]")


@pytest.fixture
def nemo_http(tekken, monkeypatch):
    from tt_strata.runners import nemochonk_runner

    tok = TekkenV15Tokenizer(tekken)
    host = SimpleNamespace(max_seq=256, generate=Mock())
    response = Mock()

    def send(messages, emitted_ids=None, **options):
        def make_server(address, handler):
            request = handler.__new__(handler)
            body = json.dumps({"messages": messages, **options}).encode()
            request.path = "/v1/chat/completions"
            request.headers = {"Content-Length": str(len(body))}
            request.rfile = BytesIO(body)
            request._send = response
            return SimpleNamespace(serve_forever=request.do_POST)

        host.generate.return_value = (emitted_ids, {})
        monkeypatch.setattr(nemochonk_runner, "ThreadingHTTPServer", make_server)
        nemochonk_runner.run_server(host, tok, "test", "localhost", 0)
        return response.call_args.args

    return send, tok, host


def test_nemochonk_http_separates_thinking_by_token_id(nemo_http):
    send, tok, _ = nemo_http
    ids = [34, *tok.encode("Think."), 35, *tok.encode("Answer [THINK]."), tok.eos_id]
    status, body = send([{"role": "user", "content": "Hi"}], ids)
    assert status == 200
    assert body["choices"][0]["message"] == {
        "role": "assistant", "content": "Answer [THINK].", "reasoning_content": "Think.",
    }
    assert tok.parse_chat([34, *tok.encode("still thinking")])["reasoning_content"] == "still thinking"


def test_nemochonk_keeps_one_wrapper_per_system_message(tekken):
    tok = TekkenV15Tokenizer(tekken)
    messages = [{"role": "system", "content": "Use metric."}, {"role": "system", "content": "Use commas."},
                {"role": "user", "content": "Hi"}]
    assert tok.decode(tok.encode_messages(messages)).startswith(
        "<s>[SYSTEM_PROMPT]Use metric.[/SYSTEM_PROMPT][SYSTEM_PROMPT]Use commas.[/SYSTEM_PROMPT][MODEL_SETTINGS]"
    )


@pytest.mark.parametrize(("roles", "field"), [
    (["user", "assistant", "system", "user"], "system message cannot follow"),
    (["user", "assistant"], "end with a user"),
    (["user", "tool", "user"], "Unsupported NemoChonk chat role"),
])
def test_invalid_nemochonk_role_order_returns_400(nemo_http, roles, field):
    send, _, host = nemo_http
    status, body = send([{"role": role, "content": "Hi"} for role in roles])
    assert status == 400 and field in body["error"]
    host.generate.assert_not_called()


@pytest.mark.parametrize("content", [None, "", []])
def test_nemochonk_rejects_assistant_history_with_no_text_or_thinking(nemo_http, content):
    send, _, host = nemo_http
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": content},
                {"role": "user", "content": "Continue"}]
    status, body = send(messages, [])
    assert status == 400 and "text or thinking" in body["error"]
    host.generate.assert_not_called()


def test_nemochonk_accepts_thinking_only_assistant_history(tekken):
    tok = TekkenV15Tokenizer(tekken)
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "Wait."},
                {"role": "user", "content": "Continue"}]
    assert "[THINK]Wait.[/THINK]</s>" in tok.decode(tok.encode_messages(messages))


@pytest.mark.chat_reference
def test_nemochonk_system_and_thinking_match_the_live_maker():
    asset = os.environ.get("NEMOCHONK_TOKENIZER")
    if not asset:
        pytest.skip("Set NEMOCHONK_TOKENIZER to the maker's tekken.json")
    request = pytest.importorskip("mistral_common.protocol.instruct.request")
    mistral = pytest.importorskip("mistral_common.tokens.tokenizers.mistral")
    maker = mistral.MistralTokenizer.from_file(asset)
    tok = TekkenV15Tokenizer(asset)
    messages = [
        {"role": "system", "content": "Use metric."}, {"role": "system", "content": "Use commas."},
        {"role": "user", "content": "가방에는 뭐가 들어 있나요?"},
        {"role": "assistant", "reasoning_content": " Sort the bag. ", "content": "핸드폰, 열쇠."},
        {"role": "user", "content": [{"type": "text", "text": "Now"}, {"type": "text", "text": " count them."}]},
    ]
    for effort in (None, "low", "high", "max"):
        chat_request = request.ChatCompletionRequest.from_openai(messages, reasoning_effort=effort)
        assert tok.encode_messages(messages, reasoning_effort=effort) == maker.encode_chat_completion(chat_request).tokens


@pytest.mark.chat_reference
def test_v15_chat_ids_match_the_published_tokenizer():
    asset = os.environ.get("NEMOCHONK_TOKENIZER")
    if not asset:
        pytest.skip("Set NEMOCHONK_TOKENIZER to the maker's tekken.json")
    tok = TekkenV15Tokenizer(asset)
    messages = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "안녕"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "More?"},
        {"role": "user", "content": [{"type": "text", "text": "Do"}, {"type": "text", "text": " it."}]},
    ]
    assert tok.encode_messages(messages, reasoning_effort="max") == [
        1, 17, 5123, 24966, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37,
        3, 19617, 178610, 4, 25415, 1046, 2, 3, 18207, 2726, 9034, 1732, 1046, 4,
    ]
