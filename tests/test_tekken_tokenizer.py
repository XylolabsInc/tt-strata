# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only tests for the NemoChonk Tekken tokenizer."""

from __future__ import annotations

import base64
import json
import os
import sys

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
