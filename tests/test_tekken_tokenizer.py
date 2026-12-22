# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only tests for the NemoChonk Tekken tokenizer."""

from __future__ import annotations

import base64
import json
import sys

import pytest

from tt_strata.runners.nemochonk_runner import TekkenV15Tokenizer

NUM_SPECIAL = 10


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
                "special_tokens": [{"rank": 1, "token_str": "<s>"}, {"rank": 2, "token_str": "</s>"}],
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
