# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from tt_strata.runners.deepseek_v41_runner import _encode_chat


def test_runner_does_not_encode_a_fallback_when_the_chat_template_rejects_input():
    jinja2 = pytest.importorskip("jinja2")
    tokenizer = Mock()
    tokenizer.apply_chat_template.side_effect = jinja2.TemplateError("Unknown role: bad")
    with pytest.raises(jinja2.TemplateError, match="Unknown role"):
        _encode_chat(tokenizer, [{"role": "bad", "content": "hi"}])
    tokenizer.encode.assert_not_called()


def test_runner_uses_the_makers_chat_template():
    assets = os.environ.get("DEEPSEEK_V41_ASSETS")
    if not assets:
        pytest.skip("Set DEEPSEEK_V41_ASSETS to the published tokenizer and chat template")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(Path(assets), local_files_only=True)
    messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "안녕"}]
    ids = _encode_chat(tokenizer, messages)
    assert ids == tokenizer.encode("<｜begin▁of▁sentence｜><｜System｜>Be brief<｜User｜>안녕<｜Assistant｜></think>",
                                   add_special_tokens=False)
