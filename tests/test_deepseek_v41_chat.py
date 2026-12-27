# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tt_strata.runners import deepseek_v41_runner
from tt_strata.runners.deepseek_v41_assets import install_chat_template, published_chat_template
from tt_strata.runners.deepseek_v41_runner import _encode_chat, _load_chat_tokenizer


def test_old_store_uses_the_packaged_maker_template(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizer = Mock(chat_template=None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    assert _load_chat_tokenizer(tmp_path) is tokenizer
    assert tokenizer.chat_template == published_chat_template().decode("utf-8")
    assert hashlib.sha256(published_chat_template()).hexdigest() == (
        "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
    )
    tokenizer.apply_chat_template.assert_called_once()


def test_new_store_gets_template_and_license_without_overwriting(tmp_path):
    install_chat_template(tmp_path)
    template = tmp_path / "chat_template.jinja"
    assert template.read_bytes() == published_chat_template()
    assert "Copyright (c) 2023 DeepSeek" in (tmp_path / "chat_template.LICENSE").read_text()
    template.write_text("local template")
    install_chat_template(tmp_path)
    assert template.read_text() == "local template"


def test_invalid_template_stops_startup_before_loading_the_store(monkeypatch, tmp_path, capsys):
    jinja2 = pytest.importorskip("jinja2")
    transformers = pytest.importorskip("transformers")
    tokenizer = Mock(chat_template="bad")
    tokenizer.apply_chat_template.side_effect = jinja2.TemplateError("invalid template syntax")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    store = Mock()
    monkeypatch.setattr(deepseek_v41_runner, "DeepSeekV41Store", store)
    monkeypatch.setattr(sys, "argv", ["deepseek_v41_runner", "--store", str(tmp_path), "--serve"])
    with pytest.raises(SystemExit, match="2"):
        deepseek_v41_runner.main()
    store.assert_not_called()
    assert "chat template" in capsys.readouterr().err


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
