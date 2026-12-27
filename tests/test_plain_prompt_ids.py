# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import json
import os
from pathlib import Path

import pytest

GOLDEN = json.loads(Path(__file__).with_name("plain_prompt_ids.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=list(GOLDEN["models"]))
def plain_prompt_tokenizer(request):
    model = request.param
    snapshot = GOLDEN["models"][model]
    assets = os.environ.get(snapshot["env"])
    if not assets:
        pytest.skip(f"Set {snapshot['env']} to the tokenizer and template listed in plain_prompt_ids.json")
    path = Path(assets)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == snapshot[name], name
    transformers = pytest.importorskip("transformers")
    return model, transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


@pytest.mark.chat_reference
@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["name"])
def test_plain_prompts_keep_the_recorded_v014_ids(plain_prompt_tokenizer, case):
    from tt_strata.runners import deepseek_v41_runner, ling32_flash_runner

    model, tokenizer = plain_prompt_tokenizer
    messages = case["messages"]
    if model == "deepseek":
        ids = deepseek_v41_runner._encode_chat(tokenizer, messages)
    elif model == "ling":
        ids = ling32_flash_runner._encode_chat(tokenizer, messages)
    else:
        # These two wrappers render before handing token IDs to the Strata runner.
        effort = {"reasoning_effort": "low"} if case.get("max_tokens", 256) <= 128 else {}
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False, **effort,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    assert ids == case["ids"][model]
