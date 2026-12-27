# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import pytest

from tt_strata.runners import glimmer_runner


@pytest.mark.parametrize("location", ["store", "upstream"])
def test_main_stops_on_the_generation_config_eot(tmp_path, monkeypatch, location):
    transformers = pytest.importorskip("transformers")
    store = tmp_path / "store"
    upstream = tmp_path / "upstream"
    store.mkdir()
    upstream.mkdir()
    (upstream / "tokenizer.json").touch()
    (tmp_path / location / "generation_config.json").write_text('{"eos_token_id": [200001, 200008]}')
    monkeypatch.setattr(sys, "argv", ["glimmer_runner", "--store", str(store), "--upstream-dir", str(upstream), "--no-trace"])
    monkeypatch.setattr(glimmer_runner, "GlimmerStore", lambda *args, **kwargs: object())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: SimpleNamespace(eos_token_id=200001))
    monkeypatch.setattr(glimmer_runner.server_stop, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(glimmer_runner, "trace_stats", lambda *args: {"trace_replays": 0})

    def run(args, store, tok, eos, *, trace):
        tokens = iter([(200008, None), (99, None)])
        model = SimpleNamespace(prefill=lambda _: (42, None), decode_step=lambda *_: next(tokens),
                                max_seq=100, use_trace=trace, _trace_replays=0)
        output, _ = glimmer_runner.GlimmerStrataHost.generate(model, [10], max_new_tokens=3, eos_ids=eos)
        assert eos == {200001, 200008}
        assert output == [42, 200008]

    monkeypatch.setattr(glimmer_runner, "_run", run)
    glimmer_runner.main()
