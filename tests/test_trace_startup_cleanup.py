# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners import bh_tp4_ops, compressed_decode, glimmer_runner, ling32_flash_runner, server_stop, server_warmup


@pytest.mark.parametrize("model", ("compressed", "glimmer", "ling"))
@pytest.mark.parametrize("failure", ("open", "load", "close_during_fallback"))
def test_trace_startup_keeps_the_error_and_closes_once(monkeypatch, tmp_path, model, failure):
    oom = RuntimeError("Out of Memory: Not enough space to allocate 1 B DRAM buffer")
    error = RuntimeError("invalid tensor in store") if failure == "load" else oom
    close_error = RuntimeError("device close failed")
    opened, closed = [], []
    dev = SimpleNamespace(enable_program_cache=Mock())
    host = SimpleNamespace(
        use_trace=True, warm_up_steps=Mock(return_value=[]), release_trace=Mock(),
        _decode_trace=SimpleNamespace(release=Mock()),
    )

    def open_mesh(*, trace_region_size, **kwargs):
        opened.append(trace_region_size)
        if failure == "open" and trace_region_size:
            raise error
        return dev

    def close(mesh):
        assert mesh is dev
        closed.append(mesh)
        if failure != "open":
            raise close_error

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        close_mesh_device=close, is_trace_capture_active=Mock(return_value=False),
    ))
    monkeypatch.setattr(bh_tp4_ops, "open_mesh", open_mesh)
    monkeypatch.setattr(server_stop, "exit_on_sigterm", Mock())
    monkeypatch.setattr(server_stop, "TraceThreadingHTTPServer", Mock())
    monkeypatch.setattr(server_stop, "serve", Mock())
    monkeypatch.setattr(server_warmup, "warm_up", Mock())
    monkeypatch.setenv("TT_METAL_CACHE", str(tmp_path))
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", "mesh.textproto")
    load = Mock(return_value=host, side_effect=None if failure == "open" else error)

    def run():
        if model == "compressed":
            with compressed_decode.warmed_model(load, lambda region: open_mesh(trace_region_size=region),
                                                chips=4, trace_region=1024, requested=True, warm=True):
                pass
            return
        module = glimmer_runner if model == "glimmer" else ling32_flash_runner
        model_args = ["--mode", "serve"] if model == "glimmer" else ["--serve", "--bf16-embedding"]
        host_name, store_name = (("GlimmerStrataHost", "GlimmerStore") if model == "glimmer"
                                 else ("Ling32FlashHost", "Ling32FlashStore"))
        tokenizer = SimpleNamespace(eos_token_id=None, convert_tokens_to_ids=Mock(return_value=[200022, 200023, 200007]))
        loader = Mock(return_value=tokenizer)
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=loader)))
        monkeypatch.setattr(module, host_name, load)
        monkeypatch.setattr(module, store_name, Mock())
        monkeypatch.setattr(sys, "argv", ["runner", "--store", str(tmp_path), *model_args])
        module.main()

    if failure == "open":
        run()
        assert len(opened) == 2 and opened[0] > 0 and opened[1] == 0
        if model == "compressed":
            assert host._decode_trace._trace_failed
        else:
            assert host._trace_failed
    else:
        with pytest.raises(RuntimeError) as caught:
            run()
        assert caught.value is error
        assert any(str(close_error) in note for note in error.__notes__)
        assert len(opened) == 1 and opened[0] > 0
    assert closed == [dev]
