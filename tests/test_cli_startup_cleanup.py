# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners import bh_tp4_ops, glm53_runner, ling32_runner, qwen38_runner


@pytest.mark.parametrize("runner, model", [
    (glm53_runner, "Glm53"), (ling32_runner, "Ling32"), (qwen38_runner, "Qwen38"),
])
@pytest.mark.parametrize("failure", ["constructor", "ready", "release", "close"])
def test_cli_closes_mesh_after_failed_startup(monkeypatch, tmp_path, runner, model, failure):
    error = RuntimeError("stage load failed")
    events = []
    dev = object()

    def close(mesh):
        assert mesh is dev
        events.append("close")
        if failure == "close":
            raise RuntimeError("close failed")

    def release():
        events.append("release")
        if failure == "release":
            raise RuntimeError("trace release failed")

    stage = SimpleNamespace(release_trace=release)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_mesh_device=close))
    tokenizer = Mock()
    tokenizer.encode.return_value.ids = [7]
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Mock(from_file=Mock(return_value=tokenizer))))
    monkeypatch.setattr(bh_tp4_ops, "open_mesh", Mock(return_value=dev))
    monkeypatch.setattr(runner, f"{model}Store", Mock())
    monkeypatch.setattr(runner, f"{model}StageHost", Mock(
        return_value=stage, side_effect=error if failure == "constructor" else None,
    ))
    monkeypatch.setattr(runner, "dram_usage_summary", Mock(side_effect=error))
    monkeypatch.setattr(runner, "enable_measured", Mock())
    if runner is glm53_runner:
        monkeypatch.setattr(runner, "validate_expert_sharding", Mock())
    for key in ("TT_VISIBLE_DEVICES", "TT_MESH_GRAPH_DESC_PATH", "TT_METAL_CACHE", "TENSIX_DECODE_PROGRAM", "STRATA_FABRIC"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(sys, "argv", [model, "--store", str(tmp_path), "--cache-dir", str(tmp_path), "--trace"])

    with pytest.raises(RuntimeError) as caught:
        runner.main()
    assert caught.value is error
    assert events == (["close"] if failure == "constructor" else ["release", "close"])


def test_qwen_worker_reports_failed_load(monkeypatch, tmp_path):
    dev = object()
    close = Mock()
    error = RuntimeError("bad layer shard")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_mesh_device=close))
    monkeypatch.setattr(bh_tp4_ops, "open_mesh", Mock(return_value=dev))
    monkeypatch.setattr(qwen38_runner, "Qwen38Store", Mock(side_effect=error))
    for key in ("TT_VISIBLE_DEVICES", "TT_MESH_GRAPH_DESC_PATH", "TT_METAL_CACHE", "OMP_NUM_THREADS"):
        monkeypatch.setenv(key, "")
    spec = dict(visible="0,1", mgd="mesh.textproto", cache=str(tmp_path), cpus=[])
    commands = Mock()

    with pytest.raises(RuntimeError) as caught:
        qwen38_runner._stage_worker(1, spec, str(tmp_path), 128, False, False, Mock(), Mock(), commands)
    assert caught.value is error
    commands.put.assert_called_once_with(("ERR", 1, repr(error)))
    close.assert_called_once_with(dev)
