# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from pathlib import Path
import select
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tt_strata.runners import qwen38_runner


def test_qwen_failed_stage_signals_and_reaps_a_loading_peer(monkeypatch, tmp_path):
    tok = SimpleNamespace(encode=lambda _: SimpleNamespace(ids=[1]))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=Mock(return_value=tok))))
    monkeypatch.setattr(qwen38_runner, "build_stage_specs", Mock(return_value=[{"cache": str(tmp_path)}] * 2))
    in_qs = [Mock(), Mock()]
    failed, loading = Mock(), Mock()
    failed.is_alive.return_value = False
    loading.is_alive.side_effect = (True, False)
    commands = Mock()
    commands.get.return_value = ("ERR", 0, "invalid layer")
    ctx = SimpleNamespace(Queue=Mock(side_effect=[*in_qs, Mock(), Mock(), commands]),
                          Process=Mock(side_effect=[failed, loading]))
    monkeypatch.setattr(qwen38_runner.mp, "get_context", Mock(return_value=ctx))
    args = SimpleNamespace(store=tmp_path, prompt="hello", mode="tp2pp2", split=1, trace=False,
                           max_seq=128, fast_kernels=False)

    with pytest.raises(RuntimeError, match="Stage 0 failed: invalid layer"):
        qwen38_runner.run_4chip(args)

    for queue in in_qs:
        queue.put.assert_called_once_with(None)
    loading.terminate.assert_called_once_with()
    assert loading.join.call_args_list == [call(timeout=30), call(timeout=5)]
    failed.terminate.assert_not_called()


def test_pipeline_worker_closes_its_device_on_sigterm(tmp_path):
    child = """
import sys
import time
from types import SimpleNamespace
from tt_strata.runners import bh_tp4_ops, qwen38_runner

def load(*args, **kwargs):
    print('starting', flush=True)
    while True:
        time.sleep(1)

sys.modules['ttnn'] = SimpleNamespace(close_mesh_device=lambda _: print('closed', flush=True))
bh_tp4_ops.open_mesh = lambda **kw: object()
qwen38_runner.Qwen38Store = load
spec = dict(visible='0,1', mgd='mesh.textproto', cache=sys.argv[1], cpus=[])
qwen38_runner._stage_worker(0, spec, sys.argv[1], 128, False, False, None, None, None)
"""
    with subprocess.Popen([sys.executable, "-c", child, str(tmp_path)],
                          cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, text=True) as worker:
        try:
            ready, _, _ = select.select([worker.stdout], [], [], 20)
            assert ready and worker.stdout.readline() == "starting\n"
        finally:
            worker.terminate()
        output, _ = worker.communicate(timeout=10)
        assert worker.returncode == 0
        assert output == "closed\n"
