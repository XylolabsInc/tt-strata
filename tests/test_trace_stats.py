# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import sys
from unittest.mock import MagicMock

import pytest

from tt_strata.runners.glm53_runner import Glm53StageHost
from tt_strata.runners.ling32_runner import Ling32StageHost
from tt_strata.runners.nemochonk_runner import NemoChonkHost
from tt_strata.runners.qwen38_runner import Qwen38StageHost
from tt_strata.runners.trace_stats import trace_stats


@pytest.fixture(params=[Glm53StageHost, Ling32StageHost, NemoChonkHost, Qwen38StageHost])
def stage(request, monkeypatch):
    tt = MagicMock()
    tt.is_trace_capture_active.return_value = False
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    host = object.__new__(request.param)
    host.use_trace = True
    host._trace_failed = False
    host._trace_replays = 0
    host.chips = 4
    host.device = object()
    host.layer_ids = [0]
    host._trace = host._trace_out = host._trace_in = None
    host._decode_inputs = MagicMock(return_value=[object(), object()])
    host._decode_body = MagicMock()
    host._decode_read_out = host._read_out = host._read_tok = MagicMock(return_value=42)
    if isinstance(host, NemoChonkHost):
        host._traces = {}
        host.force_sparse_dsa = False
        host.dsa_topk = 2048
        host.max_seq = 4224
        host._make_ids = host._make_pos = MagicMock()
        step = lambda: host.step(7, 1)[0]
    elif isinstance(host, Glm53StageHost):
        step = lambda: host.step(7, 1, None)[0]
    else:
        step = lambda: host.decode_stage(7, 1, None)
    return tt, host, step


def test_eager_exception_does_not_advance_state_twice(stage):
    _, host, step = stage
    host._decode_body.side_effect = RuntimeError("partial step")
    with pytest.raises(RuntimeError, match="partial step"):
        step()
    assert host._decode_body.call_count == 1


def test_capture_error_releases_trace_and_preserves_first_result(stage):
    tt, host, step = stage
    host._decode_body.side_effect = [object(), RuntimeError("capture failed")]
    assert step() == 42
    tt.release_trace.assert_called_once_with(host.device, tt.begin_trace_capture.return_value)
    assert trace_stats(host, True) == {
        "trace_requested": True, "trace": False, "trace_replays": 0, "trace_fallback": True
    }


def test_trace_stats_count_replays_only(stage):
    tt, host, step = stage
    assert step() == 42
    assert trace_stats(host, True)["trace"] is False
    assert step() == 42
    assert step() == 42
    assert trace_stats(host, True)["trace_replays"] == tt.execute_trace.call_count == 2
    assert trace_stats(host, True)["trace"] is True


def test_pipeline_does_not_claim_unobserved_replay():
    assert trace_stats(None, True) == {"trace_requested": True, "trace": None}


@pytest.mark.parametrize("traced", [True, False])
def test_nemochonk_tg128_uses_separate_prompts_and_power_windows(monkeypatch, traced):
    from tt_strata.runners import ling32_runner, nemochonk_runner

    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    power = MagicMock()
    power.return_value.stop_and_summarize.return_value = {"total_w": 200.0}
    monkeypatch.setattr(ling32_runner, "PowerSampler", power)
    host, tok = MagicMock(), MagicMock()
    tok.encode_chat.return_value = [1, 2, 3]
    tok.decode.return_value = "done"
    host.load_seconds, host.dram_summary = 1.0, {}
    host.max_seq = 4224
    host.prefill.return_value = 1, {}
    host.generate.return_value = [2], {}
    host.use_trace, host._trace_failed, host._trace_replays = traced, False, 0

    def step(token, pos):
        host._trace_replays += int(traced and pos not in (1, 4093))
        return token, {}

    host.step.side_effect = step
    result = nemochonk_runner.run_benchmark(host, tok, None)
    assert [len(c.args[0]) for c in host.prefill.call_args_list] == [512, 512, 1, 512]
    assert [c.args[1] for c in host.step.call_args_list] == [*range(1, 132), *range(4093, 4224)]
    assert [c.args[2] for c in power.return_value.stop_and_summarize.call_args_list] == [512, 128, 128]
    assert result["trace"] == traced
    assert result["trace_replays"] == (256 if traced else 0)
    assert result["decode_windows"]["d0"]["start"] == 4
    assert result["decode_windows"]["d4096"]["start"] == 4096
    assert result["decode_windows"]["d4096"]["synthetic_position"] is True
