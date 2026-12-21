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
