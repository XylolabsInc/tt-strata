# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for the Strata runners' first traced decode step when the eager step fails part-way."""

import sys
from types import SimpleNamespace

import pytest

from tt_strata.runners import glm53_runner, ling32_flash_runner, ling32_runner, nemochonk_runner, qwen38_runner


class Boom(RuntimeError):
    pass


def _fake_ttnn():
    def never(*a, **kw):
        raise AssertionError("trace capture must not start after a failed eager step")

    return SimpleNamespace(
        begin_trace_capture=never,
        end_trace_capture=never,
        execute_trace=never,
        copy_host_to_device_tensor=never,
        deallocate=lambda t: None,
    )


def _host(cls, calls):
    h = object.__new__(cls)
    h.use_trace = True
    h._trace_failed = False
    h._trace = None
    h._traces = {}
    h.layer_ids = [0, 1]
    h.chips = 4
    h.device = None
    h.force_sparse_dsa = False
    h.dsa_topk = 1 << 30
    h.max_seq = 4224
    h.release_trace = lambda: None
    h.release_traces = lambda: None

    def body(*a, **kw):
        calls.append(1)
        raise Boom("layer 1 failed after layer 0 updated its state")

    h._decode_body = body
    h._decode_inputs = lambda *a, **kw: [object(), object()]
    h._make_ids = lambda *a, **kw: object()
    h._make_pos = lambda *a, **kw: object()
    h._position = lambda *a, **kw: (object(), object())
    return h


CASES = [
    (ling32_runner.Ling32StageHost, "decode_stage", (5, 7, None)),
    (qwen38_runner.Qwen38StageHost, "decode_stage", (5, 7, None)),
    (glm53_runner.Glm53StageHost, "step", (5, 7, None)),
    (ling32_flash_runner.Ling32FlashHost, "decode", (5, 7)),
    (nemochonk_runner.NemoChonkHost, "step", (5, 7)),
]


@pytest.mark.parametrize("cls,method,args", CASES, ids=[c[0].__name__ for c in CASES])
def test_failed_eager_step_is_not_run_twice(monkeypatch, cls, method, args):
    monkeypatch.setitem(sys.modules, "ttnn", _fake_ttnn())
    calls = []
    host = _host(cls, calls)
    with pytest.raises(Boom):
        getattr(host, method)(*args)
    assert calls == [1], "the decode body ran again after it failed part-way"
    assert host._trace_failed
