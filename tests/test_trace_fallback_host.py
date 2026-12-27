# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for the Strata runners' first traced decode step when the eager step fails part-way."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata import kernels
from tt_strata.kernels.mckp_dispatch import RetryMckpTrace
from tt_strata.runners import compressed_decode, glm53_runner, ling32_flash_runner, ling32_runner, nemochonk_runner, qwen38_runner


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


def test_glm_step_synchronizes_and_recaptures_after_retry(monkeypatch):
    host = object.__new__(glm53_runner.Glm53StageHost)
    host.device = object()
    host.use_trace, host._trace_failed, host._trace_replays = True, False, 0
    host._trace = host._trace_in = host._trace_out = None
    host.layer_ids = [0]
    active, next_id = None, 0
    events = []

    def begin(dev, *, cq_id):
        nonlocal active, next_id
        assert dev is host.device and cq_id == 0 and active is None
        next_id += 1
        active = next_id
        events.append(("begin", active))
        return active

    def end(dev, tid, *, cq_id):
        nonlocal active
        assert dev is host.device and cq_id == 0 and active == tid
        active = None
        events.append(("end", tid))

    def sync(dev, *, cq_id):
        assert dev is host.device and cq_id == 0 and active is None
        events.append(("sync", None))

    def release(dev, tid):
        assert dev is host.device and active is None
        events.append(("release", tid))

    def body(token, pos):
        events.append(("body", pos))
        if active == 1:
            raise RetryMckpTrace("warm the smaller expert program")
        return token + 1

    execute = Mock()
    tt = SimpleNamespace(begin_trace_capture=begin, end_trace_capture=end, execute_trace=execute,
                         synchronize_device=sync, release_trace=release, is_trace_capture_active=lambda _: active is not None,
                         deallocate=lambda t: events.append(("free", t)), copy_host_to_device_tensor=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    host._decode_inputs = lambda token, pos, _, *, device: (token, pos)
    host._decode_body = body
    host._read_out = lambda token: token

    assert host.step(5, 7, None) == (6, {})
    assert events == [("body", 7), ("free", 6), ("begin", 1), ("body", 7), ("end", 1),
                      ("sync", None), ("release", 1), ("free", 5), ("free", 7)]
    assert host._trace is host._trace_in is host._trace_out is None
    assert not host._trace_failed and host._trace_replays == 0

    assert host.step(6, 8, None) == (7, {})
    assert host._trace == 2
    assert host.step(7, 9, None) == (7, {})
    execute.assert_called_once_with(host.device, 2, cq_id=0, blocking=False)
    assert host._trace_replays == 1
    host.release_trace()


@pytest.mark.parametrize("left_open", [False, True], ids=["closed-queue", "active-queue"])
def test_glm_failed_capture_end_clears_trace_state(monkeypatch, left_open):
    host = object.__new__(glm53_runner.Glm53StageHost)
    host.device = object()
    host.use_trace, host._trace_failed, host._trace_replays = True, False, 0
    host._trace = host._trace_in = host._trace_out = None
    host.layer_ids = [0]
    recording = False
    recorded_output = object()

    def begin(dev, *, cq_id):
        nonlocal recording
        recording = True
        return 1

    def end(dev, tid, *, cq_id):
        nonlocal recording
        assert host._trace_out is recorded_output
        recording = left_open
        raise Boom("end_trace_capture failed")

    def is_active(dev):
        assert host._trace_failed
        return recording

    def sync(dev, *, cq_id):
        assert host._trace_failed and not recording

    tt = SimpleNamespace(begin_trace_capture=Mock(side_effect=begin), end_trace_capture=end,
                         is_trace_capture_active=is_active, synchronize_device=Mock(side_effect=sync),
                         release_trace=Mock(), deallocate=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    host._decode_inputs = lambda token, pos, _, *, device: (token, pos)
    host._decode_body = Mock(side_effect=lambda token, pos: recorded_output if recording else token + 1)
    host._read_out = lambda token: token

    if left_open:
        with pytest.raises(compressed_decode.DecodeTraceError, match="did not finish recording") as exc:
            host.step(5, 7, None)
        assert isinstance(exc.value.__context__, Boom)
        tt.synchronize_device.assert_not_called()
        tt.release_trace.assert_not_called()
        tt.deallocate.assert_called_once_with(6)
        with pytest.raises(compressed_decode.DecodeTraceError, match="still recording"):
            host.step(6, 8, None)
        assert host._decode_body.call_count == 2
    else:
        assert host.step(5, 7, None) == (6, {})
        tt.synchronize_device.assert_called_once_with(host.device, cq_id=0)
        tt.release_trace.assert_called_once_with(host.device, 1)
        assert [entry.args[0] for entry in tt.deallocate.call_args_list] == [6, 5, 7, recorded_output]
        assert host.step(6, 8, None) == (7, {})
        assert host._decode_body.call_count == 3

    assert host._trace is host._trace_in is host._trace_out is None
    assert host._trace_failed and not host._trace_replays
    tt.begin_trace_capture.assert_called_once_with(host.device, cq_id=0)


@pytest.mark.parametrize("stage", ["gate_up", "down"])
@pytest.mark.parametrize("own_xrot", [True, False])
def test_moe_retry_frees_only_owned_intermediates(monkeypatch, stage, own_xrot):
    from tests.test_wave2_cpu import upstream_loader

    x = SimpleNamespace(device=lambda: "device")
    x_rot = SimpleNamespace(device=lambda: "device")
    h, h_rot = object(), object()
    with upstream_loader() as (moe, _, tt):
        monkeypatch.setattr(moe, "fwht128", Mock(side_effect=lambda v, *a, **kw: x_rot if v is x else h_rot))
        monkeypatch.setattr(moe, "gate_up", Mock(return_value=h))
        monkeypatch.setattr(moe, stage, Mock(side_effect=RetryMckpTrace("resize unpack buffers")))
        with pytest.raises(RetryMckpTrace, match="resize unpack buffers"):
            moe.moe_layer(x, {"inv_sxd_unit": True}, "ids", "weights", 2, h128="fwht",
                          x_rot=None if own_xrot else x_rot)
        expected = [x_rot] if own_xrot else []
        if stage == "down":
            expected.extend([h, h_rot])
        assert [call.args[0] for call in tt.deallocate.call_args_list] == expected


@pytest.mark.parametrize("convert", [True, False])
def test_glm_routed_row_releases_route_and_conversion_on_retry(monkeypatch, convert):
    x = SimpleNamespace(memory_config=lambda: SimpleNamespace(buffer_type="dram" if convert else "l1"))
    converted = object()
    tt = SimpleNamespace(BufferType=SimpleNamespace(L1="l1"), L1_MEMORY_CONFIG="l1", DRAM_MEMORY_CONFIG="dram",
                         to_memory_config=Mock(return_value=converted), deallocate=Mock())
    moe = SimpleNamespace(moe_layer_ep=Mock(side_effect=RetryMckpTrace("resize unpack buffers")))
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(kernels, "strata_moe", moe, raising=False)
    layer = object.__new__(glm53_runner.Glm53StrataMoELayer)
    layer.router = SimpleNamespace(route_row=lambda *_a, **_kw: ("ids", "weights"))
    layer.P, layer.k_decode, layer.tp4i, layer.limit, layer.chips = {}, 8, False, 10, 4
    layer.host = SimpleNamespace(h128="fwht")
    with pytest.raises(RetryMckpTrace):
        layer._run_routed_row(x)
    assert [call.args[0] for call in tt.deallocate.call_args_list] == ([converted] if convert else []) + ["ids", "weights"]
