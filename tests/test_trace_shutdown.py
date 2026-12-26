# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import signal
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.runners import compressed_decode as cd, glimmer_runner, ling32_flash_runner, server_stop


def _ling(dev):
    host = ling32_flash_runner.Ling32FlashHost.__new__(ling32_flash_runner.Ling32FlashHost)
    host.device, host.use_trace, host._trace_failed = dev, True, False
    host._trace = host._trace_in = host._trace_out = None
    host._trace_replays = 0
    host._make_ids = Mock(return_value="token")
    host._position = Mock(return_value=("pos", "idx"))
    host._decode_body = Mock(return_value="out")
    host._read_out = Mock(return_value=23)
    return host


def _glimmer(dev):
    host = glimmer_runner.GlimmerStrataHost.__new__(glimmer_runner.GlimmerStrataHost)
    host.dev, host._trace_ready, host._trace_failed = dev, True, False
    host._trace = host._trace_out = None
    host._trace_replays = 0
    host._trace_in = ()
    host._decode_inputs = Mock(return_value=("token", "pos", "idx"))
    host._decode_body = Mock(return_value=("hidden", "output", False))
    host._read_lm_head = Mock(return_value=(23, None))
    return host


@pytest.mark.parametrize("model", ("compressed", "glimmer", "ling"))
def test_sigterm_after_begin_returns_does_not_strand_capture(monkeypatch, model):
    events = []
    dev = SimpleNamespace(set_program_cache_misses_allowed=Mock())

    def begin(dev, *, cq_id):
        events.append("begin")
        signal.raise_signal(signal.SIGTERM)
        return 0

    def end(dev, tid, *, cq_id):
        assert tid == 0 and cq_id == 0
        events.append("end")

    tt = SimpleNamespace(begin_trace_capture=begin, end_trace_capture=end, synchronize_device=Mock(),
                         deallocate=Mock(), release_trace=lambda *_: events.append("release"))
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(server_stop, "_stopping", threading.Event())
    original = signal.getsignal(signal.SIGTERM)
    try:
        server_stop.exit_on_sigterm()
        with pytest.raises(SystemExit) as caught:
            if model == "compressed":
                host = SimpleNamespace(dev=dev, _decode_body=lambda _: (None, "out"))
                trace = cd.CompressedDecode(host, window=128, width=512, rates={})
                trace.inputs[()] = "inputs"
                try:
                    trace._record(())
                finally:
                    trace.forget()
            elif model == "glimmer":
                host = _glimmer(dev)
                try:
                    host.decode_step(8, 1)
                finally:
                    host.release_trace()
            else:
                host = _ling(dev)
                try:
                    host.decode(8, 1)
                finally:
                    host.release_trace()
        assert caught.value.code == 0
    finally:
        signal.signal(signal.SIGTERM, original)
    assert events == ["begin", "end", "release"]


def test_ling_cleans_failed_first_read_without_capturing(monkeypatch):
    error = RuntimeError("first token read failed")
    tt = SimpleNamespace(begin_trace_capture=Mock(), deallocate=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    host = _ling(object())
    host._read_out.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        host.decode(8, 1)
    assert caught.value is error
    assert [call.args[0] for call in tt.deallocate.call_args_list] == ["out", "token", "pos", "idx"]
    assert host._trace_failed
    tt.begin_trace_capture.assert_not_called()


def test_ling_does_not_fall_back_on_a_queue_still_capturing(monkeypatch):
    error = RuntimeError("end_trace_capture failed before record_end")
    release = Mock()
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        begin_trace_capture=Mock(return_value=0), end_trace_capture=Mock(side_effect=error),
        is_trace_capture_active=Mock(return_value=True), deallocate=Mock(), release_trace=release,
    ))
    host = _ling(object())
    with pytest.raises(cd.DecodeTraceError) as caught:
        host.decode(8, 1)
    assert caught.value.__cause__ is error
    release.assert_not_called()
    assert host._trace == 0


@pytest.mark.parametrize("model", ("compressed", "glimmer", "ling"))
def test_replay_failure_reaches_trace_server(monkeypatch, model):
    error = RuntimeError("queue stopped during replay")
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        execute_trace=Mock(side_effect=error), copy_host_to_device_tensor=Mock(),
    ))
    dev = object()
    if model == "compressed":
        trace = cd.CompressedDecode(SimpleNamespace(dev=dev), window=128, width=512, rates={})
        trace.inputs[()] = "inputs"
        trace.traces[()] = 0
        trace._write = Mock()
        step, fatal = lambda: trace.step(8, 2, None), cd.DecodeTraceError
    elif model == "glimmer":
        host = _glimmer(dev)
        host._trace = 0
        step, fatal = lambda: host.decode_step(8, 2), glimmer_runner._DecodeTraceError
    else:
        host = _ling(dev)
        host._trace, host._trace_in = 0, ("token", "pos", "idx")
        step, fatal = lambda: host.decode(8, 2), cd.DecodeTraceError

    server = server_stop.TraceHTTPServer.__new__(server_stop.TraceHTTPServer)
    lock = threading.Lock()
    with pytest.raises(fatal) as caught:
        with server.trace_request(lock, fatal) as ready:
            assert ready
            step()
    assert caught.value.__cause__ is error
    with pytest.raises(fatal) as stopped:
        server.service_actions()
    assert stopped.value is caught.value
