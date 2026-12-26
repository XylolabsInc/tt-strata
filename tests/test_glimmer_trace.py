# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import signal
import sys
import threading
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tt_strata.runners import bh_tp4_ops as tp4, glimmer_runner as runner, server_stop


@pytest.fixture
def glimmer(monkeypatch):
    events = Mock()
    dev = SimpleNamespace(enable_program_cache=events.cache, set_program_cache_misses_allowed=events.cache_misses)
    k, v = object(), object()
    tt = SimpleNamespace(uint32="u32", int32="i32", ROW_MAJOR_LAYOUT="row", DRAM_MEMORY_CONFIG="dram")

    def from_torch(data, *, dtype, layout, mesh_mapper, device=None, memory_config=None):
        assert layout == tt.ROW_MAJOR_LAYOUT and mesh_mapper is dev
        assert memory_config == (tt.DRAM_MEMORY_CONFIG if device is not None else None)
        return SimpleNamespace(shape=tuple(data.shape), dtype=dtype, words=data.flatten().tolist(), device=device)

    tt.from_torch = from_torch
    tt.ReplicateTensorToMesh = lambda mesh: mesh
    tt.begin_trace_capture = events.begin
    tt.begin_trace_capture.return_value = 0
    tt.end_trace_capture = events.end
    tt.is_trace_capture_active = lambda mesh: False
    tt.synchronize_device = events.sync
    tt.release_trace = events.release
    tt.deallocate = events.free
    tt.execute_trace = events.replay
    tt.close_mesh_device = events.close
    tt.copy_host_to_device_tensor = events.write
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    host = object.__new__(runner.GlimmerStrataHost)
    host.dev, host.chips, host.vocab, host.max_seq, host.use_trace = dev, 4, 256, 768, True
    host._trace = host._trace_out = None
    host._trace_in = ()
    host._trace_failed = host._trace_ready = False
    host._trace_replays = 0
    kv = SimpleNamespace(k=k, v=v)
    host.layers = [{"attn": SimpleNamespace(kv=kv, reset=lambda: events.reset(k, v))}]

    def prefill(ids):
        host.release_trace()  # as the real prefill does first
        events.prefill(ids)
        host.reset_states()
        return 9, None

    host.prefill = prefill
    host._decode_body = events.body
    host._decode_body.return_value = (object(), object(), True)
    host._lm_head_output = events.head
    host._lm_head_output.return_value = (object(), True)
    host._read_lm_head = events.read
    host._read_lm_head.return_value = (9, None)
    host._embed_normed = events.embed_eager
    host._decode_layers = events.layers_eager
    monkeypatch.setattr(runner, "warm_up_steps", lambda **_: [("existing shapes", events.warm_shapes)])
    return host, events


def test_capture_order_and_replay_inputs(glimmer):
    host, events = glimmer
    assert host.decode_step(5, 1) == (9, None)
    events.begin.assert_not_called()
    events.reset_mock()

    for _, run in host.warm_up_steps():
        run()
    calls = [c[0] for c in events.mock_calls]
    assert calls[:3] == ["warm_shapes", "prefill", "reset"]
    begin = calls.index("begin")
    assert calls[begin - 6:begin + 4] == [
        "body", "read", "free", "free", "sync", "cache_misses", "begin", "body", "end", "cache_misses",
    ]
    assert calls[begin + 4:] == ["write"] * 3 + ["replay", "read", "sync", "release"] + ["free"] * 5 + ["reset"]
    assert events.cache_misses.call_args_list == [call(False), call(True)]
    events.begin.assert_called_once_with(host.dev, cq_id=0)
    events.end.assert_called_once_with(host.dev, 0, cq_id=0)
    assert not host._trace_in and host._trace is None and host._trace_out is None
    assert host._trace_replays == 0

    host.prefill([1])
    host.decode_step(9, 1)
    events.body.assert_has_calls([call(*host._trace_in), call(*host._trace_in)])
    events.reset_mock()
    for token, pos in [(42, 31), (71, 513)]:
        assert host.decode_step(token, pos) == (9, None)
    assert [c[0] for c in events.mock_calls] == ["write", "write", "write", "replay", "read"] * 2
    for offset, token, pos in [(0, 42, 31), (3, 71, 513)]:
        expected = [((1, 32), "u32", [token] + [0] * 31), ((1,), "i32", [pos]), ((1, 1), "u32", [pos])]
        for dst, spec, write in zip(host._trace_in, expected, events.write.call_args_list[offset:offset + 3]):
            src, buf = write.args
            assert (src.shape, src.dtype, src.words) == spec
            assert src.device is None and buf is dst and dst.device is host.dev
            assert write.kwargs == {"cq_id": 0}
    assert events.replay.call_args_list == [call(host.dev, 0, cq_id=0, blocking=False)] * 2
    assert events.read.call_args_list == [call(*host._trace_out)] * 2
    assert host._trace_replays == 2


def test_every_answer_records_its_own_trace(glimmer):
    host, events = glimmer
    for _, run in host.warm_up_steps():
        run()
    for i in range(2):
        events.reset_mock()
        _, stats = host.generate([1, 2, 3], max_new_tokens=4)
        assert stats["trace"] and stats["trace_replays"] == 2
        calls = [c[0] for c in events.mock_calls]
        # The trace of the answer before is gone before the prompt allocates anything.
        assert calls.index("prefill") < calls.index("begin") < calls.index("replay")
        if i:
            assert calls.index("release") < calls.index("prefill")
        assert calls.count("release") == i and calls.count("begin") == 1
        events.embed_eager.assert_not_called()


def test_recording_that_fails_in_an_answer_goes_on_without_a_trace(glimmer, capsys):
    host, events = glimmer
    for _, run in host.warm_up_steps():
        run()
    events.reset_mock()
    events.end.side_effect = RuntimeError("region full")
    ids, stats = host.generate([1, 2], max_new_tokens=4)
    assert ids == [9, 9, 9, 9]
    assert stats["trace_fallback"] and stats["trace_replays"] == 0
    assert events.embed_eager.call_count == 2 and events.replay.call_count == 0
    assert "TRACE FALLBACK -> EAGER: region full" in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["begin", "body", "end"])
def test_capture_failure_falls_back_once(glimmer, capsys, failure):
    host, events = glimmer
    error = RuntimeError("failed trace\nextra details")
    if failure == "body":
        events.body.side_effect = [events.body.return_value, error]
    else:
        getattr(events, failure).side_effect = error
    for _, run in host.warm_up_steps():
        run()
    assert host._trace is None and host._trace_out is None and not host._trace_in
    assert events.begin.call_count == 1
    assert events.end.call_count == events.release.call_count == int(failure != "begin")
    if failure == "body":
        calls = [c[0] for c in events.mock_calls]
        assert calls.index("end") < calls.index("release")
    assert events.mock_calls[-1][0] == "reset"

    events.embed_eager.reset_mock()
    events.layers_eager.reset_mock()
    ids, stats = host.generate([1, 2], max_new_tokens=3)
    assert ids == [9, 9, 9]
    assert not stats["trace"] and stats["trace_requested"] and stats["trace_fallback"] and stats["trace_replays"] == 0
    assert events.embed_eager.call_count == events.layers_eager.call_count == 2
    assert events.begin.call_count == 1
    assert capsys.readouterr().out.splitlines() == ["[glimmer_strata] TRACE FALLBACK -> EAGER: failed trace"]


@pytest.mark.parametrize("mode", ["trace", "eager", "failed_end", "failed_replay", "no_room"])
def test_server_releases_trace_on_sigterm_and_reopens_on_failed_end(glimmer, monkeypatch, capsys, mode):
    host, events = glimmer
    use_trace = mode != "eager"
    host.use_trace = use_trace
    hosts = [host]
    if mode in ("failed_end", "failed_replay"):
        eager = copy(host)
        eager.dev = object()
        hosts.append(eager)

        def fail_end(mesh, _trace, *, cq_id):
            sys.modules["ttnn"].is_trace_capture_active = lambda dev: dev is mesh
            raise RuntimeError("queue still recording")

        if mode == "failed_end":
            events.end.side_effect = fail_end
        else:
            events.replay.side_effect = RuntimeError("replay failed on CQ 0")

    if mode == "no_room":
        hosts.insert(0, RuntimeError("Out of Memory: Not enough space to allocate 1 B DRAM buffer"))
    options = ["--no-trace"] if not use_trace else []
    monkeypatch.setattr(sys, "argv", ["glimmer_runner", "--store", "dummy", "--mode", "serve", *options])
    monkeypatch.setattr(runner, "GlimmerStore", Mock())
    monkeypatch.setattr(runner, "GlimmerStrataHost", Mock(side_effect=hosts))
    monkeypatch.setattr(tp4, "open_mesh", Mock(side_effect=[getattr(h, "dev", host.dev) for h in hosts]))
    tokenizer = SimpleNamespace(eos_token_id=None)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Mock()))
    sys.modules["transformers"].AutoTokenizer.from_pretrained.return_value = tokenizer
    monkeypatch.setattr(server_stop, "_stopping", threading.Event())
    for name in ("STRATA_FAST_LINEAR", "STRATA_FAST_RMSNORM", "STRATA_FAST_HEAD", "STRATA_CCL_MODE", "STRATA_CCL_L1"):
        monkeypatch.setenv(name, "0")

    def serve(host, *_):
        events.listen()
        if mode == "trace":
            host.generate([1], max_new_tokens=3)
        listener = SimpleNamespace(serve_forever=lambda: signal.raise_signal(signal.SIGTERM))
        server_stop.serve(listener, threading.Lock())

    monkeypatch.setattr(runner, "run_server", serve)
    old_handler = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as stopped:
            runner.main()
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    assert stopped.value.code == 0
    opens = [call(chips=4, trace_region_size=runner.TRACE_REGION_SIZE if use_trace else 0)]
    if mode in ("failed_end", "failed_replay", "no_room"):
        opens.append(call(chips=4, trace_region_size=0))
    assert tp4.open_mesh.call_args_list == opens
    assert runner.GlimmerStrataHost.call_args.kwargs["use_trace"] == use_trace
    calls = [c[0] for c in events.mock_calls]
    if mode == "trace":
        assert calls.index("cache") < calls.index("begin") < calls.index("end") < calls.index("listen")
        assert calls.index("listen") < len(calls) - 1 - calls[::-1].index("release") < calls.index("close")
    elif mode in ("failed_end", "failed_replay"):
        assert calls.index("end") < calls.index("close") < calls.index("listen")
        assert eager._trace_failed and "release" not in calls and calls.count("begin") == 1
        if mode == "failed_end":
            assert capsys.readouterr().out.count("TRACE FALLBACK -> EAGER") == 1
    else:
        assert "begin" not in calls and "release" not in calls
    assert events.close.call_args_list == [call(getattr(h, "dev", host.dev)) for h in hosts]
