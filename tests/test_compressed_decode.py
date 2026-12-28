# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import signal
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tt_strata.runners import bh_tp4_ops, compressed_decode as cd, server_stop


class StandIn:
    int32, uint32, bfloat16 = torch.int32, torch.uint32, torch.bfloat16
    TILE_LAYOUT, ROW_MAJOR_LAYOUT, DRAM_MEMORY_CONFIG = "tile", "row", "dram"

    def __init__(self):
        self.events = []
        self.recording = None
        self.records = {}
        self.next_id = 0
        self.fail = None

    def from_torch(self, data, **kw):
        assert self.recording is None
        self.events.append("allocate" if "device" in kw else "stage")
        return data.clone()

    def copy_host_to_device_tensor(self, src, dst, *, cq_id):
        assert cq_id == 0 and self.recording is None
        self.events.append("write")
        dst.copy_(src)

    def synchronize_device(self, dev, *, cq_id):
        assert cq_id == 0 and self.recording is None
        self.events.append("sync")

    def begin_trace_capture(self, dev, *, cq_id):
        assert cq_id == 0 and self.events[-1] in ("sync", "end")
        self.recording = self.next_id
        self.next_id += 1
        self.events.append("begin")
        return self.recording

    def end_trace_capture(self, dev, tid, *, cq_id):
        assert cq_id == 0 and tid == self.recording
        if self.fail == "queue":
            raise RuntimeError("queue still recording")
        self.recording = None
        self.events.append("end")
        if self.fail == "region":
            raise RuntimeError("trace region exhausted\nextra detail")

    def execute_trace(self, dev, tid, *, cq_id, blocking):
        assert cq_id == 0 and not blocking and self.events[-1] == "write"
        self.events.append("replay")
        inputs, out = self.records[tid]
        out.copy_(inputs.ids)

    def release_trace(self, dev, tid):
        assert self.recording is None
        self.events.append("release")
        del self.records[tid]

    def is_trace_capture_active(self, dev):
        return self.recording is not None

    def to_torch(self, tensor):
        assert self.recording is None
        self.events.append("read")
        return tensor

    def deallocate(self, tensor):
        pass

    def close_device(self, dev):
        self.events.append("close")
        self.recording = None


class Host:
    TRACE_NAME = "test"

    def __init__(self, tt, max_seq, rates, *, overlap=0, trace=True):
        self.tt, self.max_seq = tt, max_seq
        self.chips = 1
        self.dev = SimpleNamespace(
            enable_program_cache=lambda: tt.events.append("cache"),
            set_program_cache_misses_allowed=lambda allowed: None,
        )
        self.use_trace = trace
        self._decode_trace = cd.CompressedDecode(self, window=128, width=512, rates=rates, overlap=overlap)

    def reset(self):
        self.tt.events.append("reset")

    def prefill(self, prompt):
        self.tt.events.append("prefill")
        return prompt[-1]

    def _prepare_decode(self):
        self.tt.events.append("prepare")

    def _release_decode(self):
        self.tt.events.append("free")

    def _write_decode_token(self, inputs, tok, pos):
        inputs.ids = inputs.put("token", torch.tensor([tok], dtype=torch.uint32))

    def _decode_body(self, inputs):
        self.tt.events.append("body")
        out = inputs.ids.clone()
        if self.tt.recording is not None:
            self.tt.records[self.tt.recording] = (inputs, out)
        return None, out

    def warm_up_steps(self):
        if self.use_trace and not self._decode_trace._trace_failed:
            yield "trace", lambda: self._decode_trace.warm(
                prefill=self.prefill, reset=self.reset, eager=lambda tok, pos: tok,
            )


@pytest.fixture
def tt(monkeypatch):
    stub = StandIn()
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    return stub


@pytest.mark.parametrize("flag", [None, "1", "0"])
def test_fast_head_option(tt, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("STRATA_FAST_HEAD", raising=False)
    else:
        monkeypatch.setenv("STRATA_FAST_HEAD", flag)
    host = Host(tt, 128, {})
    host.lm_head = object()
    hidden, picked, argmax = object(), object(), object()
    fast = Mock(return_value=(picked, 32))
    full = Mock(return_value=argmax)
    freed = []
    monkeypatch.setattr(bh_tp4_ops, "lm_head_fast_top1", fast)
    monkeypatch.setattr(cd, "full_argmax", full)
    monkeypatch.setattr(tt, "deallocate", freed.append)

    output = cd.head_output(host, hidden)
    if flag == "0":
        assert output == (None, argmax)
        fast.assert_not_called()
        full.assert_called_once_with(host, hidden)
        assert freed == [hidden]
    else:
        assert output == (hidden, picked)
        fast.assert_called_once_with(hidden, host.lm_head, host.chips, fidelity="hifi4")
        full.assert_not_called()
        assert not freed


def test_trace_inputs_capture_replay_and_reset(tt):
    host = Host(tt, 4096, {4: 1024, 128: 32}, overlap=4)
    trace = host._decode_trace
    for _, step in host.warm_up_steps():
        step()
    begin = tt.events.index("begin")
    assert tt.events[begin:begin + 3] == ["begin", "body", "end"]
    assert "allocate" not in tt.events[begin:]
    assert trace._trace_replays == 0 and not trace.traces and not trace.outputs

    def eager(tok, pos):
        raise AssertionError("the fixed step has to be used")

    trace.begin_prompt()
    assert not trace.traces
    tt.events.clear()
    assert trace.step(70, 1, eager) == 70
    assert [e for e in tt.events if e in ("begin", "end", "body", "read", "replay")] == ["body", "read", "begin", "body", "end"]
    tt.events.clear()

    assert trace.step(71, 2, eager) == 71
    inputs = trace.inputs[trace.key(2)]
    assert int(inputs.groups[4].row[0]) == 1024
    assert int(inputs.groups[4].tail_row[0]) == 2
    assert int(inputs.groups[4].previous.flatten()[0]) == 0
    assert float(inputs.groups[4].mask.flatten()[0]) < 0
    assert trace.step(72, 3, eager) == 72
    assert int(inputs.groups[4].row[0]) == 0
    assert float(inputs.groups[4].mask.flatten()[0]) == 0
    assert trace.step(73, 127, eager) == 73
    assert int(inputs.groups[128].row[0]) == 0
    assert int(inputs.first[2]) == 128
    assert trace.step(74, 159, eager) == 74
    assert int(inputs.first[2]) == 160
    assert int(inputs.end[2]) == 320
    assert int(inputs.kv_row[0]) == 287
    assert tt.events.count("write") == 4 * 16
    assert tt.events.count("replay") == 4
    assert tt.events.count("read") == 4

    # The next prompt finds no trace, and a larger cache replaces the trace of the smaller one.
    trace.begin_prompt()
    assert not trace.traces and "release" in tt.events
    host.prefill([18, 19, 20])
    assert trace.step(75, 3, eager) == 75
    before = trace._trace_replays
    assert trace.step(76, 4, eager) == 76 and trace._trace_replays == before + 1
    assert trace.step(77, 2051, eager) == 77
    assert tuple(trace.traces) == (trace.key(2051),)
    assert trace.inputs[trace.key(2051)].groups[4].capacity == 1024
    trace.release()
    assert not trace.traces and not trace.inputs


def test_failed_recording_keeps_the_fixed_step_until_the_answer_ends(tt, capsys):
    host = Host(tt, 4096, {4: 1024})
    trace = host._decode_trace
    for _, step in host.warm_up_steps():
        step()
    calls = []

    def eager(tok, pos):
        calls.append(pos)
        return tok

    trace.begin_prompt()
    tt.fail = "region"
    tt.events.clear()
    assert [trace.step(5, pos, eager) for pos in (3, 4, 5)] == [5, 5, 5]
    assert calls == [] and tt.events.count("replay") == 0 and tt.events.count("read") == 3
    assert "TRACE FALLBACK -> EAGER" in capsys.readouterr().out
    trace.begin_prompt()
    assert not trace.inputs
    assert trace.step(5, 3, eager) == 5 and calls == [3]


@pytest.mark.parametrize("parity", [False, True], ids=["dry-run", "parity"])
@pytest.mark.parametrize("downgrades", [1, 2, 4])
def test_warm_replays_after_codec_downgrade(tt, monkeypatch, parity, downgrades):
    host = Host(tt, 64, {})
    trace = host._decode_trace
    decode = host._decode_body

    def dry_and_capture(inputs):
        out = decode(inputs)
        in_parity = "prefill" in tt.events
        if tt.recording is not None and in_parity == parity and trace._mckp_trace_retries < downgrades:
            raise cd.RetryMckpTrace("smaller expert program needs warming")
        return out

    monkeypatch.setattr(host, "_decode_body", dry_and_capture)
    trace.warm(prefill=host.prefill, reset=host.reset, eager=lambda tok, pos: tok)
    dry_run = tt.events[:tt.events.index("prefill")]
    assert dry_run.count("begin") == (1 if parity else 1 + downgrades)
    if parity:
        assert tt.events.count("prefill") == 2 + (downgrades + 1) // 2
    starts = [i for i, event in enumerate(tt.events) if event == "begin"]
    stops = [i for i, event in enumerate(tt.events) if event == "end"]
    assert all("body" in tt.events[stop:start] for stop, start in zip(stops[:-1], starts[1:], strict=True))
    assert tt.events.count("replay") == 2
    assert dry_run.count("replay") == 1
    assert trace._mckp_trace_retries == downgrades
    assert not trace._trace_failed and not tt.records and tt.recording is None


@pytest.mark.parametrize("bad_replay", [False, True])
def test_warm_rejects_missing_or_wrong_replay_after_downgrade(tt, monkeypatch, capsys, bad_replay):
    host = Host(tt, 64, {})
    trace = host._decode_trace
    decode = host._decode_body
    replay = tt.execute_trace

    def dry_and_capture(inputs):
        out = decode(inputs)
        if tt.recording is not None and "prefill" in tt.events and (not bad_replay or not trace._mckp_trace_retries):
            raise cd.RetryMckpTrace("smaller expert program needs warming")
        return out

    def replay_wrong_token(dev, tid, **kw):
        replay(dev, tid, **kw)
        if "prefill" in tt.events:
            tt.records[tid][1].fill_(7)

    monkeypatch.setattr(host, "_decode_body", dry_and_capture)
    if bad_replay:
        monkeypatch.setattr(tt, "execute_trace", replay_wrong_token)
    trace.warm(prefill=host.prefill, reset=host.reset, eager=lambda tok, pos: tok)
    assert trace._trace_failed and not trace.inputs and not tt.records and tt.recording is None
    stats = trace.stats(0)
    assert stats["trace_replays"] == 0 and not stats["trace"]
    assert tt.events.count("replay") == 1 + int(bad_replay)
    if not bad_replay:
        assert tt.events.count("prefill") == 4  # One baseline and three replay rounds.
        assert tt.events.count("begin") == 7  # One width check and two attempts per round.
    message = "replay disagrees with eager" if bad_replay else "decode did not replay its trace"
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("bad_width", [False, True])
def test_warm_checks_each_width_after_capture_retries(tt, monkeypatch, capsys, bad_width):
    host = Host(tt, 4096, {1: 4096})
    trace = host._decode_trace
    widths = list(dict.fromkeys(trace.key(pos) for pos in range(host.max_seq - 1, -1, -1)))
    assert len(widths) == 4
    visited, retried = [], set()
    decode, execute = host._decode_body, tt.execute_trace

    def decode_or_downgrade(inputs):
        out = decode(inputs)
        if tt.recording is not None and "prefill" not in tt.events and inputs.caps not in retried:
            retried.add(inputs.caps)
            raise cd.RetryMckpTrace("warm the downgraded program")
        return out

    def replay(dev, tid, **kw):
        execute(dev, tid, **kw)
        if "prefill" not in tt.events:
            inputs, output = tt.records[tid]
            visited.append(inputs.caps)
            if bad_width and inputs.caps == widths[1]:
                output.fill_(7)

    monkeypatch.setattr(host, "_decode_body", decode_or_downgrade)
    monkeypatch.setattr(tt, "execute_trace", replay)
    trace.warm(prefill=host.prefill, reset=host.reset, eager=lambda tok, pos: tok)

    assert visited == (widths[:2] if bad_width else widths)
    assert retried == set(visited)
    assert trace._trace_failed == bad_width
    assert trace._trace_replays == 0
    assert not trace.traces and not tt.records and tt.recording is None
    assert ("replay disagrees with eager decode at warm-up for" in capsys.readouterr().out) == bad_width


def test_warm_compares_neighbouring_widths_with_the_same_history(tt, monkeypatch, capsys):
    """The inputs of a step can depend on the tokens before it, like DeepSeek's Engram rows."""
    host = Host(tt, 2048, {1: 2048, 2: 1024})
    trace = host._decode_trace
    reps = {trace.key(pos): pos for pos in range(host.max_seq - 1, -1, -1)}
    assert {1024, 1025} <= set(reps.values())
    history = torch.zeros(host.max_seq, dtype=torch.uint32)

    def write(inputs, tok, pos):
        history[pos] = tok
        inputs.ids = inputs.put("token", history[max(pos - 1, 0):pos + 1].sum().reshape(1).to(torch.uint32))

    monkeypatch.setattr(host, "_write_decode_token", write)
    trace.warm(prefill=host.prefill, reset=host.reset, eager=lambda tok, pos: int(history[pos - 1]) + tok)
    assert "for ((" not in capsys.readouterr().out


def test_warm_up_against_the_fixed_step(tt):
    """With `run` as the reference a trace survives an eager path that gives other tokens."""
    for reference, failed in (("eager", True), ("run", False)):
        host = Host(tt, 64, {})
        trace, before = host._decode_trace, tt.events.count("replay")
        other = lambda tok, pos: tok + 1
        trace.warm(prefill=host.prefill, reset=host.reset, eager=other if reference == "eager" else trace.run)
        assert trace._trace_failed == failed
        assert tt.events.count("replay") - before == 2


def test_compressed_capacity_borders(tt):
    host = Host(tt, 4096, {1: 4096, 2: 2048})
    trace = host._decode_trace
    for _, step in host.warm_up_steps():
        step()
    positions = (511, 512, 1023, 1024, 1025, 2047, 2048, 2049)
    capacity = ((512, 512), (1024, 512), (1024, 512), (2048, 512), (2048, 1024),
                (2048, 1024), (4096, 1024), (4096, 2048))
    for pos, sizes in zip(positions, capacity):
        assert trace.step(7, pos, None) == 7
        groups = trace.inputs[trace.key(pos)].groups
        assert tuple(g.capacity for g in groups.values()) == sizes
        for rate, group in groups.items():
            assert int(group.row[0]) == (pos // rate if (pos + 1) % rate == 0 else trace.rates[rate - 1][1])
            assert int((group.mask == 0).sum()) == (pos + 1) // rate
    trace.release()


@pytest.mark.parametrize("failure", ["region", "queue"])
def test_failed_capture_falls_back(tt, capsys, failure):
    tt.fail = failure
    opened = []

    def open_device(region):
        opened.append(region)
        return SimpleNamespace(enable_program_cache=lambda: tt.events.append("cache"))

    def load(dev, record):
        host = Host(tt, 128, {}, trace=record)
        return host

    with cd.warmed_model(load, open_device, chips=1, trace_region=1024, requested=True, warm=False) as host:
        stats = host._decode_trace.stats(0)
        assert stats == dict(trace_requested=True, trace=False, trace_replays=0, trace_fallback=True)
        assert not host._decode_trace.traces
    assert opened == ([1024, 0] if failure == "queue" else [1024])
    assert capsys.readouterr().out.count("TRACE FALLBACK -> EAGER:") == 1


@pytest.mark.parametrize("message, reloads", [
    ("TT_FATAL\nOut of Memory: Not enough space to allocate 1 B DRAM buffer", True), ("Out of Memory: L1 buffer", False), ("broken file", False),
])
def test_a_model_that_does_not_fit_beside_the_trace_region_loads_without_it(tt, capsys, message, reloads):
    opened, closed = [], []
    tt.close_device = closed.append

    def open_device(region):
        opened.append(region)
        return SimpleNamespace(enable_program_cache=lambda: None, region=region)

    def load(dev, record):
        if dev.region:
            raise RuntimeError(message)
        return Host(tt, 128, {}, trace=record)

    start = cd.warmed_model(load, open_device, chips=1, trace_region=1024, requested=True, warm=False)
    if not reloads:
        with pytest.raises(RuntimeError, match="L1|broken"):
            start.__enter__()
        assert opened == [1024] and len(closed) == 1
        return
    with start as host:
        assert opened == [1024, 0] and [d.region for d in closed] == [1024]
        assert host._decode_trace.stats(0)["trace_fallback"]
    assert len(closed) == 2 and "TRACE FALLBACK -> EAGER" in capsys.readouterr().out


@pytest.mark.parametrize("requested", [False, True])
def test_sigterm_releases_traces_then_closes_device(tt, monkeypatch, requested):
    import threading

    monkeypatch.setattr(server_stop, "_stopping", threading.Event())
    original = signal.getsignal(signal.SIGTERM)
    host = Host(tt, 128, {}, trace=requested)
    try:
        with pytest.raises(SystemExit) as caught:
            server_stop.exit_on_sigterm()
            with cd.warmed_model(
                lambda dev, record: host, lambda size: host.dev, chips=1, trace_region=1024,
                requested=requested, warm=False,
            ):
                if requested:
                    host._decode_trace.begin_prompt()
                    host._decode_trace.step(1, 1, None)
                signal.raise_signal(signal.SIGTERM)
        assert caught.value.code == 0
    finally:
        signal.signal(signal.SIGTERM, original)
    assert tt.events[-1] == "close"
    assert ("release" in tt.events) == requested
    if requested:
        assert tt.events.index("release") < tt.events.index("close")
    else:
        assert "begin" not in tt.events
