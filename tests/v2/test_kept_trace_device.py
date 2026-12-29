# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The recorded decode step survives a prompt, and is recorded again when the prompt leaves a new buffer behind."""

import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("TENSIX_RUN_SILICON") != "1", reason="needs a Blackhole chip or ttsim")


def test_trace_survives_prompts(monkeypatch):
    import torch
    import ttnn

    from tt_strata.runners import kept_trace

    monkeypatch.setenv("STRATA_KEEP_TRACE", "1")
    dev = ttnn.open_device(device_id=0, trace_region_size=8 << 20)
    kept = []

    def full(value, width):
        return ttnn.from_torch(
            torch.full((1, 1, 32, width), float(value)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    try:
        one, state = full(1, 256), full(0, 256)
        host = SimpleNamespace(device=dev, _trace=None, _trace_out=None, _trace_replays=0, recordings=0)

        def release():
            if host._trace is not None:
                ttnn.release_trace(dev, host._trace)
                ttnn.deallocate(host._trace_out)
                host._trace = host._trace_out = None

        host.release_trace = release

        def body():
            a = ttnn.add(one, state)
            b = ttnn.add(a, a)
            ttnn.deallocate(a)
            ttnn.copy(b, state)
            return b

        def prompt(value, width, leave=False):
            kept_trace.before_prompt(host)
            p = full(value, width)
            q = ttnn.exp(p)
            ttnn.deallocate(p)
            s = full(value, 256)
            ttnn.copy(s, state)
            ttnn.deallocate(s)
            ttnn.deallocate(q)
            if leave:
                kept.append(full(5, 256))

        def step():
            kept_trace.before_step(host)
            if host._trace is None:
                out = body()
                result = float(ttnn.to_torch(out)[0, 0, 0, 0])
                ttnn.deallocate(out)
                host._trace = ttnn.begin_trace_capture(dev, cq_id=0)
                host._trace_out = body()
                ttnn.end_trace_capture(dev, host._trace, cq_id=0)
                kept_trace.recorded(host)
                host.recordings += 1
                return result
            ttnn.execute_trace(dev, host._trace, cq_id=0, blocking=False)
            host._trace_replays += 1
            return float(ttnn.to_torch(host._trace_out)[0, 0, 0, 0])

        def answer(value, width=2048, **kw):
            prompt(value, width, **kw)
            got = [step() for _ in range(3)]
            want = [2 * value + 2, 4 * value + 6, 8 * value + 14]
            assert got == want

        answer(0)
        assert host.recordings == 1
        for value in (1, 2, 0):
            answer(value)
        assert host.recordings == 1
        answer(1, width=1024)  # a new prompt length brings new kernels
        assert host.recordings == 2
        answer(2)
        answer(1, width=1024)
        assert host.recordings == 2
        answer(2, leave=True)
        assert host.recordings == 3
        assert float(ttnn.to_torch(kept[0])[0, 0, 0, 0]) == 5
        answer(0)
        assert host.recordings == 3
        kept_trace.before_step(host)  # a replay that fails before it is counted
        answer(1)
        assert host.recordings == 4
        release()
    finally:
        ttnn.close_device(dev)
