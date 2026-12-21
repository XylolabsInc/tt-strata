# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests: results JSON reports the trace that was replayed, not the --trace request."""

import queue
from pathlib import Path
from types import SimpleNamespace

from tt_strata.runners import bh_tp4_ops as tp4

ROOT = Path(__file__).resolve().parents[1]


def test_trace_live_states():
    assert not tp4.trace_live(None)
    assert not tp4.trace_live(SimpleNamespace(use_trace=False, _trace=7, _trace_failed=False))
    assert not tp4.trace_live(SimpleNamespace(use_trace=True, _trace=None, _trace_failed=False))
    assert not tp4.trace_live(SimpleNamespace(use_trace=True, _trace=None, _trace_failed=True))
    assert tp4.trace_live(SimpleNamespace(use_trace=True, _trace=7, _trace_failed=False))
    assert tp4.trace_live(SimpleNamespace(use_trace=True, _traces={False: (1, [], None)}, _trace_failed=False))


class Worker:
    """Answers TRACE_LIVE like a stage worker's loop."""

    def __init__(self, live):
        self.live, self.out = live, queue.Queue()

    def put(self, msg):
        assert msg == ("TRACE_LIVE",)
        self.out.put(("TRACE_LIVE_RES", self.live))


def test_trace_live_workers_needs_every_stage():
    ws = [Worker(True) for _ in range(4)]
    assert tp4.trace_live_workers(ws, [w.out for w in ws])
    ws[2].live = False
    assert not tp4.trace_live_workers(ws, [w.out for w in ws])
    assert not tp4.trace_live_workers([], [])


def test_results_json_does_not_echo_the_request():
    for name in ("ling32_runner", "glm53_runner", "qwen38_runner", "ling32_flash_runner"):
        src = (ROOT / "tt_strata" / "runners" / f"{name}.py").read_text()
        assert '"trace": args.trace' not in src, name
        assert '"trace_requested": args.trace' in src, name
    for name in ("ling32_runner", "glm53_runner", "qwen38_runner"):
        src = (ROOT / "tt_strata" / "runners" / f"{name}.py").read_text()
        assert '"TRACE_LIVE"' in src and '"TRACE_LIVE_RES"' in src, name
