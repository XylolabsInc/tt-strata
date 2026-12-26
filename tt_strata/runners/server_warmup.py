# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run everything a request can use once, before the server listens.

TT-Metal compiles a kernel when an operation first runs with a new shape, and it compiles one operation after the
other. On an empty kernel cache that takes many minutes, longer than a client waits for an answer.
"""

import os
import threading
import time
from pathlib import Path


def _built_kernels() -> int:
    """Kernels in TT-Metal's cache: <cache>/<build>/kernels/<name>/<hash>."""
    cache = os.environ.get("TT_METAL_CACHE")
    return sum(1 for _ in Path(cache).glob("*/kernels/*/*")) if cache else 0


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d} min"


def warm_up(steps, *, every: float = 30.0) -> float:
    """Run `steps`, pairs of (what, function), and report progress. Returns the seconds it took."""
    steps = list(steps)
    start, before = time.monotonic(), _built_kernels()
    now, done = [""], threading.Event()

    def report():
        while not done.wait(every):
            print(f"[warm-up] {now[0]}: {_built_kernels() - before} kernels built, {_clock(time.monotonic() - start)}", flush=True)

    print("[warm-up] running every prompt length once; the first start builds the kernels, later ones reuse them", flush=True)
    threading.Thread(target=report, daemon=True).start()
    try:
        for i, (what, run) in enumerate(steps, 1):
            now[0] = f"step {i} of {len(steps)}, {what}"
            t0 = time.monotonic()
            run()
            print(f"[warm-up] {now[0]}: done in {_clock(time.monotonic() - t0)}", flush=True)
    finally:
        done.set()
    seconds = time.monotonic() - start
    print(f"[warm-up] ready after {_clock(seconds)}, {_built_kernels() - before} kernels built", flush=True)
    return seconds
