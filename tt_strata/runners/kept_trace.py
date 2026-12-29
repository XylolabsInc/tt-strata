# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Keep the recorded decode step while the next prompt runs.

A replay writes to addresses that were free when the step was recorded. The recording stays usable after a prompt if the
live buffers are the ones from the end of the recording. Otherwise something new, for example the kernels of a prompt
length seen for the first time, may lie at such an address, and the step is recorded again.
"""

import os
import sys
import time

from tt_strata.kernels._source import path_in_use


def _live_buffers(device) -> frozenset:
    import ttnn

    return frozenset(
        (b.device_id, str(b.buffer_type), b.address, b.max_size_per_bank)
        for b in ttnn._ttnn.reports.get_buffers(device)
    )


def _release(owner) -> None:
    owner._trace_buffers = None
    owner.release_trace()


def recorded(owner) -> None:
    """Call when the recording has ended."""
    import ttnn

    owner._trace_buffers = None
    # An output in L1 could be in the way of a prompt's circular buffers. The MTP drafter has a recording of its own,
    # which nothing here checks.
    if (os.environ.get("STRATA_KEEP_TRACE", "0") == "1" and getattr(owner, "_mtp_drafter", None) is None
            and owner._trace_out.memory_config().buffer_type == ttnn.BufferType.DRAM):
        start = time.perf_counter()
        owner._trace_buffers = _live_buffers(owner.device)
        owner._trace_checked, owner._trace_seen = True, None
        print(f"[kept trace] {len(owner._trace_buffers)} live buffers, looked up in {(time.perf_counter() - start) * 1e3:.1f} ms", flush=True)


def before_prompt(owner) -> None:
    """Release the recording before a prompt, or leave it for `before_step` to decide."""
    if (getattr(owner, "_trace_buffers", None) is None or owner._trace is None
            or getattr(owner, "_mtp_drafter", None) is not None
            or owner._trace_replays == owner._trace_seen):  # the last replay failed
        _release(owner)
    else:
        owner._trace_checked, owner._trace_seen = False, None


def before_step(owner) -> None:
    """Release a recording that the last prompt has made unsafe."""
    if getattr(owner, "_trace_buffers", None) is None or owner._trace is None:
        return
    if not owner._trace_checked:
        owner._trace_checked = True
        if _live_buffers(owner.device) != owner._trace_buffers:
            _release(owner)
            return
        path_in_use("STRATA_KEEP_TRACE")
    owner._trace_seen = owner._trace_replays


def after_request(owner) -> None:
    """Release the recording after an answer of the server, unless it is kept and the answer went well."""
    if getattr(owner, "_trace_buffers", None) is None or sys.exception() is not None:
        _release(owner)
