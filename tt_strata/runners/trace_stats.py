# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Report observed trace execution separately from the requested mode."""


def trace_stats(stage, requested: bool) -> dict:
    if stage is None:
        # Pipeline workers do not report replay counts to the coordinator.
        return {"trace_requested": requested, "trace": None if requested else False}
    replays = stage._trace_replays
    return {
        "trace_requested": requested,
        "trace": replays > 0 and not stage._trace_failed,
        "trace_replays": replays,
        "trace_fallback": stage._trace_failed,
    }


def out_of_dram(exc: BaseException) -> bool:
    """TT-Metal's message for an allocation that found no room in the chips' DRAM."""
    return isinstance(exc, RuntimeError) and "Out of Memory:" in str(exc) and " DRAM " in str(exc)
