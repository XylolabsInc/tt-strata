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
