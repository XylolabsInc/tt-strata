# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""What a packed Qwen3.8-Flash-Next store says about itself in pack_state.json."""

from __future__ import annotations

import json
from pathlib import Path


def mtp_hidden_norm(root: Path) -> str:
    """How the store's drafter norms the four hidden streams: "one" RMS over all of them (vLLM) or one for "each"
    (transformers). Calibrated experts fit only the variant they were calibrated with, so the store names it."""
    path = Path(root) / "pack_state.json"
    state = json.loads(path.read_text()) if path.is_file() else {}
    kind = state.get("mtp_norm")
    if kind is None and not state.get("calibrated", False):
        return "one"
    if kind not in ("one", "each"):
        raise ValueError(f"{path}: mtp_norm is {kind!r}, expected 'one' or 'each'")
    return kind
