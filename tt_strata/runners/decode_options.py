# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Decode options that are on by default, per runner.

Each option was timed on four chips against the same build with the option off,
with identical token ids and bit-equal layer outputs. A runner turns on only the
options measured with its own models. The other runners leave them off. Set a
variable to 0 to turn its option off.
"""

import os

_SHARED = ("STRATA_PACK_DECODE_CCL", "STRATA_REUSE_TRACE_INPUTS")

MEASURED = {
    "ling32": _SHARED,
    "glm53": _SHARED,
    "qwen38": _SHARED,
    # STRATA_BALANCE_MCKP_GU acts only on the NemoChonk-Flash expert shape.
    "nemochonk": _SHARED + (
        "STRATA_TILE_GDP", "STRATA_DSA_ROW_IO", "STRATA_FUSED_WIDE", "STRATA_BALANCE_MCKP_GU",
    ),
    # The packed gather also needs STRATA_CCL_MODE=ag_r4 and STRATA_CCL_L1=1.
    "devstral2_123b": ("STRATA_PACK_DECODE_CCL", "STRATA_REUSE_DECODE_ROPE"),
}


def enable_measured(name: str, *, chips: int = 4) -> None:
    """Default the measured options to on. Keep any value the caller has set."""
    if chips != 4:
        return
    for option in MEASURED.get(name, ()):
        os.environ.setdefault(option, "1")
