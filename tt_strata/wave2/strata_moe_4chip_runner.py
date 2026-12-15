#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Shared TP4+EP4 runner for the six Wave 2 attention/MoE model families."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_strata.wave2.runner_common import main

MODELS = (
    "glm45_air",
    "solar_open_100b",
    "qwen3_235b",
    "k_exaone_236b",
    "solar_open2_250b",
    "step37_flash",
)

if __name__ == "__main__":
    raise SystemExit(main(allowed=MODELS))
