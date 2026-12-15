#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Nemotron Super Mamba-2/attention/latent ReLU² MoE TP4+EP4 text runner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_strata.wave2.runner_common import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            allowed=("nemotron3_super_120b", "nemotron35_super_vl_120b"),
            default="nemotron3_super_120b",
        )
    )
