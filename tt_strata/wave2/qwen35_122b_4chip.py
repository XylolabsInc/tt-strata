#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.5-122B GDN/full attention + EP4 BFP4_R, without PLE."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_strata.wave2.runner_common import main

if __name__ == "__main__":
    raise SystemExit(main(allowed=("qwen35_122b",), default="qwen35_122b"))
