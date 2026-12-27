# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Shared --rtn opt-in for packers that round routed experts without calibration."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_rtn_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--rtn",
        action="store_true",
        help="Round experts to nearest without calibration (for tests; higher KL)",
    )


def require_rtn_or_calib(
    ap: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    skip: bool = False,
    calib_arg: str | None = None,
    calib_option: str = "--calib-codes",
) -> None:
    """Refuse uncalibrated expert packs unless --rtn is passed, and reject --rtn with calibration input."""
    if skip:
        return
    if calib_arg is not None:
        calib = getattr(args, calib_arg)
        if args.rtn == (calib is not None):
            ap.error(
                f"pass either {calib_option} DIR (calibrated experts) "
                "or --rtn (round to nearest; the same size, higher KL)"
            )
        if calib is not None and not Path(calib).is_dir():
            ap.error(f"{calib_option} {calib} is not a directory")
        return
    if not args.rtn:
        ap.error("pass --rtn (round to nearest; the same size, higher KL)")
