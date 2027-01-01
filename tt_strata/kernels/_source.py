# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Symlink-safe kernel source loader with local header inlining for tt_strata.kernels."""

import os
from pathlib import Path
import re
from threading import Lock

CPP_DIR = Path(__file__).parent / "cpp"
_CACHE: dict[tuple[str, str, bool], str] = {}
_CB_FLAG = re.compile(r"^#if (STRATA_CB_[A-Z0-9_]+)$", re.MULTILINE)
_CB_DEFAULT = re.compile(r"^#ifndef (STRATA_CB_[A-Z0-9_]+)\n#define \1 ([01])\n#endif$", re.MULTILINE)
_CB_LOCK = Lock()
_CB_OVERRIDES: dict[str, str] | None = None


_PATHS_IN_USE: set[str] = set()


def path_in_use(switch: str) -> None:
    """Say once that the code behind an optional switch really runs. A speed run looks for this line, so a switch that a
    runner ignores or a kernel declines can't pass for a measurement."""
    if switch not in _PATHS_IN_USE:
        _PATHS_IN_USE.add(switch)
        print(f"[strata path] {switch} in use", flush=True)


def _cb_config() -> dict[str, str]:
    global _CB_OVERRIDES
    with _CB_LOCK:
        if _CB_OVERRIDES is not None:
            return _CB_OVERRIDES

        force_all = os.environ.get("STRATA_CB_ALL", "0")
        if force_all not in {"0", "1"}:
            raise ValueError("STRATA_CB_ALL must be 0 or 1")
        defaults = _CB_DEFAULT.findall((CPP_DIR / "strata_cb_order.h").read_text())
        overrides = {}
        enabled = 0
        for flag, default in defaults:
            value = os.environ.get(flag, default)
            if value not in {"0", "1"}:
                raise ValueError(f"{flag} must be 0 or 1")
            if force_all == "1":
                value = "1"
            enabled += value == "1"
            if value != default:
                overrides[flag] = value
        print(f"[tt-strata] CB read-backs enabled {enabled}/{len(defaults)}", flush=True)
        _CB_OVERRIDES = overrides
        return overrides


def _cb_overrides(source: str) -> str:
    overrides = _cb_config()
    return "".join(
        f"#define {flag} {overrides[flag]}\n"
        for flag in sorted(set(_CB_FLAG.findall(source)) & overrides.keys())
    )


def cpp_path(name: str, *, experimental: bool = False) -> Path:
    """Select the released translation unit when an optional schedule is off."""
    released = CPP_DIR / "release017" / name
    return released if not experimental and released.is_file() else CPP_DIR / name


def load_cpp(name: str, role_define: str | None = None, *, experimental: bool = False) -> str:
    """Read a kernel source from `cpp/` and inline its local headers."""
    key = (name, role_define or "", experimental)
    if key not in _CACHE:
        txt = cpp_path(name, experimental=experimental).read_text()
        overrides = _cb_overrides(txt)
        for header in (
            "strata_compat.h", "dense_ops.h", "q8_embedding.h", "strata_gu_tail.h", "glimmer_weight_stream.h",
            "strata_store_done.h", "strata_cb_order.h", "bh_mhc_fixed.h",
        ):
            include = f'#include "{header}"'
            if include in txt:
                txt = txt.replace(include, (CPP_DIR / header).read_text())
        role = f"#define {role_define} 1\n" if role_define else ""
        _CACHE[key] = role + overrides + txt
    return _CACHE[key]
