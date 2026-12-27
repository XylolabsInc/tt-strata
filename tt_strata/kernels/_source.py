# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Symlink-safe kernel source loader with local header inlining for tt_strata.kernels."""

import os
from pathlib import Path
import re

CPP_DIR = Path(__file__).parent / "cpp"
_CACHE: dict[tuple[str, str], str] = {}
_CB_FLAG = re.compile(r"^#if (STRATA_CB_[A-Z0-9_]+)$", re.MULTILINE)


def _cb_overrides(source: str) -> str:
    defines = []
    for flag in sorted(set(_CB_FLAG.findall(source))):
        value = os.environ.get(flag)
        if value is not None:
            if value not in {"0", "1"}:
                raise ValueError(f"{flag} must be 0 or 1")
            defines.append(f"#define {flag} {value}\n")
    return "".join(defines)


def load_cpp(name: str, role_define: str | None = None) -> str:
    """Read a kernel source from `cpp/` and inline its local headers."""
    key = (name, role_define or "")
    if key not in _CACHE:
        txt = (CPP_DIR / name).read_text()
        overrides = _cb_overrides(txt)
        for header in (
            "strata_compat.h", "dense_ops.h", "q8_embedding.h", "strata_gu_tail.h",
            "strata_store_done.h", "strata_cb_order.h",
        ):
            include = f'#include "{header}"'
            if include in txt:
                txt = txt.replace(include, (CPP_DIR / header).read_text())
        role = f"#define {role_define} 1\n" if role_define else ""
        _CACHE[key] = role + overrides + txt
    return _CACHE[key]
