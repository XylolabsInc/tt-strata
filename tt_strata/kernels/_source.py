# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Symlink-safe kernel source loader with local header inlining for tt_strata.kernels."""

from pathlib import Path

CPP_DIR = Path(__file__).parent / "cpp"
_CACHE: dict[tuple[str, str], str] = {}


def load_cpp(name: str, role_define: str | None = None) -> str:
    """Read a kernel source from `cpp/` and inline its local headers."""
    key = (name, role_define or "")
    if key not in _CACHE:
        txt = (CPP_DIR / name).read_text()
        for header in ("strata_compat.h", "dense_ops.h", "q8_embedding.h", "strata_gu_tail.h", "strata_store_done.h"):
            include = f'#include "{header}"'
            if include in txt:
                txt = txt.replace(include, (CPP_DIR / header).read_text())
        _CACHE[key] = f"#define {role_define} 1\n{txt}" if role_define else txt
    return _CACHE[key]
