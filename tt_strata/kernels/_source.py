# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Symlink-safe kernel source loader with local header inlining for tt_strata.kernels."""

from pathlib import Path

CPP_DIR = Path(__file__).parent / "cpp"
_CACHE: dict[tuple[str, str], str] = {}


def load_cpp(name: str, role_define: str | None = None) -> str:
    """Read a kernel source from `cpp/` and inline `strata_compat.h` and `dense_ops.h`."""
    key = (name, role_define or "")
    if key not in _CACHE:
        txt = (CPP_DIR / name).read_text()
        if '#include "strata_compat.h"' in txt:
            txt = txt.replace('#include "strata_compat.h"', (CPP_DIR / "strata_compat.h").read_text())
        if '#include "dense_ops.h"' in txt:
            txt = txt.replace('#include "dense_ops.h"', (CPP_DIR / "dense_ops.h").read_text())
        _CACHE[key] = f"#define {role_define} 1\n{txt}" if role_define else txt
    return _CACHE[key]
