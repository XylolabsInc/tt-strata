# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Configurable path resolution for Strata runners, kernel trees, caches, and mesh descriptors."""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec
from pathlib import Path


def kernels_root() -> str:
    """Resolve the `tensix-kernels` root directory via env, `tensix_runner.kernels`, or sibling checkout."""
    env = os.environ.get("TENSIX_KERNELS", "").strip()
    if env:
        return env
    try:
        from tensix_runner import kernels as _tr_kernels

        root = getattr(_tr_kernels, "_root", None)
        if root:
            return str(root)
    except Exception:
        pass
    try:
        import strata as _strata_pkg

        return str(Path(_strata_pkg.__file__).resolve().parents[1])
    except Exception:
        pass
    sibling = Path(__file__).resolve().parents[3] / "tensix-kernels"
    return str(sibling)


def ensure_kernels_on_path(*subdirs: str) -> str:
    """Add `tensix-kernels` (and optional subdirs like `gated_delta`) to `sys.path` if present."""
    root = kernels_root()
    if root and Path(root).exists() and root not in sys.path:
        sys.path.insert(0, root)
    for sub in subdirs:
        p = str(Path(root) / sub)
        if Path(p).exists() and p not in sys.path:
            sys.path.insert(0, p)
    return root


def mesh_graph_descriptor_dir() -> str:
    """Locate tt-metal's `mesh_graph_descriptors` directory from `TENSIX_MGD_DIR` or installed `ttnn`."""
    env = os.environ.get("TENSIX_MGD_DIR", "").strip()
    if env:
        return env
    # Runners resolve defaults during import, before a mesh is acquired.
    try:
        spec = find_spec("ttnn")
    except (ImportError, ValueError):
        return ""
    if spec is None or not spec.origin:
        return ""
    return str(Path(spec.origin).resolve().parent / "tt_metal" / "fabric" / "mesh_graph_descriptors")


def default_1x4_mgd(override: str | None = None) -> str:
    """Resolve a 1x4 mesh graph descriptor path via CLI override, `TENSIX_1X4_MGD`, or ttnn's fabric dir."""
    if override:
        return str(override)
    env = os.environ.get("TENSIX_1X4_MGD", "").strip()
    if env:
        return env
    md_dir = mesh_graph_descriptor_dir()
    if md_dir:
        cand = Path(md_dir) / "p300_x2_1x4_mesh_graph_descriptor.textproto"
        if cand.exists():
            return str(cand)
        return str(Path(md_dir) / "p300_x2_mesh_graph_descriptor.textproto")
    return "p300_x2_mesh_graph_descriptor.textproto"


def default_cache_dir(name: str, cache_root: str | Path | None = None) -> str:
    """Per-stage TT-NN compile cache directory (override with `--cache-dir` or `TENSIX_STRATA_CACHE`)."""
    base = cache_root or os.environ.get("TT_STRATA_CACHE", os.environ.get("TENSIX_STRATA_CACHE"))
    if base is None:  # a user without a home folder can still name one of the above
        base = Path.home() / ".cache" / "tt-strata"
    return str(Path(base) / name)


def default_store_dir(name: str) -> str:
    """Default Strata store directory (override with `--store` / `--out-store` or `TENSIX_STRATA_STORE`)."""
    base = Path(os.environ.get("TT_STRATA_STORE", os.environ.get("TENSIX_STRATA_STORE", str(Path.cwd() / "strata-stores"))))
    return str(base / name)


def default_results_path(filename: str) -> str:
    """Default benchmark JSON output path (override with `--out-json` or `TENSIX_STRATA_RESULTS`)."""
    base = Path(os.environ.get("TT_STRATA_RESULTS", os.environ.get("TENSIX_STRATA_RESULTS", str(Path.cwd() / "results"))))
    return str(base / filename)
