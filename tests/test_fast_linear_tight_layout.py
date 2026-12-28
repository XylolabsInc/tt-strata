# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""STRATA_FL_TIGHT=1: blocks of two tiles where blocks of four would pad the bank shards.

The layout test needs no chip. The device test compares both layouts with the FP64 product on one chip:

  TENSIX_RUN_SILICON=1 pytest -s tests/test_fast_linear_tight_layout.py
"""

import os
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners import bh_tp4_ops as tp4


@pytest.mark.parametrize("n,normal,tight", [
    (7680, (8, 4, 8), (8, 2, 15)),  # 30 tiles per bank
    (5632, (8, 4, 6), (8, 2, 11)),  # 22
    (4096, (8, 4, 4), (8, 4, 4)),  # 16: four fits
    (7168, (8, 4, 7), (8, 4, 7)),  # 28: four fits
    (7424, (8, 4, 8), (8, 4, 8)),  # 29: two pads as well
    (1408, (8, 2, 3), (8, 2, 3)),  # 6
])
def test_layout(monkeypatch, n, normal, tight):
    fl = SimpleNamespace(dev_mod=SimpleNamespace(resolve_banks=lambda *a: 8))
    monkeypatch.setattr(tp4, "_get_fl", lambda: fl)
    monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
    monkeypatch.setenv("STRATA_FL_MODE", "all")
    monkeypatch.delenv("STRATA_FL_TIGHT", raising=False)
    assert tp4._fl_layout(None, n, 640, "bfp8") == normal
    monkeypatch.setenv("STRATA_FL_TIGHT", "1")
    assert tp4._fl_layout(None, n, 640, "bfp8") == tight


@pytest.mark.skipif(os.environ.get("TENSIX_RUN_SILICON", "0") != "1", reason="needs a chip or the simulator")
@pytest.mark.parametrize("n,k", [(7680, 1024), (5632, 640), (5632, 1792)])
def test_device_matches_the_wide_layout(monkeypatch, n, k):
    import ttnn

    monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
    monkeypatch.setenv("STRATA_FL_MODE", "all")
    g = torch.Generator().manual_seed(n + k)
    w = (torch.randn(n, k, generator=g) * 0.02).to(torch.bfloat16)
    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        weights = {}
        for tight in ("0", "1"):
            monkeypatch.setenv("STRATA_FL_TIGHT", tight)
            weights[tight] = tp4.replicated_matrix(dev, w, "bfp8", 1)
            assert isinstance(weights[tight], tp4._FLWeight) and weights[tight].packed["sbw"] == (2 if tight == "1" else 4)
        assert weights["1"].packed["bytes"] < weights["0"].packed["bytes"]
        for rows in (1, 64):
            x = torch.randn(1, 1, rows, k, generator=g).to(torch.bfloat16)
            exact = x.double().reshape(rows, k) @ w.double().T
            error = {}
            for tight, weight in weights.items():
                xd = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                     memory_config=ttnn.L1_MEMORY_CONFIG)
                y = tp4.local_linear(xd, weight, "hifi2", mc=ttnn.DRAM_MEMORY_CONFIG)
                got = ttnn.to_torch(y).double().reshape(-1, n)[:rows]
                error[tight] = float((got - exact).norm() / exact.norm())
                ttnn.deallocate(y)
                ttnn.deallocate(xd)
            print(f"[fl tight] n={n} k={k} rows={rows}: error against FP64 {error}", flush=True)
            assert error["0"] < 0.02 and error["1"] <= 1.05 * error["0"]
    finally:
        ttnn.close_device(dev)
