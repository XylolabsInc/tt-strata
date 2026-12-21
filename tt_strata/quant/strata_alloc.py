# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Byte-budget codec allocation for Strata MoE experts from measured per-expert errors.

Each expert has a small menu of options (for NemoChonk: the (gate/up, down) codec pairs over {S2_K, S3_K}) with
an exact device byte cost and a measured error (the routed-output error of that expert on held-out calibration
tokens, divided by the layer's routed-output energy, so layers are comparable). The plan minimizes the summed
error with the total bytes at most the budget:

1. Lagrangian relaxation: for a price lam every expert takes argmin(err + lam * cost); bisection on lam finds
   the cheapest price whose plan fits.
2. Greedy repair: with the bytes left under the budget, apply the upgrades with the best error drop per extra
   byte that still fit, until none fits.

The result is within one item's error of the integer optimum for this separable objective.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, TILE

# Bytes per 32x32 tile including the compact G=64 bf16 scales (16 groups x 2 B per tile).
TILE_BYTES = {CODEC_S2K: 256 + 32, CODEC_S3K: 384 + 32}


def matrix_bytes(rows: int, cols: int, code: int) -> int:
    return (rows // TILE) * (cols // TILE) * TILE_BYTES[code]


def solve_budget_plan(costs: np.ndarray, errs: np.ndarray, budget: float, iters: int = 100) -> Tuple[np.ndarray, dict]:
    """costs, errs: [N, K]. Returns (choice [N] in 0..K-1, info)."""
    costs = np.asarray(costs, dtype=np.float64)
    errs = np.asarray(errs, dtype=np.float64)
    n, k = costs.shape
    rows = np.arange(n)

    def pick(lam: float) -> np.ndarray:
        return np.argmin(errs + lam * costs, axis=1)

    lo, hi = 0.0, 1.0
    min_cost = costs.min(axis=1).sum()
    if min_cost > budget:
        raise ValueError(f"budget {budget:.0f} below the cheapest plan {min_cost:.0f}")
    while costs[rows, pick(hi)].sum() > budget:
        hi *= 4.0
    if costs[rows, pick(lo)].sum() <= budget:
        hi = lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if costs[rows, pick(mid)].sum() > budget:
            lo = mid
        else:
            hi = mid
    choice = pick(hi)
    spent = costs[rows, choice].sum()

    # Greedy repair with the leftover bytes.
    improved = True
    while improved:
        improved = False
        left = budget - spent
        d_cost = costs - costs[rows, choice][:, None]
        d_err = errs[rows, choice][:, None] - errs
        ok = (d_cost > 0) & (d_cost <= left) & (d_err > 0)
        if not ok.any():
            break
        ratio = np.where(ok, d_err / np.where(d_cost > 0, d_cost, 1.0), -np.inf)
        flat = int(np.argmax(ratio))
        i, j = divmod(flat, k)
        choice[i] = j
        spent += d_cost[i, j]
        improved = True
    info = {
        "bytes": float(spent),
        "budget": float(budget),
        "err": float(errs[rows, choice].sum()),
        "lambda": float(hi),
        "counts": np.bincount(choice, minlength=k).tolist(),
    }
    return choice, info
