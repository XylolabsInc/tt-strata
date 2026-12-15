#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Generic Tensix DRAM-budget Lagrangian MCKP per-expert codec allocator for Strata MoE models.

Allocates `(gu_codec, dn_codec)` in `{S1.5, S2_K, S3_K, BFP4_R}` under a caller-specified device
DRAM budget (`--dram-budget-gib` and `--backbone-gib`) using either calibrated per-expert Hessian
sensitivity (`--sensitivity-dir`) or a depth-weighted default sensitivity profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_NAME,
    CODEC_S15,
    CODEC_S2K,
    CODEC_S3K,
    TILE,
)

# Tensix tile storage sizes (bytes per 32x32 tile)
TENSIX_TILE_BYTES: Dict[int, int] = {
    CODEC_S15: 256,     # 2-bit packed ternary BFP2c tile
    CODEC_S2K: 256,     # 2-bit symmetric Strata tile
    CODEC_S3K: 384,     # 3-bit symmetric Strata tile (256 B lo2 + 128 B hi1)
    CODEC_BFP4_R: 576,  # Native Tensix BFP4_b tile (64 B shared exponents + 512 B nibbles)
}

# Empirical relative H-MSE calibration slopes per codec (used for global Lagrangian MCKP trade-off)
REL_ERR_GU: Dict[int, float] = {
    CODEC_S15: 0.0578,
    CODEC_S2K: 0.0320,
    CODEC_BFP4_R: 0.01135,
    CODEC_S3K: 0.00896,
}
REL_ERR_DN: Dict[int, float] = {
    CODEC_S15: 0.0680,
    CODEC_S2K: 0.0380,
    CODEC_BFP4_R: 0.01350,
    CODEC_S3K: 0.01050,
}


def expert_tensix_bytes(gc: int, dc: int, hidden_dim: int = 2048, inter_dim: int = 512) -> int:
    """Device DRAM footprint (bytes) of one routed expert with codecs (gc, dc) on Tensix."""
    gu_tiles = (hidden_dim // TILE) * (2 * inter_dim // TILE)
    dn_tiles = (inter_dim // TILE) * (hidden_dim // TILE)
    gu_scales = 0 if gc == CODEC_BFP4_R else (2 * inter_dim // TILE) * 2048
    dn_scales = 0 if dc == CODEC_BFP4_R else (hidden_dim // TILE) * 2048
    return gu_tiles * TENSIX_TILE_BYTES[gc] + gu_scales + dn_tiles * TENSIX_TILE_BYTES[dc] + dn_scales


def dram_budget_report(
    codec_hist: Dict[Tuple[int, int], int],
    n_layers: int,
    n_experts: int,
    hidden_dim: int,
    inter_dim: int,
    backbone_gib: float,
    dram_budget_gib: float,
) -> dict:
    """Summarize total device DRAM allocation for a planned expert codec histogram."""
    expert_bytes = sum(
        expert_tensix_bytes(gc, dc, hidden_dim, inter_dim) * count
        for (gc, dc), count in codec_hist.items()
    )
    sxd_bytes = n_layers * n_experts * inter_dim * 2
    expert_gib = expert_bytes / (1024 ** 3)
    sxd_gib = sxd_bytes / (1024 ** 3)
    total_gib = backbone_gib + expert_gib + sxd_gib
    return {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "hidden_dim": hidden_dim,
        "inter_dim": inter_dim,
        "backbone_gib": round(backbone_gib, 4),
        "experts_gib": round(expert_gib, 4),
        "sxd_gib": round(sxd_gib, 4),
        "total_gib": round(total_gib, 4),
        "budget_gib": round(dram_budget_gib, 4),
        "headroom_gib": round(dram_budget_gib - total_gib, 4),
        "fits_budget": total_gib <= dram_budget_gib + 1e-9,
    }


def solve_mckp_tensix(
    importance: np.ndarray,
    dram_budget_gib: float,
    candidates: List[Tuple[int, int]],
    *,
    importance_dn: np.ndarray | None = None,
    layer_uniform: bool = False,
    backbone_gib: float = 10.0,
    hidden_dim: int = 2048,
    inter_dim: int = 512,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Lagrangian MCKP + greedy slack top-up over [n_layers, n_experts] routed experts."""
    n_layers, n_exp = importance.shape
    imp_gu_2d = importance.astype(np.float64)
    imp_dn_2d = (importance_dn if importance_dn is not None else importance * 1.4).astype(np.float64)
    sxd_bytes = n_layers * n_exp * inter_dim * 2
    expert_budget = int((dram_budget_gib - backbone_gib) * (1024 ** 3)) - sxd_bytes
    if expert_budget <= 0:
        raise ValueError(f"DRAM budget {dram_budget_gib} GiB leaves no space after backbone {backbone_gib} GiB")

    if layer_uniform:
        imp_gu = imp_gu_2d.sum(axis=1)
        imp_dn = imp_dn_2d.sum(axis=1)
        unit_mult = n_exp
    else:
        imp_gu = imp_gu_2d.reshape(-1)
        imp_dn = imp_dn_2d.reshape(-1)
        unit_mult = 1
    n_units = len(imp_gu)

    cands = []
    for gc, dc in sorted(
        candidates,
        key=lambda p: (
            expert_tensix_bytes(p[0], p[1], hidden_dim, inter_dim),
            REL_ERR_GU[p[0]] + 1.4 * REL_ERR_DN[p[1]],
        ),
    ):
        b = expert_tensix_bytes(gc, dc, hidden_dim, inter_dim) * unit_mult
        cands.append((gc, dc, REL_ERR_GU[gc], REL_ERR_DN[dc], b))

    err_gu_arr = np.array([c[2] for c in cands], dtype=np.float64)
    err_dn_arr = np.array([c[3] for c in cands], dtype=np.float64)
    byt_arr = np.array([c[4] for c in cands], dtype=np.float64)
    dist = imp_gu[:, None] * err_gu_arr[None, :] + imp_dn[:, None] * err_dn_arr[None, :]

    def eval_lam(lam: float):
        cost = dist + lam * byt_arr[None, :]
        ch = np.argmin(cost, axis=1)
        return ch, int(byt_arr[ch].sum())

    ch_lo, b_lo = eval_lam(0.0)
    if b_lo <= expert_budget:
        choice = ch_lo
    else:
        lo, hi = 0.0, 1e12
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            _, bm = eval_lam(mid)
            if bm > expert_budget:
                lo = mid
            else:
                hi = mid
        choice, cur_b = eval_lam(hi)
        if cur_b > expert_budget:
            raise ValueError(
                f"Minimum candidate footprint ({cur_b / (1024 ** 3):.3f} GiB) exceeds available expert budget "
                f"({expert_budget / (1024 ** 3):.3f} GiB)"
            )
        while True:
            rem = expert_budget - cur_b
            best_g, best_i, best_nc = -1.0, -1, -1
            for i in range(n_units):
                c0 = choice[i]
                for nc in range(len(cands)):
                    db = int(byt_arr[nc] - byt_arr[c0])
                    if db <= 0 or db > rem:
                        continue
                    de = float(dist[i, c0] - dist[i, nc])
                    if de > 0:
                        g = de / db
                        if g > best_g:
                            best_g, best_i, best_nc = g, i, nc
            if best_i < 0:
                break
            cur_b += int(byt_arr[best_nc] - byt_arr[choice[best_i]])
            choice[best_i] = best_nc

    if layer_uniform:
        gc_map = np.repeat(np.array([cands[c][0] for c in choice], dtype=np.int32)[:, None], n_exp, axis=1)
        dc_map = np.repeat(np.array([cands[c][1] for c in choice], dtype=np.int32)[:, None], n_exp, axis=1)
    else:
        gc_map = np.array([cands[c][0] for c in choice], dtype=np.int32).reshape(n_layers, n_exp)
        dc_map = np.array([cands[c][1] for c in choice], dtype=np.int32).reshape(n_layers, n_exp)

    hist: Dict[Tuple[int, int], int] = {}
    for L in range(n_layers):
        for e in range(n_exp):
            k = (int(gc_map[L, e]), int(dc_map[L, e]))
            hist[k] = hist.get(k, 0) + 1
    rep = dram_budget_report(hist, n_layers, n_exp, hidden_dim, inter_dim, backbone_gib, dram_budget_gib)
    rep["codec_hist"] = {f"{CODEC_NAME[k[0]]}/{CODEC_NAME[k[1]]}": v for k, v in sorted(hist.items())}
    chosen_dist = float(np.sum(dist[np.arange(n_units), choice]))
    denom = float(np.sum(imp_gu) + np.sum(imp_dn))
    rep["weighted_err"] = round(chosen_dist / max(denom, 1e-12), 6)
    rep["layer_uniform"] = layer_uniform
    return gc_map, dc_map, rep


def load_sensitivity_dir(sens_dir: str, n_layers: int = 40, n_exp: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Load calibrated per-expert Hessian sensitivity from layer_XX_*.pt files."""
    import torch

    d = Path(sens_dir)
    imp_gu = np.zeros((n_layers, n_exp), dtype=np.float64)
    imp_dn = np.zeros((n_layers, n_exp), dtype=np.float64)
    for L in range(n_layers):
        cands = sorted(d.glob(f"layer_{L:02d}_*.pt"))
        if not cands:
            raise FileNotFoundError(f"Missing layer_{L:02d}_*.pt in {d}")
        s = torch.load(cands[0], map_location="cpu", weights_only=False)
        h = s["hmse"]
        oe = np.maximum(np.asarray(s["out_energy"], dtype=np.float64), 1e-6)
        w = np.sqrt(oe)
        imp_gu[L] = (np.asarray(h["gate"], dtype=np.float64) + np.asarray(h["up"], dtype=np.float64)) * w
        imp_dn[L] = np.asarray(h["down"], dtype=np.float64) * w * 1.4
    return np.maximum(imp_gu, 1e-9), np.maximum(imp_dn, 1e-9)


def default_layer_importance(n_layers: int = 40, n_exp: int = 256) -> np.ndarray:
    """Layer-depth sensitivity profile protecting early and final MoE layers."""
    imp = np.ones((n_layers, n_exp), dtype=np.float64)
    early_hi = max(1, n_layers // 10)
    early_lo = max(2, n_layers // 5)
    late_start = max(early_lo, n_layers - max(1, n_layers // 10))
    for L in range(n_layers):
        if L < early_hi:
            imp[L] *= 2.0
        elif L < early_lo or L >= late_start:
            imp[L] *= 1.4
    return imp


def family_candidates(family: str) -> List[Tuple[int, int]]:
    """Return candidate (gu_codec, dn_codec) pairs for a codec family preset."""
    if family == "hw_only":
        return [
            (CODEC_S15, CODEC_S15),
            (CODEC_S15, CODEC_BFP4_R),
            (CODEC_BFP4_R, CODEC_S15),
            (CODEC_BFP4_R, CODEC_BFP4_R),
        ]
    if family == "sfpu_s2_s3":
        return [
            (CODEC_S2K, CODEC_S2K),
            (CODEC_S2K, CODEC_S3K),
            (CODEC_S3K, CODEC_S2K),
            (CODEC_S3K, CODEC_S3K),
        ]
    if family == "all_strata":
        return [
            (CODEC_S15, CODEC_S15),
            (CODEC_S2K, CODEC_S2K),
            (CODEC_S2K, CODEC_S3K),
            (CODEC_S3K, CODEC_S3K),
            (CODEC_S3K, CODEC_BFP4_R),
            (CODEC_BFP4_R, CODEC_BFP4_R),
        ]
    raise ValueError(f"Unknown codec family: {family!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic Tensix DRAM-budget MCKP codec planner for Strata MoE models.")
    ap.add_argument("--dram-budget-gib", type=float, default=28.0, help="Target total device DRAM budget in GiB")
    ap.add_argument("--backbone-gib", type=float, default=10.0, help="Non-expert backbone + KV cache DRAM in GiB")
    ap.add_argument("--layers", type=int, default=40, help="Number of MoE layers")
    ap.add_argument("--experts", type=int, default=256, help="Number of routed experts per layer")
    ap.add_argument("--hidden-dim", type=int, default=2048, help="Model hidden dimension (multiple of 128)")
    ap.add_argument("--inter-dim", type=int, default=512, help="Per-expert intermediate dimension (multiple of 128)")
    ap.add_argument("--sensitivity-dir", default="", help="Optional directory of layer_XX_*.pt Hessian stats")
    ap.add_argument("--layer-uniform", action="store_true", help="Assign one homogeneous codec pair per layer")
    ap.add_argument(
        "--family",
        choices=["hw_only", "all_strata", "sfpu_s2_s3"],
        default="all_strata",
        help="Codec search space preset",
    )
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    cands = family_candidates(args.family)
    if args.sensitivity_dir:
        imp_gu, imp_dn = load_sensitivity_dir(args.sensitivity_dir, args.layers, args.experts)
    else:
        imp_gu = default_layer_importance(args.layers, args.experts)
        imp_dn = None
    gc_map, dc_map, rep = solve_mckp_tensix(
        imp_gu,
        args.dram_budget_gib,
        cands,
        importance_dn=imp_dn,
        layer_uniform=args.layer_uniform,
        backbone_gib=args.backbone_gib,
        hidden_dim=args.hidden_dim,
        inter_dim=args.inter_dim,
    )
    print(f"[MCKP {args.family} budget={args.dram_budget_gib} GiB] {json.dumps(rep, indent=2)}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"gu": gc_map.tolist(), "dn": dc_map.tolist(), "summary": rep}))
        print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
