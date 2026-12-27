# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device/simulator verification for `bh_moe_scatter_mm.cpp` (`STRATA_MATMUL_SCATTER=1`).

Builds seeded random bucket workloads with NumPy, runs both the stock BRISC loop
(`STRATA_MATMUL_SCATTER=0`) and the matrix-engine scatter (`STRATA_MATMUL_SCATTER=1`),
and compares each against an exact FP64 sum rounded directly to BF16 (RNE).

Usage (simulator or single Blackhole chip):
  python3 tests/v2/test_scatter_mm_device.py
  python3 tests/v2/test_scatter_mm_device.py --host-only
  python3 tests/v2/test_scatter_mm_device.py --large
"""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from tt_strata.kernels import scatter_mm_layout as sml

TILE = 32

# Non-finite BF16 bit patterns injected into unused rows (r >= m) and unused buckets (b >= n_buckets).
POISON_BF16 = np.array([0x7FC0, 0xFFC0, 0x7F81, 0x7F80, 0xFF80], dtype=np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    """Exact conversion from raw BF16 uint16 bits to float64."""
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def f64_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Direct IEEE-754 float64 -> BF16 round-to-nearest, ties-to-even (no FP32 double rounding)."""
    arr = np.asarray(x, dtype=np.float64)
    bits = arr.view(np.uint64)
    sign = ((bits >> np.uint64(48)) & np.uint64(0x8000)).astype(np.uint16)
    exp64 = ((bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int32)
    mant52 = bits & np.uint64((1 << 52) - 1)

    out = np.zeros(arr.shape, dtype=np.uint16)

    # NaN / Inf
    is_special = exp64 == 0x7FF
    if np.any(is_special):
        is_nan = is_special & (mant52 != 0)
        is_inf = is_special & (mant52 == 0)
        out[is_inf] = sign[is_inf] | np.uint16(0x7F80)
        out[is_nan] = sign[is_nan] | np.uint16(0x7FC0)

    exp_bf = exp64 - 896  # 1023 - 127

    # Overflow to Inf
    is_ovf = (~is_special) & (exp_bf >= 255)
    if np.any(is_ovf):
        out[is_ovf] = sign[is_ovf] | np.uint16(0x7F80)

    # Normal BF16 range: 1 <= exp_bf <= 254
    is_norm = (~is_special) & (exp_bf >= 1) & (exp_bf <= 254)
    if np.any(is_norm):
        m52 = mant52[is_norm]
        m7 = (m52 >> np.uint64(45)) & np.uint64(0x7F)
        rb = (m52 >> np.uint64(44)) & np.uint64(1)
        sb = (m52 & np.uint64((1 << 44) - 1)) != 0
        inc = ((rb == 1) & (sb | ((m7 & np.uint64(1)) == 1))).astype(np.uint32)
        mag = ((exp_bf[is_norm].astype(np.uint32) << 7) | m7.astype(np.uint32)) + inc
        out[is_norm] = sign[is_norm] | mag.astype(np.uint16)

    # Subnormal BF16 range: -7 <= exp_bf <= 0 (normal FP64 numbers with implicit 1)
    is_sub = (~is_special) & (exp64 > 0) & (exp_bf <= 0) & (exp_bf >= -7)
    if np.any(is_sub):
        shift = (45 + (1 - exp_bf[is_sub])).astype(np.uint64)
        sig = np.uint64(1 << 52) | mant52[is_sub]
        q = sig >> shift
        rem_mask = (np.uint64(1) << shift) - np.uint64(1)
        rem = sig & rem_mask
        half = np.uint64(1) << (shift - np.uint64(1))
        inc = ((rem > half) | ((rem == half) & ((q & np.uint64(1)) == 1))).astype(np.uint32)
        mag = q.astype(np.uint32) + inc
        out[is_sub] = sign[is_sub] | mag.astype(np.uint16)

    # Underflow to signed zero (exp_bf < -7 or FP64 zero/subnormal)
    is_zero = (~is_special) & (~is_ovf) & (~is_norm) & (~is_sub)
    if np.any(is_zero):
        out[is_zero] = sign[is_zero]

    return out


def f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    """Round finite float32 array to BF16 uint16 (RNE)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def bf16_is_nonfinite(u16: np.ndarray) -> np.ndarray:
    return (u16 & np.uint16(0x7FFF)) >= np.uint16(0x7F80)


def bf16_to_ordered_i32(u16: np.ndarray) -> np.ndarray:
    """Monotonic signed integer order over finite BF16 values (+0 and -0 both map to 0)."""
    u = u16.astype(np.int32)
    return np.where((u & 0x8000) != 0, -(u & 0x7FFF), u)


@dataclass(frozen=True)
class ScatterCase:
    name: str
    H: int
    T: int
    n_buckets: int
    max_buckets: int
    seed: int
    sharded_8bank: bool = False
    mode: str = "random"  # "random", "m1_m32", "heavy_token", "poison_neg", "empty"
    run_old: bool = True


def build_case_data(case: ScatterCase) -> dict[str, np.ndarray]:
    """Generate seeded NumPy inputs + exact FP64 reference for one scatter test case."""
    rng = np.random.default_rng(case.seed)
    t_pad = ((max(case.T, 1) + TILE - 1) // TILE) * TILE
    H = case.H
    B = case.n_buckets
    MB = case.max_buckets
    assert 0 <= B <= MB

    hdr_u32 = np.zeros((1, 1, 1, 32), dtype=np.uint32)
    hdr_u32[0, 0, 0, 0] = B
    hdr_u32[0, 0, 0, 1] = case.T
    hdr_u32[0, 0, 0, 2] = B

    desc_u16 = np.zeros((MB, 64), dtype=np.uint16)
    desc_u16[:, 32:] = 0xFFFF
    bw_u16 = np.zeros((MB, 32), dtype=np.uint16)

    # Pre-fill ALL y_bkt with NaN/Inf poison so any touch of unused rows or unused buckets fails loudly.
    poison_idx = rng.integers(0, len(POISON_BF16), size=(MB * TILE, H))
    y_bkt_u16 = POISON_BF16[poison_idx].copy()

    # Keep track of active tokens to test untouched-row +0.0 guarantee.
    untouched_tokens = set()
    if case.mode == "poison_neg" and case.T >= 4:
        # Leave several tokens inside active tiles untouched (e.g. token 1, 17, 31, T-1).
        untouched_tokens = {t for t in (1, 17, 31, case.T - 1) if t < case.T}
    allowed_tokens = np.array([t for t in range(case.T) if t not in untouched_tokens], dtype=np.int32)

    for b in range(B):
        if case.mode == "m1_m32":
            m = 1 if (b % 2 == 0) else 32
        elif case.mode == "heavy_token":
            m = int(rng.integers(4, 33))
        elif case.mode == "poison_neg":
            m = 1 if b == 0 else (31 if b == 1 else int(rng.integers(1, 32)))
        else:
            m = int(rng.integers(1, 33))

        if case.mode == "heavy_token":
            # Force tokens 0 and T-1 into every bucket so L1 accumulation spans many groups.
            hot = [0, case.T - 1] if case.T > 1 else [0]
            if m <= len(hot):
                toks = np.array(hot[:m], dtype=np.uint16)
            else:
                extra = rng.integers(0, case.T, size=m - len(hot), dtype=np.uint16)
                toks = np.sort(np.concatenate([np.array(hot, dtype=np.uint16), extra]))
        else:
            toks = np.sort(rng.choice(allowed_tokens, size=m, replace=True)).astype(np.uint16)

        desc_u16[b, 0] = b % 64
        desc_u16[b, 1] = m
        desc_u16[b, 32 : 32 + m] = toks

        # Active routing weights in BF16 (positive and negative values to exercise sign & cancellation).
        if case.mode == "poison_neg":
            w_f32 = rng.uniform(0.05, 0.5, size=m).astype(np.float32)
            # Negative y_bkt rows stress (+0.0) * (-x) on untouched rows within the same tile.
            y_f32 = -rng.uniform(0.25, 4.0, size=(m, H)).astype(np.float32)
        else:
            w_f32 = rng.uniform(-0.5, 0.75, size=m).astype(np.float32)
            y_f32 = rng.normal(0.0, 1.5, size=(m, H)).astype(np.float32)

        bw_u16[b, :m] = f32_to_bf16_u16_rne(w_f32)
        y_bkt_u16[b * TILE : b * TILE + m, :] = f32_to_bf16_u16_rne(y_f32)
        # Unused rows r >= m remain NaN/Inf poison from initialization.

    # Reference FP64 sum over active rows only.
    ref_sum = np.zeros((t_pad, H), dtype=np.float64)
    max_term = np.zeros((t_pad, H), dtype=np.float64)
    touched = np.zeros(t_pad, dtype=bool)
    for b in range(B):
        m = int(desc_u16[b, 1])
        w_f64 = bf16_u16_to_f64(bw_u16[b, :m])
        y_f64 = bf16_u16_to_f64(y_bkt_u16[b * TILE : b * TILE + m, :])
        for r in range(m):
            tok = int(desc_u16[b, 32 + r])
            if tok >= case.T:
                continue
            touched[tok] = True
            term = w_f64[r] * y_f64[r]
            ref_sum[tok] += term
            max_term[tok] = np.maximum(max_term[tok], np.abs(term))

    ref_u16 = f64_to_bf16_u16(ref_sum)
    ref_u16[~touched] = np.uint16(0x0000)
    non_cancelled = (max_term == 0.0) | (np.abs(ref_sum) >= (max_term / 256.0))

    return {
        "hdr_u32": hdr_u32,
        "desc_u16": desc_u16.reshape(1, 1, MB, 64),
        "bw_u16": bw_u16.reshape(1, 1, MB, 32),
        "y_bkt_u16": y_bkt_u16.reshape(1, 1, MB * TILE, H),
        "ref_sum": ref_sum,
        "max_term": max_term,
        "ref_u16": ref_u16,
        "touched": touched,
        "non_cancelled": non_cancelled,
        "t_pad": t_pad,
    }


def evaluate_output(actual_u16: np.ndarray, ref: dict[str, np.ndarray]) -> dict[str, int]:
    """Compare raw BF16 uint16 output against exact FP64->BF16 reference."""
    ref_u16 = ref["ref_u16"]
    touched = ref["touched"]
    non_cancelled = ref["non_cancelled"]
    assert actual_u16.shape == ref_u16.shape

    nonfinite = int(np.count_nonzero(bf16_is_nonfinite(actual_u16)))
    untouched_bad = int(np.count_nonzero(actual_u16[~touched] != np.uint16(0x0000)))
    n_differ = int(np.count_nonzero(actual_u16 != ref_u16))

    if nonfinite > 0:
        return {
            "max_ulp_all": 999_999,
            "max_ulp_non_cancelled": 999_999,
            "max_err_of_largest_term": 999_999.0,
            "n_differ": n_differ,
            "nonfinite": nonfinite,
            "untouched_bad": untouched_bad,
        }

    ulp = np.abs(bf16_to_ordered_i32(actual_u16) - bf16_to_ordered_i32(ref_u16))
    max_all = int(ulp.max()) if ulp.size else 0
    max_nc = int(ulp[non_cancelled].max()) if np.any(non_cancelled) else 0
    # The inputs are rounded to BF16 already, so a sum is known only to about one unit of its largest term.
    size = np.maximum(ref["max_term"], np.abs(ref["ref_sum"]))
    unit = np.exp2(np.floor(np.log2(np.where(size > 0, size, 1.0))) - 7)
    err = np.abs(bf16_u16_to_f64(actual_u16) - ref["ref_sum"]) / unit
    return {
        "max_ulp_all": max_all,
        "max_ulp_non_cancelled": max_nc,
        "max_err_of_largest_term": float(err.max()) if err.size else 0.0,
        "n_differ": n_differ,
        "nonfinite": nonfinite,
        "untouched_bad": untouched_bad,
    }


def default_cases(*, include_large: bool = False) -> list[ScatterCase]:
    cases = [
        # Empty buckets (B = 0) with NaN/Inf in unused bucket slots -> all +0.0
        ScatterCase("h4096_t512_b0", H=4096, T=512, n_buckets=0, max_buckets=16, seed=101, mode="empty"),
        ScatterCase("h6144_t33_b0", H=6144, T=33, n_buckets=0, max_buckets=8, seed=102, mode="empty"),
        # Single & two buckets with explicit m=1 and m=32 + NaN/Inf in unused rows & buckets
        ScatterCase("h4096_t512_b1_m1", H=4096, T=512, n_buckets=1, max_buckets=8, seed=103, mode="m1_m32"),
        ScatterCase("h4096_t512_b2_m1_m32", H=4096, T=512, n_buckets=2, max_buckets=8, seed=104, mode="m1_m32"),
        ScatterCase("h6144_t511_b2_m1_m32", H=6144, T=511, n_buckets=2, max_buckets=8, seed=105, mode="m1_m32"),
        # T = 33 (non-multiple of 32, rt_cnt = 2) with negative values + untouched rows + poison
        ScatterCase("h4096_t33_b16_poison_neg", H=4096, T=33, n_buckets=16, max_buckets=32, seed=106, mode="poison_neg"),
        ScatterCase("h6144_t33_b16_poison_neg", H=6144, T=33, n_buckets=16, max_buckets=32, seed=107, mode="poison_neg"),
        # Same token in many buckets (96 buckets -> 3 L1-acc groups of 32)
        ScatterCase("h4096_t511_b96_heavy_tok", H=4096, T=511, n_buckets=96, max_buckets=128, seed=108, mode="heavy_token"),
        # Full 400-bucket prefill cases at H=4096 and H=6144 (interleaved across 8 DRAM banks)
        ScatterCase("h4096_t512_b400_dram", H=4096, T=512, n_buckets=400, max_buckets=448, seed=109, mode="random"),
        ScatterCase("h6144_t512_b400_dram", H=6144, T=512, n_buckets=400, max_buckets=448, seed=110, mode="random"),
        # Explicit 8-bank WIDTH_SHARDED DRAM layout for both H=4096 and H=6144
        ScatterCase("h4096_t511_b64_8bank_sharded", H=4096, T=511, n_buckets=64, max_buckets=96, seed=111, sharded_8bank=True, mode="heavy_token"),
        ScatterCase("h6144_t512_b64_8bank_sharded", H=6144, T=512, n_buckets=64, max_buckets=96, seed=112, sharded_8bank=True, mode="m1_m32"),
    ]
    if include_large:
        # Exercises the expanded T=2048 / max_buckets=1024 limits (new path only).
        cases.append(
            ScatterCase(
                "h4096_t2048_b1024_new_only",
                H=4096, T=2048, n_buckets=1024, max_buckets=1024, seed=113, mode="random", run_old=False,
            )
        )
    return cases


@contextmanager
def _scatter_switch(value: str):
    prev = os.environ.get("STRATA_MATMUL_SCATTER")
    os.environ["STRATA_MATMUL_SCATTER"] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("STRATA_MATMUL_SCATTER", None)
        else:
            os.environ["STRATA_MATMUL_SCATTER"] = prev


def _upload_bf16(dev, u16: np.ndarray, *, tiled: bool, memory_config):
    import torch
    import ttnn

    t = torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16)
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=memory_config,
    )


def _download_bf16_u16(tensor, t_pad: int, H: int) -> np.ndarray:
    import torch
    import ttnn

    return (
        ttnn.to_torch(tensor)
        .reshape(t_pad, H)
        .contiguous()
        .view(torch.int16)
        .numpy()
        .view(np.uint16)
        .copy()
    )


def run_device_case(dev, case: ScatterCase, repeats: int = 0) -> dict:
    import time

    import torch
    import ttnn

    from tt_strata.kernels import strata_moe_prefill as pre

    data = build_case_data(case)
    t_pad = int(data["t_pad"])

    if case.sharded_8bank:
        dram_g = dev.dram_grid_size()
        n_banks = int(dram_g.x * dram_g.y)
        if n_banks != 8:
            raise RuntimeError(f"{case.name}: expected 8 DRAM banks, device has {n_banks}")
        bank_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
        shard_spec = ttnn.ShardSpec(
            bank_grid,
            (case.max_buckets * TILE, case.H // 8),
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        yb_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard_spec)
    else:
        yb_mc = ttnn.DRAM_MEMORY_CONFIG

    hdr = ttnn.from_torch(
        torch.from_numpy(data["hdr_u32"].view(np.int32).copy()),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    desc = ttnn.from_torch(
        torch.from_numpy(data["desc_u16"].astype(np.int32)),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    bw = _upload_bf16(dev, data["bw_u16"], tiled=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y_bkt = _upload_bf16(dev, data["y_bkt_u16"], tiled=True, memory_config=yb_mc)

    old_stats = None
    new_stats = None
    old_vs_new_diff = None
    try:
        old_u16 = None
        if case.run_old:
            with _scatter_switch("0"):
                y_old = pre._scatter_add_buckets(
                    y_bkt, hdr, desc, bw, T=case.T, t_pad=t_pad, H=case.H, max_buckets=case.max_buckets
                )
            ttnn.synchronize_device(dev)
            old_u16 = _download_bf16_u16(y_old, t_pad, case.H)
            ttnn.deallocate(y_old)
            old_stats = evaluate_output(old_u16, data)

        with _scatter_switch("1"):
            y_new = pre._scatter_add_buckets(
                y_bkt, hdr, desc, bw, T=case.T, t_pad=t_pad, H=case.H, max_buckets=case.max_buckets
            )
        ttnn.synchronize_device(dev)
        new_u16 = _download_bf16_u16(y_new, t_pad, case.H)
        ttnn.deallocate(y_new)
        new_stats = evaluate_output(new_u16, data)

        for value in ("0", "1") if repeats and case.run_old else ("1",) if repeats else ():
            with _scatter_switch(value):
                start = time.perf_counter()
                for _ in range(repeats):
                    out = pre._scatter_add_buckets(
                        y_bkt, hdr, desc, bw, T=case.T, t_pad=t_pad, H=case.H, max_buckets=case.max_buckets
                    )
                    ttnn.deallocate(out)
                ttnn.synchronize_device(dev)
            print(f"{case.name}: STRATA_MATMUL_SCATTER={value} {(time.perf_counter() - start) * 1e3 / repeats:.3f} ms a call")

        if old_u16 is not None:
            old_vs_new_diff = int(np.count_nonzero(old_u16 != new_u16))
    finally:
        for tensor in (y_bkt, bw, desc, hdr):
            ttnn.deallocate(tensor)

    passed = (
        new_stats["nonfinite"] == 0
        and new_stats["untouched_bad"] == 0
        and new_stats["max_err_of_largest_term"] <= 1.0
    )
    return {
        "case": case.name,
        "H": case.H,
        "T": case.T,
        "B": case.n_buckets,
        "max_buckets": case.max_buckets,
        "sharded_8bank": case.sharded_8bank,
        "old": old_stats,
        "new": new_stats,
        "old_vs_new_diff": old_vs_new_diff,
        "passed": passed,
    }


def run_host_self_check() -> None:
    """Host-only check of layout planner, L1 CB budgets, and FP64/BF16 RNE reference helpers."""
    for ht in (128, 192):
        for rt_cnt in (2, 16, 64):
            plan = sml.plan_scatter_mm_work(ht, rt_cnt, 11, 10)
            assert plan.max_tiles_per_core - plan.min_tiles_per_core <= 1
    assert sml.cb_budget(512, 768)["within_budget"]
    assert sml.cb_budget(2048, 1024)["within_budget"]

    # Check direct FP64 -> BF16 RNE tie-breaking (exact midpoint between 1.0 and 1.0 + 2^-7).
    mid_even = np.array([1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8], dtype=np.float64)
    got = f64_to_bf16_u16(mid_even)
    assert got.tolist() == [0x3F80, 0x3F82], f"RNE ties-to-even failed: {got.tolist()}"

    # Check synthetic case generator + evaluator on a small case.
    c = ScatterCase("host_smoke", H=256, T=33, n_buckets=4, max_buckets=8, seed=7, mode="poison_neg")
    d = build_case_data(c)
    stats = evaluate_output(d["ref_u16"], d)
    assert stats == {
        "max_ulp_all": 0,
        "max_ulp_non_cancelled": 0,
        "max_err_of_largest_term": stats["max_err_of_largest_term"],
        "n_differ": 0,
        "nonfinite": 0,
        "untouched_bad": 0,
    }
    print("Host-only layout and reference self-check passed.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify bh_moe_scatter_mm against old path and FP64.")
    parser.add_argument("--host-only", action="store_true", help="Run host-only layout/reference checks without ttnn.")
    parser.add_argument("--large", action="store_true", help="Also run T=2048, B=1024 (new path vs FP64).")
    parser.add_argument("--time", type=int, default=0, metavar="N", help="Also time N calls per case and path (chips only).")
    parser.add_argument("--case", action="append", default=[], help="Filter to specific case name(s).")
    args = parser.parse_args()

    if args.host_only:
        run_host_self_check()
        return 0

    import ttnn

    cases = default_cases(include_large=args.large)
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c.name in wanted]
        if not cases:
            raise ValueError(f"No matching cases for {sorted(wanted)}")

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    dev.enable_program_cache()
    failures = []
    try:
        g = dev.compute_with_storage_grid_size()
        dg = dev.dram_grid_size()
        print(f"Device grid: {g.x}x{g.y} workers, {dg.x}x{dg.y} DRAM banks", flush=True)
        for case in cases:
            res = run_device_case(dev, case, args.time)
            old_s = res["old"]
            new_s = res["new"]
            old_txt = (
                f"old(ulp_nc={old_s['max_ulp_non_cancelled']}, ulp_all={old_s['max_ulp_all']}, "
                f"err={old_s['max_err_of_largest_term']:.3f}, diff={old_s['n_differ']}, bad0={old_s['untouched_bad']}, nf={old_s['nonfinite']})"
                if old_s is not None
                else "old(skipped)"
            )
            new_txt = (
                f"new(ulp_nc={new_s['max_ulp_non_cancelled']}, ulp_all={new_s['max_ulp_all']}, "
                f"err={new_s['max_err_of_largest_term']:.3f}, diff={new_s['n_differ']}, bad0={new_s['untouched_bad']}, nf={new_s['nonfinite']})"
            )
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {res['case']} (H={res['H']}, T={res['T']}, B={res['B']}/{res['max_buckets']}, "
                f"8bank_sharded={res['sharded_8bank']}): {old_txt} | {new_txt} | "
                f"old_vs_new_diff={res['old_vs_new_diff']}",
                flush=True,
            )
            if not res["passed"]:
                failures.append(res["case"])
    finally:
        ttnn.close_device(dev)

    if failures:
        raise SystemExit(f"FAILED cases: {', '.join(failures)}")
    print(f"All {len(cases)} scatter_mm device cases passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
