# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Width-sharded (`TP4_I`) Strata v1.2 MoE layout, planning, transcoding, and device upload.

Under `TP4_I`, every chip `r` in a `1 x chips` mesh holds ALL `E` experts (zero `CODEC_SKIP`),
each sliced along the intermediate width `I` to `I_loc = I_full // chips` (requiring `I_loc % 128 == 0`
for exact FWHT-128 invariance). Because activations (`swiglu` / `clamped_relu2`) are elementwise and
FWHT-128 operates independently on each 128-element block, every chip runs the exact same `k` active
experts (`1.00x` load balance, zero EP4 straggler wait) and one `reduce_sum_mesh` sums the `chips`
partial `[1, 1, 1, H]` outputs.

Host-importable without `ttnn`: `import ttnn` is kept inside device upload functions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tt_strata.kernels import weight_sums
from tt_strata.format.mckp_metadata import MAX_PREFILL_BUCKETS, MAX_PREFILL_TOKENS, mckp_bucket_capacity
from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S2K,
    CODEC_S3K,
    CODEC_S15,
    CODEC_S15_5TRIT,
    FWHT_BLOCK,
    GROUP_G,
    TILE,
    bfp4_tiles_bytes,
    fwht128,
    pack_bfp2c_tiles,
    pack_s15_5trit_tiles,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
)

CODEC_SKIP = 255
U32_TILE = 4096
BFP4_TB = 576
BFP2_DB = 256
S15_5TRIT_DB = 208

BLACKHOLE_GRID_CORES = 110
BLACKHOLE_WORKER_L1_BYTES = 1_530_976
MAX_PREFILL_EXPERTS = 576
DN_SCALE_STG_BYTES = 6144


def align64(n: int) -> int:
    return (n + 63) & ~63


def align_wrow(n: int) -> int:
    """Align bank row width so 4-chip FDMeshCommandQueue always has <= 32 KiB sharded pages."""
    if n <= 16384:
        return align64(n)
    return ((n + 1023) // 1024) * 1024


def default_gu_ps(width_for_pairs: int, banks: int) -> int:
    pairs = width_for_pairs // TILE
    max_bp = (pairs + banks - 1) // banks
    if max_bp <= 3:
        return 1
    if max_bp == 8:
        return 4
    return (max_bp + 2) // 3


def default_dn_kw(I: int) -> int:
    it = I // TILE
    for kw in (8, 10, 6, 4):
        if it % kw == 0 and (it // kw) % 2 == 0:
            return kw
    raise ValueError(f"Cannot pick even-NCH KW for I={I} (IT={it})")


def dn_bank_cols(H: int, banks: int) -> list[tuple[int, int]]:
    nt = H // TILE
    q, r = divmod(nt, banks)
    out: list[tuple[int, int]] = []
    c0 = 0
    for b in range(banks):
        nc = q + (1 if b < r else 0)
        out.append((c0, nc))
        c0 += nc
    return out


def dn_core_slices(bank_cols: list[tuple[int, int]], cpb: int) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for b, (gc0, bnc) in enumerate(bank_cols):
        q, r = divmod(bnc, cpb)
        off = 0
        for j in range(cpb):
            nc = q + (1 if j < r else 0)
            out.append((b, off, nc, gc0 + off))
            off += nc
    return out


def dn_layout_width(cpb: int, bank_cols: list[tuple[int, int]]) -> int:
    if cpb < 1:
        raise ValueError("Down projection needs at least one worker per bank")
    return min(cpb, max(width for _, width in bank_cols))


def optimal_tp4i_gu_exp_cpb(
    k: int,
    banks: int,
    gu_ps: int,
    grid_cores: int = BLACKHOLE_GRID_CORES,
) -> int:
    """Smallest `exp_cpb` achieving minimum wave count `ceil(k / exp_cpb)` on `grid_cores`."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    max_exp_cpb = max(1, grid_cores // (banks * gu_ps))
    min_waves = (k + max_exp_cpb - 1) // max_exp_cpb
    return max(1, (k + min_waves - 1) // min_waves)


GU_ROW_SPLIT_MAX_WORKERS = 128
GU_ROW_SPLIT_MAX_TASKS = 32
GU_ROW_SPLIT_MAX_HELPERS = 16
GU_ROW_SPLIT_EXTRA_L1_BYTES = 47_104  # cb_mail(12 KiB) + cb_part(8 KiB) + cb_hpart(24 KiB) + cb_wscr(+2 KiB)


def gu_row_split_enabled() -> bool:
    """Return True when STRATA_GU_ROW_SPLIT=1 is set in the environment."""
    val = os.environ.get("STRATA_GU_ROW_SPLIT", "0").strip()
    if val not in ("0", "1"):
        raise ValueError(f"STRATA_GU_ROW_SPLIT must be 0 or 1, got {val!r}")
    return val == "1"


def gu_row_split_codec_weight(codec: int, pc: int = 1) -> int:
    """Per-q-step (16 K-tiles) compute cost weight matching strata_moe_gu.cpp."""
    if codec == CODEC_S3K:
        return 11 * pc
    if codec in (CODEC_S2K, CODEC_S15_5TRIT):
        return 8 * pc
    if codec in (CODEC_BFP4_R, CODEC_S15):
        return 2 * pc
    return 8 * pc


def gu_row_split_eligible(
    H: int,
    I_slice: int,
    k: int,
    banks: int,
    gu_ps: int,
    act_mode: str = "swiglu",
    *,
    grid_cores: int = BLACKHOLE_GRID_CORES,
    group_size: int = GROUP_G,
) -> bool:
    """Check whether gate/up K-row splitting fits the grid, task table, and L1 budget."""
    if act_mode not in ("swiglu", "clamped_relu2"):
        return False
    if H % (16 * TILE) != 0 or I_slice % TILE != 0:
        return False
    kt = H // TILE
    it = I_slice // TILE
    gt = group_size // TILE
    if gt not in (2, 4) or kt < 32 or kt > 256 or kt % gt != 0:
        return False
    if act_mode == "clamped_relu2" and (it % 2) != 0:
        return False
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    if pairs < banks or k < 1 or k > 16 or banks < 1 or gu_ps < 1:
        return False
    max_bp = (pairs + banks - 1) // banks
    if (max_bp + gu_ps - 1) // gu_ps > 3:
        return False
    n_workers = min(int(grid_cores), GU_ROW_SPLIT_MAX_WORKERS)
    if n_workers < banks * gu_ps:
        return False
    # Guarantee every worker stays well below GU_ROW_SPLIT_MAX_TASKS even on mixed codecs.
    if k * pairs > 6 * n_workers:
        return False
    # Verify L1 budget with mode-3 (32-page cb_wu) leaves at least 256 KiB free.
    np_cnt = ((kt // gt) + 31) // 32
    if np_cnt > 4:
        return False
    kw, nc = 8, 6
    w4_pages = 2 * kw * nc
    w2_pages = 2 * kw * nc
    stock_cb_bytes = (
        2 * kt * 2048
        + 2 * w4_pages * BFP4_TB
        + 2 * w2_pages * 320
        + 6 * U32_TILE
        + 32 * 1088
        + np_cnt * nc * 2048
        + 4 * nc * 4096
        + (1 + 1 + 14 + 14 + 12) * 2048
    )
    return (stock_cb_bytes + GU_ROW_SPLIT_EXTRA_L1_BYTES) <= (BLACKHOLE_WORKER_L1_BYTES - 256 * 1024)


def simulate_gu_row_split_schedule(
    H: int,
    I_slice: int,
    expert_ids: Sequence[int],
    expert_codecs: Sequence[int],
    *,
    banks: int = 8,
    gu_ps: int | None = None,
    act_mode: str = "swiglu",
    n_workers: int = BLACKHOLE_GRID_CORES,
) -> dict[str, Any]:
    """Exact host mirror of `smoe::plan_row_split` in `strata_moe_gu.cpp`.

    Returns per-worker task lists and summary metrics (active workers, longest/shortest
    worker tiles, split counts, cross-bank workers, and total partial bytes).
    """
    kt = H // TILE
    it = I_slice // TILE
    assert kt % 16 == 0, f"KT={kt} must be a multiple of 16"
    n_full16 = kt // 16
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    gu_ps_use = default_gu_ps(pairs * TILE, banks) if gu_ps is None else int(gu_ps)
    q_p, r_p = divmod(pairs, banks)
    k = len(expert_ids)
    assert len(expert_codecs) == k

    items: list[dict[str, int]] = []
    for b in range(banks):
        for s in range(k):
            e = int(expert_ids[s])
            if e == 0xFFFF:
                continue
            c = int(expert_codecs[s])
            if c == CODEC_SKIP:
                continue
            rank = (b + banks - (e % banks)) % banks
            b_pairs = q_p + (1 if rank < r_p else 0)
            b_p0 = rank * q_p + min(rank, r_p)
            if c in (CODEC_S2K, CODEC_S3K):
                for lp in range(b_pairs):
                    items.append(
                        {
                            "bank": b,
                            "slot": s,
                            "codec": c,
                            "b_pairs": b_pairs,
                            "local_p0": lp,
                            "pc": 1,
                            "out_p0": b_p0 + lp,
                            "u": gu_row_split_codec_weight(c, 1),
                        }
                    )
            else:
                sub_q, sub_r = divmod(b_pairs, gu_ps_use)
                for ps in range(gu_ps_use):
                    pc = sub_q + (1 if ps < sub_r else 0)
                    lp = ps * sub_q + min(ps, sub_r)
                    if pc == 0:
                        continue
                    items.append(
                        {
                            "bank": b,
                            "slot": s,
                            "codec": c,
                            "b_pairs": b_pairs,
                            "local_p0": lp,
                            "pc": pc,
                            "out_p0": b_p0 + lp,
                            "u": gu_row_split_codec_weight(c, pc),
                        }
                    )

    worker_tasks: list[list[dict[str, int]]] = [[] for _ in range(n_workers)]
    total_q = len(items) * n_full16
    if total_q == 0:
        return {
            "n_workers": n_workers,
            "active_workers": 0,
            "cap": 0,
            "total_q": 0,
            "max_worker_tiles": 0,
            "min_active_worker_tiles": 0,
            "max_worker_cost": 0,
            "split_items": 0,
            "total_helpers": 0,
            "partial_bytes": 0,
            "cross_bank_workers": 0,
            "worker_tasks": worker_tasks,
        }

    min_u = min(it_d["u"] for it_d in items)
    max_u = max(it_d["u"] for it_d in items)
    total_cost = sum(n_full16 * it_d["u"] for it_d in items)

    if min_u == max_u:
        base_q, rem_q = divmod(total_q, n_workers)
        cap = (base_q + (1 if rem_q > 0 else 0)) * min_u
        w = 0
        rem = base_q + (1 if 0 < rem_q else 0)
        for it_d in items:
            q = 0
            cur_owner = -1
            cur_owner_task_idx = -1
            cur_hidx = 0
            while q < n_full16:
                if rem == 0:
                    w += 1
                    rem = base_q + (1 if w < rem_q else 0)
                take = min(rem, n_full16 - q)
                q0, q1 = q, q + take
                if q0 == 0 and q1 == n_full16:
                    role = 0  # SOLO
                    owner_w = w
                    hidx = 0
                elif q0 == 0:
                    role = 1  # OWNER
                    owner_w = w
                    hidx = 0
                    cur_owner = w
                    cur_owner_task_idx = len(worker_tasks[w])
                    cur_hidx = 0
                else:
                    role = 2  # HELPER
                    owner_w = cur_owner
                    hidx = cur_hidx
                    cur_hidx += 1
                    worker_tasks[cur_owner][cur_owner_task_idx]["n_helpers"] += 1
                worker_tasks[w].append(
                    {
                        **it_d,
                        "q0": q0,
                        "q1": q1,
                        "role": role,
                        "owner_w": owner_w,
                        "helper_idx": hidx,
                        "n_helpers": 0,
                    }
                )
                rem -= take
                q += take
    else:
        lo = max((total_cost + n_workers - 1) // n_workers, max_u)
        hi = lo + max_u

        def _feasible(cand: int) -> bool:
            w_c = 0
            rem_c = cand
            for it_d in items:
                u = it_d["u"]
                q = 0
                while q < n_full16:
                    take = rem_c // u
                    if take == 0:
                        w_c += 1
                        if w_c >= n_workers:
                            return False
                        rem_c = cand
                        take = rem_c // u
                    if take > n_full16 - q:
                        take = n_full16 - q
                    rem_c -= take * u
                    q += take
            return w_c < n_workers

        while lo < hi:
            mid = (lo + hi) // 2
            if _feasible(mid):
                hi = mid
            else:
                lo = mid + 1
        cap = lo

        w = 0
        rem = cap
        for it_d in items:
            u = it_d["u"]
            q = 0
            cur_owner = -1
            cur_owner_task_idx = -1
            cur_hidx = 0
            while q < n_full16:
                take = rem // u
                if take == 0:
                    w += 1
                    rem = cap
                    take = rem // u
                if take > n_full16 - q:
                    take = n_full16 - q
                q0, q1 = q, q + take
                if q0 == 0 and q1 == n_full16:
                    role = 0  # SOLO
                    owner_w = w
                    hidx = 0
                elif q0 == 0:
                    role = 1  # OWNER
                    owner_w = w
                    hidx = 0
                    cur_owner = w
                    cur_owner_task_idx = len(worker_tasks[w])
                    cur_hidx = 0
                else:
                    role = 2  # HELPER
                    owner_w = cur_owner
                    hidx = cur_hidx
                    cur_hidx += 1
                    worker_tasks[cur_owner][cur_owner_task_idx]["n_helpers"] += 1
                worker_tasks[w].append(
                    {
                        **it_d,
                        "q0": q0,
                        "q1": q1,
                        "role": role,
                        "owner_w": owner_w,
                        "helper_idx": hidx,
                        "n_helpers": 0,
                    }
                )
                rem -= take * u
                q += take

    worker_tiles = [sum((t["q1"] - t["q0"]) * 16 * 2 * t["pc"] for t in ts) for ts in worker_tasks]
    worker_costs = [sum((t["q1"] - t["q0"]) * t["u"] for t in ts) for ts in worker_tasks]
    active_tiles = [x for x in worker_tiles if x > 0]
    split_items = sum(1 for ts in worker_tasks for t in ts if t["role"] == 1)
    total_helpers = sum(1 for ts in worker_tasks for t in ts if t["role"] == 2)
    partial_bytes = sum(t["pc"] * 2 * 128 for ts in worker_tasks for t in ts if t["role"] == 2)
    cross_bank_workers = sum(1 for ts in worker_tasks if len({t["bank"] for t in ts}) > 1)
    return {
        "n_workers": n_workers,
        "active_workers": len(active_tiles),
        "cap": cap,
        "total_q": total_q,
        "max_worker_tiles": max(worker_tiles) if worker_tiles else 0,
        "min_active_worker_tiles": min(active_tiles) if active_tiles else 0,
        "max_worker_cost": max(worker_costs) if worker_costs else 0,
        "split_items": split_items,
        "total_helpers": total_helpers,
        "partial_bytes": partial_bytes,
        "cross_bank_workers": cross_bank_workers,
        "worker_tasks": worker_tasks,
    }


def bank_blob_lengths(
    k_tiles: int,
    bnc: int,
    codec: int,
    gt: int = 2,
) -> tuple[int, int, int]:
    """Exact unaligned byte lengths `(wbytes, sbytes, hbytes)` for one bank slice of one expert."""
    if codec == CODEC_BFP4_R:
        return k_tiles * bnc * BFP4_TB, 0, 0
    if k_tiles % gt != 0:
        raise ValueError(f"k_tiles={k_tiles} not divisible by gt={gt}")
    g_cnt = k_tiles // gt
    sbytes = bnc * g_cnt * 64
    if codec == CODEC_S15:
        return k_tiles * bnc * BFP2_DB, sbytes, 0
    if codec == CODEC_S15_5TRIT:
        return k_tiles * bnc * S15_5TRIT_DB, sbytes, 0
    if codec not in (CODEC_S2K, CODEC_S3K):
        raise ValueError(f"Unsupported codec={codec}")
    if k_tiles % 4 != 0:
        raise ValueError(f"Strata S2_K/S3_K requires k_tiles % 4 == 0, got {k_tiles}")
    n_full16 = k_tiles // 16
    rem16 = k_tiles % 16
    if rem16 not in (0, 4, 8):
        raise ValueError(f"Unsupported REM16={rem16} for k_tiles={k_tiles}")
    n_full32 = k_tiles // 32
    has_half16 = (n_full16 & 1) != 0
    lo_tiles = n_full16 * bnc + ((bnc + (16 // rem16) - 1) // (16 // rem16) if rem16 > 0 else 0)
    wbytes = lo_tiles * U32_TILE
    if codec == CODEC_S2K:
        return wbytes, sbytes, 0
    hi_tiles = (
        n_full32 * bnc
        + ((bnc + 1) // 2 if has_half16 else 0)
        + ((bnc + (32 // rem16) - 1) // (32 // rem16) if rem16 > 0 else 0)
    )
    return wbytes, sbytes, hi_tiles * U32_TILE


def _validate_gu_kernel_constraints(
    kt: int, pairs: int, banks: int, gu_ps: int, *, grid_cores: int = BLACKHOLE_GRID_CORES
) -> None:
    # At KT=272 even G=128 requires 1,549,312 B of gate/up CBs per worker.
    if kt > 256:
        raise ValueError(f"gate_up circular buffers exceed Blackhole worker L1 for KT={kt}")
    if gu_ps < 1 or banks * gu_ps > grid_cores:
        raise ValueError(f"gu_ps={gu_ps} needs 1 to {grid_cores // banks} splits for banks={banks}")
    max_bp = (pairs + banks - 1) // banks
    if (max_bp + gu_ps - 1) // gu_ps > 3:
        raise ValueError(f"gu_ps={gu_ps} yields >3 pairs/core for pairs={pairs}, banks={banks}")


def _validate_dn_kernel_constraints(
    H: int,
    I_slice: int,
    banks: int,
    dn_cpb: int,
    group_size: int,
    *,
    grid_cores: int = BLACKHOLE_GRID_CORES,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]], int, int]:
    """Validate `strata_moe_dn.cpp` invariants (IT >= 16, dn_cpb <= min_bnc, NC <= 6, scale_stg_l1)."""
    it = I_slice // TILE
    gt = group_size // TILE
    if it < 16:
        raise ValueError(
            f"strata_moe_dn.cpp requires I_loc >= 512 (IT >= 16), got I_loc={I_slice} (IT={it})"
        )
    r_act = it // gt
    if r_act > 32:
        raise ValueError(
            f"strata_moe_dn.cpp requires R_ACT = IT / GT <= 32, got {r_act} (I_loc={I_slice})"
        )
    bank_cols = dn_bank_cols(H, banks)
    min_bnc = min(nc for _, nc in bank_cols)
    if dn_cpb < 1 or banks * dn_cpb > grid_cores:
        raise ValueError(f"dn_cpb={dn_cpb} exceeds grid_cores={grid_cores} with banks={banks}")
    if dn_cpb > min_bnc:
        raise ValueError(f"dn_cpb={dn_cpb} > min_bnc={min_bnc} leaves empty down cores")
    core_slices = dn_core_slices(bank_cols, dn_cpb)
    nc_max = max(s[2] for s in core_slices)
    if nc_max > 6:
        raise ValueError(f"dn_cpb={dn_cpb} gives nc_max={nc_max} > 6 for H={H}, banks={banks}")
    if r_act < 32 and nc_max * r_act * 64 > DN_SCALE_STG_BYTES:
        raise ValueError(
            f"strata_moe_dn.cpp scale_stg_l1 overflow: nc_max*r_act*64="
            f"{nc_max * r_act * 64} > {DN_SCALE_STG_BYTES} (nc_max={nc_max}, r_act={r_act})"
        )
    # Match the decode down CB table. Ring pages are sized by the LCM of
    # per-core column counts, so a 5/6 split can exceed L1 despite NC <= 6.
    nc_lcm = math.lcm(*(cols for _, _, cols, _ in core_slices))
    kw = default_dn_kw(I_slice)
    w_pages = (2 if it // kw >= 4 else 1) * nc_lcm * kw
    cb_bytes = (
        (2 * it + nc_lcm + nc_max + 42) * 2048
        + (nc_lcm + 2 * nc_max + 6) * 4096
        + 2 * w_pages * (BFP4_TB + BFP2_DB + 64)
        + 16 * 1088
    )
    if cb_bytes > BLACKHOLE_WORKER_L1_BYTES:
        raise ValueError(f"down circular buffers require {cb_bytes} B of Blackhole worker L1")
    return bank_cols, core_slices, nc_max, r_act


def validate_tp4i_shape(
    H: int,
    I_full: int,
    E: int,
    chips: int = 4,
    *,
    act_mode: str = "swiglu",
    banks: int = 8,
    group_size: int = GROUP_G,
    dn_cpb: int | None = None,
    grid_cores: int = BLACKHOLE_GRID_CORES,
) -> dict[str, Any]:
    """Validate `(H, I_full, E, chips)` against Blackhole Strata `TP4_I` kernel constraints."""
    if chips not in (1, 2, 4):
        raise ValueError(f"TP4_I requires chips in (1, 2, 4), got {chips}")
    if act_mode not in ("swiglu", "clamped_relu2"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}")
    if group_size not in (64, 128):
        raise ValueError(f"Unsupported group_size={group_size}")
    if E < 1:
        raise ValueError(f"E must be positive, got {E}")
    if H % FWHT_BLOCK != 0:
        raise ValueError(f"H={H} must be divisible by FWHT_BLOCK={FWHT_BLOCK}")
    kt = H // TILE
    gt = group_size // TILE
    if kt % 16 != 0:
        raise ValueError(
            f"gate_up requires H divisible by {16 * TILE} (KT % 16 == 0), got H={H} (KT={kt})"
        )
    if kt % gt != 0 or (kt // gt) > 128:
        raise ValueError(f"Unsupported H={H} for group_size={group_size}")
    if I_full % chips != 0:
        raise ValueError(f"I_full={I_full} is not divisible by chips={chips}")
    I_loc = I_full // chips
    if I_loc % FWHT_BLOCK != 0:
        raise ValueError(
            f"TP4_I requires I_loc = I_full // chips = {I_loc} to be divisible by "
            f"FWHT_BLOCK={FWHT_BLOCK} (I_full={I_full}, chips={chips})"
        )
    if act_mode == "clamped_relu2" and I_loc % (2 * TILE) != 0:
        raise ValueError(f"clamped_relu2 requires I_loc % 64 == 0, got I_loc={I_loc}")
    it = I_loc // TILE
    if it < 16:
        raise ValueError(
            f"strata_moe_dn.cpp requires I_loc >= 512 (IT >= 16), got I_loc={I_loc} (IT={it})"
        )
    rem16 = it % 16
    if rem16 not in (0, 4, 8):
        raise ValueError(
            f"Strata S2_K/S3_K down_proj requires (I_loc // 32) % 16 in (0, 4, 8), "
            f"got I_loc={I_loc} (IT={it}, REM16={rem16})"
        )
    dn_kw = default_dn_kw(I_loc)
    dn_nch = it // dn_kw

    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    if pairs < banks:
        raise ValueError(
            f"TP4_I requires pairs={pairs} >= banks={banks} so every DRAM bank holds work "
            f"(I_loc={I_loc}, act_mode={act_mode!r})"
        )
    gu_ps = default_gu_ps(pairs * TILE, banks)
    _validate_gu_kernel_constraints(kt, pairs, banks, gu_ps, grid_cores=grid_cores)

    bank_cols_pre = dn_bank_cols(H, banks)
    min_bnc = min(nc for _, nc in bank_cols_pre)
    dn_cpb_use = min(10, min_bnc, grid_cores // banks) if dn_cpb is None else int(dn_cpb)
    bank_cols, _core_slices, nc_max, r_act = _validate_dn_kernel_constraints(
        H, I_loc, banks, dn_cpb_use, group_size, grid_cores=grid_cores
    )
    max_bnc = max(nc for _, nc in bank_cols)

    n_full16 = it // 16
    n_full32 = it // 32
    has_half16 = (n_full16 & 1) != 0

    return {
        "H": H,
        "I_full": I_full,
        "I_loc": I_loc,
        "E": E,
        "chips": chips,
        "banks": banks,
        "act_mode": act_mode,
        "group_size": group_size,
        "gt": gt,
        "kt": kt,
        "it": it,
        "pairs": pairs,
        "gu_ps": gu_ps,
        "dn_kw": dn_kw,
        "dn_nch": dn_nch,
        "dn_cpb": dn_cpb_use,
        "bank_cols": bank_cols,
        "max_bnc": max_bnc,
        "nc_max": nc_max,
        "r_act": r_act,
        "n_full16": n_full16,
        "rem16": rem16,
        "n_full32": n_full32,
        "has_half16": has_half16,
        "prefill_it_mod8_ok": (it % 8 == 0),
    }


def estimate_layer_bytes_per_chip(
    H: int,
    I_slice: int,
    E: int,
    *,
    chips: int = 4,
    banks: int = 8,
    act_mode: str = "clamped_relu2",
    group_size: int = GROUP_G,
    codecs: Sequence[int] | None = None,
    codecs_dn: Sequence[int] | None = None,
    codec: int = CODEC_S2K,
    sharding: str = "tp4_i",
    n_ep_slices: int = 1,
    gu_r: int = 256,
    dn_r: int = 256,
) -> dict[str, int]:
    """Exact per-chip DRAM byte calculation for one MoE layer under `tp4_i` or `ep`."""
    if sharding not in ("tp4_i", "ep"):
        raise ValueError(f"Unknown sharding={sharding!r}")
    c_gu = list(codecs) if codecs is not None else [int(codec)] * E
    c_dn = list(codecs_dn) if codecs_dn is not None else c_gu
    assert len(c_gu) == E and len(c_dn) == E
    kt = H // TILE
    it = I_slice // TILE
    gt = group_size // TILE
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    q_p, r_p = divmod(pairs, banks)
    bank_cols = dn_bank_cols(H, banks)

    def _one_slice_bytes(rank_experts: list[int], use_align_wrow: bool) -> tuple[int, int, int, int]:
        gu_off = [0] * banks
        dn_off = [0] * banks
        for e in rank_experts:
            for b in range(banks):
                rk = (b + banks - (e % banks)) % banks
                bp = q_p + (1 if rk < r_p else 0)
                wb, sb, hb = bank_blob_lengths(kt, 2 * bp, c_gu[e], gt=gt)
                gu_off[b] += align64(wb) + (align64(sb) if sb else 0) + (align64(hb) if hb else 0)
            for b, (_, bnc) in enumerate(bank_cols):
                wb, sb, hb = bank_blob_lengths(it, bnc, c_dn[e], gt=gt)
                dn_off[b] += align64(wb) + (align64(sb) if sb else 0) + (align64(hb) if hb else 0)
        al = align_wrow if use_align_wrow else align64
        gu_wrow = al(-(-max(gu_off) // gu_r))
        dn_wrow = al(-(-max(dn_off) // dn_r))
        return gu_wrow, dn_wrow, banks * gu_r * gu_wrow, banks * dn_r * dn_wrow

    meta_one = 2 * E * banks * 64
    if sharding == "tp4_i":
        gu_wrow, dn_wrow, gu_b, dn_b = _one_slice_bytes(list(range(E)), use_align_wrow=True)
        return {
            "gu_wrow": gu_wrow,
            "dn_wrow": dn_wrow,
            "gu_bytes": gu_b,
            "dn_bytes": dn_b,
            "meta_bytes": meta_one,
            "total_bytes": gu_b + dn_b + meta_one,
        }

    # EP sharding: worst-case rank across `chips`, repeated across `n_ep_slices`
    gu_wrow_max = 0
    dn_wrow_max = 0
    for r in range(chips):
        exps = [e for e in range(E) if (e % chips) == r]
        gw, dw, _, _ = _one_slice_bytes(exps, use_align_wrow=False)
        gu_wrow_max = max(gu_wrow_max, gw)
        dn_wrow_max = max(dn_wrow_max, dw)
    gu_b = n_ep_slices * banks * gu_r * gu_wrow_max
    dn_b = n_ep_slices * banks * dn_r * dn_wrow_max
    meta_b = n_ep_slices * meta_one
    return {
        "gu_wrow": gu_wrow_max,
        "dn_wrow": dn_wrow_max,
        "gu_bytes": gu_b,
        "dn_bytes": dn_b,
        "meta_bytes": meta_b,
        "total_bytes": gu_b + dn_b + meta_b,
    }


def tp4i_plan_table(
    H: int,
    I_full: int,
    E: int,
    k: int,
    *,
    chips: int = 4,
    banks: int = 8,
    act_mode: str = "swiglu",
    group_size: int = GROUP_G,
    dn_cpb: int | None = None,
    gu_exp_cpb: int | None = None,
    gu_row_split: bool | None = None,
    grid_cores: int = BLACKHOLE_GRID_CORES,
    prefill_tokens: int = 512,
    codec: int = CODEC_S2K,
    n_ep_slices: int = 1,
) -> dict[str, Any]:
    """Build complete execution and memory plan table for a `TP4_I` MoE layer."""
    shape = validate_tp4i_shape(
        H,
        I_full,
        E,
        chips,
        act_mode=act_mode,
        banks=banks,
        group_size=group_size,
        dn_cpb=dn_cpb,
        grid_cores=grid_cores,
    )
    I_loc = shape["I_loc"]
    gu_ps = shape["gu_ps"]
    dn_cpb_use = shape["dn_cpb"]
    max_exp_cpb = max(1, grid_cores // (banks * gu_ps))
    exp_cpb_use = (
        optimal_tp4i_gu_exp_cpb(k, banks, gu_ps, grid_cores)
        if gu_exp_cpb is None
        else min(int(gu_exp_cpb), max_exp_cpb)
    )
    use_row_split = (gu_row_split_enabled() if gu_row_split is None else bool(gu_row_split)) and gu_row_split_eligible(
        H, I_loc, k, banks, gu_ps, act_mode, grid_cores=grid_cores, group_size=group_size
    )
    gu_waves = 1 if use_row_split else (k + exp_cpb_use - 1) // exp_cpb_use
    gu_cores = min(int(grid_cores), GU_ROW_SPLIT_MAX_WORKERS) if use_row_split else (banks * gu_ps * exp_cpb_use)
    dn_cores = banks * dn_cpb_use
    fwht_h_blocks = (k * I_loc) // FWHT_BLOCK
    fwht_h_cores = min(fwht_h_blocks, grid_cores)

    # Worst-case bucket count for T tokens, k active experts/token, E active experts on chip:
    # sum_{m active} ceil(c_e / 32) <= floor((31 * m + T * k) / 32), m <= min(E, T * k).
    m_max = min(E, prefill_tokens * k)
    worst_actual_buckets = (31 * m_max + prefill_tokens * k) // TILE
    prefill_bucket_cap = mckp_bucket_capacity(E, k, prefill_tokens)
    prefill_ok = (
        E <= MAX_PREFILL_EXPERTS
        and prefill_tokens <= MAX_PREFILL_TOKENS
        and worst_actual_buckets <= MAX_PREFILL_BUCKETS
        and shape["prefill_it_mod8_ok"]
        and shape["nc_max"] <= 4
        and codec in (CODEC_S2K, CODEC_S3K, CODEC_S15_5TRIT)
    )

    tp4i_mem = estimate_layer_bytes_per_chip(
        H,
        I_loc,
        E,
        chips=chips,
        banks=banks,
        act_mode=act_mode,
        group_size=group_size,
        codec=codec,
        sharding="tp4_i",
    )
    I_ep_slice = I_full // n_ep_slices
    ep_mem = estimate_layer_bytes_per_chip(
        H,
        I_ep_slice,
        E,
        chips=chips,
        banks=banks,
        act_mode=act_mode,
        group_size=group_size,
        codec=codec,
        sharding="ep",
        n_ep_slices=n_ep_slices,
    )

    return {
        **shape,
        "k": int(k),
        "E_loc": int(E),
        "gu_exp_cpb": exp_cpb_use,
        "max_exp_cpb": max_exp_cpb,
        "gu_waves": gu_waves,
        "gu_cores": gu_cores,
        "gu_row_split": use_row_split,
        "dn_cores": dn_cores,
        "fwht_h_blocks": fwht_h_blocks,
        "fwht_h_cores": fwht_h_cores,
        "prefill_tokens": int(prefill_tokens),
        "prefill_worst_buckets": worst_actual_buckets,
        "prefill_bucket_cap": prefill_bucket_cap,
        "prefill_supported": prefill_ok,
        "tp4i_layer_bytes": tp4i_mem,
        "ep_layer_bytes": ep_mem,
        "meta_savings_bytes_per_layer": ep_mem["meta_bytes"] - tp4i_mem["meta_bytes"],
        "total_savings_bytes_per_layer": ep_mem["total_bytes"] - tp4i_mem["total_bytes"],
    }


def small_page_sharded_layout(
    arr_np: np.ndarray,
    r0: int,
    w0: int,
    banks: int,
    *,
    max_page_bytes: int = 32768,
) -> tuple[np.ndarray, int, int]:
    """Reshape width-sharded DRAM array to `<= max_page_bytes` pages preserving linear per-bank bytes.

    Accepts shape `(chips, r0, banks * w0)` or `(r0, banks * w0)` uint8.
    Preserves byte `k` in `[0, r0 * w0)` of every `(chip, bank)` verbatim so DRAM byte offsets
    in `gu_meta` / `dn_meta` remain exact.
    """
    source, squeeze = arr_np, arr_np.ndim == 2
    if squeeze:
        arr_np = arr_np[None, :, :]
    chips = int(arr_np.shape[0])
    assert arr_np.shape == (chips, r0, banks * w0), (arr_np.shape, (chips, r0, banks * w0))

    sub = 1
    for cand in (32, 16, 12, 10, 8, 6, 5, 4, 3, 2):
        if w0 % (cand * 64) == 0 and (w0 // cand) <= min(16384, max_page_bytes):
            sub = cand
            break
    if sub == 1:
        for cand in (16, 8, 4, 2):
            if w0 % (cand * 64) == 0 and (w0 // cand) <= max_page_bytes:
                sub = cand
                break
    if sub > 1:
        w2 = w0 // sub
        r2 = r0 * sub
        re = np.ascontiguousarray(
            arr_np.reshape(chips, r0, banks, sub, w2)
            .transpose(0, 1, 3, 2, 4)
            .reshape(chips, r2, banks * w2)
        )
        return weight_sums.carry(
            re[0] if squeeze else re, source,
            transform=lambda fresh: small_page_sharded_layout(
                fresh, r0, w0, banks, max_page_bytes=max_page_bytes,
            )[0],
        ), r2, w2

    if w0 <= max_page_bytes:
        return source, r0, w0

    # Fallback when w0 > max_page_bytes has no exact 64B-aligned divisor: repack per-bank linear bytes
    # into 16 KiB rows (zero-padding only the unused tail past r0 * w0).
    w2 = min(16384, (max_page_bytes // 64) * 64)
    bank_bytes = r0 * w0
    r2 = (bank_bytes + w2 - 1) // w2
    grouped = arr_np.reshape(chips, r0, banks, w0)
    pages = np.empty((chips, r2, banks, w2), dtype=np.uint8)
    full, tail = divmod(bank_bytes, w2)
    for chip in range(chips):
        for bank in range(banks):
            linear = grouped[chip, :, bank, :].ravel()
            pages[chip, :full, bank] = linear[:full * w2].reshape(full, w2)
            if tail:
                pages[chip, full, bank, :tail] = linear[full * w2:]
                pages[chip, full, bank, tail:] = 0
            del linear
    re = pages.reshape(chips, r2, banks * w2)
    return weight_sums.carry(
        re[0] if squeeze else re, source,
        transform=lambda fresh: small_page_sharded_layout(
            fresh, r0, w0, banks, max_page_bytes=max_page_bytes,
        )[0],
    ), r2, w2


def _encode_gu_slice_banks(
    ed: dict[str, Any],
    e: int,
    *,
    H: int,
    I_sub: int,
    r0: int,
    r1: int,
    I_full: int,
    banks: int,
    gu_ps: int,
    act_mode: str,
    group_size: int,
) -> list[tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    codec = int(ed["codec"])
    kt = H // TILE
    it = I_sub // TILE
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    q_p, r_p = divmod(pairs, banks)

    if codec == CODEC_BFP4_R:
        if act_mode == "clamped_relu2":
            t_all = bfp4_tiles_bytes(ed["w"][r0:r1].T.contiguous())
        else:
            wg = ed["w"][r0:r1].T.contiguous()
            wu = ed["w"][I_full + r0 : I_full + r1].T.contiguous()
            tg = bfp4_tiles_bytes(wg)
            tu = bfp4_tiles_bytes(wu)
            t_all = torch.stack([tg, tu], dim=2).reshape(kt, 2 * pairs, BFP4_TB)
        per_bank = []
        for b in range(banks):
            rk = (b + banks - (e % banks)) % banks
            b_pairs = q_p + (1 if rk < r_p else 0)
            b_p0 = rk * q_p + min(rk, r_p)
            sub_q, sub_r = divmod(b_pairs, gu_ps)
            parts = []
            for ps in range(gu_ps):
                pc = sub_q + (1 if ps < sub_r else 0)
                lp0 = ps * sub_q + min(ps, sub_r)
                if pc > 0:
                    c0, c1 = 2 * (b_p0 + lp0), 2 * (b_p0 + lp0 + pc)
                    parts.append(t_all[:, c0:c1].contiguous().reshape(-1))
            per_bank.append((codec, torch.cat(parts), None, None))
        return per_bank

    if act_mode == "clamped_relu2":
        q_inter = ed["q"][r0:r1].T.contiguous()
        s_inter = ed["scales"][r0:r1]
    else:
        qg = ed["q"][r0:r1].T.contiguous()
        qu = ed["q"][I_full + r0 : I_full + r1].T.contiguous()
        q_inter = torch.stack(
            [qg.reshape(H, pairs, TILE), qu.reshape(H, pairs, TILE)], dim=2
        ).reshape(H, 2 * I_sub)
        sg = ed["scales"][r0:r1]
        su = ed["scales"][I_full + r0 : I_full + r1]
        s_inter = torch.stack(
            [sg.reshape(pairs, TILE, -1), su.reshape(pairs, TILE, -1)], dim=1
        ).reshape(2 * I_sub, -1)

    t_s15 = (
        pack_bfp2c_tiles(q_inter)
        if codec == CODEC_S15
        else (pack_s15_5trit_tiles(q_inter) if codec == CODEC_S15_5TRIT else None)
    )
    per_bank = []
    for b in range(banks):
        rk = (b + banks - (e % banks)) % banks
        b_pairs = q_p + (1 if rk < r_p else 0)
        b_p0 = rk * q_p + min(rk, r_p)
        c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
        sbytes = pack_scales_compact_bank(s_inter[c0 * TILE : c1 * TILE])
        if codec in (CODEC_S15, CODEC_S15_5TRIT):
            sub_q, sub_r = divmod(b_pairs, gu_ps)
            parts = []
            for ps in range(gu_ps):
                pc = sub_q + (1 if ps < sub_r else 0)
                lp0 = ps * sub_q + min(ps, sub_r)
                if pc > 0:
                    sc0, sc1 = 2 * (b_p0 + lp0), 2 * (b_p0 + lp0 + pc)
                    parts.append(t_s15[:, sc0:sc1].contiguous().reshape(-1))
            per_bank.append((codec, torch.cat(parts), sbytes, None))
        else:
            wb, hb = pack_strata_bank_codes(q_inter[:, c0 * TILE : c1 * TILE], codec)
            per_bank.append((codec, wb, sbytes, hb))
    return per_bank


def _encode_dn_slice_banks(
    ed: dict[str, Any],
    *,
    r0: int,
    r1: int,
    bank_cols: list[tuple[int, int]],
    core_slices: list[tuple[int, int, int, int]],
    group_size: int,
) -> list[tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    codec = int(ed["codec"])
    if codec == CODEC_BFP4_R:
        t_all = bfp4_tiles_bytes(ed["w"][:, r0:r1].T.contiguous())
        per_bank = []
        for b, _ in enumerate(bank_cols):
            parts = [
                t_all[:, gcol0 : gcol0 + nc].contiguous().reshape(-1)
                for sb, _coff, nc, gcol0 in core_slices
                if sb == b and nc > 0
            ]
            per_bank.append((codec, torch.cat(parts), None, None))
        return per_bank

    q_kn = ed["q"][:, r0:r1].T.contiguous()
    sc = ed["scales"][:, r0 // group_size : r1 // group_size]
    t_s15 = (
        pack_bfp2c_tiles(q_kn)
        if codec == CODEC_S15
        else (pack_s15_5trit_tiles(q_kn) if codec == CODEC_S15_5TRIT else None)
    )
    per_bank = []
    for b, (gc0, bnc) in enumerate(bank_cols):
        sbytes = pack_scales_compact_bank(sc[gc0 * TILE : (gc0 + bnc) * TILE])
        if codec in (CODEC_S15, CODEC_S15_5TRIT):
            parts = [
                t_s15[:, gcol0 : gcol0 + nc].contiguous().reshape(-1)
                for sb, _coff, nc, gcol0 in core_slices
                if sb == b and nc > 0
            ]
            per_bank.append((codec, torch.cat(parts), sbytes, None))
        else:
            wb, hb = pack_strata_bank_codes(q_kn[:, gc0 * TILE : (gc0 + bnc) * TILE], codec)
            per_bank.append((codec, wb, sbytes, hb))
    return per_bank


def _append_bank_entry(
    chunks: list[torch.Tensor],
    off: int,
    wbytes: torch.Tensor,
    sbytes: torch.Tensor | None,
    hbytes: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    woff = off
    wpad = align64(int(wbytes.numel()))
    if wpad > int(wbytes.numel()):
        wbytes = torch.cat([wbytes, torch.zeros(wpad - int(wbytes.numel()), dtype=torch.uint8)])
    chunks.append(wbytes)
    off += wpad

    soff = 0
    if sbytes is not None:
        soff = off
        spad = align64(int(sbytes.numel()))
        if spad > int(sbytes.numel()):
            sbytes = torch.cat([sbytes, torch.zeros(spad - int(sbytes.numel()), dtype=torch.uint8)])
        chunks.append(sbytes)
        off += spad

    hoff = 0
    if hbytes is not None:
        hoff = off
        hpad = align64(int(hbytes.numel()))
        if hpad > int(hbytes.numel()):
            hbytes = torch.cat([hbytes, torch.zeros(hpad - int(hbytes.numel()), dtype=torch.uint8)])
        chunks.append(hbytes)
        off += hpad

    return off, woff, soff, hoff


def append_shared_bfp4_expert(packed: dict, w_gate, w_up, w_down) -> dict:
    """Append one decode-only SwiGLU expert, width-sharded across the existing ranks."""
    m = packed["meta"]
    H, I, I_full, E, chips, banks = (m[key] for key in ("H", "I", "I_full", "E", "chips", "banks"))
    if (m["sharding"], m.get("act_mode", "swiglu")) != ("tp4_i", "swiglu"):
        raise ValueError("A shared BFP4 expert needs a SwiGLU TP4_I image")
    if w_gate.shape != (I_full, H) or w_up.shape != (I_full, H) or w_down.shape != (H, I_full):
        raise ValueError("Shared expert shape differs from the routed expert shape")

    gu = {"codec": CODEC_BFP4_R, "w": torch.cat((fwht128(w_gate.float()), fwht128(w_up.float())))}
    dn = {"codec": CODEC_BFP4_R, "w": fwht128(w_down.float())}
    group_size = m.get("group_size", GROUP_G)
    bank_cols = dn_bank_cols(H, banks)
    core_slices = dn_core_slices(bank_cols, m["dn_cpb"])
    gu_ranks, dn_ranks = [], []
    for r in range(chips):
        r0, r1 = r * I, (r + 1) * I
        gu_ranks.append(_encode_gu_slice_banks(
            gu, E, H=H, I_sub=I, r0=r0, r1=r1, I_full=I_full, banks=banks,
            gu_ps=m["gu_ps"], act_mode="swiglu", group_size=group_size,
        ))
        dn_ranks.append(_encode_dn_slice_banks(
            dn, r0=r0, r1=r1, bank_cols=bank_cols, core_slices=core_slices, group_size=group_size,
        ))

    meta = dict(m, E=E + 1, E_loc=E + 1, mckp_decode_only=int(m.get("mckp_decode_only", 0)) + 1,
                codecs=[*m["codecs"], CODEC_BFP4_R],
                codecs_dn=[*m.get("codecs_dn", m["codecs"]), CODEC_BFP4_R])
    meta.pop("tensors", None)
    out = {"meta": meta}
    for name, ranks in (("gu", gu_ranks), ("dn", dn_ranks)):
        rows, width = m[f"{name}_r"], m[f"{name}_wrow"]
        extra_rows = -(-max(blob.numel() for rank in ranks for _, blob, _, _ in rank) // width)
        extra = np.zeros((chips, banks, extra_rows * width), dtype=np.uint8)
        for r, rank in enumerate(ranks):
            for b, (_, blob, _, _) in enumerate(rank):
                extra[r, b, :blob.numel()] = blob.numpy()
        ext = extra.reshape(chips, banks, extra_rows, width).transpose(0, 2, 1, 3).reshape(
            chips, extra_rows, banks * width,
        )
        out[name] = weight_sums.joined(packed[name], ext, chips)
        entry = np.zeros((chips, banks, 16), dtype=np.uint32)
        entry[:, :, 0] = CODEC_BFP4_R
        entry[:, :, 1] = rows * width
        name_meta = f"{name}_meta"
        out[name_meta] = weight_sums.joined(packed[name_meta], entry.view(np.uint8), chips)
        meta[f"{name}_r"] = rows + extra_rows
    return out


def _replicate_rank_banks(
    bank_chunks: list[list[torch.Tensor]],
    bank_off: list[int],
    meta_u32: np.ndarray,
    *,
    E_src: int,
    E: int,
    banks: int,
) -> tuple[list[torch.Tensor], list[int]]:
    base_bufs = [
        torch.cat(bank_chunks[b]) if bank_chunks[b] else torch.zeros(0, dtype=torch.uint8)
        for b in range(banks)
    ]
    if E == E_src:
        return base_bufs, list(bank_off)
    base_off = list(bank_off)
    for e in range(E_src, E):
        src_e = e % E_src
        rep_k = e // E_src
        for b in range(banks):
            srow = src_e * banks + b
            drow = e * banks + b
            codec = int(meta_u32[srow, 0])
            meta_u32[drow, 0] = codec
            if codec == CODEC_SKIP:
                continue
            delta = rep_k * base_off[b]
            meta_u32[drow, 1] = int(meta_u32[srow, 1]) + delta
            meta_u32[drow, 2] = (int(meta_u32[srow, 2]) + delta) if int(meta_u32[srow, 2]) else 0
            meta_u32[drow, 3] = (int(meta_u32[srow, 3]) + delta) if int(meta_u32[srow, 3]) else 0
    reps = E // E_src
    rem = E % E_src
    out_bufs = []
    out_off = []
    for b in range(banks):
        parts = [base_bufs[b]] * reps
        if rem > 0:
            # Find first expert >= rem that is present in this rank, else full base_bufs[b].
            end_b = base_off[b]
            for ee in range(rem, E_src):
                if int(meta_u32[ee * banks + b, 0]) != CODEC_SKIP:
                    end_b = int(meta_u32[ee * banks + b, 1])
                    break
            parts.append(base_bufs[b][:end_b])
        cat = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.uint8)
        out_bufs.append(cat)
        out_off.append(int(cat.numel()))
    return out_bufs, out_off


def build_tp4i_rank_buffers(
    experts_gu_full: Sequence[dict[str, Any]],
    experts_dn_full: Sequence[dict[str, Any]],
    *,
    H: int,
    I_full: int,
    chips: int = 4,
    banks: int = 8,
    gu_ps: int | None = None,
    dn_cpb: int | None = None,
    act_mode: str = "clamped_relu2",
    group_size: int = GROUP_G,
    replicate_to: int | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    """Pack full-width experts into `TP4_I` rank buffers on host (zero `ttnn`).

    Chip `r` owns slice `[r * I_loc : (r + 1) * I_loc]` for ALL `E` experts (zero `CODEC_SKIP`).
    If `replicate_to > len(experts_gu_full)`, physically tiles bank buffers to `replicate_to`
    (requires `len(experts_gu_full) % banks == 0`).
    """
    E_src = len(experts_gu_full)
    assert len(experts_dn_full) == E_src
    E = int(replicate_to) if replicate_to else E_src
    if E > E_src:
        assert E_src % banks == 0, f"E_src={E_src} must be divisible by banks={banks} for exact replication"

    shape = validate_tp4i_shape(
        H, I_full, E, chips, act_mode=act_mode, banks=banks, group_size=group_size, dn_cpb=dn_cpb
    )
    I_loc = shape["I_loc"]
    gu_ps_use = int(gu_ps) if gu_ps is not None else shape["gu_ps"]
    _validate_gu_kernel_constraints(shape["kt"], shape["pairs"], banks, gu_ps_use)
    shape["gu_ps"] = gu_ps_use
    codecs = [int(e["codec"]) for e in experts_gu_full]
    codecs_dn = [int(e["codec"]) for e in experts_dn_full]
    return _pack_tp4i_experts(
        shape, codecs, codecs_dn, lambda e: (experts_gu_full[e], experts_dn_full[e]), workers=workers
    )


def _pack_tp4i_experts(shape, codecs, codecs_dn, load_expert, *, workers):
    H, I_full, I_loc, chips, banks = (shape[key] for key in ("H", "I_full", "I_loc", "chips", "banks"))
    group_size, act_mode, gu_ps = (shape[key] for key in ("group_size", "act_mode", "gu_ps"))
    bank_cols = shape["bank_cols"]
    core_slices = dn_core_slices(bank_cols, shape["dn_cpb"])

    def _encode_one(e: int):
        gu, dn = load_expert(e)
        per_rank = []
        for r in range(chips):
            r0, r1 = r * I_loc, (r + 1) * I_loc
            gpb = _encode_gu_slice_banks(
                gu,
                e,
                H=H,
                I_sub=I_loc,
                r0=r0,
                r1=r1,
                I_full=I_full,
                banks=banks,
                gu_ps=gu_ps,
                act_mode=act_mode,
                group_size=group_size,
            )
            dpb = _encode_dn_slice_banks(
                dn,
                r0=r0,
                r1=r1,
                bank_cols=bank_cols,
                core_slices=core_slices,
                group_size=group_size,
            )
            per_rank.append((gpb, dpb))
        return per_rank

    return _assemble_tp4i_banks(shape, codecs, codecs_dn, _encode_one, workers=workers)


def _assemble_tp4i_banks(shape, codecs, codecs_dn, encode_expert, *, workers):
    """Assemble bank payloads in expert order. Bound the number of experts being encoded at once."""
    E, chips, banks = (shape[key] for key in ("E", "chips", "banks"))
    E_src = len(codecs)
    gu_r = dn_r = 256
    gu_chunks = [[[] for _ in range(banks)] for _ in range(chips)]
    dn_chunks = [[[] for _ in range(banks)] for _ in range(chips)]
    gu_off = [[0] * banks for _ in range(chips)]
    dn_off = [[0] * banks for _ in range(chips)]
    gu_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)
    dn_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)

    def append(e, per_rank):
        for r, (gpb, dpb) in enumerate(per_rank):
            for b, (cd, wb, sb, hb) in enumerate(gpb):
                gu_off[r][b], woff, soff, hoff = _append_bank_entry(gu_chunks[r][b], gu_off[r][b], wb, sb, hb)
                row = e * banks + b
                gu_meta[r, row, 0] = cd
                gu_meta[r, row, 1] = woff
                gu_meta[r, row, 2] = soff
                gu_meta[r, row, 3] = hoff
            for b, (cd, wb, sb, hb) in enumerate(dpb):
                dn_off[r][b], woff, soff, hoff = _append_bank_entry(dn_chunks[r][b], dn_off[r][b], wb, sb, hb)
                row = e * banks + b
                dn_meta[r, row, 0] = cd
                dn_meta[r, row, 1] = woff
                dn_meta[r, row, 2] = soff
                dn_meta[r, row, 3] = hoff

    n_workers = min(max(1, int(workers)), max(1, os.cpu_count() or 1))
    if n_workers > 1 and E_src >= 4:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for start in range(0, E_src, n_workers):
                batch = range(start, min(start + n_workers, E_src))
                for e, per_rank in zip(batch, pool.map(encode_expert, batch)):
                    append(e, per_rank)
    else:
        for e in range(E_src):
            append(e, encode_expert(e))

    gu_raw_ranks = []
    dn_raw_ranks = []
    gu_max_all = 0
    dn_max_all = 0
    for r in range(chips):
        gb, go = _replicate_rank_banks(gu_chunks[r], gu_off[r], gu_meta[r], E_src=E_src, E=E, banks=banks)
        db, do = _replicate_rank_banks(dn_chunks[r], dn_off[r], dn_meta[r], E_src=E_src, E=E, banks=banks)
        gu_raw_ranks.append(gb)
        dn_raw_ranks.append(db)
        gu_max_all = max(gu_max_all, max(go))
        dn_max_all = max(dn_max_all, max(do))
    del gu_chunks, dn_chunks

    gu_wrow = align_wrow(-(-gu_max_all // gu_r))
    dn_wrow = align_wrow(-(-dn_max_all // dn_r))
    gu_bsize = gu_r * gu_wrow
    dn_bsize = dn_r * dn_wrow

    gu_ranks = []
    dn_ranks = []
    for r in range(chips):
        gflats, dflats = [], []
        for b in range(banks):
            gc = gu_raw_ranks[r][b]
            if int(gc.numel()) < gu_bsize:
                gc = torch.cat([gc, torch.zeros(gu_bsize - int(gc.numel()), dtype=torch.uint8)])
            gflats.append(gc.reshape(gu_r, gu_wrow))
            dc = dn_raw_ranks[r][b]
            if int(dc.numel()) < dn_bsize:
                dc = torch.cat([dc, torch.zeros(dn_bsize - int(dc.numel()), dtype=torch.uint8)])
            dflats.append(dc.reshape(dn_r, dn_wrow))
        gu_ranks.append(torch.stack(gflats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous().numpy())
        dn_ranks.append(torch.stack(dflats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous().numpy())

    return {
        "gu": np.ascontiguousarray(np.stack(gu_ranks, axis=0)),
        "gu_meta": np.ascontiguousarray(gu_meta.view(np.uint8).reshape(chips, E * banks, 64)),
        "dn": np.ascontiguousarray(np.stack(dn_ranks, axis=0)),
        "dn_meta": np.ascontiguousarray(dn_meta.view(np.uint8).reshape(chips, E * banks, 64)),
        "meta": {
            "sharding": "tp4_i",
            "H": shape["H"],
            "I": shape["I_loc"],
            "I_full": shape["I_full"],
            "E": E,
            "E_loc": E,
            "chips": chips,
            "banks": banks,
            "gu_ps": shape["gu_ps"],
            "dn_cpb": shape["dn_cpb"],
            "act_mode": shape["act_mode"],
            "group_size": shape["group_size"],
            "gu_r": gu_r,
            "dn_r": dn_r,
            "gu_wrow": gu_wrow,
            "dn_wrow": dn_wrow,
            "codecs": [codecs[e % E_src] for e in range(E)],
            "codecs_dn": [codecs_dn[e % E_src] for e in range(E)],
        },
    }


def build_ep_slice_rank_buffers(
    experts_gu_full: Sequence[dict[str, Any]],
    experts_dn_full: Sequence[dict[str, Any]],
    *,
    H: int,
    I_full: int,
    n_slices: int = 1,
    chips: int = 4,
    banks: int = 8,
    gu_ps: int | None = None,
    dn_cpb: int | None = None,
    act_mode: str = "clamped_relu2",
    group_size: int = GROUP_G,
    replicate_to: int | None = None,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Pack full-width experts into `n_slices` EP rank buffers on host (matches `pack_nemochonk_flash.py`)."""
    E_src = len(experts_gu_full)
    assert len(experts_dn_full) == E_src
    E = int(replicate_to) if replicate_to else E_src
    assert E % chips == 0 and I_full % n_slices == 0
    if E > E_src:
        assert E_src % banks == 0 and E_src % chips == 0, (E_src, banks, chips)

    I_sub = I_full // n_slices
    it = I_sub // TILE
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    gu_ps_use = int(gu_ps) if gu_ps is not None else default_gu_ps(pairs * TILE, banks)
    bank_cols_pre = dn_bank_cols(H, banks)
    dn_cpb_use = int(dn_cpb) if dn_cpb is not None else min(10, min(nc for _, nc in bank_cols_pre))
    bank_cols, core_slices, _nc_max, _r_act = _validate_dn_kernel_constraints(
        H, I_sub, banks, dn_cpb_use, group_size
    )
    gu_r = 256
    dn_r = 256

    out_slices: list[dict[str, Any]] = []
    n_workers = min(max(1, int(workers)), max(1, os.cpu_count() or 1))
    codecs_full = [int(experts_gu_full[e % E_src]["codec"]) for e in range(E)]
    codecs_dn_full = [int(experts_dn_full[e % E_src]["codec"]) for e in range(E)]

    for s in range(n_slices):
        r0, r1 = s * I_sub, (s + 1) * I_sub
        gu_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(banks)] for _ in range(chips)]
        dn_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(banks)] for _ in range(chips)]
        gu_off = [[0] * banks for _ in range(chips)]
        dn_off = [[0] * banks for _ in range(chips)]
        gu_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)
        dn_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)
        gu_meta[:, :, 0] = CODEC_SKIP
        dn_meta[:, :, 0] = CODEC_SKIP

        def _enc(e: int, r0: int = r0, r1: int = r1):
            gpb = _encode_gu_slice_banks(
                experts_gu_full[e],
                e,
                H=H,
                I_sub=I_sub,
                r0=r0,
                r1=r1,
                I_full=I_full,
                banks=banks,
                gu_ps=gu_ps_use,
                act_mode=act_mode,
                group_size=group_size,
            )
            dpb = _encode_dn_slice_banks(
                experts_dn_full[e],
                r0=r0,
                r1=r1,
                bank_cols=bank_cols,
                core_slices=core_slices,
                group_size=group_size,
            )
            return e, gpb, dpb

        if n_workers > 1 and E_src >= 4:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                encoded = list(pool.map(_enc, range(E_src)))
        else:
            encoded = [_enc(e) for e in range(E_src)]

        for e, gpb, dpb in encoded:
            rank = e % chips
            for b, (cd, wb, sb, hb) in enumerate(gpb):
                gu_off[rank][b], woff, soff, hoff = _append_bank_entry(gu_chunks[rank][b], gu_off[rank][b], wb, sb, hb)
                row = e * banks + b
                gu_meta[rank, row, 0] = cd
                gu_meta[rank, row, 1] = woff
                gu_meta[rank, row, 2] = soff
                gu_meta[rank, row, 3] = hoff
            for b, (cd, wb, sb, hb) in enumerate(dpb):
                dn_off[rank][b], woff, soff, hoff = _append_bank_entry(dn_chunks[rank][b], dn_off[rank][b], wb, sb, hb)
                row = e * banks + b
                dn_meta[rank, row, 0] = cd
                dn_meta[rank, row, 1] = woff
                dn_meta[rank, row, 2] = soff
                dn_meta[rank, row, 3] = hoff

        gu_raw_ranks, dn_raw_ranks = [], []
        gu_max_all = dn_max_all = 0
        for r in range(chips):
            gb, go = _replicate_rank_banks(gu_chunks[r], gu_off[r], gu_meta[r], E_src=E_src, E=E, banks=banks)
            db, do = _replicate_rank_banks(dn_chunks[r], dn_off[r], dn_meta[r], E_src=E_src, E=E, banks=banks)
            gu_raw_ranks.append(gb)
            dn_raw_ranks.append(db)
            gu_max_all = max(gu_max_all, max(go))
            dn_max_all = max(dn_max_all, max(do))

        gu_wrow = align64(-(-gu_max_all // gu_r))
        dn_wrow = align64(-(-dn_max_all // dn_r))
        gu_bsize = gu_r * gu_wrow
        dn_bsize = dn_r * dn_wrow

        gu_ranks, dn_ranks = [], []
        for r in range(chips):
            gflats, dflats = [], []
            for b in range(banks):
                gc = gu_raw_ranks[r][b]
                if int(gc.numel()) < gu_bsize:
                    gc = torch.cat([gc, torch.zeros(gu_bsize - int(gc.numel()), dtype=torch.uint8)])
                gflats.append(gc.reshape(gu_r, gu_wrow))
                dc = dn_raw_ranks[r][b]
                if int(dc.numel()) < dn_bsize:
                    dc = torch.cat([dc, torch.zeros(dn_bsize - int(dc.numel()), dtype=torch.uint8)])
                dflats.append(dc.reshape(dn_r, dn_wrow))
            gu_ranks.append(torch.stack(gflats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous().numpy())
            dn_ranks.append(torch.stack(dflats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous().numpy())

        out_slices.append(
            {
                "gu": np.ascontiguousarray(np.stack(gu_ranks, axis=0)),
                "gu_meta": np.ascontiguousarray(gu_meta.view(np.uint8).reshape(chips, E * banks, 64)),
                "dn": np.ascontiguousarray(np.stack(dn_ranks, axis=0)),
                "dn_meta": np.ascontiguousarray(dn_meta.view(np.uint8).reshape(chips, E * banks, 64)),
                "meta": {
                    "sharding": "ep",
                    "slice": s,
                    "H": H,
                    "I": I_sub,
                    "I_full": I_full,
                    "E": E,
                    "E_loc": E // chips,
                    "chips": chips,
                    "banks": banks,
                    "gu_ps": gu_ps_use,
                    "dn_cpb": dn_cpb_use,
                    "act_mode": act_mode,
                    "group_size": group_size,
                    "gu_r": gu_r,
                    "dn_r": dn_r,
                    "gu_wrow": gu_wrow,
                    "dn_wrow": dn_wrow,
                    "codecs": codecs_full,
                    "codecs_dn": codecs_dn_full,
                },
            }
        )
    return out_slices


def transcode_ep4_slices_to_tp4i_arrays(
    slice_metas: Sequence[dict[str, Any]],
    slice_raws: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Zero-requantization transcode of `chips` EP slice sidecars into one `TP4_I` layer.

    Each EP slice `s` holds `E` experts sharded across EP ranks `e % chips`. Gathering all EP ranks
    of slice `s` produces chip `s`'s `TP4_I` rank payload (all `E` experts for width slice `s`),
    copying every packed weight, scale, and hi-bit blob byte-for-byte while streaming one slice at
    a time to keep peak host RAM bounded.
    """
    chips = len(slice_metas)
    if chips not in (2, 4) or len(slice_raws) != chips:
        raise ValueError(
            f"Expected 2 or 4 matching EP slice metas and raw buffers, got {chips} and {len(slice_raws)}"
        )

    m0 = slice_metas[0]
    H = int(m0["H"])
    I_sub = int(m0["I"])
    E = int(m0["E"])
    banks = int(m0["banks"])
    act_mode = str(m0.get("act_mode", "clamped_relu2"))
    default_ps = default_gu_ps((I_sub // 2) if act_mode == "clamped_relu2" else I_sub, banks)
    gu_ps = int(m0.get("gu_ps", default_ps))
    dn_cpb = int(m0.get("dn_cpb", 6))
    group_size = int(m0.get("group_size", GROUP_G))
    I_full = I_sub * chips

    validate_tp4i_shape(H, I_full, E, chips, act_mode=act_mode, banks=banks, group_size=group_size, dn_cpb=dn_cpb)
    for s, m in enumerate(slice_metas):
        if (
            int(m["H"]),
            int(m["I"]),
            int(m["E"]),
            int(m.get("chips", chips)),
            int(m["banks"]),
            int(m.get("gu_ps", gu_ps)),
            int(m.get("dn_cpb", dn_cpb)),
            str(m.get("act_mode", act_mode)),
            int(m.get("group_size", group_size)),
        ) != (H, I_sub, E, chips, banks, gu_ps, dn_cpb, act_mode, group_size):
            raise ValueError(f"EP slice {s} metadata does not match slice 0")

    kt = H // TILE
    it = I_sub // TILE
    gt = group_size // TILE
    pairs = (it // 2) if act_mode == "clamped_relu2" else it
    q_p, r_p = divmod(pairs, banks)
    bank_cols = dn_bank_cols(H, banks)
    gu_r = 256
    dn_r = 256

    def _slice_tensor(meta: dict[str, Any], raw: np.ndarray, name: str) -> np.ndarray:
        t = meta["tensors"][name]
        return raw[t["off"] : t["off"] + t["nbytes"]].reshape(t["shape"])

    # Pass 1: inspect tiny metadata tables only (no weight copies) & compute exact per-(rank, bank) sizes.
    gu_totals = [[0] * banks for _ in range(chips)]
    dn_totals = [[0] * banks for _ in range(chips)]
    meta_views: list[tuple[np.ndarray, np.ndarray]] = []
    for s in range(chips):
        m, raw = slice_metas[s], slice_raws[s]
        gum_u32 = np.frombuffer(
            np.ascontiguousarray(_slice_tensor(m, raw, "gu_meta")).tobytes(), dtype=np.uint32
        ).reshape(chips, E, banks, 16)
        dnm_u32 = np.frombuffer(
            np.ascontiguousarray(_slice_tensor(m, raw, "dn_meta")).tobytes(), dtype=np.uint32
        ).reshape(chips, E, banks, 16)
        meta_views.append((gum_u32, dnm_u32))

        for e in range(E):
            ep_r = e % chips
            for b in range(banks):
                cd_g = int(gum_u32[ep_r, e, b, 0])
                if cd_g == CODEC_SKIP:
                    raise ValueError(f"EP slice {s}: expert {e} missing on expected EP rank {ep_r} bank {b} (gu)")
                rk = (b + banks - (e % banks)) % banks
                bp = q_p + (1 if rk < r_p else 0)
                wb, sb, hb = bank_blob_lengths(kt, 2 * bp, cd_g, gt=gt)
                wpad, spad, hpad = align64(wb), (align64(sb) if sb else 0), (align64(hb) if hb else 0)
                woff, soff, hoff = int(gum_u32[ep_r, e, b, 1]), int(gum_u32[ep_r, e, b, 2]), int(gum_u32[ep_r, e, b, 3])
                if sb and soff != woff + wpad:
                    raise ValueError(f"EP slice {s} gu e={e} b={b}: soff={soff} != woff+wpad={woff + wpad}")
                if hb and hoff != soff + spad:
                    raise ValueError(f"EP slice {s} gu e={e} b={b}: hoff={hoff} != soff+spad={soff + spad}")
                gu_totals[s][b] += wpad + spad + hpad

                cd_d = int(dnm_u32[ep_r, e, b, 0])
                if cd_d == CODEC_SKIP:
                    raise ValueError(f"EP slice {s}: expert {e} missing on expected EP rank {ep_r} bank {b} (dn)")
                bnc = bank_cols[b][1]
                wb, sb, hb = bank_blob_lengths(it, bnc, cd_d, gt=gt)
                wpad, spad, hpad = align64(wb), (align64(sb) if sb else 0), (align64(hb) if hb else 0)
                woff, soff, hoff = int(dnm_u32[ep_r, e, b, 1]), int(dnm_u32[ep_r, e, b, 2]), int(dnm_u32[ep_r, e, b, 3])
                if sb and soff != woff + wpad:
                    raise ValueError(f"EP slice {s} dn e={e} b={b}: soff={soff} != woff+wpad={woff + wpad}")
                if hb and hoff != soff + spad:
                    raise ValueError(f"EP slice {s} dn e={e} b={b}: hoff={hoff} != soff+spad={soff + spad}")
                dn_totals[s][b] += wpad + spad + hpad

    gu_wrow = align_wrow(-(-max(max(row) for row in gu_totals) // gu_r))
    dn_wrow = align_wrow(-(-max(max(row) for row in dn_totals) // dn_r))
    gu_bsize = gu_r * gu_wrow
    dn_bsize = dn_r * dn_wrow

    gu_stack = np.zeros((chips, gu_r, banks * gu_wrow), dtype=np.uint8)
    dn_stack = np.zeros((chips, dn_r, banks * dn_wrow), dtype=np.uint8)
    gu_meta_out = np.zeros((chips, E, banks, 16), dtype=np.uint32)
    dn_meta_out = np.zeros((chips, E, banks, 16), dtype=np.uint32)

    # Pass 2: stream one slice `s` at a time (gu then dn) into TP4_I rank `s`.
    codecs_gu: list[int] = []
    codecs_dn: list[int] = []
    for s in range(chips):
        m, raw = slice_metas[s], slice_raws[s]
        gum_u32, dnm_u32 = meta_views[s]
        s_gu_r, s_gu_w = int(m["gu_r"]), int(m["gu_wrow"])
        gu_lin = np.ascontiguousarray(
            _slice_tensor(m, raw, "gu")
            .reshape(chips, s_gu_r, banks, s_gu_w)
            .transpose(0, 2, 1, 3)
            .reshape(chips, banks, s_gu_r * s_gu_w)
        )
        gu_rank_banks = np.zeros((banks, gu_bsize), dtype=np.uint8)
        g_cur = [0] * banks
        for e in range(E):
            ep_r = e % chips
            if s == 0:
                codecs_gu.append(int(gum_u32[ep_r, e, 0, 0]))
                codecs_dn.append(int(dnm_u32[ep_r, e, 0, 0]))
            for b in range(banks):
                cd_g = int(gum_u32[ep_r, e, b, 0])
                rk = (b + banks - (e % banks)) % banks
                bp = q_p + (1 if rk < r_p else 0)
                wb, sb, hb = bank_blob_lengths(kt, 2 * bp, cd_g, gt=gt)
                wpad, spad, hpad = align64(wb), (align64(sb) if sb else 0), (align64(hb) if hb else 0)
                src_off = int(gum_u32[ep_r, e, b, 1])
                dst_off = g_cur[b]
                span = wpad + spad + hpad
                gu_rank_banks[b, dst_off : dst_off + span] = gu_lin[ep_r, b, src_off : src_off + span]
                gu_meta_out[s, e, b, 0] = cd_g
                gu_meta_out[s, e, b, 1] = dst_off
                gu_meta_out[s, e, b, 2] = (dst_off + wpad) if sb else 0
                gu_meta_out[s, e, b, 3] = (dst_off + wpad + spad) if hb else 0
                g_cur[b] += span
        gu_stack[s] = (
            gu_rank_banks.reshape(banks, gu_r, gu_wrow).transpose(1, 0, 2).reshape(gu_r, banks * gu_wrow)
        )
        del gu_lin, gu_rank_banks

        s_dn_r, s_dn_w = int(m["dn_r"]), int(m["dn_wrow"])
        dn_lin = np.ascontiguousarray(
            _slice_tensor(m, raw, "dn")
            .reshape(chips, s_dn_r, banks, s_dn_w)
            .transpose(0, 2, 1, 3)
            .reshape(chips, banks, s_dn_r * s_dn_w)
        )
        dn_rank_banks = np.zeros((banks, dn_bsize), dtype=np.uint8)
        d_cur = [0] * banks
        for e in range(E):
            ep_r = e % chips
            for b in range(banks):
                cd_d = int(dnm_u32[ep_r, e, b, 0])
                bnc = bank_cols[b][1]
                wb, sb, hb = bank_blob_lengths(it, bnc, cd_d, gt=gt)
                wpad, spad, hpad = align64(wb), (align64(sb) if sb else 0), (align64(hb) if hb else 0)
                src_off = int(dnm_u32[ep_r, e, b, 1])
                dst_off = d_cur[b]
                span = wpad + spad + hpad
                dn_rank_banks[b, dst_off : dst_off + span] = dn_lin[ep_r, b, src_off : src_off + span]
                dn_meta_out[s, e, b, 0] = cd_d
                dn_meta_out[s, e, b, 1] = dst_off
                dn_meta_out[s, e, b, 2] = (dst_off + wpad) if sb else 0
                dn_meta_out[s, e, b, 3] = (dst_off + wpad + spad) if hb else 0
                d_cur[b] += span
        dn_stack[s] = (
            dn_rank_banks.reshape(banks, dn_r, dn_wrow).transpose(1, 0, 2).reshape(dn_r, banks * dn_wrow)
        )
        del dn_lin, dn_rank_banks

    gum_stack = np.ascontiguousarray(gu_meta_out.view(np.uint8).reshape(chips, E * banks, 64))
    dnm_stack = np.ascontiguousarray(dn_meta_out.view(np.uint8).reshape(chips, E * banks, 64))

    out_meta: dict[str, Any] = {
        "sharding": "tp4_i",
        "H": H,
        "I": I_sub,
        "I_full": I_full,
        "E": E,
        "E_loc": E,
        "chips": chips,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "act_mode": act_mode,
        "group_size": group_size,
        "gu_r": gu_r,
        "dn_r": dn_r,
        "gu_wrow": gu_wrow,
        "dn_wrow": dn_wrow,
        "codecs": m0.get("codecs", codecs_gu),
        "codecs_dn": m0.get("codecs_dn", codecs_dn),
        "calibrated": bool(m0.get("calibrated", False)),
        "calib_sha256": m0.get("calib_sha256"),
    }
    return {"gu": gu_stack, "gu_meta": gum_stack, "dn": dn_stack, "dn_meta": dnm_stack, "meta": out_meta}


def check_sidecar_size(path: Path, meta: dict[str, Any]) -> None:
    """Refuse a file that ends before its last tensor, as an interrupted write leaves it."""
    ranges = []
    for name in ("gu", "gu_meta", "dn", "dn_meta"):
        tensor = meta["tensors"][name]
        start, length = tensor["off"], tensor["nbytes"]
        if start < 0 or length < 0 or length != math.prod(tensor["shape"]):
            raise ValueError(f"{path}: invalid {name} byte range")
        ranges.append((start, start + length, name))
    end = 0
    for start, stop, name in sorted(ranges):
        if start < end:
            raise ValueError(f"{path}: overlapping {name} byte range")
        end = stop
    size = path.stat().st_size
    if size < end:
        raise ValueError(f"{path}: expected {end} bytes, found {size}")


def check_sidecar(path: Path, meta: dict[str, Any]) -> None:
    check_sidecar_size(path, meta)
    digest = meta.get("payload_sha256")
    if digest:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"{path}: TP4_I payload checksum mismatch")


def write_tp4i_sidecar(
    out_prefix: str | Path,
    packed: dict[str, Any],
    *,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write `{out_prefix}.bh_tp4i.bin` and `{out_prefix}.bh_tp4i.json` atomically."""
    pref = Path(out_prefix)
    pref.parent.mkdir(parents=True, exist_ok=True)
    bin_path = Path(f"{pref}.bh_tp4i.bin")
    json_path = Path(f"{pref}.bh_tp4i.json")

    tensors_meta: dict[str, Any] = {}
    off_b = 0
    tmp_bin = Path(f"{bin_path}.tmp")
    digest = hashlib.sha256()
    with tmp_bin.open("wb") as fb:
        for name in ("gu", "gu_meta", "dn", "dn_meta"):
            arr = np.ascontiguousarray(packed[name], dtype=np.uint8)
            mv = memoryview(arr).cast("B")
            tensors_meta[name] = {
                "off": off_b,
                "nbytes": mv.nbytes,
                "shape": list(arr.shape),
                "dtype": "uint8",
            }
            fb.write(mv)
            digest.update(mv)
            off_b += mv.nbytes
    json_path.unlink(missing_ok=True)
    weight_sums.forget(bin_path)
    os.replace(tmp_bin, bin_path)

    meta = {**packed["meta"], **(extra_meta or {}), "tensors": tensors_meta, "payload_sha256": digest.hexdigest()}
    tmp_json = Path(f"{json_path}.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_json, json_path)
    return bin_path, json_path


def read_tp4i_sidecar(tp4i_prefix: str | Path) -> dict[str, Any]:
    """Load `{tp4i_prefix}.bh_tp4i.{json,bin}` into host uint8 arrays + metadata."""
    pref = str(tp4i_prefix)
    if pref.endswith(".bh_tp4i.json"):
        pref = pref[: -len(".bh_tp4i.json")]
    elif pref.endswith(".bh_tp4i.bin"):
        pref = pref[: -len(".bh_tp4i.bin")]
    json_path = Path(f"{pref}.bh_tp4i.json")
    bin_path = Path(f"{pref}.bh_tp4i.bin")
    meta = json.loads(json_path.read_text())
    check_sidecar_size(bin_path, meta)
    parts = {name: weight_sums.part(bin_path, meta["tensors"][name], name, copy=True) for name in weight_sums.PARTS}
    return {**parts, "meta": meta}


SLICES_LAYOUT = "tp4_i-slices"


def transcode_ep4_slice_files(slice_prefixes: Sequence[str | Path]) -> dict[str, Any]:
    """The TP4_I layer of the EP slice images, one per chip."""
    chips = len(slice_prefixes)
    paths = [Path(f"{prefix}.bh_ep{chips}.bin") for prefix in slice_prefixes]
    metas = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
    for path, meta in zip(paths, metas):
        check_sidecar_size(path, meta)

    def transcode():
        packed = transcode_ep4_slices_to_tp4i_arrays(metas, [weight_sums.whole(p, m) for p, m in zip(paths, metas)])
        return tuple(packed[name] for name in weight_sums.PARTS), packed

    return weight_sums.derived(paths[0], SLICES_LAYOUT, transcode)[1]


def transcode_ep4_layer_files(
    slice_prefixes: Sequence[str | Path],
    out_prefix: str | Path,
    *,
    chips: int = 4,
    sublayer: int | None = None,
) -> dict[str, Any]:
    """Transcode `chips` EP slice sidecars on disk directly to `{out_prefix}.bh_tp4i.{bin,json}`."""
    if len(slice_prefixes) != chips:
        raise ValueError(f"Expected {chips} EP slice prefixes, got {len(slice_prefixes)}")
    packed = transcode_ep4_slice_files(slice_prefixes)
    write_tp4i_sidecar(out_prefix, packed)

    m = packed["meta"]
    codecs = m["codecs"]
    codecs_dn = m.get("codecs_dn", codecs)
    manifest_path = Path(f"{out_prefix}.json")
    manifest_tmp = Path(f"{manifest_path}.tmp")
    manifest = {
        "H": m["H"],
        "I": m["I"],
        "I_full": m["I_full"],
        "E": m["E"],
        "chips": m["chips"],
        "sharding": "tp4_i",
        "act_mode": m["act_mode"],
        "s3_count": sum(1 for c in codecs if c == CODEC_S3K),
        "codecs": codecs,
        "codecs_dn": codecs_dn,
        "s3_count_dn": sum(1 for c in codecs_dn if c == CODEC_S3K),
        "calibrated": bool(m.get("calibrated", False)),
        "calib_sha256": m.get("calib_sha256"),
    }
    if sublayer is not None:
        manifest["sublayer"] = int(sublayer)
    manifest_tmp.write_text(json.dumps(manifest) + "\n")
    os.replace(manifest_tmp, manifest_path)

    per_chip_bytes = (
        int(m["banks"]) * (int(m["gu_r"]) * int(m["gu_wrow"]) + int(m["dn_r"]) * int(m["dn_wrow"]))
        + int(m["E"]) * int(m["banks"]) * 128
    )
    return {"meta": m, "per_chip_bytes": per_chip_bytes}


def pack_tp4i_from_mckp_file(
    mckp_prefix: str | Path,
    *,
    H: int,
    I_full: int,
    E: int,
    chips: int,
    banks: int,
    gu_ps: int | None,
    dn_cpb: int,
    act_mode: str | None,
    workers: int = 8,
) -> dict[str, Any]:
    """Slice an unpacked `.mckp.{json,bin}` file along `I_full` into `TP4_I` rank buffers."""
    pref = str(mckp_prefix)
    bin_path = Path(pref if pref.endswith(".bin") else f"{pref}.bin")
    meta_path = Path(pref[:-4] + ".json" if pref.endswith(".bin") else f"{pref}.json")
    manifest = json.loads(meta_path.read_text())
    if (int(manifest["H"]), int(manifest["I"]), int(manifest["E"])) != (H, I_full, E):
        raise ValueError(f"{meta_path}: expected an MCKP layer with H={H}, I={I_full}, E={E}")
    mode = act_mode or str(manifest.get("act_mode", "swiglu"))
    weight_sums.unlisted()
    mv = memoryview(np.memmap(bin_path, dtype=np.uint8, mode="r"))
    recs_by_e = {int(r["e"]): r for r in manifest["records"]}
    gu_rows = I_full if mode == "clamped_relu2" else 2 * I_full

    def _unbitpack(buf: memoryview, n_elems: int, codec: int) -> torch.Tensor:
        n_lo = n_elems // 4
        lo = np.frombuffer(buf[:n_lo], dtype=np.uint8)
        out = np.empty(n_elems, dtype=np.uint8)
        for j in range(4):
            out[j::4] = (lo >> (2 * j)) & 3
        if codec == CODEC_S3K:
            hi = np.unpackbits(np.frombuffer(buf[n_lo:], dtype=np.uint8), bitorder="little")
            out |= hi << 2
        return torch.from_numpy(out)

    def read_expert(e):
        r = recs_by_e[e]
        codec = int(r["codec"])
        off = int(r["off"])
        l_qgu, l_sgu, l_qdn, l_sdn = [int(x) for x in r["lens"]]
        p0 = off
        p1 = p0 + l_qgu
        p2 = p1 + l_sgu
        p3 = p2 + l_qdn
        p4 = p3 + l_sdn
        q_gu = _unbitpack(mv[p0:p1], gu_rows * H, codec).reshape(gu_rows, H)
        sc_gu = (
            torch.from_numpy(np.frombuffer(mv[p1:p2], dtype=np.uint16).copy())
            .view(torch.bfloat16)
            .reshape(gu_rows, H // GROUP_G)
        )
        q_dn = _unbitpack(mv[p2:p3], H * I_full, codec).reshape(H, I_full)
        sc_dn = (
            torch.from_numpy(np.frombuffer(mv[p3:p4], dtype=np.uint16).copy())
            .view(torch.bfloat16)
            .reshape(H, I_full // GROUP_G)
        )
        return {"codec": codec, "q": q_gu, "scales": sc_gu}, {"codec": codec, "q": q_dn, "scales": sc_dn}

    codecs = [int(recs_by_e[e]["codec"]) for e in range(E)]
    if any(c not in (CODEC_S2K, CODEC_S3K) for c in codecs):
        raise ValueError(f"{meta_path}: TP4_I MCKP requires S2_K or S3_K codes")
    shape = validate_tp4i_shape(
        H, I_full, E, chips, act_mode=mode, banks=banks, dn_cpb=dn_cpb
    )
    if gu_ps is not None:
        _validate_gu_kernel_constraints(shape["kt"], shape["pairs"], banks, gu_ps)
        shape["gu_ps"] = gu_ps
    return _pack_tp4i_experts(shape, codecs, codecs, read_expert, workers=workers)


def upload_packed_layer(
    device,
    packed: dict[str, Any],
    *,
    dn_cpb_override: int | None = None,
    alloc_inv_sxd: bool = False,
    prefill: tuple[int, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Upload host-packed `TP4_I` or `EP` rank buffers to Blackhole DRAM (<= 32 KiB sharded pages)."""
    m = packed["meta"]
    H = int(m["H"])
    I_loc = int(m["I"])
    I_full = int(m.get("I_full", I_loc))
    E = int(m["E"])
    chips = int(m["chips"])
    banks = int(m["banks"])
    gu_ps = int(m["gu_ps"])
    stored_cpb = int(m["dn_cpb"])
    act_mode = str(m.get("act_mode", "swiglu"))
    group_size = int(m.get("group_size", GROUP_G))
    sharding = str(m.get("sharding", "tp4_i"))
    gu_r, gu_wrow = int(m["gu_r"]), int(m["gu_wrow"])
    dn_r, dn_wrow = int(m["dn_r"]), int(m["dn_wrow"])

    pairs = I_loc // (2 * TILE if act_mode == "clamped_relu2" else TILE)
    _validate_gu_kernel_constraints(H // TILE, pairs, banks, gu_ps)
    dn_cpb = int(dn_cpb_override) if dn_cpb_override is not None else stored_cpb
    bank_cols, core_slices, _nc_max, _r_act = _validate_dn_kernel_constraints(
        H, I_loc, banks, dn_cpb, group_size
    )
    if dn_layout_width(stored_cpb, bank_cols) != dn_layout_width(dn_cpb, bank_cols):
        raise ValueError(
            f"Packed dn_cpb={stored_cpb} (layout width {dn_layout_width(stored_cpb, bank_cols)}) "
            f"is incompatible with requested dn_cpb={dn_cpb} ({dn_layout_width(dn_cpb, bank_cols)})"
        )

    from tt_strata.format.mckp_metadata import validate_banked_codecs

    decode_only = int(m.get("mckp_decode_only", 0))
    gu_declared = m.get("codecs")
    routed_codecs, local_experts = validate_banked_codecs(
        packed["gu_meta"], packed["dn_meta"], label=f"Strata {sharding} image",
        experts=E, banks=banks, chips=chips, decode_only=decode_only, sharding=sharding,
        gu_declared=gu_declared, dn_declared=m.get("codecs_dn", gu_declared),
        prefill=prefill,
    )

    import ttnn

    from tt_strata.kernels import strata_moe as sm

    grid = sm._bank_grid(banks)
    shard = {"mesh_mapper": ttnn.ShardTensorToMesh(device, dim=0)} if chips > 1 else {}
    replicate = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if chips > 1 else {}

    def _upload(arr_np: np.ndarray, memory_config):
        t = torch.from_numpy(arr_np[0] if (chips == 1 and arr_np.ndim == 3) else arr_np)
        return ttnn.from_torch(
            t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config, **shard
        )

    gu_arr, gu_r_up, gu_w_up = small_page_sharded_layout(packed["gu"], gu_r, gu_wrow, banks)
    gu_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (gu_r_up, gu_w_up), ttnn.ShardOrientation.ROW_MAJOR),
    )
    gu_dev = _upload(gu_arr, gu_mc)
    ttnn.synchronize_device(device)
    del gu_arr

    gu_meta_dev = _upload(packed["gu_meta"], ttnn.DRAM_MEMORY_CONFIG)

    dn_arr, dn_r_up, dn_w_up = small_page_sharded_layout(packed["dn"], dn_r, dn_wrow, banks)
    dn_mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (dn_r_up, dn_w_up), ttnn.ShardOrientation.ROW_MAJOR),
    )
    dn_dev = _upload(dn_arr, dn_mc)
    ttnn.synchronize_device(device)
    del dn_arr

    dn_meta_dev = _upload(packed["dn_meta"], ttnn.DRAM_MEMORY_CONFIG)
    inv_sxd_dev = (
        ttnn.from_torch(
            torch.ones((E, I_loc), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **replicate,
        )
        if alloc_inv_sxd
        else None
    )
    ttnn.synchronize_device(device)

    meta_bytes = E * banks * 128
    per_chip_bytes = (
        banks * (gu_r_up * gu_w_up + dn_r_up * dn_w_up)
        + meta_bytes
        + (E * I_loc * 2 if alloc_inv_sxd else 0)
    )
    return {
        "sharding": sharding,
        "E": E,
        "E_loc": E if sharding == "tp4_i" else local_experts,
        "chips": chips,
        "H": H,
        "I": I_loc,
        "I_full": I_full,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "bank_cols": bank_cols,
        "core_slices": core_slices,
        "gu": gu_dev,
        "gu_meta": gu_meta_dev,
        "dn": dn_dev,
        "dn_meta": dn_meta_dev,
        "inv_sxd": inv_sxd_dev,
        "inv_sxd_unit": True,
        "is_bfp4_only": routed_codecs == {CODEC_BFP4_R},
        "routed_codecs": routed_codecs,
        "mckp_decode_only": decode_only,
        "act_mode": act_mode,
        "gu_pair_tail": False,
        "group_size": group_size,
        "gt": group_size // TILE,
        "meta_bytes": meta_bytes,
        "per_chip_bytes": per_chip_bytes,
        "total_bytes": per_chip_bytes * chips,
    }


def pack_layer_tp4i_from_mixed_store(
    device,
    tp4i_prefix: str | Path | None = None,
    *,
    ep4_slice_prefixes: Sequence[str | Path] | None = None,
    mckp_prefix: str | Path | None = None,
    H: int = 1536,
    I_full: int = 7168,
    E: int = 512,
    chips: int = 4,
    gu_ps: int | None = None,
    dn_cpb: int = 6,
    max_banks: int | None = None,
    act_mode: str = "clamped_relu2",
    alloc_inv_sxd: bool = False,
) -> dict[str, Any]:
    """Load one `TP4_I` MoE layer onto a `1 x chips` Blackhole mesh.

    Resolution order:
      1. Fast-DMA prepacked `{tp4i_prefix}.bh_tp4i.{json,bin}` sidecar if present and matching.
      2. Zero-requantization host transcode from `chips` existing `{slice}.bh_ep{chips}.{json,bin}` files.
      3. Direct width-slicing of an unpacked `{mckp_prefix}.{json,bin}` file.
    """
    from tt_strata.kernels import strata_moe as sm

    banks = sm._dram_banks(device, max_banks)
    dn_cpb_use = int(os.environ.get("STRATA_DN_CPB", str(dn_cpb)))
    shape = validate_tp4i_shape(H, I_full, E, chips, act_mode=act_mode, banks=banks, dn_cpb=dn_cpb_use)
    I_loc = shape["I_loc"]
    bank_cols = shape["bank_cols"]
    gu_ps_want = int(gu_ps) if gu_ps is not None else shape["gu_ps"]

    bad_tp4i = None
    if tp4i_prefix is not None:
        pref = str(tp4i_prefix)
        tp_json = Path(f"{pref}.bh_tp4i.json")
        tp_bin = Path(f"{pref}.bh_tp4i.bin")
        if tp_json.is_file() and tp_bin.is_file():
            try:
                loaded = read_tp4i_sidecar(pref)
                m = loaded["meta"]
                stored_cpb = int(m.get("dn_cpb", dn_cpb_use))
                matches = (
                    int(m["banks"]) == banks
                    and int(m["H"]) == H
                    and int(m["I"]) == I_loc
                    and int(m["E"]) == E
                    and int(m.get("chips", chips)) == chips
                    and str(m.get("act_mode", act_mode)) == act_mode
                    and int(m.get("gu_ps", gu_ps_want)) == gu_ps_want
                    and dn_layout_width(stored_cpb, bank_cols) == dn_layout_width(dn_cpb_use, bank_cols)
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                bad_tp4i = exc
            else:
                if matches:
                    return upload_packed_layer(device, loaded, dn_cpb_override=dn_cpb_use, alloc_inv_sxd=alloc_inv_sxd)
                del loaded

    bad_ep4 = None
    if ep4_slice_prefixes is not None and len(ep4_slice_prefixes) == chips:
        try:
            packed = transcode_ep4_slice_files(ep4_slice_prefixes)
        except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
            bad_ep4 = exc
        else:
            if bad_tp4i is not None:
                print(f"Ignoring bad TP4_I sidecar and using EP4: {bad_tp4i}", flush=True)
            return upload_packed_layer(device, packed, dn_cpb_override=dn_cpb_use, alloc_inv_sxd=alloc_inv_sxd)

    if mckp_prefix is not None:
        packed = pack_tp4i_from_mckp_file(
            mckp_prefix,
            H=H,
            I_full=I_full,
            E=E,
            chips=chips,
            banks=banks,
            gu_ps=gu_ps_want,
            dn_cpb=dn_cpb_use,
            act_mode=act_mode,
        )
        P = upload_packed_layer(device, packed, dn_cpb_override=dn_cpb_use, alloc_inv_sxd=alloc_inv_sxd)
        del packed
        return P

    if bad_tp4i is not None and bad_ep4 is not None:
        raise ValueError(f"Cannot load {tp4i_prefix}: {bad_tp4i}; EP4 fallback also failed: {bad_ep4}") from bad_ep4
    if bad_tp4i is not None:
        raise ValueError(f"Cannot load {tp4i_prefix}: {bad_tp4i}") from bad_tp4i
    if bad_ep4 is not None and not isinstance(bad_ep4, FileNotFoundError):
        raise ValueError(f"Cannot load EP4 fallback: {bad_ep4}") from bad_ep4
    raise FileNotFoundError(
        f"No TP4_I sidecar ({tp4i_prefix}.bh_tp4i.{{json,bin}}), EP{chips} slice sidecars, or .mckp file found"
    )
