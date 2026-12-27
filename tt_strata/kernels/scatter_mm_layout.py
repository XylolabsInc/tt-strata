# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-importable work partitioning and L1 CB budget planner for `bh_moe_scatter_mm.cpp`.

Kept free of `ttnn` and `torch` imports so host-only unit tests can verify layout,
load balance, tile indexing, and L1 circular-buffer budgets without device libraries.
"""

from __future__ import annotations

from dataclasses import dataclass

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096
SCR_PAGE = 4096

MAX_SCATTER_MM_T = 2048
MAX_SCATTER_MM_BUCKETS = 1024

S_SLOTS = 32
K_GRP = 32
META_PAGES = 4
OUT_PAGES = 8
MAX_CB_BUDGET_BYTES = 1_363_148  # ~1.3 MiB per worker core


def align64(n: int) -> int:
    return (n + 63) & ~63


def bf16_tile_elem_idx(row: int, col: int) -> int:
    """Element index (0..1023) of `(row, col)` in a 32x32 4-face TT-Metal BF16 tile."""
    if not (0 <= row < TILE and 0 <= col < TILE):
        raise ValueError(f"Tile coordinate out of range: ({row}, {col})")
    return ((row & 16) << 5) | ((col & 16) << 4) | ((row & 15) << 4) | (col & 15)


def scratch_layout_bytes(max_buckets: int) -> dict[str, int]:
    """Exact byte offsets and total size inside BRISC `cb_scr`, matching `bh_moe_scatter_mm.cpp`."""
    if not (1 <= max_buckets <= MAX_SCATTER_MM_BUCKETS):
        raise ValueError(f"max_buckets={max_buckets} out of [1, {MAX_SCATTER_MM_BUCKETS}]")
    hdr_off = 0
    desc_off = 128
    bw_off = desc_off + align64(max_buckets * 128)
    mask_off = bw_off + align64(max_buckets * 64)
    act_off = mask_off + align64(max_buckets * 8)
    inv_off = act_off + align64(max_buckets * 2)
    dirty_cnt_off = inv_off + align64(max_buckets)
    dirty_idx_off = dirty_cnt_off + align64(S_SLOTS * 4)
    stg_idx_off = dirty_idx_off + align64(S_SLOTS * 64)
    stg_val_off = stg_idx_off + 256
    total_bytes = stg_val_off + 256
    pages = (total_bytes + SCR_PAGE - 1) // SCR_PAGE
    return {
        "hdr_off": hdr_off,
        "desc_off": desc_off,
        "bw_off": bw_off,
        "mask_off": mask_off,
        "act_off": act_off,
        "inv_off": inv_off,
        "dirty_cnt_off": dirty_cnt_off,
        "dirty_idx_off": dirty_idx_off,
        "stg_idx_off": stg_idx_off,
        "stg_val_off": stg_val_off,
        "total_bytes": total_bytes,
        "pages": pages,
        "alloc_bytes": pages * SCR_PAGE,
    }


def scratch_pages(max_buckets: int) -> int:
    return scratch_layout_bytes(max_buckets)["pages"]


def segments_for_span(tile_start: int, tile_count: int, rt_cnt: int) -> tuple[tuple[int, int, int], ...]:
    """Expand a linear `(ct, rt)` tile span into `(ct, rt0, rt_len)` column segments."""
    if tile_start < 0 or tile_count < 0 or rt_cnt < 1:
        raise ValueError(f"Invalid span: start={tile_start}, count={tile_count}, rt_cnt={rt_cnt}")
    out: list[tuple[int, int, int]] = []
    pos = tile_start
    end = tile_start + tile_count
    while pos < end:
        ct = pos // rt_cnt
        rt0 = pos % rt_cnt
        rt_len = min(rt_cnt - rt0, end - pos)
        out.append((ct, rt0, rt_len))
        pos += rt_len
    return tuple(out)


@dataclass(frozen=True)
class CoreWork:
    x: int
    y: int
    tile_start: int
    tile_count: int
    segments: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class ScatterMMPlan:
    ht: int
    rt_cnt: int
    grid_x: int
    grid_y: int
    ncores: int
    total_tiles: int
    max_seg_rt: int
    min_tiles_per_core: int
    max_tiles_per_core: int
    max_segs_per_core: int
    total_segments: int
    cores: tuple[CoreWork, ...]


def plan_scatter_mm_work(ht: int, rt_cnt: int, grid_x: int = 11, grid_y: int = 10) -> ScatterMMPlan:
    """Partition `ht * rt_cnt` output tiles across up to `grid_x * grid_y` cores.

    Flattens `(ct, rt)` in column-major order and slices evenly across cores so every
    core owns `floor(N/G)` or `ceil(N/G)` output tiles. For 128 columns on 110 cores
    with T=512 (`rt_cnt=16`), each core owns 18 or 19 tiles (~1.19x of one column)
    instead of 32 tiles (2.0x).
    """
    max_rt = MAX_SCATTER_MM_T // TILE
    if ht < 1:
        raise ValueError(f"ht must be >= 1, got {ht}")
    if not (1 <= rt_cnt <= max_rt):
        raise ValueError(f"rt_cnt={rt_cnt} out of [1, {max_rt}]")
    if grid_x < 1 or grid_y < 1:
        raise ValueError(f"Invalid grid {grid_x}x{grid_y}")

    total_tiles = ht * rt_cnt
    ncores = min(total_tiles, grid_x * grid_y)
    coords = [(x, y) for y in range(grid_y) for x in range(grid_x)][:ncores]
    q, rem = divmod(total_tiles, ncores)

    cores: list[CoreWork] = []
    pos = 0
    for i, (x, y) in enumerate(coords):
        cnt = q + (1 if i < rem else 0)
        segs = segments_for_span(pos, cnt, rt_cnt)
        cores.append(CoreWork(x=x, y=y, tile_start=pos, tile_count=cnt, segments=segs))
        pos += cnt

    max_seg_rt = max(rt_len for cw in cores for (_, _, rt_len) in cw.segments)
    min_t = min(cw.tile_count for cw in cores)
    max_t = max(cw.tile_count for cw in cores)
    max_s = max(len(cw.segments) for cw in cores)
    tot_s = sum(len(cw.segments) for cw in cores)
    return ScatterMMPlan(
        ht=ht,
        rt_cnt=rt_cnt,
        grid_x=grid_x,
        grid_y=grid_y,
        ncores=ncores,
        total_tiles=total_tiles,
        max_seg_rt=max_seg_rt,
        min_tiles_per_core=min_t,
        max_tiles_per_core=max_t,
        max_segs_per_core=max_s,
        total_segments=tot_s,
        cores=tuple(cores),
    )


def cb_budget(
    t_pad: int,
    max_buckets: int,
    *,
    ht: int = 128,
    grid_x: int = 11,
    grid_y: int = 10,
) -> dict:
    """Compute exact per-core circular buffer allocations for `bh_moe_scatter_mm.cpp`."""
    if t_pad < TILE or t_pad % TILE != 0 or t_pad > MAX_SCATTER_MM_T:
        raise ValueError(f"t_pad={t_pad} must be a multiple of {TILE} in [{TILE}, {MAX_SCATTER_MM_T}]")
    rt_cnt = t_pad // TILE
    plan = plan_scatter_mm_work(ht, rt_cnt, grid_x, grid_y)
    scr_p = scratch_pages(max_buckets)
    entries = (
        {"cb": 0, "name": "cb_s", "dtype": "bfloat16", "page_size": BF_TILE, "pages": S_SLOTS, "bytes": BF_TILE * S_SLOTS},
        {"cb": 1, "name": "cb_y", "dtype": "bfloat16", "page_size": BF_TILE, "pages": 2 * K_GRP, "bytes": BF_TILE * 2 * K_GRP},
        {"cb": 2, "name": "cb_acc", "dtype": "float32", "page_size": FP32_TILE, "pages": plan.max_seg_rt, "bytes": FP32_TILE * plan.max_seg_rt},
        {"cb": 10, "name": "cb_meta", "dtype": "bfloat16", "page_size": BF_TILE, "pages": META_PAGES, "bytes": BF_TILE * META_PAGES},
        {"cb": 11, "name": "cb_scr", "dtype": "uint32", "page_size": SCR_PAGE, "pages": scr_p, "bytes": SCR_PAGE * scr_p},
        {"cb": 16, "name": "cb_out", "dtype": "bfloat16", "page_size": BF_TILE, "pages": OUT_PAGES, "bytes": BF_TILE * OUT_PAGES},
    )
    total = sum(e["bytes"] for e in entries)
    return {
        "t_pad": t_pad,
        "rt_cnt": rt_cnt,
        "max_buckets": max_buckets,
        "ht": ht,
        "grid": (grid_x, grid_y),
        "max_seg_rt": plan.max_seg_rt,
        "cbs": entries,
        "total_bytes": total,
        "limit_bytes": MAX_CB_BUDGET_BYTES,
        "within_budget": total <= MAX_CB_BUDGET_BYTES,
    }
