# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests (no ttnn, no torch) for `scatter_mm_layout.py`."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import patch

import pytest

from tt_strata.kernels import scatter_mm_layout as sml


def test_host_importable_without_ttnn():
    with patch.dict(sys.modules, {"ttnn": None, "torch": None}):
        reloaded = importlib.reload(sml)
        plan = reloaded.plan_scatter_mm_work(128, 16, 11, 10)
        assert plan.ncores == 110


@pytest.mark.parametrize(
    ("ht", "rt_cnt", "grid_x", "grid_y", "expected_max_tiles"),
    [
        (128, 16, 11, 10, 19),   # H=4096, T=512: 2048 tiles / 110 cores -> 18..19 (1.19x of 1 col)
        (192, 16, 11, 10, 28),   # H=6144, T=512: 3072 tiles / 110 cores -> 27..28 (1.75x of 1 col)
        (128, 2, 11, 10, 3),     # H=4096, T=33:  256 tiles / 110 cores -> 2..3 (1.50x of 1 col)
        (192, 2, 11, 10, 4),     # H=6144, T=33:  384 tiles / 110 cores -> 3..4
        (128, 1, 11, 10, 2),     # H=4096, T<=32: 128 tiles / 110 cores -> 1..2
        (128, 64, 11, 10, 75),   # H=4096, T=2048: 8192 tiles / 110 cores -> 74..75 (1.17x of 1 col)
        (192, 64, 11, 10, 112),  # H=6144, T=2048: 12288 tiles / 110 cores -> 111..112
        (64, 16, 11, 10, 10),    # H=2048, T=512: 1024 tiles / 110 cores -> 9..10 (all 110 cores used)
        (8, 2, 11, 10, 1),       # Fewer tiles than cores: 16 cores get 1 tile each
    ],
)
def test_work_plan_exact_partition_and_balance(ht, rt_cnt, grid_x, grid_y, expected_max_tiles):
    plan = sml.plan_scatter_mm_work(ht, rt_cnt, grid_x, grid_y)
    assert plan.total_tiles == ht * rt_cnt
    assert plan.ncores == min(ht * rt_cnt, grid_x * grid_y)
    assert plan.max_tiles_per_core == expected_max_tiles
    assert plan.max_tiles_per_core - plan.min_tiles_per_core <= 1

    # Verify every (ct, rt) output tile is covered exactly once and every core has unique coords.
    seen_tiles: set[tuple[int, int]] = set()
    seen_coords: set[tuple[int, int]] = set()
    for cw in plan.cores:
        assert 0 <= cw.x < grid_x and 0 <= cw.y < grid_y
        assert (cw.x, cw.y) not in seen_coords
        seen_coords.add((cw.x, cw.y))
        assert cw.tile_count == sum(rt_len for _, _, rt_len in cw.segments)
        for ct, rt0, rt_len in cw.segments:
            assert 0 <= ct < ht
            assert 0 <= rt0 < rt_cnt
            assert 1 <= rt_len <= rt_cnt - rt0
            assert rt_len <= plan.max_seg_rt
            for rt in range(rt0, rt0 + rt_len):
                assert (ct, rt) not in seen_tiles
                seen_tiles.add((ct, rt))

    assert len(seen_tiles) == ht * rt_cnt
    assert seen_tiles == {(ct, rt) for ct in range(ht) for rt in range(rt_cnt)}


def test_128_cols_on_110_cores_well_below_2x():
    for rt_cnt in (2, 4, 8, 16, 32, 64):
        plan = sml.plan_scatter_mm_work(128, rt_cnt, 11, 10)
        ratio = plan.max_tiles_per_core / rt_cnt
        assert ratio < 1.6, f"rt_cnt={rt_cnt}: ratio={ratio:.3f} too close to 2.0x"


def test_eight_bank_column_coverage():
    for ht in (128, 192):
        plan = sml.plan_scatter_mm_work(ht, 16, 11, 10)
        bank_counts = [0] * 8
        for cw in plan.cores:
            for ct, _, rt_len in cw.segments:
                bank_counts[ct % 8] += rt_len
        assert len(set(bank_counts)) == 1
        assert bank_counts[0] == (ht // 8) * 16


def test_cb_budgets_for_512_768_and_2048_1024():
    b512 = sml.cb_budget(512, 768, ht=128, grid_x=11, grid_y=10)
    b2048 = sml.cb_budget(2048, 1024, ht=128, grid_x=11, grid_y=10)

    assert b512["within_budget"]
    assert b2048["within_budget"]
    assert b512["total_bytes"] == 446_464
    assert b2048["total_bytes"] == 696_320
    assert b512["total_bytes"] < sml.MAX_CB_BUDGET_BYTES
    assert b2048["total_bytes"] < sml.MAX_CB_BUDGET_BYTES

    # Verify CB indices match bh_moe_scatter_mm.cpp.
    assert [e["cb"] for e in b512["cbs"]] == [0, 1, 2, 10, 11, 16]
    assert [e["cb"] for e in b2048["cbs"]] == [0, 1, 2, 10, 11, 16]


def test_scratch_layout_alignment_and_non_overlap():
    for max_buckets in (1, 16, 400, 768, 1024):
        lay = sml.scratch_layout_bytes(max_buckets)
        offsets = [
            ("hdr_off", 128),
            ("desc_off", max_buckets * 128),
            ("bw_off", max_buckets * 64),
            ("mask_off", max_buckets * 8),
            ("act_off", max_buckets * 2),
            ("inv_off", max_buckets),
            ("dirty_cnt_off", sml.S_SLOTS * 4),
            ("dirty_idx_off", sml.S_SLOTS * 64),
            ("stg_idx_off", 256),
            ("stg_val_off", 256),
        ]
        prev_end = 0
        for name, size in offsets:
            off = lay[name]
            assert off % 64 == 0, f"{name}={off} not 64B aligned"
            assert off >= prev_end, f"{name}={off} overlaps previous end {prev_end}"
            prev_end = off + size
        assert prev_end <= lay["total_bytes"] <= lay["alloc_bytes"]
        assert lay["alloc_bytes"] == lay["pages"] * sml.SCR_PAGE


def test_bf16_tile_elem_idx_bijection_and_faces():
    seen = set()
    for r in range(32):
        face_row_off_bytes = (r >> 4) * 1024 + (r & 15) * 32
        for c in range(32):
            idx = sml.bf16_tile_elem_idx(r, c)
            assert 0 <= idx < 1024
            seen.add(idx)
            expected_bytes = face_row_off_bytes + (512 if c >= 16 else 0) + (c & 15) * 2
            assert idx * 2 == expected_bytes
    assert len(seen) == 1024


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        sml.plan_scatter_mm_work(0, 16)
    with pytest.raises(ValueError):
        sml.plan_scatter_mm_work(128, 0)
    with pytest.raises(ValueError):
        sml.plan_scatter_mm_work(128, 65)
    with pytest.raises(ValueError):
        sml.scratch_pages(0)
    with pytest.raises(ValueError):
        sml.scratch_pages(1025)
    with pytest.raises(ValueError):
        sml.cb_budget(511, 768)
    with pytest.raises(ValueError):
        sml.cb_budget(2080, 768)
