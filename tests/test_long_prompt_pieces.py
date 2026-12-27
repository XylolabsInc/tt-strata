# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only tests (no ttnn) for long prompt pieces (1,024 / 2,048), bucketer scratch layout,
bucket capacity vs brute-force routing, scatter fallback, and runner piece limits."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tt_strata.format.mckp_metadata import (
    MAX_PREFILL_BUCKETS,
    MAX_PREFILL_TOKENS,
    check_prefill_placement,
    mckp_bucket_capacity,
)
from tt_strata.kernels import bucket_layout as bkl
from tt_strata.kernels.strata_moe_tp4i import tp4i_plan_table
from tt_strata.runners import (
    deepseek_v41_runner,
    expert_sharding,
    glm53_runner,
    ling32_flash_runner,
    nemochonk_memory,
)
from tt_strata.runners.prompt_pieces import (
    GROUPS,
    PROMPT_LENGTHS,
    PROMPT_PIECE_ENV,
    TILE,
    configured_prompt_piece,
    groups_capacity,
    groups_starts,
    groups_step,
    prompt_lengths,
    prompt_pieces,
    warm_up_steps,
)

ROOT = Path(__file__).parents[1]

TEST_LENGTHS = (1, 31, 33, 127, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4000)


# ---------------------------------------------------------------------------
# 1. STRATA_PROMPT_PIECE switch and prompt_pieces partitioning
# ---------------------------------------------------------------------------

def test_default_prompt_lengths_constant_is_unchanged(monkeypatch):
    monkeypatch.delenv(PROMPT_PIECE_ENV, raising=False)
    assert PROMPT_LENGTHS == (32, 128, 512)
    assert GROUPS == 512
    assert configured_prompt_piece() == 512
    assert prompt_lengths() == (32, 128, 512)
    assert groups_step() == 512


@pytest.mark.parametrize("env_val,expected", [
    (None, (32, 128, 512)),
    ("", (32, 128, 512)),
    ("512", (32, 128, 512)),
    ("1024", (32, 128, 512, 1024)),
    ("2048", (32, 128, 512, 1024, 2048)),
    (" 1024 ", (32, 128, 512, 1024)),
])
def test_prompt_piece_switch_appends_longer_lengths(monkeypatch, env_val, expected):
    if env_val is None:
        monkeypatch.delenv(PROMPT_PIECE_ENV, raising=False)
    else:
        monkeypatch.setenv(PROMPT_PIECE_ENV, env_val)
    assert prompt_lengths() == expected
    assert configured_prompt_piece() == expected[-1]
    assert groups_step() == expected[-1]


@pytest.mark.parametrize("bad", ["0", "32", "256", "768", "4096", "abc", "-512", "1024.0"])
def test_prompt_piece_switch_rejects_invalid_values(monkeypatch, bad):
    monkeypatch.setenv(PROMPT_PIECE_ENV, bad)
    with pytest.raises(ValueError, match=r"512.*1024.*2048"):
        configured_prompt_piece()
    with pytest.raises(ValueError, match=r"512.*1024.*2048"):
        prompt_lengths()


@pytest.mark.parametrize("piece_val", [None, "512", "1024", "2048"])
@pytest.mark.parametrize("trim_to_limit", [True, False])
@pytest.mark.parametrize("length", TEST_LENGTHS)
def test_prompt_pieces_for_boundary_lengths(monkeypatch, piece_val, trim_to_limit, length):
    if piece_val is None:
        monkeypatch.delenv(PROMPT_PIECE_ENV, raising=False)
    else:
        monkeypatch.setenv(PROMPT_PIECE_ENV, piece_val)

    lengths = prompt_lengths()
    longest = lengths[-1]
    max_seq = 4224
    pieces = prompt_pieces(length, max_seq, trim_to_limit=trim_to_limit)

    assert [start for start, _, _ in pieces] == list(range(0, length, longest))
    assert sum(tokens for _, tokens, _ in pieces) == length
    assert all(tokens == rows == longest for _, tokens, rows in pieces[:-1])
    last_start, last_tok, last_rows = pieces[-1]
    assert last_tok == length - last_start
    assert last_tok <= last_rows
    expected_untrimmed = next(r for r in lengths if r >= last_tok)
    if trim_to_limit:
        expected_rows = min(expected_untrimmed, (max_seq + TILE - 1) // TILE * TILE - last_start)
    else:
        expected_rows = expected_untrimmed
    assert last_rows == expected_rows


@pytest.mark.parametrize("piece_val", ["512", "1024", "2048"])
@pytest.mark.parametrize("length", TEST_LENGTHS)
def test_prompt_pieces_trim_to_limit_at_exact_max_seq(monkeypatch, piece_val, length):
    monkeypatch.setenv(PROMPT_PIECE_ENV, piece_val)
    lengths = prompt_lengths()
    longest = lengths[-1]

    trimmed = prompt_pieces(length, length, trim_to_limit=True)
    untrimmed = prompt_pieces(length, length, trim_to_limit=False)

    assert [s for s, _, _ in trimmed] == [s for s, _, _ in untrimmed]
    assert [t for _, t, _ in trimmed] == [t for _, t, _ in untrimmed]
    assert trimmed[:-1] == untrimmed[:-1]

    last_start, last_tok, trimmed_rows = trimmed[-1]
    _, _, untrimmed_rows = untrimmed[-1]
    limit_pad = (length + TILE - 1) // TILE * TILE
    assert untrimmed_rows in lengths and untrimmed_rows >= last_tok
    assert trimmed_rows == min(untrimmed_rows, limit_pad - last_start)
    assert last_start + trimmed_rows <= limit_pad
    assert trimmed_rows <= untrimmed_rows
    assert last_tok <= trimmed_rows
    if trimmed_rows != untrimmed_rows:
        assert last_start + untrimmed_rows > limit_pad
    # Check 4000 specifically exercises trimming at max_seq=4000 for 2048.
    if length == 4000 and longest == 2048:
        assert trimmed == [(0, 2048, 2048), (2048, 1952, 1952)]
        assert untrimmed == [(0, 2048, 2048), (2048, 1952, 2048)]


@pytest.mark.parametrize("piece_val", ["512", "1024", "2048"])
@pytest.mark.parametrize("max_seq", [2048, 4096, 4224])
@pytest.mark.parametrize("rates", [(1, 2), (4, 128)])
def test_warm_up_covers_all_compressed_shapes_for_each_piece_size(monkeypatch, piece_val, max_seq, rates):
    monkeypatch.setenv(PROMPT_PIECE_ENV, piece_val)
    ran = set()
    longest = prompt_lengths()[-1]

    def shape(start, rows):
        most = [max(32, (max_seq // rate + 31) // 32 * 32) for rate in rates]
        capacity = [groups_capacity(start + rows, rate, m) for rate, m in zip(rates, most)]
        assert all((start + rows) // rate <= c for rate, c in zip(rates, capacity))
        return {(start > 0 and rows > 1, rows, rate, c) for rate, c in zip(rates, capacity)}

    def prefill(tokens):
        for start, _, rows in prompt_pieces(len(tokens), max_seq):
            ran.update(shape(start, rows))
        return 5

    def decode(token, pos):
        ran.update(shape(pos, 1))
        return 5

    starts = sorted({longest}.union(*(groups_starts(rate, max_seq) for rate in rates)))
    for _, run in warm_up_steps(reset=lambda: None, prefill=prefill, decode=decode, limit=max_seq - 1, starts=starts):
        run()
    warm = set(ran)
    for length in (1, 31, 33, 127, 511, 512, 513, 1023, 1024, 1025, 1500, max_seq - 1):
        if length < max_seq:
            prefill([1] * length)
            decode(5, length)
    assert ran == warm


# ---------------------------------------------------------------------------
# 2. Bucketer scratch layout (bh_moe_bucket.cpp <-> bucket_layout.py)
# ---------------------------------------------------------------------------

def test_bucket_layout_host_importable_without_ttnn():
    with patch.dict(sys.modules, {"ttnn": None, "torch": None}):
        reloaded = importlib.reload(bkl)
        lay = reloaded.bucket_scratch_layout(2048, 1024, 576)
        assert lay["pages"] == 123
        assert lay["alloc_bytes"] <= reloaded.MAX_BUCKET_CB_BYTES
    assert bkl.MAX_BUCKET_TOKENS == MAX_PREFILL_TOKENS
    assert bkl.MAX_BUCKET_COUNT == MAX_PREFILL_BUCKETS


@pytest.mark.parametrize("max_tokens", list(range(32, 2049, 32)))
@pytest.mark.parametrize("max_buckets", [16, 64, 208, 432, 592, 768, 816, 1024])
def test_bucket_scratch_layout_alignment_non_overlap_and_pages(max_tokens, max_buckets):
    for max_experts in (9, 72, 288, 576):
        lay = bkl.bucket_scratch_layout(max_tokens, max_buckets, max_experts)
        regions = [
            ("ids_off", max_tokens * 64),
            ("w_off", max_tokens * 64),
            ("meta_off", max_experts * 64),
            ("desc_off", max_buckets * 128),
            ("bw_off", max_buckets * 64),
            ("hdr_off", 128),
            ("is_local_off", max_experts),
            ("cnt_off", max_experts * 2),
            ("bbase_off", max_experts * 2),
            ("filled_off", max_experts * 2),
        ]
        prev_end = 0
        for name, size in regions:
            off = lay[name]
            assert off % 64 == 0, f"{name}={off} not 64B aligned"
            assert off >= prev_end, f"{name}={off} overlaps previous end {prev_end}"
            prev_end = off + size
        assert prev_end <= lay["total_bytes"] <= lay["alloc_bytes"]
        assert lay["alloc_bytes"] == lay["pages"] * bkl.SCR_PAGE
        assert lay["alloc_bytes"] - lay["total_bytes"] < bkl.SCR_PAGE
        assert lay["alloc_bytes"] <= bkl.MAX_BUCKET_CB_BYTES


def test_bucket_scratch_layout_rejects_invalid_dimensions():
    for args in [
        (0, 16, 64),
        (31, 16, 64),
        (48, 16, 64),
        (2080, 16, 64),
        (512, 0, 64),
        (512, 1025, 64),
        (512, 16, 0),
        (512, 16, 577),
    ]:
        with pytest.raises(ValueError):
            bkl.bucket_scratch_layout(*args)


def test_bucket_cpp_matches_host_scratch_layout_constants():
    cpp = (ROOT / "tt_strata/kernels/cpp/bh_moe_bucket.cpp").read_text()
    for needle in (
        "constexpr uint32_t MAX_TOKENS = get_compile_time_arg_val(4);",
        "constexpr uint32_t SCR_PAGES = get_compile_time_arg_val(5);",
        "constexpr auto ids_args = TensorAccessorArgs<6>();",
        "constexpr uint32_t W_OFF = bucket_l1::align64(IDS_OFF + MAX_TOKENS * 64u);",
        "constexpr uint32_t META_OFF = bucket_l1::align64(W_OFF + MAX_TOKENS * 64u);",
        "constexpr uint32_t DESC_OFF = bucket_l1::align64(META_OFF + E * 64u);",
        "constexpr uint32_t BW_OFF = bucket_l1::align64(DESC_OFF + MAX_BUCKETS * 128u);",
        "constexpr uint32_t HDR_OFF = bucket_l1::align64(BW_OFF + MAX_BUCKETS * 64u);",
        "constexpr uint32_t IS_LOCAL_OFF = bucket_l1::align64(HDR_OFF + 128u);",
        "constexpr uint32_t CNT_OFF = bucket_l1::align64(IS_LOCAL_OFF + E);",
        "constexpr uint32_t BBASE_OFF = bucket_l1::align64(CNT_OFF + E * 2u);",
        "constexpr uint32_t FILLED_OFF = bucket_l1::align64(BBASE_OFF + E * 2u);",
        "constexpr uint32_t TOTAL_BYTES = bucket_l1::align64(FILLED_OFF + E * 2u);",
        "static_assert(SCR_PAGES * bucket_l1::SCR_PAGE >= TOTAL_BYTES",
        "cb_reserve_back(cb_scr, SCR_PAGES);",
    ):
        assert needle in cpp, f"Missing expected layout expression in bh_moe_bucket.cpp: {needle}"


# ---------------------------------------------------------------------------
# 3. Bucket capacity vs brute-force count of groups for random top-k routes
# ---------------------------------------------------------------------------

def _brute_force_buckets(routes: np.ndarray, local_mask: np.ndarray) -> int:
    counts = np.bincount(routes.ravel(), minlength=len(local_mask))
    local_counts = counts[local_mask]
    return int(((local_counts + TILE - 1) // TILE).sum())


@pytest.mark.parametrize("local_experts", [9, 36, 72, 144])
@pytest.mark.parametrize("k", [4, 6, 8, 16])
@pytest.mark.parametrize("rows", [32, 128, 512, 1024, 2048])
def test_bucket_capacity_against_brute_force_random_routes(local_experts, k, rows):
    rng = np.random.default_rng(1000 * local_experts + 100 * k + rows)
    cap = mckp_bucket_capacity(local_experts, k, rows)
    assert 1 <= cap <= MAX_PREFILL_BUCKETS

    # Worst-case bound from check_prefill_placement.
    k_eff = min(k, local_experts)
    assignments = rows * k_eff
    active = min(local_experts, assignments)
    worst = min(active * (rows // TILE), active + (assignments - active) // TILE)

    if worst > MAX_PREFILL_BUCKETS:
        with pytest.raises(ValueError, match="Use smaller prompt pieces"):
            check_prefill_placement("test", 0, local_experts, k, (rows,))
        # Even when all-local worst-case exceeds 1,024, EP4-distributed routes across
        # E = 4 * local_experts still fit comfortably inside cap.
        global_e = 4 * local_experts
        local_mask = np.arange(global_e) % 4 == 0
        for _ in range(5):
            routes = np.array([rng.choice(global_e, size=k, replace=False) for _ in range(rows)], dtype=np.int32)
            assert _brute_force_buckets(routes, local_mask) <= cap
        return

    check_prefill_placement("test", 0, local_experts, k, (rows,))
    assert worst <= cap

    # Test both uniform and skewed (Zipf-like) random top-k routes landing solely on the local experts.
    local_mask = np.ones(local_experts, dtype=bool)
    probs = 1.0 / (np.arange(1, local_experts + 1, dtype=np.float64) ** 0.9)
    probs /= probs.sum()
    for skewed in (False, True):
        for _ in range(4):
            p = probs if skewed else None
            routes = np.array(
                [rng.choice(local_experts, size=k_eff, replace=False, p=p) for _ in range(rows)],
                dtype=np.int32,
            )
            actual = _brute_force_buckets(routes, local_mask)
            assert actual <= worst <= cap


# ---------------------------------------------------------------------------
# 4. Scatter fallback when STRATA_MATMUL_SCATTER=0 and T > 512 or max_buckets > 768
# ---------------------------------------------------------------------------

def test_scatter_add_buckets_forces_mm_past_loop_limits(monkeypatch):
    stub_ttnn = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ttnn", stub_ttnn)
    import tt_strata.kernels.strata_moe_prefill as smp

    called = []

    def fake_mm(y_bkt, hdr, desc, bw, *, T, t_pad, H, max_buckets):
        called.append((T, t_pad, H, max_buckets))
        return "mm_out"

    monkeypatch.setattr(smp, "_scatter_add_buckets_mm", fake_mm)
    monkeypatch.setenv("STRATA_MATMUL_SCATTER", "0")

    for T, t_pad, max_buckets in [(513, 1024, 336), (1024, 1024, 560), (2048, 2048, 816), (512, 512, 800)]:
        out = smp._scatter_add_buckets(None, None, None, None, T=T, t_pad=t_pad, H=4096, max_buckets=max_buckets)
        assert out == "mm_out"
    assert called == [(513, 1024, 4096, 336), (1024, 1024, 4096, 560), (2048, 2048, 4096, 816), (512, 512, 4096, 800)]


# ---------------------------------------------------------------------------
# 5. Shared helpers and per-runner prompt piece limits
# ---------------------------------------------------------------------------

def test_glm53_and_expert_sharding_follow_prompt_piece_switch(monkeypatch):
    glm_cfg = dict(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=288, num_experts_per_tok=8)
    for val, expected_plan in [
        ("512", (8, (32, 128, 512))),
        ("1024", (8, (32, 128, 512, 1024))),
        ("2048", (8, (32, 128, 512, 1024, 2048))),
    ]:
        monkeypatch.setenv(PROMPT_PIECE_ENV, val)
        monkeypatch.setenv("STRATA_BATCHED_PREFILL", "1")
        assert glm53_runner._prefill_plan(8, 4224) == expected_plan
        shape = expert_sharding.mckp_tp4i_shape(glm_cfg)
        assert shape["I_loc"] == 512


def test_tp4i_plan_table_at_1024_and_2048():
    # GLM-5.3 TP4_I fits 2,048 tokens (worst 791 <= 816 <= 1024).
    p_glm = tp4i_plan_table(4096, 2048, 288, 8, prefill_tokens=2048)
    assert p_glm["prefill_supported"]
    assert p_glm["prefill_worst_buckets"] == 791
    assert p_glm["prefill_bucket_cap"] == 816

    # NemoChonk-Flash TP4_I fits 1,024 tokens (worst 816 <= 848 <= 1024), NOT 2,048 (worst 1136 > 1024).
    p_nc_1024 = tp4i_plan_table(1536, 7168, 512, 10, act_mode="clamped_relu2", dn_cpb=6, prefill_tokens=1024)
    assert p_nc_1024["prefill_supported"]
    assert p_nc_1024["prefill_worst_buckets"] == 816
    assert p_nc_1024["prefill_bucket_cap"] == 848

    p_nc_2048 = tp4i_plan_table(1536, 7168, 512, 10, act_mode="clamped_relu2", dn_cpb=6, prefill_tokens=2048)
    assert not p_nc_2048["prefill_supported"]
    assert p_nc_2048["prefill_worst_buckets"] == 1136


def test_nemochonk_prompt_piece_limits(monkeypatch):
    flash_blocks = [{"ffn_type": "moe"} for _ in range(36)] + [{"ffn_type": "dense"} for _ in range(16)]
    store = SimpleNamespace(blocks=flash_blocks, params={"moe": {"num_experts": 512, "num_experts_per_tok": 10}})

    # TP4_I: 512 and 1024 allowed, 2048 rejected (needs 1,136 > 1,024 buckets).
    for val in ("512", "1024"):
        monkeypatch.setenv(PROMPT_PIECE_ENV, val)
        assert nemochonk_memory.validate_prompt_piece(store, 4, 4224, "balanced", "tp4_i", "strata") == int(val)
    monkeypatch.setenv(PROMPT_PIECE_ENV, "2048")
    with pytest.raises(nemochonk_memory.ContextLimitError, match="1136 buckets"):
        nemochonk_memory.validate_prompt_piece(store, 4, 4224, "balanced", "tp4_i", "strata")

    # EP4 balanced: 512, 1024, 2048 allowed.
    assert nemochonk_memory.validate_prompt_piece(store, 4, 4224, "balanced", "ep", "strata") == 2048

    # EP4 gdp_bfp8: 1024 allowed, 2048 rejected for DRAM margin.
    monkeypatch.setenv(PROMPT_PIECE_ENV, "1024")
    assert nemochonk_memory.validate_prompt_piece(store, 4, 4224, "gdp_bfp8", "ep", "strata") == 1024
    monkeypatch.setenv(PROMPT_PIECE_ENV, "2048")
    with pytest.raises(nemochonk_memory.ContextLimitError, match="gdp_bfp8"):
        nemochonk_memory.validate_prompt_piece(store, 4, 4224, "gdp_bfp8", "ep", "strata")

    # Single-chip Strata: capped at 512.
    monkeypatch.setenv(PROMPT_PIECE_ENV, "1024")
    with pytest.raises(nemochonk_memory.ContextLimitError, match="512-token"):
        nemochonk_memory.validate_prompt_piece(store, 1, 2048, "bfp8", "ep", "strata")


@pytest.mark.parametrize("runner_mod", [ling32_flash_runner, deepseek_v41_runner])
def test_runners_kept_at_512_reject_longer_piece_switch(monkeypatch, runner_mod):
    monkeypatch.delenv(PROMPT_PIECE_ENV, raising=False)
    assert runner_mod._check_prompt_piece() == 512
    monkeypatch.setenv(PROMPT_PIECE_ENV, "512")
    assert runner_mod._check_prompt_piece() == 512
    for val in ("1024", "2048"):
        monkeypatch.setenv(PROMPT_PIECE_ENV, val)
        with pytest.raises(ValueError, match="512"):
            runner_mod._check_prompt_piece()
