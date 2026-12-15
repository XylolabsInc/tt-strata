# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for the generic Tensix DRAM-budget Lagrangian MCKP codec planner."""

import numpy as np
import pytest

from tt_strata.format.tensix_format import CODEC_BFP4_R, CODEC_S15, CODEC_S2K, CODEC_S3K
from tt_strata.quant import mckp_plan as mp


def test_expert_tensix_bytes_ordering():
    b_s15 = mp.expert_tensix_bytes(CODEC_S15, CODEC_S15)
    b_s2 = mp.expert_tensix_bytes(CODEC_S2K, CODEC_S2K)
    b_s3 = mp.expert_tensix_bytes(CODEC_S3K, CODEC_S3K)
    b_bfp4 = mp.expert_tensix_bytes(CODEC_BFP4_R, CODEC_BFP4_R)
    assert b_s15 == b_s2 < b_s3 < b_bfp4


@pytest.mark.parametrize("family", ["hw_only", "sfpu_s2_s3", "all_strata"])
def test_mckp_respects_budget_and_is_monotonic(family):
    imp = mp.default_layer_importance(n_layers=8, n_exp=64)
    cands = mp.family_candidates(family)
    prev_err = float("inf")
    for budget in (3.0, 3.5, 4.2, 5.5):
        gc_map, dc_map, rep = mp.solve_mckp_tensix(
            imp,
            dram_budget_gib=budget,
            candidates=cands,
            backbone_gib=2.0,
            hidden_dim=2048,
            inter_dim=512,
        )
        assert gc_map.shape == (8, 64)
        assert dc_map.shape == (8, 64)
        assert rep["fits_budget"] is True
        assert rep["total_gib"] <= budget + 1e-4
        assert rep["weighted_err"] <= prev_err + 1e-6
        prev_err = rep["weighted_err"]


def test_mckp_layer_uniform_and_impossible_budget():
    imp = mp.default_layer_importance(n_layers=6, n_exp=32)
    gc_map, dc_map, rep = mp.solve_mckp_tensix(
        imp,
        dram_budget_gib=2.6,
        candidates=mp.family_candidates("all_strata"),
        layer_uniform=True,
        backbone_gib=2.0,
    )
    assert rep["layer_uniform"] is True
    assert rep["fits_budget"] is True
    for L in range(6):
        assert len(set(gc_map[L].tolist())) == 1
        assert len(set(dc_map[L].tolist())) == 1

    with pytest.raises(ValueError):
        mp.solve_mckp_tensix(
            imp,
            dram_budget_gib=1.5,
            candidates=mp.family_candidates("all_strata"),
            backbone_gib=2.0,
        )
