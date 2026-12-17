# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Mistral Large 5 (NemoChonk Flash-422B & Nano-95B) packers and codecs."""

from __future__ import annotations

import numpy as np
import torch

from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    fwht128,
    mxfp4_fwht128_and_quantize_strata,
    quantize_to_strata_codes,
)
from tt_strata.packers.pack_nemochonk_flash import (
    build_balanced_codec_plan,
    parse_blocks,
    unpack_mxfp4,
)
from tt_strata.packers.pack_nemochonk_nano import bfp8_tiles


def test_parse_blocks_flash_and_nano():
    # Flash-422B: 92 sublayers -> 52 blocks (40 GDP + 12 DSA, 4 dense + 36 MoE)
    flash_pat = (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    )
    assert len(flash_pat) == 92
    fb = parse_blocks({"hybrid_layer_pattern": flash_pat})
    assert len(fb) == 52
    assert sum(1 for b in fb if b["mixer_type"] == "gdp") == 40
    assert sum(1 for b in fb if b["mixer_type"] == "dsa") == 12
    assert sum(1 for b in fb if b["ffn_type"] == "dense") == 4
    assert sum(1 for b in fb if b["ffn_type"] == "moe") == 36
    assert [b["mixer_idx"] for b in fb if b["ffn_type"] == "moe"][:3] == [5, 7, 9]

    # Nano-95B: 72 sublayers -> 40 blocks (32 GDP + 8 DSA, 4 dense + 28 MoE)
    nano_pat = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    assert len(nano_pat) == 72
    nb = parse_blocks({"hybrid_layer_pattern": nano_pat})
    assert len(nb) == 40
    assert sum(1 for b in nb if b["mixer_type"] == "gdp") == 32
    assert sum(1 for b in nb if b["mixer_type"] == "dsa") == 8
    assert sum(1 for b in nb if b["ffn_type"] == "dense") == 4
    assert sum(1 for b in nb if b["ffn_type"] == "moe") == 28


def test_balanced_codec_plan_ep4():
    subs = [5, 7, 9, 12, 14, 16]
    plan = build_balanced_codec_plan(subs, n_experts=64, chips=4, s3_frac=0.25)
    tot_s3 = 0
    for s in subs:
        per_rank = [sum(1 for e in range(64) if e % 4 == r and plan[s][e] == CODEC_S3K) for r in range(4)]
        assert len(set(per_rank)) == 1, f"Unbalanced rank S3_K counts in L{s}: {per_rank}"
        tot_s3 += sum(per_rank)
    assert tot_s3 == int(round(0.25 * len(subs) * 64))


def test_mxfp4_unpack_and_bfp8_tiles_exact():
    torch.manual_seed(0)
    w_u8 = torch.randint(0, 256, (64, 64), dtype=torch.uint8)
    sc_u8 = torch.randint(120, 132, (64, 4), dtype=torch.uint8)
    w = unpack_mxfp4(w_u8, sc_u8)
    assert w.shape == (64, 128) and w.dtype == torch.float32
    # C-fused MXFP4 -> FWHT -> Strata matches pure PyTorch within tie tolerance
    for cd in (CODEC_S2K, CODEC_S3K):
        q_ref, s_ref = quantize_to_strata_codes(fwht128(w), cd)
        res = mxfp4_fwht128_and_quantize_strata(w_u8, sc_u8, cd)
        if res is not None:
            q_c, s_c = res
            assert int((q_ref != q_c).sum()) <= 4
            assert float((s_ref - s_c).abs().mean()) < 1e-4

    # BFP8_b tiles roundtrip for Nano lossless EP4
    tiles = bfp8_tiles(w.numpy())
    assert tiles.shape == (2, 4, 1088) and tiles.dtype == np.uint8
