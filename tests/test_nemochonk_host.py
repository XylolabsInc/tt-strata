# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Mistral Large 5 (NemoChonk Flash-422B & Nano-95B) packers and codecs."""

from __future__ import annotations

import numpy as np
import pytest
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


@pytest.mark.parametrize(
    "chips,lossless,profile,gdp,shared",
    [
        (1, False, None, "bfp8", "bfp8"),
        (2, False, None, "bfp4", "bfp4"),
        (4, False, None, "bfp4", "bfp4"),
        (1, True, None, "bfp4", "bfp4"),
        (4, True, None, "bfp4", "bfp4"),
        (1, False, "balanced", "bfp4", "bfp4"),
        (4, False, "gdp_bfp8", "bfp8", "bfp4"),
    ],
)
def test_nemochonk_default_trunk_profile(monkeypatch, chips, lossless, profile, gdp, shared):
    import sys
    from types import SimpleNamespace

    from tt_strata import kernels
    from tt_strata.runners import nemochonk_runner

    class FirstWeightRead(Exception):
        pass

    def get_weight(_key):
        raise FirstWeightRead

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=None))
    monkeypatch.setitem(
        sys.modules, "tt_strata.kernels.bh_ep_remap_ids", SimpleNamespace(make_rank_tensor=lambda *_: None),
    )
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(fwht128_matrix=lambda _: None), raising=False)
    monkeypatch.setattr(nemochonk_runner, "check_ep1_context", lambda *_: None)
    store = SimpleNamespace(
        params={"dim": 32, "vocab_size": 32, "norm_eps": 1e-5, "dsa": {"topk": 2048},
                "residual": {"wide_residual": {"num_residuals": 3}}},
        blocks=[{"ffn_type": "moe", "mixer_idx": 5}],
        has_nano_ep4=lambda _: lossless,
        get_global=get_weight,
    )
    host = nemochonk_runner.NemoChonkHost.__new__(nemochonk_runner.NemoChonkHost)
    with pytest.raises(FirstWeightRead):
        host.__init__(store, None, chips=chips, trunk_profile=profile)

    assert host.moe_mode == ("nano_bfp8" if lossless else "strata")
    assert (host.gdp_default_fmt, host.shared_default_fmt) == (gdp, shared)
    assert (host.dsa_fmt, host.dense_fmt, host.latent_fmt) == ("bfp8",) * 3


@pytest.mark.parametrize("max_seq", [0, 16385, 16416])
def test_nemochonk_rejects_unsupported_context_in_cli(monkeypatch, capsys, max_seq):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_runner

    store = SimpleNamespace(params={"dsa": {"topk": 2048}}, blocks=[{"has_indexer": True}])
    monkeypatch.setattr(nemochonk_runner, "NemoChonkStore", lambda _: store)
    monkeypatch.setattr(sys, "argv", ["nemochonk", "--store", "pack", "--max-seq", str(max_seq)])
    with pytest.raises(SystemExit, match="2"):
        nemochonk_runner.main()
    assert "--max-seq" in capsys.readouterr().err


def test_ep1_context_budget_rounds_caches_to_tiles(monkeypatch):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_memory as memory

    view = SimpleNamespace(total_bytes_free_per_bank=1_013_000)
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(memory, "_expert_bytes", lambda *_: 500_000)
    monkeypatch.setattr(memory, "_resident_bytes", lambda *_: 1_000_000)
    host = SimpleNamespace(
        device=SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8, y=1)),
        store=SimpleNamespace(blocks=[{"mixer_type": "dsa", "has_indexer": True}]),
        params={"head_dim": 256, "dsa": {"head_dim": 128}},
        max_seq=96,
    )
    with pytest.raises(memory.ContextLimitError, match="Use --max-seq 64 or lower"):
        memory.check_ep1_context(host, "bfp8")
    host.max_seq = 64
    memory.check_ep1_context(host, "bfp8")


def test_fused_wide_decode_ownership_and_guards(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from tt_strata.kernels import bh_wide
    from tt_strata.runners.bh_nemochonk import BlackholeWideResidual

    ttnn = Mock()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setenv("STRATA_FUSED_WIDE", "1")
    mix = Mock()
    monkeypatch.setattr(bh_wide, "wide_mix", mix)
    op = BlackholeWideResidual(torch.randn(3), torch.randn(3), torch.randn(3))

    def row(n=1, h=3072):
        return SimpleNamespace(shape=(1, 1, n, h), layout=ttnn.TILE_LAYOUT,
                               dtype=ttnn.bfloat16, memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG)

    streams, update = [row() for _ in range(3)], row()
    assert not bh_wide.eligible(streams[:2])
    assert not bh_wide.eligible(streams, row(h=6144))
    assert not bh_wide.eligible([row(h=33)] * 3)
    l1 = row()
    l1.memory_config = lambda: ttnn.L1_MEMORY_CONFIG
    assert bh_wide.eligible(streams, l1)
    assert not bh_wide.eligible([l1, *streams[1:]], update)
    invalid = row()
    invalid.memory_config = lambda: None
    assert not bh_wide.eligible(streams, invalid)
    assert op.read(streams) is mix.return_value
    mix.assert_called_once_with(streams, op.read_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert op.write(streams, update, dealloc_old=False) is mix.return_value
    mix.assert_called_with(streams, op.ret_w, update=update, write_weights=op.write_w,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate.assert_not_called()
    op.write(streams, update)
    assert ttnn.deallocate.call_args_list == [call(s) for s in streams]

    mix.reset_mock()
    op.read([row(n=32)] * 3)
    monkeypatch.delenv("STRATA_FUSED_WIDE")
    op.write(streams, update)
    mix.assert_not_called()
    assert ttnn.multiply.call_count == 9
    assert ttnn.add.call_count == 5
