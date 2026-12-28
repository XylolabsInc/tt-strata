# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-chip device test for Qwen3.8 fused gated-add-pack + packed 4-rank mhc_mega_op.

Compares:
  1. Old path: bh_fast_aux.gated_add -> pack_decode_row -> concat(4 ranks) -> reduce4 -> mhc_mega_op(branch_ranks=0)
  2. New path: bh_fast_aux.gated_add_pack -> concat(4 ranks) -> mhc_mega_op(branch_ranks=4)
  3. Host FP64 reference (torch.float64)
  4. One injected fault (corrupted shared-gate tile offset on one rank) that the check must catch.

Run on a Blackhole host:
  TENSIX_RUN_SILICON=1 pytest -s tree/tests/test_qwen38_fused_ccl_mhc_device.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)

TILE = 32
H = 2560
HC_COUNT = 4
LOWRANK = 256
EPS = 1e-6


@pytest.fixture(scope="module")
def device():
    import ttnn

    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


def _import_mega():
    from tt_strata.runners import paths as _paths

    _paths.ensure_kernels_on_path()
    sibling = Path(__file__).resolve().parents[2] / "tensix-kernels"
    if sibling.is_dir() and str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))
    from mhc import mega

    return mega


def _bf16_dev(device, tensor, mc):
    import ttnn

    return ttnn.from_torch(
        tensor.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )


def _block_float(tensor, dtype):
    import ttnn

    h = ttnn.from_torch(tensor.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(h).float()


def _pack_ref_fp64(yr_bf16: torch.Tensor, sh_bf16: torch.Tensor, sg_scalar: float) -> torch.Tensor:
    """Host FP64 calculation of gated_add_pack layout [32, ceil(kt/32)*32]."""
    kt = yr_bf16.numel() // TILE
    np_cnt = (kt + TILE - 1) // TILE
    g = torch.sigmoid(torch.tensor(sg_scalar, dtype=torch.float64))
    y = yr_bf16.reshape(-1).double() + g * sh_bf16.reshape(-1).double()
    packed = torch.zeros((TILE, np_cnt * TILE), dtype=torch.float64)
    for t in range(kt):
        pt = t // TILE
        r = t % TILE
        packed[r, pt * TILE : (pt + 1) * TILE] = y[t * TILE : (t + 1) * TILE]
    return packed


def _mhc_ref_fp64(
    hyper_bf16: torch.Tensor,
    gamma_bf16: torch.Tensor,
    inj_in_bf16: torch.Tensor,
    y_ranks_fp64: list[torch.Tensor],
    w_down_q: torch.Tensor,
    w_comb_q: torch.Tensor,
    w_up_q: torch.Tensor,
):
    """Host FP64 calculation of 4-rank sum + inject + 4-stream RMSNorm + W_down + SiLU + W_up + combine."""
    y_sum = sum(y_ranks_fp64).reshape(1, H)
    h_out = hyper_bf16.double() + inj_in_bf16.double() @ y_sum
    inv_rms = torch.rsqrt((h_out * h_out).mean(dim=-1, keepdim=True) + EPS)
    normed = h_out * inv_rms * gamma_bf16.double()
    flat = normed.reshape(1, HC_COUNT * H)
    d_lr = flat @ w_down_q.double()
    d_comb = flat @ w_comb_q.double()
    act = torch.nn.functional.silu(d_lr * 0.25)
    next_inj = (2.0 * torch.sigmoid(d_comb * 0.25)).T
    up = (act @ w_up_q.double()).reshape(HC_COUNT, H)
    mixed = 0.25 * (torch.sigmoid(up) * normed).sum(dim=0, keepdim=True)
    return mixed, next_inj, h_out


def _assert_close(label: str, got: torch.Tensor, ref: torch.Tensor, *, rtol: float, atol: float):
    torch.testing.assert_close(got.double(), ref.double(), rtol=rtol, atol=atol, msg=label)


@pytest.mark.parametrize("sg_is_fp32", [True, False])
@pytest.mark.parametrize("mem_pair", [("l1", "l1"), ("dram", "dram"), ("l1", "dram"), ("dram", "l1")])
def test_gated_add_pack_matches_old_and_fp64(device, sg_is_fp32, mem_pair):
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa

    yr_kind, sh_kind = mem_pair
    mc_yr = ttnn.L1_MEMORY_CONFIG if yr_kind == "l1" else ttnn.DRAM_MEMORY_CONFIG
    mc_sh = ttnn.L1_MEMORY_CONFIG if sh_kind == "l1" else ttnn.DRAM_MEMORY_CONFIG
    mc_sg = mc_yr
    g = torch.Generator().manual_seed(101 + int(sg_is_fp32) + (10 if yr_kind == "dram" else 0) + (20 if sh_kind == "dram" else 0))

    # Keep step 0 tensors alive while running step 1 so buffer addresses differ on program cache hit,
    # and vary sg_tile_off across steps when sg_is_fp32.
    live_prev = []
    sg_vals = [0.001953125, -90.0, 90.0] if sg_is_fp32 else [0.75, -1.25]
    try:
        for step, sg_val in enumerate(sg_vals):
            sg_tile_off = (16 if step % 2 == 0 else 5) if sg_is_fp32 else 0
            yr_h = (torch.randn(1, 1, 1, H, generator=g) * 0.5).to(torch.bfloat16)
            sh_h = (torch.randn(1, 1, 1, H, generator=g) * 0.5).to(torch.bfloat16)
            if step == 0 and sg_is_fp32:
                # Cancellation probe: TF32 truncation of g=sigmoid(2^-9) ≈ 0.5+2^-11 drops to 0.5 and gives 0.0.
                yr_h[0, 0, 0, :64] = -1.0
                sh_h[0, 0, 0, :64] = 2.0

            if sg_is_fp32:
                sg_h = torch.randn(1, 1, 1, 544, generator=g, dtype=torch.float32) * 2.0
                sg_h[0, 0, 0, sg_tile_off * TILE] = sg_val
                sg_dev = ttnn.from_torch(
                    sg_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                    device=device, memory_config=mc_sg,
                )
                sg_eff = float(sg_h[0, 0, 0, sg_tile_off * TILE].item())
            else:
                sg_h = torch.tensor([[[[sg_val]]]], dtype=torch.bfloat16)
                sg_dev = ttnn.from_torch(
                    sg_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    device=device, memory_config=mc_sg,
                )
                sg_eff = float(sg_h[0, 0, 0, 0].item())

            yr_dev = _bf16_dev(device, yr_h, mc_yr)
            sh_dev = _bf16_dev(device, sh_h, mc_sh)

            # Old path: gated_add -> pack_decode_row
            y_old = fa.gated_add(yr_dev, sh_dev, sg_dev, sg_tile_off=sg_tile_off, memory_config=ttnn.L1_MEMORY_CONFIG)
            p_old = fa.pack_decode_row(y_old)
            ttnn.deallocate(y_old)

            # New path: fused gated_add_pack
            p_new = fa.gated_add_pack(yr_dev, sh_dev, sg_dev, sg_tile_off=sg_tile_off, memory_config=ttnn.L1_MEMORY_CONFIG)

            got_old = ttnn.to_torch(p_old).reshape(TILE, -1)
            got_new = ttnn.to_torch(p_new).reshape(TILE, -1)
            ref_fp64 = _pack_ref_fp64(yr_h, sh_h, sg_eff)

            if step == 0:
                live_prev.extend((yr_dev, sh_dev, sg_dev, p_old, p_new))
            else:
                for t in (yr_dev, sh_dev, sg_dev, p_old, p_new):
                    ttnn.deallocate(t)

            # Active rows + zeroed tail rows (pt=2, rows 16..31) must match old and FP64 reference.
            _assert_close(f"new vs old (fp32={sg_is_fp32}, {mem_pair}, step={step})", got_new, got_old, rtol=8e-3, atol=2e-4)
            _assert_close(f"new vs fp64 (fp32={sg_is_fp32}, {mem_pair}, step={step})", got_new, ref_fp64, rtol=1e-2, atol=2e-4)
            _assert_close(f"old vs fp64 (fp32={sg_is_fp32}, {mem_pair}, step={step})", got_old, ref_fp64, rtol=1e-2, atol=2e-4)
            # Tail rows in dense tile 2 (kt=80 -> rows 16..31 of tile 2) must be exact zero.
            assert torch.equal(got_new[16:, 2 * TILE : 3 * TILE].float(), torch.zeros(16, TILE))
    finally:
        for t in live_prev:
            ttnn.deallocate(t)


def test_gated_add_pack_keeps_the_gate_in_fp32(device):
    """The routed and the shared part cancel almost completely, so a gate cut to 10 mantissa bits would give zero."""
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa

    logit = 2.0 ** -10
    yr_h = torch.full((1, 1, 1, H), -1.0, dtype=torch.bfloat16)
    sh_h = torch.full((1, 1, 1, H), 2.0, dtype=torch.bfloat16)
    sg = ttnn.from_torch(torch.full((1, 1, 1, TILE), logit), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                         device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    yr, sh = _bf16_dev(device, yr_h, ttnn.L1_MEMORY_CONFIG), _bf16_dev(device, sh_h, ttnn.L1_MEMORY_CONFIG)
    out = fa.gated_add_pack(yr, sh, sg, sg_tile_off=0, memory_config=ttnn.L1_MEMORY_CONFIG)
    got = ttnn.to_torch(out).reshape(TILE, -1)
    for x in (yr, sh, sg, out):
        ttnn.deallocate(x)
    _assert_close("nearly cancelling sum", got, _pack_ref_fp64(yr_h, sh_h, logit), rtol=2e-2, atol=0.0)


# The runner picks three cores per bank for this width, with three or four tiles each.
@pytest.mark.parametrize("cpb", [3, 2])
def test_4rank_packed_into_mhc_mega_and_injected_fault(device, monkeypatch, cpb):
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa
    from tt_strata.runners.qwen38_runner import _fused_ccl_mhc_enabled

    # Default switch state must be off so nothing changes unless opted in.
    monkeypatch.delenv("STRATA_QWEN38_FUSED_CCL_MHC", raising=False)
    assert _fused_ccl_mhc_enabled(4) is False
    monkeypatch.setenv("STRATA_QWEN38_FUSED_CCL_MHC", "1")
    assert _fused_ccl_mhc_enabled(4) is True
    monkeypatch.delenv("STRATA_QWEN38_FUSED_CCL_MHC", raising=False)

    mega = _import_mega()
    g = torch.Generator().manual_seed(2026)

    hyper_h = (torch.randn(HC_COUNT, H, generator=g) * 0.5).to(torch.bfloat16)
    gamma_h = (1.0 + 0.1 * torch.randn(HC_COUNT, H, generator=g)).to(torch.bfloat16)
    inj_in_h = (0.5 + torch.rand(HC_COUNT, 1, generator=g)).to(torch.bfloat16)

    w_down_raw = torch.randn(HC_COUNT * H, LOWRANK, generator=g) * 0.04
    w_comb_raw = torch.randn(HC_COUNT * H, HC_COUNT, generator=g) * 0.04
    w_up_raw = torch.randn(LOWRANK, HC_COUNT * H, generator=g) * 0.04

    w_down_q = _block_float(w_down_raw, ttnn.bfloat8_b)
    w_comb_q = _block_float(w_comb_raw, ttnn.bfloat8_b)
    w_up_q = _block_float(w_up_raw, ttnn.bfloat8_b)

    w_down_sk = mega.pack_w_down_mega(device, w_down_raw, w_comb_raw, dtype=ttnn.bfloat8_b, cores_per_bank=cpb)
    w_up_grp = mega.pack_w_up_mega(device, w_up_raw, dtype=ttnn.bfloat8_b)
    gamma_dev = mega.pack_gamma_mega(device, gamma_h.reshape(1, 1, HC_COUNT, H), compact=True)

    # Replicated router + shared gate logits [1, 1, 1, 544] FP32:
    # tile 16 elem 0 = true shared gate (+2.0), tile 0 elem 0 = distinct decoy (-3.0) for fault injection.
    sg_h = torch.zeros(1, 1, 1, 544, dtype=torch.float32)
    sg_h[0, 0, 0, 0] = -3.0
    sg_h[0, 0, 0, 16 * TILE] = 2.0
    sg_dev = ttnn.from_torch(
        sg_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    yr_ranks_h = [(torch.randn(1, 1, 1, H, generator=g) * 0.3).to(torch.bfloat16) for _ in range(4)]
    sh_ranks_h = [(torch.randn(1, 1, 1, H, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    yr_devs = [_bf16_dev(device, t, ttnn.L1_MEMORY_CONFIG) for t in yr_ranks_h]
    sh_devs = [_bf16_dev(device, t, ttnn.L1_MEMORY_CONFIG) for t in sh_ranks_h]

    # Old path: per-rank gated_add + pack_decode_row -> concat (simulates all_gather) -> reduce4 -> mhc_mega(branch_ranks=0)
    old_packed_ranks = []
    for r in range(4):
        y_r = fa.gated_add(yr_devs[r], sh_devs[r], sg_dev, sg_tile_off=16, memory_config=ttnn.L1_MEMORY_CONFIG)
        p_r = fa.pack_decode_row(y_r)
        ttnn.deallocate(y_r)
        old_packed_ranks.append(ttnn.to_memory_config(p_r, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(p_r)
    y_all_old_dram = ttnn.concat(old_packed_ranks, dim=3)
    for t in old_packed_ranks:
        ttnn.deallocate(t)
    y_all_old = ttnn.to_memory_config(y_all_old_dram, ttnn.L1_MEMORY_CONFIG)
    ttnn.deallocate(y_all_old_dram)
    y_sum_old = fa.reduce4(y_all_old, cores=16, memory_config=ttnn.L1_MEMORY_CONFIG, packed_width=H)
    ttnn.deallocate(y_all_old)

    hyper_dev_old = _bf16_dev(device, hyper_h.reshape(1, 1, HC_COUNT, H), ttnn.L1_MEMORY_CONFIG)
    inj_dev_old = _bf16_dev(device, inj_in_h.reshape(1, 1, HC_COUNT, 1), ttnn.L1_MEMORY_CONFIG)
    mixed_old, next_inj_old, h_out_old = mega.mhc_mega_op(
        hyper_dev_old, gamma_dev, w_down_sk, w_up_grp,
        branch_out=y_sum_old, inject_col=inj_dev_old,
        use_combine=True, eps=EPS, lowrank=LOWRANK,
        out_mem=ttnn.L1_MEMORY_CONFIG, hyper_mem=ttnn.L1_MEMORY_CONFIG, inject_mem=ttnn.L1_MEMORY_CONFIG,
        cores_per_bank=cpb, pack128=True, dual_noc_comm=True, live_face=True, local_const=True, live_out=False,
        branch_ranks=0,
    )

    got_old_m = ttnn.to_torch(mixed_old).float().reshape(1, H)
    got_old_i = ttnn.to_torch(next_inj_old).float().reshape(HC_COUNT, 1)
    got_old_h = ttnn.to_torch(h_out_old).float().reshape(HC_COUNT, H)
    for t in (y_sum_old, hyper_dev_old, inj_dev_old):
        ttnn.deallocate(t)
    # The old results stay allocated, and the free space gets a wrong value: a tile the new path skips can't pass.
    wrong = [_bf16_dev(device, torch.full((1, 1, HC_COUNT, H), 77.0), ttnn.L1_MEMORY_CONFIG) for _ in range(12)]
    for t in wrong:
        ttnn.deallocate(t)

    # New path: per-rank fused gated_add_pack -> concat (simulates all_gather) -> mhc_mega(branch_ranks=4)
    new_packed_ranks = []
    for r in range(4):
        p_r = fa.gated_add_pack(yr_devs[r], sh_devs[r], sg_dev, sg_tile_off=16, memory_config=ttnn.L1_MEMORY_CONFIG)
        new_packed_ranks.append(ttnn.to_memory_config(p_r, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(p_r)
    y_all_new_dram = ttnn.concat(new_packed_ranks, dim=3)
    for t in new_packed_ranks:
        ttnn.deallocate(t)
    y_all_new = ttnn.to_memory_config(y_all_new_dram, ttnn.L1_MEMORY_CONFIG)
    ttnn.deallocate(y_all_new_dram)

    hyper_dev_new = _bf16_dev(device, hyper_h.reshape(1, 1, HC_COUNT, H), ttnn.L1_MEMORY_CONFIG)
    inj_dev_new = _bf16_dev(device, inj_in_h.reshape(1, 1, HC_COUNT, 1), ttnn.L1_MEMORY_CONFIG)
    mixed_new, next_inj_new, h_out_new = mega.mhc_mega_op(
        hyper_dev_new, gamma_dev, w_down_sk, w_up_grp,
        branch_out=y_all_new, inject_col=inj_dev_new,
        use_combine=True, eps=EPS, lowrank=LOWRANK,
        out_mem=ttnn.L1_MEMORY_CONFIG, hyper_mem=ttnn.L1_MEMORY_CONFIG, inject_mem=ttnn.L1_MEMORY_CONFIG,
        cores_per_bank=cpb, pack128=True, dual_noc_comm=True, live_face=True, local_const=True, live_out=False,
        branch_ranks=4,
    )

    got_new_m = ttnn.to_torch(mixed_new).float().reshape(1, H)
    got_new_i = ttnn.to_torch(next_inj_new).float().reshape(HC_COUNT, 1)
    got_new_h = ttnn.to_torch(h_out_new).float().reshape(HC_COUNT, H)
    for t in (hyper_dev_new, inj_dev_new, mixed_new, next_inj_new, h_out_new):
        ttnn.deallocate(t)

    # Also verify final hc_mixer boundary (use_combine=False, BF16 weights, DRAM hyper_mem) with branch_ranks=4.
    w_down_bf16 = mega.pack_w_down_mega(device, w_down_raw, None, dtype=ttnn.bfloat16, cores_per_bank=cpb)
    w_up_bf16 = mega.pack_w_up_mega(device, w_up_raw, dtype=ttnn.bfloat16)
    hyper_dev_fin = _bf16_dev(device, hyper_h.reshape(1, 1, HC_COUNT, H), ttnn.L1_MEMORY_CONFIG)
    inj_dev_fin = _bf16_dev(device, inj_in_h.reshape(1, 1, HC_COUNT, 1), ttnn.L1_MEMORY_CONFIG)
    mixed_fin, next_inj_fin, h_out_fin = mega.mhc_mega_op(
        hyper_dev_fin, gamma_dev, w_down_bf16, w_up_bf16,
        branch_out=y_all_new, inject_col=inj_dev_fin,
        use_combine=False, eps=EPS, lowrank=LOWRANK,
        out_mem=ttnn.L1_MEMORY_CONFIG, hyper_mem=ttnn.DRAM_MEMORY_CONFIG, inject_mem=ttnn.DRAM_MEMORY_CONFIG,
        cores_per_bank=cpb, pack128=True, dual_noc_comm=True, live_face=True, local_const=True, live_out=False,
        branch_ranks=4,
    )
    assert next_inj_fin is None
    got_fin_m = ttnn.to_torch(mixed_fin).float().reshape(1, H)
    for t in (y_all_new, w_down_bf16, w_up_bf16, hyper_dev_fin, inj_dev_fin, mixed_fin, h_out_fin):
        ttnn.deallocate(t)

    g_true = torch.sigmoid(torch.tensor(2.0, dtype=torch.float64))
    y_ranks_fp64 = [yr.reshape(1, H).double() + g_true * sh.reshape(1, H).double() for yr, sh in zip(yr_ranks_h, sh_ranks_h)]
    ref_m, ref_i, ref_h = _mhc_ref_fp64(hyper_h, gamma_h, inj_in_h, y_ranks_fp64, w_down_q, w_comb_q, w_up_q)
    ref_fin_m, _, _ = _mhc_ref_fp64(
        hyper_h, gamma_h, inj_in_h, y_ranks_fp64,
        w_down_raw.to(torch.bfloat16).float(), w_comb_raw.to(torch.bfloat16).float(), w_up_raw.to(torch.bfloat16).float(),
    )

    # Compare new vs old and new vs FP64 host reference.
    _assert_close("h_out new vs old", got_new_h, got_old_h, rtol=1.5e-2, atol=1.5e-2)
    _assert_close("mixed new vs old", got_new_m, got_old_m, rtol=1.5e-2, atol=1.5e-2)
    _assert_close("next_inj new vs old", got_new_i, got_old_i, rtol=1.5e-2, atol=1.5e-2)

    _assert_close("h_out new vs fp64", got_new_h, ref_h, rtol=2.5e-2, atol=2.5e-2)
    _assert_close("mixed new vs fp64", got_new_m, ref_m, rtol=2.5e-2, atol=2.5e-2)
    _assert_close("next_inj new vs fp64", got_new_i, ref_i, rtol=2.5e-2, atol=2.5e-2)
    _assert_close("final hc_mixer mixed new vs fp64", got_fin_m, ref_fin_m, rtol=2.5e-2, atol=2.5e-2)

    # Injected fault: wrong sg_tile_off=0 (reads decoy logit -3.0 instead of +2.0) on rank 2.
    fault_ranks = []
    for r in range(4):
        p_r = fa.gated_add_pack(
            yr_devs[r], sh_devs[r], sg_dev,
            sg_tile_off=(0 if r == 2 else 16),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        fault_ranks.append(ttnn.to_memory_config(p_r, ttnn.DRAM_MEMORY_CONFIG))
        ttnn.deallocate(p_r)
    y_all_fault_dram = ttnn.concat(fault_ranks, dim=3)
    for t in fault_ranks:
        ttnn.deallocate(t)
    y_all_fault = ttnn.to_memory_config(y_all_fault_dram, ttnn.L1_MEMORY_CONFIG)
    ttnn.deallocate(y_all_fault_dram)
    hyper_dev_f = _bf16_dev(device, hyper_h.reshape(1, 1, HC_COUNT, H), ttnn.L1_MEMORY_CONFIG)
    inj_dev_f = _bf16_dev(device, inj_in_h.reshape(1, 1, HC_COUNT, 1), ttnn.L1_MEMORY_CONFIG)
    mixed_f, next_inj_f, h_out_f = mega.mhc_mega_op(
        hyper_dev_f, gamma_dev, w_down_sk, w_up_grp,
        branch_out=y_all_fault, inject_col=inj_dev_f,
        use_combine=True, eps=EPS, lowrank=LOWRANK,
        out_mem=ttnn.L1_MEMORY_CONFIG, hyper_mem=ttnn.L1_MEMORY_CONFIG, inject_mem=ttnn.L1_MEMORY_CONFIG,
        cores_per_bank=cpb, pack128=True, dual_noc_comm=True, live_face=True, local_const=True, live_out=False,
        branch_ranks=4,
    )
    got_f_h = ttnn.to_torch(h_out_f).float().reshape(HC_COUNT, H)
    with pytest.raises(AssertionError):
        _assert_close("injected fault must fail", got_f_h, ref_h, rtol=2.5e-2, atol=2.5e-2)

    for t in (
        *yr_devs, *sh_devs, sg_dev, gamma_dev, w_down_sk, w_up_grp, mixed_old, next_inj_old, h_out_old,
        y_all_fault, hyper_dev_f, inj_dev_f, mixed_f, next_inj_f, h_out_f,
    ):
        ttnn.deallocate(t)
