# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-chip device parity tests for DeepSeek-V4.1-Flash fast dense, fused router, and packed CCL paths."""

from __future__ import annotations

import os

import pytest
import torch

pytest.importorskip("ttnn")

from tt_strata.kernels import bh_fast_aux as fa
from tt_strata.kernels import strata_moe as sm
from tt_strata.kernels.bh_group_router import (
    pack_dense_bias_f32,
    sigmoid_group_router_batched,
    sigmoid_group_router_from_logits,
)
from tt_strata.runners import bh_tp4_ops as tp4
from tt_strata.runners.bh_kda_mla import BlackholeSwiGLUClamped
from tt_strata.runners.deepseek_v41_runner import _ds_fast_dense, _ds_fast_router, _ds_packed_ccl

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, trace_region_size=0)
    dev.enable_program_cache()
    yield dev
    ttnn.close_device(dev)


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Return max distance in BF16 units of the last place (treats +0.0 and -0.0 as equal)."""
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    assert af.shape == bf.shape, (af.shape, bf.shape)
    assert torch.isfinite(af).all() and torch.isfinite(bf).all(), "non-finite BF16 output"
    ua = a.to(torch.bfloat16).contiguous().reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.to(torch.bfloat16).contiguous().reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
    return int((oa - ob).abs().max().item())


def _assert_no_worse(name: str, old: torch.Tensor, new: torch.Tensor, exact: torch.Tensor) -> None:
    """Judge both paths by FP64: values that cancel to nearly zero change sign within the rounding of either path."""
    top = exact.abs().max().clamp_min(1e-30)
    e_old, e_new = (float((t.double() - exact).norm() / exact.norm().clamp_min(1e-30)) for t in (old, new))
    m_old, m_new = (float((t.double() - exact).abs().max() / top) for t in (old, new))
    print(f"[ds_fast] {name}: error against FP64 old={e_old:.3e} new={e_new:.3e} largest old={m_old:.3e} new={m_new:.3e}", flush=True)
    assert e_new <= 1.05 * e_old + 1e-6 and m_new <= 1.5 * m_old + 1e-6, f"{name}: new path is further from FP64"


def _to_tile(dev, t: torch.Tensor, *, dtype=None, mc=None):
    import ttnn

    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG,
    )


def _dense_inputs(k: int, rows: int, seed: int) -> list[tuple[str, torch.Tensor]]:
    rng = torch.Generator().manual_seed(seed)
    rand = (torch.randn((1, 1, rows, k), generator=rng, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    zeros = torch.zeros((1, 1, rows, k), dtype=torch.bfloat16)
    alt = torch.where((torch.arange(k) & 1) == 0, 1.5, -1.5).to(torch.bfloat16).reshape(1, 1, 1, k).expand(1, 1, rows, k).clone()
    large = (torch.randn((1, 1, rows, k), generator=rng, dtype=torch.float32) * 6.0).to(torch.bfloat16)
    tiny = (torch.randn((1, 1, rows, k), generator=rng, dtype=torch.float32) * 1e-3).to(torch.bfloat16)
    return [("random", rand), ("zeros", zeros), ("alternating", alt), ("large", large), ("tiny", tiny)]


def _check_router_parity(
    dev,
    logits_f32: torch.Tensor,
    bias_f32: torch.Tensor,
    *,
    top_k: int = 6,
    scale: float = 2.5,
    score_mode: str = "sqrt_softplus",
    max_weight_ulp: int = 2,
    check_exact_ids: bool = True,
) -> int:
    """Compare old 4-op router (softplus + sqrt + add + batched BRISC) vs fused router from logits."""
    import ttnn

    E = int(bias_f32.numel())
    logits_dev = _to_tile(dev, logits_f32.reshape(1, 1, 1, E), dtype=ttnn.float32, mc=ttnn.L1_MEMORY_CONFIG)
    bias_dev = _to_tile(dev, bias_f32.reshape(1, 1, 1, E), dtype=ttnn.float32, mc=ttnn.DRAM_MEMORY_CONFIG)
    bias_dense = pack_dense_bias_f32(dev, bias_f32.reshape(-1), chips=1)

    sp = ttnn.softplus(logits_dev)
    scores = ttnn.sqrt(sp)
    ttnn.deallocate(sp)
    biased = ttnn.add(scores, bias_dev)
    old_ids_d, old_w_d = sigmoid_group_router_batched(
        scores,
        biased,
        T=1,
        E=E,
        top_k=top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=scale,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ttnn.deallocate(scores)
    ttnn.deallocate(biased)

    new_ids_d, new_w_d = sigmoid_group_router_from_logits(
        logits_dev,
        bias_dense,
        E=E,
        top_k=top_k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=scale,
        score_mode=score_mode,
    )

    old_ids = ttnn.to_torch(old_ids_d).reshape(-1).to(torch.int64)
    old_w = ttnn.to_torch(old_w_d).reshape(-1).to(torch.bfloat16)
    new_ids = ttnn.to_torch(new_ids_d).reshape(-1).to(torch.int64)
    new_w = ttnn.to_torch(new_w_d).reshape(-1).to(torch.bfloat16)

    for t in (logits_dev, bias_dev, bias_dense, old_ids_d, old_w_d, new_ids_d, new_w_d):
        ttnn.deallocate(t)

    assert torch.equal(new_ids[top_k:], torch.zeros(32 - top_k, dtype=torch.int64)), "non-zero tail ids"
    assert torch.equal(new_w[top_k:].view(torch.int16), torch.zeros(32 - top_k, dtype=torch.int16)), "non-zero tail weights"
    if check_exact_ids:
        assert torch.equal(new_ids[:top_k], old_ids[:top_k]), (
            f"router ids mismatch: new={new_ids[:top_k].tolist()} old={old_ids[:top_k].tolist()}"
        )
    ulp = _bf16_ulp_diff(new_w[:top_k], old_w[:top_k])
    assert ulp <= max_weight_ulp, (
        f"router weight ULP {ulp} > {max_weight_ulp}: new={new_w[:top_k].tolist()} old={old_w[:top_k].tolist()}"
    )
    return ulp


def test_switches_off_by_default(monkeypatch):
    for name in ("STRATA_DS_FAST_DENSE", "STRATA_DS_FAST_ROUTER", "STRATA_DS_PACKED_CCL", "STRATA_CCL_LINKS"):
        monkeypatch.delenv(name, raising=False)
    assert not _ds_fast_dense()
    assert not _ds_fast_router()
    assert not _ds_packed_ccl()
    import ttnn

    assert "num_links" not in sm._ccl_kw(ttnn.L1_MEMORY_CONFIG)
    assert sm._ccl_kw(ttnn.L1_MEMORY_CONFIG, num_links=2)["num_links"] == 2
    monkeypatch.setenv("STRATA_CCL_LINKS", "1")
    assert "num_links" not in sm._ccl_kw(ttnn.L1_MEMORY_CONFIG, num_links=2)
    monkeypatch.delenv("STRATA_CCL_LINKS", raising=False)
    monkeypatch.setenv("STRATA_CCL_L1", "")
    assert sm.ccl_mem_cfg() == ttnn.DRAM_MEMORY_CONFIG
    monkeypatch.delenv("STRATA_CCL_L1", raising=False)


def test_fast_dense_attention_and_shared_parity(device, monkeypatch):
    import ttnn

    monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
    monkeypatch.setenv("STRATA_FL_MODE", "opt")
    monkeypatch.delenv("STRATA_BFP8_LOFI", raising=False)

    # Per-chip DeepSeek-V4.1-Flash attention projection shapes (out_loc, in_loc).
    shapes = [
        ("wq_a", 1536, 5120, "rep"),
        ("wq_b", 8192, 1536, "col"),
        ("wkv", 512, 5120, "rep"),
        ("wo_a", 1024, 4096, "ranks"),
        ("wo_b", 5120, 2048, "row"),
    ]
    worst_ulp = 0
    for idx, (name, n_out, k_in, kind) in enumerate(shapes):
        rng = torch.Generator().manual_seed(100 + idx)
        w_cpu = (torch.randn((n_out, k_in), generator=rng, dtype=torch.float32) * (k_in ** -0.5)).to(torch.bfloat16)

        if kind == "rep":
            w_old = tp4.replicated_matrix(device, w_cpu, "bfp8", 1, force_fl=False)
            w_new = tp4.replicated_matrix(device, w_cpu, "bfp8", 1, force_fl=True)
        elif kind == "col":
            w_old = tp4.sharded_col_matrix(device, w_cpu, "bfp8", 1, force_fl=False)
            w_new = tp4.sharded_col_matrix(device, w_cpu, "bfp8", 1, force_fl=True)
        elif kind == "ranks":
            w_old = tp4.sharded_col_ranks(device, [w_cpu], "bfp8", 1, force_fl=False)
            w_new = tp4.sharded_col_ranks(device, [w_cpu], "bfp8", 1, force_fl=True)
        else:
            w_old = tp4.sharded_row_matrix(device, w_cpu, "bfp8", 1, force_fl=False)
            w_new = tp4.sharded_row_matrix(device, w_cpu, "bfp8", 1, force_fl=True)

        assert not isinstance(w_old, tp4._FLWeight), f"{name}: stock mode unexpectedly used fast_linear"
        assert isinstance(w_new, tp4._FLWeight), f"{name}: force_fl=True did not pack fast_linear weight"

        # Verify decode (rows=1) and prompt/prefill (rows=32, 128, 512) reuse the same _FLWeight.
        for rows in (1, 32, 128, 512):
            mc = ttnn.L1_MEMORY_CONFIG if rows == 1 else ttnn.DRAM_MEMORY_CONFIG
            cases = _dense_inputs(k_in, rows, seed=200 + idx * 10 + rows) if rows <= 32 else _dense_inputs(k_in, rows, seed=200 + idx * 10 + rows)[:2]
            for case, x_cpu in cases:
                x_dev = _to_tile(device, x_cpu, mc=mc)
                y_old = tp4.local_linear(x_dev, w_old, "hifi2", mc=ttnn.DRAM_MEMORY_CONFIG)
                y_new = tp4.local_linear(x_dev, w_new, "hifi2", mc=ttnn.DRAM_MEMORY_CONFIG)
                got_old = ttnn.to_torch(y_old)[:, :, :rows, :n_out]
                got_new = ttnn.to_torch(y_new)[:, :, :rows, :n_out]
                ttnn.deallocate(x_dev)
                ttnn.deallocate(y_old)
                ttnn.deallocate(y_new)

                ulp = _bf16_ulp_diff(got_new, got_old)
                worst_ulp = max(worst_ulp, ulp)
                print(f"[ds_fast_dense] {name} rows={rows} case={case}: max_ulp={ulp}", flush=True)
                assert ulp <= 4, f"{name} rows={rows} case={case}: max_ulp={ulp} > 4"

        ttnn.deallocate(w_old)
        ttnn.deallocate(w_new.packed["w"])

    # Shared expert per-chip width (I_sh_loc=576 -> 2*I_sh_loc=1152 = 36 tiles across 8 banks, kt=18 on down).
    H, I_loc = 5120, 576
    rng = torch.Generator().manual_seed(777)
    wg = (torch.randn((I_loc, H), generator=rng) * (H ** -0.5)).to(torch.bfloat16)
    wu = (torch.randn((I_loc, H), generator=rng) * (H ** -0.5)).to(torch.bfloat16)
    wd = (torch.randn((H, I_loc), generator=rng) * (I_loc ** -0.5)).to(torch.bfloat16)
    sh_old = BlackholeSwiGLUClamped(device, wg, wu, wd, fmt="bfp8", swiglu_limit=10.0, chips=1, force_fl=False)
    sh_new = BlackholeSwiGLUClamped(device, wg, wu, wd, fmt="bfp8", swiglu_limit=10.0, chips=1, force_fl=True)
    assert sh_new.megatron and isinstance(sh_new.impl.w_gu, tp4._FLWeight) and isinstance(sh_new.impl.w_down, tp4._FLWeight)

    wg_t, wu_t, wd_t = (ttnn.to_torch(t).double().reshape(t.shape[-2], t.shape[-1]) for t in (sh_old.w_gate, sh_old.w_up, sh_old.w_down))
    assert tuple(wg_t.shape) == (H, I_loc) and tuple(wd_t.shape) == (I_loc, H)
    for rows in (1, 32, 128, 512):
        mc = ttnn.L1_MEMORY_CONFIG if rows == 1 else ttnn.DRAM_MEMORY_CONFIG
        cases = _dense_inputs(H, rows, seed=880 + rows) if rows <= 32 else _dense_inputs(H, rows, seed=880 + rows)[:2]
        for case, x_cpu in cases:
            x_dev = _to_tile(device, x_cpu, mc=mc)
            y_old = sh_old.forward_partial(x_dev, rows=rows, out_mc=ttnn.DRAM_MEMORY_CONFIG)
            y_new = sh_new.forward_partial(x_dev, rows=rows, out_mc=ttnn.DRAM_MEMORY_CONFIG)
            got_old = ttnn.to_torch(y_old)[:, :, :rows, :H]
            got_new = ttnn.to_torch(y_new)[:, :, :rows, :H]
            ttnn.deallocate(x_dev)
            ttnn.deallocate(y_old)
            ttnn.deallocate(y_new)

            ulp = _bf16_ulp_diff(got_new, got_old)
            worst_ulp = max(worst_ulp, ulp)
            print(f"[ds_fast_dense] shared_mlp rows={rows} case={case}: max_ulp={ulp}", flush=True)
            x64 = x_cpu.double()
            exact = (torch.nn.functional.silu((x64 @ wg_t).clamp(max=10.0)) * (x64 @ wu_t).clamp(-10.0, 10.0)) @ wd_t
            _assert_no_worse(f"shared_mlp rows={rows} case={case}", got_old, got_new, exact)

    for t in (sh_old.w_gate, sh_old.w_up, sh_old.w_down, sh_new.impl.w_gu.packed["w"], sh_new.impl.w_down.packed["w"]):
        ttnn.deallocate(t)
    print(f"[ds_fast_dense] overall max_ulp={worst_ulp}", flush=True)


def test_fast_router_sqrt_softplus_parity_and_ties(device, monkeypatch):
    import ttnn

    monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
    monkeypatch.setenv("STRATA_FL_MODE", "opt")
    E, H, top_k, scale = 384, 5120, 6, 2.5
    rng = torch.Generator().manual_seed(4242)

    # 1. Direct logits -> router parity on random and extreme cases (including strict tie-breaking).
    bias_rand = torch.randn((E,), generator=rng, dtype=torch.float32) * 0.1
    bias_rand = bias_rand - bias_rand.mean()
    bias_zero = torch.zeros((E,), dtype=torch.float32)

    logits_rand = torch.randn((E,), generator=rng, dtype=torch.float32) * 3.0
    logits_all_tie = torch.full((E,), 1.25, dtype=torch.float32)
    logits_boundary_tie = torch.full((E,), -5.0, dtype=torch.float32)
    logits_boundary_tie[10:20] = 2.0  # 10 experts tied -> must select [10, 11, 12, 13, 14, 15]
    logits_large_pos = torch.linspace(15.0, 45.0, E, dtype=torch.float32)
    logits_large_neg = torch.full((E,), -120.0, dtype=torch.float32)
    logits_large_neg[[3, 17, 64, 129, 255, 383]] = torch.tensor([-110.0, -95.0, -50.0, 0.0, 12.0, 35.0])
    logits_all_neg = torch.full((E,), -150.0, dtype=torch.float32)  # softplus == 0.0 -> guard must avoid NaN
    # Close FP32 spacing (2e-4 around 1.0) collapses under TF32 (10-bit mantissa ~1e-3), catching missing UnpackToDestFp32.
    logits_tf32_close = torch.full((E,), -2.0, dtype=torch.float32)
    logits_tf32_close[100:108] = torch.tensor(
        [1.0000, 1.0002, 1.0004, 1.0006, 1.0008, 1.0010, 1.0012, 1.0014], dtype=torch.float32
    )
    bias_tf32_close = torch.zeros((E,), dtype=torch.float32)
    bias_tf32_close[200:208] = torch.tensor(
        [0.5000, 0.5002, 0.5004, 0.5006, 0.5008, 0.5010, 0.5012, 0.5014], dtype=torch.float32
    )
    logits_bias_close = torch.full((E,), 1.0, dtype=torch.float32)

    cases = [
        ("random", logits_rand, bias_rand, True),
        ("all_tie", logits_all_tie, bias_zero, True),
        ("boundary_tie", logits_boundary_tie, bias_zero, True),
        ("large_pos", logits_large_pos, bias_rand, True),
        ("large_neg_mixed", logits_large_neg, bias_zero, True),
        ("all_underflow_zero", logits_all_neg, bias_zero, True),
        ("tf32_close_logits", logits_tf32_close, bias_zero, True),
        ("tf32_close_bias", logits_bias_close, bias_tf32_close, True),
    ]
    worst_ulp = 0
    for name, lg, bs, exact_ids in cases:
        ulp = _check_router_parity(device, lg, bs, top_k=top_k, scale=scale, check_exact_ids=exact_ids)
        worst_ulp = max(worst_ulp, ulp)
        print(f"[ds_fast_router] direct case={name}: max_ulp={ulp}", flush=True)

    # Independent PyTorch FP32 reference check on large positive logits (catches shared TT-NN/kernel drift).
    lg_ref_d = _to_tile(device, logits_large_pos.reshape(1, 1, 1, E), dtype=ttnn.float32, mc=ttnn.L1_MEMORY_CONFIG)
    bs_ref_d = pack_dense_bias_f32(device, bias_rand, chips=1)
    ref_ids_d, ref_w_d = sigmoid_group_router_from_logits(
        lg_ref_d, bs_ref_d, E=E, top_k=top_k, n_group=1, topk_group=1, routed_scaling_factor=scale, score_mode="sqrt_softplus"
    )
    pt_scores = torch.sqrt(torch.nn.functional.softplus(logits_large_pos, beta=1.0, threshold=20.0))
    pt_top = torch.topk(pt_scores + bias_rand, top_k).indices
    pt_sel = pt_scores[pt_top]
    pt_w = (pt_sel / (pt_sel.sum() + 1e-20) * scale).to(torch.bfloat16)
    assert torch.equal(ttnn.to_torch(ref_ids_d).reshape(-1)[:top_k].to(torch.int64), pt_top)
    assert _bf16_ulp_diff(ttnn.to_torch(ref_w_d).reshape(-1)[:top_k], pt_w) <= 2
    for t in (lg_ref_d, bs_ref_d, ref_ids_d, ref_w_d):
        ttnn.deallocate(t)

    # Verify E=512 (covers SFPU iterations d=6,7 for rows 12..15 of faces 0 & 1).
    logits_512 = torch.full((512,), -5.0, dtype=torch.float32)
    logits_512[490:512] = torch.linspace(0.5, 4.0, 22, dtype=torch.float32)
    ulp_512 = _check_router_parity(device, logits_512, torch.zeros((512,), dtype=torch.float32), top_k=top_k, scale=scale)
    worst_ulp = max(worst_ulp, ulp_512)

    # Verify program-cache runtime address renewal with simultaneously live buffers at distinct addresses.
    lg_a = _to_tile(device, logits_rand.reshape(1, 1, 1, E), dtype=ttnn.float32, mc=ttnn.L1_MEMORY_CONFIG)
    lg_b = _to_tile(device, logits_large_pos.reshape(1, 1, 1, E), dtype=ttnn.float32, mc=ttnn.L1_MEMORY_CONFIG)
    bs_a = pack_dense_bias_f32(device, bias_rand, chips=1)
    bs_b = pack_dense_bias_f32(device, bias_zero, chips=1)
    assert lg_a.buffer_address() != lg_b.buffer_address() and bs_a.buffer_address() != bs_b.buffer_address()
    ia, wa = sigmoid_group_router_from_logits(
        lg_a, bs_a, E=E, top_k=top_k, n_group=1, topk_group=1, routed_scaling_factor=scale, score_mode="sqrt_softplus"
    )
    ib, wb = sigmoid_group_router_from_logits(
        lg_b, bs_b, E=E, top_k=top_k, n_group=1, topk_group=1, routed_scaling_factor=scale, score_mode="sqrt_softplus"
    )
    assert ia.buffer_address() != ib.buffer_address() and wa.buffer_address() != wb.buffer_address()
    assert not torch.equal(ttnn.to_torch(ia).reshape(-1)[:top_k], ttnn.to_torch(ib).reshape(-1)[:top_k])
    for t in (lg_a, lg_b, bs_a, bs_b, ia, wa, ib, wb):
        ttnn.deallocate(t)

    # Positive parity check for score_mode="sigmoid" with n_group=8, topk_group=4, extra_cnt=1 (GLM/Ling path).
    lg_sig = torch.randn((512,), generator=rng, dtype=torch.float32) * 2.0
    bs_sig = torch.randn((512,), generator=rng, dtype=torch.float32) * 0.1
    lg_sig_d = _to_tile(device, lg_sig.reshape(1, 1, 1, 512), dtype=ttnn.float32, mc=ttnn.L1_MEMORY_CONFIG)
    bs_sig_d = _to_tile(device, bs_sig.reshape(1, 1, 1, 512), dtype=ttnn.float32, mc=ttnn.DRAM_MEMORY_CONFIG)
    bs_sig_dense = pack_dense_bias_f32(device, bs_sig, chips=1)
    sc_sig = ttnn.sigmoid(lg_sig_d)
    ch_sig = ttnn.add(sc_sig, bs_sig_d)
    ref_ids_d, ref_w_d = sigmoid_group_router_batched(
        sc_sig, ch_sig, T=1, E=512, top_k=8, n_group=8, topk_group=4, routed_scaling_factor=2.5, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    got_ids_d, got_w_d = sigmoid_group_router_from_logits(
        lg_sig_d, bs_sig_dense, E=512, top_k=8, n_group=8, topk_group=4, routed_scaling_factor=2.5, extra_cnt=1, extra_id0=512, score_mode="sigmoid"
    )
    assert torch.equal(ttnn.to_torch(got_ids_d).reshape(-1)[:8], ttnn.to_torch(ref_ids_d).reshape(-1)[:8])
    assert int(ttnn.to_torch(got_ids_d).reshape(-1)[8].item()) == 512
    assert _bf16_ulp_diff(ttnn.to_torch(got_w_d).reshape(-1)[:8], ttnn.to_torch(ref_w_d).reshape(-1)[:8]) <= 2
    for t in (lg_sig_d, bs_sig_d, bs_sig_dense, sc_sig, ch_sig, ref_ids_d, ref_w_d, got_ids_d, got_w_d):
        ttnn.deallocate(t)

    # 2. End-to-end linear + router parity (and verify single _FLWeight also serves prefill rows=32).
    w_gate_cpu = (torch.randn((E, H), generator=rng) * (H ** -0.5)).to(torch.bfloat16)
    w_old = tp4.replicated_matrix(device, w_gate_cpu, "bf16", 1)
    w_new = tp4.replicated_fl_router_matrix(device, w_gate_cpu, 1, fmt="bf16")
    assert not isinstance(w_old, tp4._FLWeight)
    assert isinstance(w_new, tp4._FLWeight)
    bias_dev = _to_tile(device, bias_rand.reshape(1, 1, 1, E), dtype=ttnn.float32)
    bias_dense = pack_dense_bias_f32(device, bias_rand, chips=1)

    x_cpu = (torch.randn((1, 1, 1, H), generator=rng) * 0.5).to(torch.bfloat16)
    x_dev = _to_tile(device, x_cpu, mc=ttnn.L1_MEMORY_CONFIG)
    lg_old = tp4.local_linear(x_dev, w_old, "hifi4", out32=True)
    sp = ttnn.softplus(lg_old); ttnn.deallocate(lg_old)
    sc = ttnn.sqrt(sp); ttnn.deallocate(sp)
    bi = ttnn.add(sc, bias_dev)
    old_ids_d, old_w_d = sigmoid_group_router_batched(
        sc, bi, T=1, E=E, top_k=top_k, n_group=1, topk_group=1, routed_scaling_factor=scale, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ttnn.deallocate(sc); ttnn.deallocate(bi)

    lg_new = tp4.local_linear(x_dev, w_new, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
    new_ids_d, new_w_d = sigmoid_group_router_from_logits(
        lg_new, bias_dense, E=E, top_k=top_k, n_group=1, topk_group=1, routed_scaling_factor=scale, score_mode="sqrt_softplus",
    )
    ttnn.deallocate(lg_new)

    old_ids = ttnn.to_torch(old_ids_d).reshape(-1)[:top_k].to(torch.int64)
    new_ids = ttnn.to_torch(new_ids_d).reshape(-1)[:top_k].to(torch.int64)
    old_w = ttnn.to_torch(old_w_d).reshape(-1)[:top_k].to(torch.bfloat16)
    new_w = ttnn.to_torch(new_w_d).reshape(-1)[:top_k].to(torch.bfloat16)
    e2e_ulp = _bf16_ulp_diff(new_w, old_w)
    worst_ulp = max(worst_ulp, e2e_ulp)
    print(f"[ds_fast_router] end-to-end max_ulp={e2e_ulp} ids_match={bool(torch.equal(old_ids, new_ids))}", flush=True)
    assert torch.equal(new_ids, old_ids)
    assert e2e_ulp <= 2

    # Prefill path reuses the same w_new _FLWeight with out32=True across rows=32, 128 (Dst fallback), 512 (_matmul_prefill).
    for pf_rows in (32, 128, 512):
        x_pf_cpu = (torch.randn((1, 1, pf_rows, H), generator=rng) * 0.5).to(torch.bfloat16)
        x_pf = _to_tile(device, x_pf_cpu)
        pf_old = tp4.local_linear(x_pf, w_old, "hifi4", out32=True)
        pf_new = tp4.local_linear(x_pf, w_new, "hifi4", out32=True)
        pf_ulp = _bf16_ulp_diff(ttnn.to_torch(pf_new), ttnn.to_torch(pf_old))
        print(f"[ds_fast_router] prefill rows={pf_rows} logits bf16-equiv max_ulp={pf_ulp}", flush=True)
        cut = (slice(None), slice(None), slice(0, pf_rows), slice(0, E))
        _assert_no_worse(f"router logits rows={pf_rows}", ttnn.to_torch(pf_old)[cut], ttnn.to_torch(pf_new)[cut], x_pf_cpu.double() @ w_gate_cpu.double().T)
        ttnn.deallocate(x_pf); ttnn.deallocate(pf_old); ttnn.deallocate(pf_new)

    for t in (x_dev, old_ids_d, old_w_d, new_ids_d, new_w_d, bias_dev, bias_dense, w_old, w_new.packed["w"]):
        ttnn.deallocate(t)


def test_packed_ccl_row_pack_and_reduce4_parity(device):
    """Compare unpacked vs one-row packed reduce4 on H=5120 (simulating 4-chip gathered partials on 1 chip)."""
    import ttnn

    worst_ulp = 0
    for H in (5120, 4608):
        rng = torch.Generator().manual_seed(9001 + H)
        cases = [
            ("random", [torch.randn((1, 1, 1, H), generator=rng).to(torch.bfloat16) for _ in range(4)]),
            ("zeros", [torch.zeros((1, 1, 1, H), dtype=torch.bfloat16) for _ in range(4)]),
            (
                "extreme_cancel",
                [
                    torch.full((1, 1, 1, H), 1e4, dtype=torch.bfloat16),
                    torch.full((1, 1, 1, H), -1e4, dtype=torch.bfloat16),
                    torch.linspace(-100.0, 100.0, H, dtype=torch.bfloat16).reshape(1, 1, 1, H),
                    torch.full((1, 1, 1, H), 0.25, dtype=torch.bfloat16),
                ],
            ),
        ]
        for src_name, src_mc in (("L1", ttnn.L1_MEMORY_CONFIG), ("DRAM", ttnn.DRAM_MEMORY_CONFIG)):
            for name, ranks in cases:
                rank_devs = [_to_tile(device, r, mc=src_mc) for r in ranks]
                unpacked_all = ttnn.concat(rank_devs, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
                old_sum = fa.reduce4(unpacked_all, cores=24, memory_config=ttnn.L1_MEMORY_CONFIG, packed_width=None)

                packed_ranks = [fa.pack_decode_row(r) for r in rank_devs]
                packed_all = ttnn.concat(packed_ranks, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
                new_sum = fa.reduce4(packed_all, cores=24, memory_config=ttnn.L1_MEMORY_CONFIG, packed_width=H)

                got_old = ttnn.to_torch(old_sum)[:, :, :1, :H]
                got_new = ttnn.to_torch(new_sum)[:, :, :1, :H]
                ulp = _bf16_ulp_diff(got_new, got_old)
                worst_ulp = max(worst_ulp, ulp)
                print(f"[ds_packed_ccl] H={H} src={src_name} case={name}: max_ulp={ulp}", flush=True)
                assert ulp == 0, f"packed reduce4 differed by {ulp} ULP on H={H} src={src_name} case={name}"

                for t in (*rank_devs, unpacked_all, old_sum, *packed_ranks, packed_all, new_sum):
                    ttnn.deallocate(t)
    print(f"[ds_packed_ccl] overall max_ulp={worst_ulp}", flush=True)


def test_injected_fault_caught(device):
    """Inject a wrong score function (sigmoid instead of sqrt_softplus) and verify parity check fails."""
    E = 384
    rng = torch.Generator().manual_seed(1337)
    logits = torch.randn((E,), generator=rng, dtype=torch.float32) * 3.0
    # Push clear positive values where sigmoid saturates near 1.0 while sqrt(softplus(x)) grows as sqrt(x).
    logits[:6] = torch.tensor([12.0, 9.0, 6.0, 4.0, 2.5, 1.5], dtype=torch.float32)
    bias = torch.zeros((E,), dtype=torch.float32)

    with pytest.raises(AssertionError):
        _check_router_parity(
            device,
            logits,
            bias,
            top_k=6,
            scale=2.5,
            score_mode="sigmoid",
            max_weight_ulp=2,
            check_exact_ids=True,
        )
