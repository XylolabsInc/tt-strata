# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-chip Blackhole parity test for DeepSeek-V4.1-Flash fused residual streams (H=5120)."""

from __future__ import annotations

import os

import pytest
import torch

from tt_strata.kernels import bh_fast_aux
from tt_strata.runners.bh_kda_mla import BlackholeSinkhornMHC
from tt_strata.runners.deepseek_v41_runner import BlackholePipelinedMHC

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")

H = 5120
HC = 4
ITERS = 20
HC_EPS = 1e-6
RMS_EPS = 1e-6


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, trace_region_size=0)
    dev.enable_program_cache()
    yield dev
    ttnn.close_device(dev)


def _to_tile(dev, tensor: torch.Tensor, *, l1: bool = False):
    import ttnn

    mc = ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(
        tensor.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mc,
    )


def _read_bf16(tensor, shape: tuple[int, ...]) -> torch.Tensor:
    import ttnn

    return ttnn.to_torch(tensor).reshape(shape).to(torch.bfloat16).contiguous()


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert a.shape == b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite BF16 output"
    ua = a.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    oa = torch.where((ua & 0x8000) != 0, -(ua & 0x7FFF), ua)
    ob = torch.where((ub & 0x8000) != 0, -(ub & 0x7FFF), ub)
    return int((oa - ob).abs().max().item())


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _make_weights(seed: int, *, bfp8_exact: bool = False, skewed_bias: bool = False):
    rng = torch.Generator().manual_seed(seed)
    if bfp8_exact:
        signs = torch.randint(0, 2, (24, HC * H), generator=rng, dtype=torch.int32) * 2 - 1
        fn = (signs.to(torch.float32) * 0.03125).to(torch.bfloat16)
    else:
        fn = (torch.randn((24, HC * H), generator=rng) * 0.02).to(torch.bfloat16)
    if skewed_bias:
        base = torch.tensor(
            [
                -3.0, 2.5, -1.5, 4.0,
                3.5, -2.0, 1.0, -3.5,
                -6.0, 4.0, -2.0, 5.0,
                5.0, -5.0, 3.0, -4.0,
                -4.0, -3.0, 6.0, 1.0,
                2.0, 5.0, -6.0, -1.0,
            ],
            dtype=torch.float32,
        )
    else:
        base = torch.randn((24,), generator=rng, dtype=torch.float32) * 0.4
    scale = torch.tensor([0.25, 0.55, 0.90], dtype=torch.float32)
    return fn, base, scale


def _make_cases() -> list[tuple[str, torch.Tensor, list[torch.Tensor]]]:
    rng = torch.Generator().manual_seed(20260512)
    base_h = torch.randn((1, 1, HC, H), generator=rng).to(torch.bfloat16)
    base_parts = [(torch.randn((1, 1, 1, H), generator=rng) * 0.5).to(torch.bfloat16) for _ in range(4)]

    tail_h = torch.zeros((1, 1, HC, H), dtype=torch.bfloat16)
    tail_h[:, :, :, 4096:] = torch.randn((1, 1, HC, H - 4096), generator=rng).to(torch.bfloat16)
    tail_parts = [torch.zeros((1, 1, 1, H), dtype=torch.bfloat16) for _ in range(4)]
    for p in tail_parts:
        p[:, :, :, 4096:] = (torch.randn((1, 1, 1, H - 4096), generator=rng) * 0.5).to(torch.bfloat16)

    last_core_h = torch.zeros((1, 1, HC, H), dtype=torch.bfloat16)
    last_core_h[:, :, :, 4864:] = torch.randn((1, 1, HC, H - 4864), generator=rng).to(torch.bfloat16)
    last_core_parts = [torch.zeros((1, 1, 1, H), dtype=torch.bfloat16) for _ in range(4)]
    for p in last_core_parts:
        p[:, :, :, 4864:] = (torch.randn((1, 1, 1, H - 4864), generator=rng) * 0.5).to(torch.bfloat16)

    spike_h = (torch.randn((1, 1, HC, H), generator=rng) * 1e-2).to(torch.bfloat16)
    spike_h[0, 0, 0, 7] = 128.0
    spike_h[0, 0, 1, 2049] = -128.0
    spike_h[0, 0, 2, 4100] = 128.0
    spike_h[0, 0, 3, 5119] = -128.0
    spike_parts = [(torch.randn((1, 1, 1, H), generator=rng) * 1e-2).to(torch.bfloat16) for _ in range(4)]
    spike_parts[0][0, 0, 0, 4099] = 64.0
    spike_parts[3][0, 0, 0, 5118] = -64.0

    return [
        ("random_normal", base_h, base_parts),
        ("tiny_scale", (base_h.float() * 1e-4).to(torch.bfloat16), [(p.float() * 1e-4).to(torch.bfloat16) for p in base_parts]),
        ("large_scale", (base_h.float() * 1e3).to(torch.bfloat16), [(p.float() * 1e3).to(torch.bfloat16) for p in base_parts]),
        ("all_zeros", torch.zeros((1, 1, HC, H), dtype=torch.bfloat16), base_parts),
        ("tail_core_only", tail_h, tail_parts),
        ("last_core_only", last_core_h, last_core_parts),
        ("outlier_spike", spike_h, spike_parts),
    ]


def _check_mixes(
    dev,
    old_mhc: BlackholePipelinedMHC,
    new_mhc: BlackholePipelinedMHC,
    hyper_cpu: torch.Tensor,
    *,
    atol: float,
    max_ulp_limit: int | None = None,
) -> dict[str, int]:
    import ttnn

    h_dev = _to_tile(dev, hyper_cpu)
    try:
        o_pre, o_post, o_comb = old_mhc.compute_mixes_decode(h_dev)
        n_pre, n_post, n_comb = new_mhc.compute_mixes_decode(h_dev)
        try:
            ref = (
                _read_bf16(o_pre, (1, 1, 1, HC)),
                _read_bf16(o_post, (1, 1, HC, 1)),
                _read_bf16(o_comb, (1, 1, HC, HC)),
            )
            got = (
                _read_bf16(n_pre, (1, 1, 1, HC)),
                _read_bf16(n_post, (1, 1, HC, 1)),
                _read_bf16(n_comb, (1, 1, HC, HC)),
            )
        finally:
            for t in (o_pre, o_post, o_comb, n_pre, n_post, n_comb):
                ttnn.deallocate(t)
    finally:
        ttnn.deallocate(h_dev)

    ulps = {}
    for name, r_t, g_t in zip(("pre", "post", "comb_t"), ref, got):
        u = _bf16_max_ulp(g_t, r_t)
        err = _max_abs(g_t, r_t)
        ulps[name] = u
        assert err <= atol, f"{name} max_abs={err:.6g} > {atol} (max_ulp={u})"
        if max_ulp_limit is not None:
            assert u <= max_ulp_limit, f"{name} max_ulp={u} > {max_ulp_limit} (max_abs={err:.6g})"
    return ulps


def _check_collapse(
    dev,
    old_mhc: BlackholePipelinedMHC,
    new_mhc: BlackholePipelinedMHC,
    hyper_cpu: torch.Tensor,
    pre_cpu: torch.Tensor,
    *,
    pre_l1: bool,
    max_ulp_limit: int = 2,
) -> int:
    import ttnn

    h_dev = _to_tile(dev, hyper_cpu)
    p_dev = _to_tile(dev, pre_cpu, l1=pre_l1)
    try:
        o_col = old_mhc.collapse_with_decode(h_dev, p_dev)
        n_col = new_mhc.collapse_with_decode(h_dev, p_dev)
        try:
            ref = _read_bf16(o_col, (1, 1, 1, H))
            got = _read_bf16(n_col, (1, 1, 1, H))
        finally:
            ttnn.deallocate(o_col)
            ttnn.deallocate(n_col)
    finally:
        ttnn.deallocate(h_dev)
        ttnn.deallocate(p_dev)

    u = _bf16_max_ulp(got, ref)
    assert u <= max_ulp_limit, f"collapse max_ulp={u} > {max_ulp_limit} (max_abs={_max_abs(got, ref):.6g})"
    return u


def _assert_no_worse(name, old, new, hyper, branch, post, comb_t):
    """Judge both paths by the FP64 result: near zero a ULP count says nothing about which one is off."""
    exact = comb_t.double() @ hyper.double() + post.double() @ branch.double()
    norm = exact.norm().clamp_min(1e-30)
    e_old, e_new = (float((t.double() - exact).norm() / norm) for t in (old, new))
    peak = [float((t.double() - exact).abs().max() / exact.abs().max().clamp_min(1e-30)) for t in (old, new)]
    print(f"[ds_fast_streams {name}] error against FP64: old={e_old:.3e} new={e_new:.3e} largest old={peak[0]:.3e} new={peak[1]:.3e}", flush=True)
    assert e_new <= 1.05 * e_old + 1e-6 and peak[1] <= 1.5 * peak[0] + 1e-6, f"{name}: new path is further from FP64"


def _check_inject(
    dev,
    old_mhc: BlackholePipelinedMHC,
    new_mhc: BlackholePipelinedMHC,
    hyper_cpu: torch.Tensor,
    branch_cpu: torch.Tensor,
    post_cpu: torch.Tensor,
    comb_t_cpu: torch.Tensor,
    *,
    post_l1: bool = True,
) -> int:
    import ttnn

    o_out = old_mhc.inject_decode(
        _to_tile(dev, hyper_cpu),
        _to_tile(dev, branch_cpu),
        _to_tile(dev, post_cpu),
        _to_tile(dev, comb_t_cpu),
    )
    n_out = new_mhc.inject_decode(
        _to_tile(dev, hyper_cpu),
        _to_tile(dev, branch_cpu, l1=True),
        _to_tile(dev, post_cpu, l1=post_l1),
        _to_tile(dev, comb_t_cpu, l1=post_l1),
    )
    try:
        ref = _read_bf16(o_out, (1, 1, HC, H))
        got = _read_bf16(n_out, (1, 1, HC, H))
    finally:
        ttnn.deallocate(o_out)
        ttnn.deallocate(n_out)

    u = _bf16_max_ulp(got, ref)
    col_scale = torch.maximum(
        hyper_cpu.float().abs().amax(dim=2, keepdim=True),
        branch_cpu.float().abs(),
    ).clamp_min(1e-6)
    rel = (got.float() - ref.float()).abs() / col_scale
    _assert_no_worse("inject", ref, got, hyper_cpu, branch_cpu, post_cpu, comb_t_cpu)
    assert float(rel.max().item()) <= 2e-2, f"inject max col-scaled err={float(rel.max().item()):.6g} (max_ulp={u})"
    return u


def _check_inject_reduce4(
    dev,
    old_mhc: BlackholePipelinedMHC,
    new_mhc: BlackholePipelinedMHC,
    hyper_cpu: torch.Tensor,
    partials_cpu: list[torch.Tensor],
    post_cpu: torch.Tensor,
    comb_t_cpu: torch.Tensor,
    *,
    packed: bool,
) -> int:
    import ttnn

    branch_sum = sum((p.float() for p in partials_cpu), torch.zeros((1, 1, 1, H), dtype=torch.float32)).to(torch.bfloat16)
    o_out = old_mhc.inject_decode(
        _to_tile(dev, hyper_cpu),
        _to_tile(dev, branch_sum),
        _to_tile(dev, post_cpu),
        _to_tile(dev, comb_t_cpu),
    )

    if packed:
        packed_parts = []
        for p in partials_cpu:
            p_l1 = _to_tile(dev, p, l1=True)
            packed_parts.append(bh_fast_aux.pack_decode_row(p_l1))
            ttnn.deallocate(p_l1)
        cat_d = ttnn.concat(packed_parts, dim=3)
        for pt in packed_parts:
            ttnn.deallocate(pt)
        if cat_d.memory_config().buffer_type != ttnn.BufferType.L1:
            y_all = ttnn.to_memory_config(cat_d, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(cat_d)
        else:
            y_all = cat_d
    else:
        y_all = _to_tile(dev, torch.cat(partials_cpu, dim=3), l1=True)

    n_out = new_mhc.mhc.inject_reduce4(
        _to_tile(dev, hyper_cpu),
        y_all,
        _to_tile(dev, post_cpu, l1=True),
        _to_tile(dev, comb_t_cpu, l1=True),
        packed=packed,
    )
    try:
        ref = _read_bf16(o_out, (1, 1, HC, H))
        got = _read_bf16(n_out, (1, 1, HC, H))
    finally:
        ttnn.deallocate(o_out)
        ttnn.deallocate(n_out)

    u = _bf16_max_ulp(got, ref)
    col_scale = torch.maximum(
        hyper_cpu.float().abs().amax(dim=2, keepdim=True),
        torch.stack([p.float().abs() for p in partials_cpu], dim=0).sum(dim=0),
    ).clamp_min(1e-6)
    rel = (got.float() - ref.float()).abs() / col_scale
    _assert_no_worse(f"inject_reduce4 packed={packed}", ref, got, hyper_cpu, sum(p.double() for p in partials_cpu), post_cpu, comb_t_cpu)
    assert float(rel.max().item()) <= 3e-2, f"inject_reduce4(packed={packed}) max col-scaled err={float(rel.max().item()):.6g} (max_ulp={u})"
    return u


def test_switch_default_off_and_on(device, monkeypatch):
    import ttnn

    fn, base, scale = _make_weights(11)
    monkeypatch.delenv("STRATA_DS_FAST_STREAMS", raising=False)
    monkeypatch.setenv("STRATA_FAST_AUX", "1")
    off_mhc = BlackholePipelinedMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS)
    assert off_mhc.use_fast_aux is False
    assert off_mhc.mhc.use_fast_aux is False
    assert off_mhc.mhc.fn_t.dtype == ttnn.bfloat16

    monkeypatch.setenv("STRATA_DS_FAST_STREAMS", "1")
    on_mhc = BlackholePipelinedMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS)
    assert on_mhc.use_fast_aux is True
    assert on_mhc.mhc.use_fast_aux is True
    assert on_mhc.mhc.fn_t.dtype == ttnn.bfloat8_b


def test_glm_4096_invariance(device, monkeypatch):
    import ttnn

    monkeypatch.setenv("STRATA_FAST_AUX", "1")
    monkeypatch.setenv("STRATA_SINKHORN_FPU", "1")
    monkeypatch.delenv("STRATA_MHC_PROJ_CORES", raising=False)
    rng = torch.Generator().manual_seed(4096)
    fn = (torch.randn((24, HC * 4096), generator=rng) * 0.02).to(torch.bfloat16)
    base = torch.randn((24,), generator=rng, dtype=torch.float32) * 0.4
    scale = torch.tensor([0.08, 0.08, 0.08], dtype=torch.float32)
    glm = BlackholeSinkhornMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=1e-5)
    assert glm.use_fast_aux is True
    h_dev = _to_tile(device, torch.randn((1, 1, HC, 4096), generator=rng).to(torch.bfloat16))
    post, comb, col = glm.collapse(h_dev)
    for t in (h_dev, post, comb, col):
        ttnn.deallocate(t)

    dev_id = bh_fast_aux._dev_key(device)
    part_keys = [k for k in bh_fast_aux._PROGRAMS if k[0] == "bh_mhc_proj_partial_v2" and k[1] == dev_id and k[2] == 128 and k[4] == 16]
    assert part_keys, "GLM 4096 did not dispatch 16-core projection"
    fpu_keys = [k for k in bh_fast_aux._PROGRAMS if k[0] == "bh_sinkhorn_fpu_4x4" and k[1] == dev_id and k[2] == 16]
    assert fpu_keys, "GLM 4096 did not dispatch 16-core FPU Sinkhorn"
    prog = bh_fast_aux._PROGRAMS[fpu_keys[-1]]
    assert prog.kernels[0].kernel_source == bh_fast_aux._src("bh_sinkhorn_fpu_reader.cpp")
    assert prog.cbs[5].total_size == bh_fast_aux.FP32_TILE

    monkeypatch.setenv("STRATA_MHC_PROJ_CORES", "32")
    h_dev32 = _to_tile(device, torch.randn((1, 1, HC, 4096), generator=rng).to(torch.bfloat16))
    post32, comb32, col32 = glm.collapse(h_dev32)
    for t in (h_dev32, post32, comb32, col32):
        ttnn.deallocate(t)
    red32_keys = [k for k in bh_fast_aux._PROGRAMS if k[0] == "bh_sinkhorn_reduce_4x4" and k[1] == dev_id and k[2] == 32]
    assert red32_keys, "GLM 4096 with STRATA_MHC_PROJ_CORES=32 did not keep legacy BRISC reduce fallback"
    fpu32_keys = [k for k in bh_fast_aux._PROGRAMS if k[0] == "bh_sinkhorn_fpu_4x4" and k[1] == dev_id and k[2] == 32]
    assert not fpu32_keys, "GLM 4096 with STRATA_MHC_PROJ_CORES=32 unexpectedly switched to FPU n32"


@pytest.mark.parametrize("sinkhorn_fpu", ["1", "0"])
def test_deepseek_streams_parity_random_and_extreme(device, monkeypatch, sinkhorn_fpu):
    monkeypatch.setenv("STRATA_SINKHORN_FPU", sinkhorn_fpu)
    monkeypatch.delenv("STRATA_MHC_PROJ_CORES", raising=False)
    monkeypatch.delenv("STRATA_MHC_MIX_CORES", raising=False)

    fn, base, scale = _make_weights(101)
    old_mhc = BlackholePipelinedMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    new_mhc = BlackholePipelinedMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)

    fn_exact, base_exact, scale_exact = _make_weights(202, bfp8_exact=True)
    old_exact = BlackholePipelinedMHC(device, 1, fn_exact, base_exact, scale_exact, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    new_exact = BlackholePipelinedMHC(device, 1, fn_exact, base_exact, scale_exact, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)

    fn_skew, base_skew, scale_skew = _make_weights(303, skewed_bias=True)
    old_skew = BlackholePipelinedMHC(device, 1, fn_skew, base_skew, scale_skew, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    new_skew = BlackholePipelinedMHC(device, 1, fn_skew, base_skew, scale_skew, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)

    old_eps = BlackholePipelinedMHC(device, 1, fn_exact, base_exact, scale_exact, hc_mult=HC, iters=ITERS, hc_eps=0.05, rms_eps=RMS_EPS, use_fast_aux=False)
    new_eps = BlackholePipelinedMHC(device, 1, fn_exact, base_exact, scale_exact, hc_mult=HC, iters=ITERS, hc_eps=0.05, rms_eps=RMS_EPS, use_fast_aux=True)

    id_pre = torch.zeros((1, 1, 1, HC), dtype=torch.bfloat16)
    id_pre[0, 0, 0, 0] = 1.0
    mix_pre = torch.tensor([[[[0.125, 0.375, 0.25, 0.25]]]], dtype=torch.bfloat16)
    post_ref = torch.tensor([[[[0.5], [1.25], [0.75], [1.5]]]], dtype=torch.bfloat16)
    comb_ref = torch.tensor(
        [[[[0.40, 0.20, 0.15, 0.25],
           [0.10, 0.50, 0.20, 0.20],
           [0.30, 0.10, 0.45, 0.15],
           [0.20, 0.20, 0.20, 0.40]]]],
        dtype=torch.bfloat16,
    )

    worst: dict[str, int] = {
        "mix_pre": 0,
        "mix_post": 0,
        "mix_comb_t": 0,
        "mix_exact_max": 0,
        "collapse_dram_pre": 0,
        "collapse_l1_pre": 0,
        "inject": 0,
        "inject_reduce4_unpacked": 0,
        "inject_reduce4_packed": 0,
    }

    for name, hyper_cpu, partials_cpu in _make_cases():
        m_ulps = _check_mixes(device, old_mhc, new_mhc, hyper_cpu, atol=3e-2)
        worst["mix_pre"] = max(worst["mix_pre"], m_ulps["pre"])
        worst["mix_post"] = max(worst["mix_post"], m_ulps["post"])
        worst["mix_comb_t"] = max(worst["mix_comb_t"], m_ulps["comb_t"])

        exact_atol = 1.5e-2
        e_ulps = _check_mixes(device, old_exact, new_exact, hyper_cpu, atol=exact_atol)
        worst["mix_exact_max"] = max(worst["mix_exact_max"], max(e_ulps.values()))

        _check_mixes(device, old_eps, new_eps, hyper_cpu, atol=exact_atol)

        s_ulps = _check_mixes(device, old_skew, new_skew, hyper_cpu, atol=3e-2)
        worst["mix_pre"] = max(worst["mix_pre"], s_ulps["pre"])
        worst["mix_post"] = max(worst["mix_post"], s_ulps["post"])
        worst["mix_comb_t"] = max(worst["mix_comb_t"], s_ulps["comb_t"])

        u_col_d = _check_collapse(device, old_mhc, new_mhc, hyper_cpu, id_pre, pre_l1=False)
        u_col_l = _check_collapse(device, old_mhc, new_mhc, hyper_cpu, mix_pre, pre_l1=True)
        worst["collapse_dram_pre"] = max(worst["collapse_dram_pre"], u_col_d)
        worst["collapse_l1_pre"] = max(worst["collapse_l1_pre"], u_col_l)

        branch_cpu = sum((p.float() for p in partials_cpu), torch.zeros((1, 1, 1, H), dtype=torch.float32)).to(torch.bfloat16)
        u_inj = _check_inject(device, old_mhc, new_mhc, hyper_cpu, branch_cpu, post_ref, comb_ref)
        u_r4 = _check_inject_reduce4(device, old_mhc, new_mhc, hyper_cpu, partials_cpu, post_ref, comb_ref, packed=False)
        u_r4p = _check_inject_reduce4(device, old_mhc, new_mhc, hyper_cpu, partials_cpu, post_ref, comb_ref, packed=True)
        worst["inject"] = max(worst["inject"], u_inj)
        worst["inject_reduce4_unpacked"] = max(worst["inject_reduce4_unpacked"], u_r4)
        worst["inject_reduce4_packed"] = max(worst["inject_reduce4_packed"], u_r4p)

        print(
            f"[ds_fast_streams fpu={sinkhorn_fpu} case={name}] "
            f"mix_ulp={m_ulps} exact_ulp={e_ulps} col_ulp=({u_col_d},{u_col_l}) "
            f"inj_ulp={u_inj} r4_ulp=({u_r4},{u_r4p})",
            flush=True,
        )

    dev_id = bh_fast_aux._dev_key(device)
    assert any(k[0] == "bh_mhc_proj_partial_v2" and k[1] == dev_id and k[2] == 160 and k[4] == 20 for k in bh_fast_aux._PROGRAMS)
    if sinkhorn_fpu == "1":
        fpu20 = [k for k in bh_fast_aux._PROGRAMS if k[0] == "bh_sinkhorn_fpu_4x4" and k[1] == dev_id and k[2] == 20]
        assert fpu20, "DeepSeek H=5120 did not dispatch 20-core FPU Sinkhorn"
        prog20 = bh_fast_aux._PROGRAMS[fpu20[-1]]
        assert prog20.kernels[0].kernel_source == bh_fast_aux._src("bh_sinkhorn_fpu_reader_n32.cpp")
        assert prog20.cbs[5].total_size == 2 * bh_fast_aux.FP32_TILE
    else:
        assert any(k[0] == "bh_sinkhorn_reduce_4x4" and k[1] == dev_id and k[2] == 20 for k in bh_fast_aux._PROGRAMS)
    assert any(k[0] == "bh_mhc_mix_v2" and k[1] == dev_id and k[3] == 0 and k[4] == 160 and k[5] == 40 for k in bh_fast_aux._PROGRAMS)
    assert any(k[0] == "bh_mhc_mix_v2" and k[1] == dev_id and k[3] == 4 and k[4] == 160 and k[5] == 80 for k in bh_fast_aux._PROGRAMS)

    print(f"[ds_fast_streams fpu={sinkhorn_fpu} MAX_ULP_SUMMARY] {worst}", flush=True)


def test_pipelined_two_sublayer_chain(device, monkeypatch):
    import ttnn

    monkeypatch.setenv("STRATA_SINKHORN_FPU", "1")
    fn_a, base_a, scale_a = _make_weights(401, bfp8_exact=True)
    fn_f, base_f, scale_f = _make_weights(402, bfp8_exact=True)
    old_a = BlackholePipelinedMHC(device, 1, fn_a, base_a, scale_a, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    new_a = BlackholePipelinedMHC(device, 1, fn_a, base_a, scale_a, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)
    old_f = BlackholePipelinedMHC(device, 1, fn_f, base_f, scale_f, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    new_f = BlackholePipelinedMHC(device, 1, fn_f, base_f, scale_f, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)

    rng = torch.Generator().manual_seed(403)
    hyper_cpu = torch.randn((1, 1, HC, H), generator=rng).to(torch.bfloat16)
    ao_cpu = (torch.randn((1, 1, 1, H), generator=rng) * 0.5).to(torch.bfloat16)
    fo_cpu = (torch.randn((1, 1, 1, H), generator=rng) * 0.5).to(torch.bfloat16)
    id_pre = torch.zeros((1, 1, 1, HC), dtype=torch.bfloat16)
    id_pre[0, 0, 0, 0] = 1.0

    def _run_chain(mhc_a, mhc_f):
        h = _to_tile(device, hyper_cpu)
        p0 = _to_tile(device, id_pre)
        attn_pre, post_a, comb_a = mhc_a.compute_mixes_decode(h)
        x_a = mhc_a.collapse_with_decode(h, p0)
        ttnn.deallocate(p0)
        h = mhc_a.inject_decode(h, _to_tile(device, ao_cpu), post_a, comb_a)
        ffn_pre, post_f, comb_f = mhc_f.compute_mixes_decode(h)
        x_f = mhc_f.collapse_with_decode(h, attn_pre)
        ttnn.deallocate(attn_pre)
        h = mhc_f.inject_decode(h, _to_tile(device, fo_cpu), post_f, comb_f)
        h_fin = mhc_f.collapse_with_decode(h, ffn_pre)
        ttnn.deallocate(h)
        ttnn.deallocate(ffn_pre)
        out = (_read_bf16(x_a, (1, 1, 1, H)), _read_bf16(x_f, (1, 1, 1, H)), _read_bf16(h_fin, (1, 1, 1, H)))
        for t in (x_a, x_f, h_fin):
            ttnn.deallocate(t)
        return out

    ref_a, ref_f, ref_fin = _run_chain(old_a, old_f)
    got_a, got_f, got_fin = _run_chain(new_a, new_f)
    ulps = {
        "x_a": _bf16_max_ulp(got_a, ref_a),
        "x_f": _bf16_max_ulp(got_f, ref_f),
        "h_fin": _bf16_max_ulp(got_fin, ref_fin),
    }
    print(f"[ds_fast_streams chain MAX_ULP] {ulps}", flush=True)
    assert ulps["x_a"] <= 2
    torch.testing.assert_close(got_f.float(), ref_f.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(got_fin.float(), ref_fin.float(), rtol=3e-2, atol=3e-2)


def test_injected_fault_caught(device, monkeypatch):
    """Inject width-4096 tail truncation (tiles 128..159) and single last-core drop (tiles 152..159) faults."""
    monkeypatch.delenv("STRATA_SINKHORN_FPU", raising=False)
    fn, base, scale = _make_weights(505)
    fn_tail_fault = fn.clone()
    fn_last_core_fault = fn.clone()
    for s in range(HC):
        fn_tail_fault[:, s * H + 4096 : (s + 1) * H] = 0
        fn_last_core_fault[:, s * H + 4864 : (s + 1) * H] = 0

    old_mhc = BlackholePipelinedMHC(device, 1, fn, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=False)
    faulty_tail = BlackholePipelinedMHC(device, 1, fn_tail_fault, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)
    faulty_last = BlackholePipelinedMHC(device, 1, fn_last_core_fault, base, scale, hc_mult=HC, iters=ITERS, hc_eps=HC_EPS, rms_eps=RMS_EPS, use_fast_aux=True)

    cases = dict((name, h) for name, h, _ in _make_cases())
    with pytest.raises(AssertionError):
        _check_mixes(device, old_mhc, faulty_tail, cases["tail_core_only"], atol=3e-2)
    with pytest.raises(AssertionError):
        _check_mixes(device, old_mhc, faulty_last, cases["last_core_only"], atol=3e-2)
