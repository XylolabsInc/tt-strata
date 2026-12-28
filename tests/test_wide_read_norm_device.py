# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-chip Blackhole device test comparing fused bh_wide_read_norm against wide_mix + fast_rms_norm."""

from __future__ import annotations

import os

import pytest
import torch


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Largest elementwise difference between two BF16 tensors in units of the last place."""
    a_bf = a.to(torch.bfloat16).reshape(-1)
    b_bf = b.to(torch.bfloat16).reshape(-1)
    assert a_bf.shape == b_bf.shape, (a_bf.shape, b_bf.shape)
    assert torch.isfinite(a_bf).all() and torch.isfinite(b_bf).all(), "non-finite output"
    au = a_bf.view(torch.int16).to(torch.int32) & 0xFFFF
    bu = b_bf.view(torch.int16).to(torch.int32) & 0xFFFF
    ai = torch.where((au & 0x8000) != 0, -(au & 0x7FFF), au)
    bi = torch.where((bu & 0x8000) != 0, -(bu & 0x7FFF), bu)
    return int((ai - bi).abs().max().item())


def _upload_streams(dev, host_streams: list[torch.Tensor]):
    import ttnn

    return [
        ttnn.from_torch(
            t.to(torch.bfloat16).reshape(1, 1, 1, -1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for t in host_streams
    ]


def _upload_norm_weight(dev, w: torch.Tensor, mc=None):
    import ttnn

    return ttnn.as_tensor(
        w.to(torch.bfloat16).reshape(1, 1, w.numel() // 32, 32).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if mc is None else mc,
    )


def _read_row(tensor, width: int) -> torch.Tensor:
    import ttnn

    return ttnn.to_torch(tensor).to(torch.bfloat16).reshape(-1)[:width].clone()


def _compare_case(
    monkeypatch,
    dev,
    label: str,
    host_streams: list[torch.Tensor],
    host_gammas: list[torch.Tensor],
    read_weights: list[list[float]],
    eps: float,
    mc,
    max_allowed_ulp: int,
    *,
    gamma_mc=None,
) -> int:
    import ttnn

    from tt_strata.kernels import bh_wide_read_norm
    from tt_strata.runners.bh_nemochonk import BlackholeWideReadout

    width = int(host_streams[0].numel())
    streams = _upload_streams(dev, host_streams)
    gammas = [_upload_norm_weight(dev, g, mc=gamma_mc) for g in host_gammas]
    ops = []
    for rw in read_weights:
        op = BlackholeWideReadout(torch.zeros(3))
        op.read_w = list(rw)
        ops.append(op)

    try:
        assert bh_wide_read_norm.eligible(streams, gammas, memory_config=mc), label
        with monkeypatch.context() as mp:
            mp.setenv("STRATA_FUSED_WIDE", "1")
            mp.setenv("STRATA_FAST_RMSNORM", "1")

            fused_returns = []
            orig_fused = bh_wide_read_norm.wide_read_norm

            def spy_fused(*args, **kwargs):
                res = orig_fused(*args, **kwargs)
                fused_returns.append(res is not None)
                return res

            mp.setattr(bh_wide_read_norm, "wide_read_norm", spy_fused)

            results = []
            for switch in ("0", "1"):
                mp.setenv("STRATA_NEMO_WIDE_NORM", switch)
                if len(ops) == 1:
                    out = ops[0].read_normed(streams, gammas[0], eps, memory_config=mc)
                    assert out.memory_config() == mc, f"{label}: memory_config mismatch"
                    assert out.dtype == ttnn.bfloat16 and tuple(out.shape) == (1, 1, 1, width), label
                    vals = [_read_row(out, width)]
                    ttnn.deallocate(out)
                else:
                    out0, out1 = ops[0].read_normed_pair(streams, gammas[0], ops[1], gammas[1], eps, memory_config=mc)
                    for out in (out0, out1):
                        assert out.memory_config() == mc, f"{label}: memory_config mismatch"
                        assert out.dtype == ttnn.bfloat16 and tuple(out.shape) == (1, 1, 1, width), label
                    vals = [_read_row(out0, width), _read_row(out1, width)]
                    ttnn.deallocate(out0)
                    ttnn.deallocate(out1)
                results.append(vals)

        assert fused_returns == [True], f"{label}: fused kernel silently fell back ({fused_returns})"
        worst_ulp = max(_bf16_max_ulp(a, b) for a, b in zip(results[0], results[1]))
        print(f"[bh_wide_read_norm] {label}: max_ulp={worst_ulp} (limit={max_allowed_ulp})", flush=True)
        assert worst_ulp <= max_allowed_ulp, f"{label}: max_ulp={worst_ulp} > {max_allowed_ulp}"
        return worst_ulp
    finally:
        for t in [*streams, *gammas]:
            ttnn.deallocate(t)


def _extreme_cases(width: int, rng: torch.Generator):
    base = torch.randn(width, generator=rng)
    spike = torch.randn(width, generator=rng) * 1e3
    spike[-1] = 1e4
    gamma_ones = torch.ones(width)
    gamma_mix = torch.tensor([-100.0, 0.0, 100.0]).repeat((width + 2) // 3)[:width]
    return [
        (
            "all_zero",
            [torch.zeros(width) for _ in range(3)],
            [gamma_ones, gamma_mix],
            [[0.5, 0.25, 0.75], [0.125, 0.625, 0.875]],
            1e-5,
        ),
        (
            "tiny_underflow",
            [torch.full((width,), 1e-18) for _ in range(3)],
            [gamma_ones, gamma_ones],
            [[0.5, 0.5, 0.5], [0.25, 0.5, 0.75]],
            1e-5,
        ),
        (
            "large_tail_spike",
            [spike, -0.5 * spike, torch.randn(width, generator=rng) * 10.0],
            [gamma_ones, gamma_mix],
            [[0.501953125, 0.505859375, 0.75], [0.75, 0.25, 0.5]],
            1e-5,
        ),
        (
            "near_cancel",
            [base, -base, torch.randn(width, generator=rng) * 1e-2],
            [gamma_ones, gamma_ones],
            [[0.501953125, 0.501953125, 0.75], [0.505859375, 0.505859375, 0.25]],
            1e-5,
        ),
        (
            "extreme_gamma",
            [torch.randn(width, generator=rng) for _ in range(3)],
            [gamma_mix, -gamma_mix],
            [[0.3, 0.6, 0.9], [0.8, 0.4, 0.2]],
            1e-6,
        ),
        (
            "eps_sensitive_signed_weights",
            [torch.randn(width, generator=rng) * 1e-3 for _ in range(3)],
            [gamma_ones, gamma_mix],
            [[-0.501953125, 0.0, 0.75], [0.25, -0.505859375, 0.5]],
            1e-2,
        ),
    ]


@pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a Blackhole device")
def test_wide_read_norm_parity_and_injected_fault(monkeypatch):
    import ttnn

    from tt_strata.kernels import bh_wide_read_norm
    from tt_strata.runners.bh_tp4_ops import open_mesh

    dev = open_mesh(1, trace_region_size=0)
    rng = torch.Generator().manual_seed(2026)
    overall_max_ulp = 0
    try:
        # 1. Random inputs across 64-tile-aligned (exact), Nano, Flash (rem=16),
        # odd-n_own (rem=1), and rem>16 (1696: kt=53, rem=21) widths, for 1 and 2
        # branches and L1/DRAM outputs.
        for width in (4096, 3072, 5632, 1056, 1696):
            exact_tree = (width // 32) % 64 == 0
            tol = 0 if exact_tree else 1
            host_streams = [torch.randn(width, generator=rng) for _ in range(3)]
            g0 = torch.randn(width, generator=rng)
            g1 = torch.randn(width, generator=rng)
            # Include exact halfway BF16 tie weights as in test_wide_device.py.
            w0 = [0.501953125, 0.505859375, 0.75]
            w1 = [float(torch.sigmoid(torch.randn(1, generator=rng)).item()) for _ in range(3)]
            for mc_name, mc in (("L1", ttnn.L1_MEMORY_CONFIG), ("DRAM", ttnn.DRAM_MEMORY_CONFIG)):
                ulp1 = _compare_case(
                    monkeypatch, dev, f"rand_1out_h{width}_{mc_name}",
                    host_streams, [g0], [w0], 1e-5, mc, tol,
                )
                ulp2 = _compare_case(
                    monkeypatch, dev, f"rand_2out_h{width}_{mc_name}",
                    host_streams, [g0, g1], [w0, w1], 1e-5, mc, tol,
                )
                overall_max_ulp = max(overall_max_ulp, ulp1, ulp2)

        # 2. Extreme inputs on exact-tree (4096) and partial-tail (5632) widths.
        for width in (4096, 5632):
            tol = 0 if (width // 32) % 64 == 0 else 2
            for name, host_streams, gammas, weights, eps in _extreme_cases(width, rng):
                ulp = _compare_case(
                    monkeypatch, dev, f"extreme_{name}_h{width}",
                    host_streams, gammas, weights, eps, ttnn.L1_MEMORY_CONFIG, tol,
                )
                overall_max_ulp = max(overall_max_ulp, ulp)

        # 2b. L1 norm weights + back-to-back same-program replays with a live L1 tensor
        # (no intervening op to re-initialize semaphores) and varying eps/factors/addrs.
        l1_blocker = ttnn.zeros(
            [1, 1, 32, 4096],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        try:
            ulp_l1w = _compare_case(
                monkeypatch,
                dev,
                "l1_gamma_2out_h5632",
                [torch.randn(5632, generator=rng) for _ in range(3)],
                [torch.randn(5632, generator=rng), torch.randn(5632, generator=rng)],
                [[0.5, 0.25, 0.75], [-0.25, 0.5, 0.125]],
                1e-5,
                ttnn.L1_MEMORY_CONFIG,
                1,
                gamma_mc=ttnn.L1_MEMORY_CONFIG,
            )
            overall_max_ulp = max(overall_max_ulp, ulp_l1w)

            from tt_strata.runners.bh_nemochonk import BlackholeWideReadout

            for n_out in (1, 2):
                width = 4096
                cases = []
                for step_i, eps_val in enumerate((1e-5, 1e-2, 1e-5, 5e-3)):
                    scale = 1e-3 if eps_val > 1e-4 else 1.0
                    s_dev = _upload_streams(dev, [torch.randn(width, generator=rng) * scale for _ in range(3)])
                    g_dev = [_upload_norm_weight(dev, torch.randn(width, generator=rng)) for _ in range(n_out)]
                    rws = [
                        [float(torch.randn(1, generator=rng).item()) for _ in range(3)]
                        for _ in range(n_out)
                    ]
                    cases.append((s_dev, g_dev, rws, eps_val))
                try:
                    # Run all fused calls back-to-back with no other op or host read in between.
                    fused_dev = []
                    try:
                        for s_dev, g_dev, rws, eps_val in cases:
                            outs = bh_wide_read_norm.wide_read_norm(
                                s_dev, tuple(zip(rws, g_dev)), eps_val, memory_config=ttnn.L1_MEMORY_CONFIG,
                            )
                            assert outs is not None and len(outs) == n_out
                            fused_dev.append(outs)
                        fused_outs = [[_read_row(o, width) for o in outs] for outs in fused_dev]
                    finally:
                        for outs in fused_dev:
                            for o in outs:
                                ttnn.deallocate(o)

                    # Compare against the old path afterwards.
                    monkeypatch.setenv("STRATA_FUSED_WIDE", "1")
                    monkeypatch.setenv("STRATA_FAST_RMSNORM", "1")
                    monkeypatch.setenv("STRATA_NEMO_WIDE_NORM", "0")
                    for idx, (s_dev, g_dev, rws, eps_val) in enumerate(cases):
                        ref_ops = []
                        for rw in rws:
                            op = BlackholeWideReadout(torch.zeros(3))
                            op.read_w = list(rw)
                            ref_ops.append(op)
                        ref_rows = []
                        for op, gd in zip(ref_ops, g_dev):
                            ro = op.read_normed(s_dev, gd, eps_val, memory_config=ttnn.L1_MEMORY_CONFIG)
                            ref_rows.append(_read_row(ro, width))
                            ttnn.deallocate(ro)
                        ulp = max(_bf16_max_ulp(a, b) for a, b in zip(ref_rows, fused_outs[idx]))
                        assert ulp == 0, f"back_to_back_n{n_out}_step{idx}: ulp={ulp}"
                finally:
                    for s_dev, g_dev, _, _ in cases:
                        for t in [*s_dev, *g_dev]:
                            ttnn.deallocate(t)
        finally:
            ttnn.deallocate(l1_blocker)

        print(f"[bh_wide_read_norm] overall max_ulp={overall_max_ulp}", flush=True)

        # 3. Injected fault: drop the third stream factor in bh_wide_read_norm._bf16
        # and verify the comparator catches the mismatch.
        orig_bf16 = bh_wide_read_norm._bf16
        call_count = [0]

        def faulty_bf16(v: float) -> int:
            idx = call_count[0]
            call_count[0] += 1
            return 0 if (idx % 3) == 2 else orig_bf16(v)

        monkeypatch.setattr(bh_wide_read_norm, "_bf16", faulty_bf16)
        fault_streams = [torch.randn(4096, generator=rng) for _ in range(3)]
        fault_gamma = [torch.ones(4096)]
        with pytest.raises(AssertionError):
            _compare_case(
                monkeypatch, dev, "injected_fault_drop_stream2",
                fault_streams, fault_gamma, [[0.5, 0.5, 0.75]], 1e-5, ttnn.L1_MEMORY_CONFIG, 0,
            )
    finally:
        ttnn.close_device(dev)
