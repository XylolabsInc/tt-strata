# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""On-device verification of fused Gated DeltaProduct decode step against BlackholeGDP."""

from __future__ import annotations

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_strata.kernels import bh_gdp_step
from tt_strata.runners.bh_nemochonk import BlackholeGDP, TILE

H_LOC = 10
DK = 128
DV = 64
U = 3
CONV_K = 4
DECAY_LB = -20.0
RMS_EPS = 1e-5
N_TOKENS = 8


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def max_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Return the largest elementwise difference in ULPs for BF16 or FP32 tensors."""
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite values in comparison"
    if a.dtype == torch.bfloat16:
        ua = a.contiguous().view(torch.uint16).to(torch.int32)
        ub = b.contiguous().view(torch.uint16).to(torch.int32)
        sign = 0x8000
    elif a.dtype == torch.float32:
        ua = a.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        ub = b.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sign = 0x80000000
    else:
        raise ValueError(f"unsupported dtype: {a.dtype}")
    oa = torch.where(ua >= sign, sign - ua, ua)
    ob = torch.where(ub >= sign, sign - ub, ub)
    return int((oa - ob).abs().max().item())


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float | int]:
    """Compute max ULP difference, max absolute difference, and relative L2 error."""
    ulp = max_ulp_diff(a, b)
    af, bf = a.double().flatten(), b.double().flatten()
    max_abs = float((af - bf).abs().max().item())
    denom = float(af.norm().item())
    rel_l2 = float((af - bf).norm().item() / denom) if denom > 0.0 else max_abs
    return {"max_ulp": ulp, "max_abs": max_abs, "rel_l2": rel_l2}


def _to_tile(dev, t: torch.Tensor, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _make_gdp_harness(
    dev,
    *,
    conv_taps_cpu: list[torch.Tensor],
    a_log_cpu: torch.Tensor,
    dt_bias_cpu: torch.Tensor,
    o_norm_cpu: torch.Tensor,
    init_ring_cpu: list[torch.Tensor],
    init_state_cpu: torch.Tensor,
) -> BlackholeGDP:
    """Create a BlackholeGDP instance holding only the step state and parameters."""
    gdp = BlackholeGDP.__new__(BlackholeGDP)
    gdp.dev = dev
    gdp.chips = 1
    gdp.head_parallel = False
    gdp.H = H_LOC
    gdp.H_loc = H_LOC
    gdp.Dk = DK
    gdp.Dv = DV
    gdp.U = U
    gdp.conv_k = CONV_K
    gdp.decay_lb = DECAY_LB
    gdp.eps = RMS_EPS
    gdp.q_scale = float(DK ** -0.5)
    gdp.q_loc = H_LOC * DK
    gdp.k_loc = H_LOC * U * DK
    gdp.v_loc = H_LOC * U * DV
    gdp.g_loc = H_LOC * DV
    gdp.c_conv = gdp.q_loc + gdp.k_loc + gdp.v_loc
    gdp.dec_pad = ((H_LOC + TILE - 1) // TILE) * TILE
    gdp.bet_pad = ((H_LOC * U + TILE - 1) // TILE) * TILE

    gdp.conv_taps = [_to_tile(dev, t.reshape(1, 1, 1, gdp.c_conv), ttnn.bfloat16) for t in conv_taps_cpu]
    neg_ea = torch.zeros(gdp.dec_pad, dtype=torch.float32)
    neg_ea[:H_LOC] = -torch.exp(a_log_cpu.float())
    dt = torch.zeros(gdp.dec_pad, dtype=torch.float32)
    dt[:H_LOC] = dt_bias_cpu.float()
    gdp.neg_exp_a = _to_tile(dev, neg_ea.reshape(1, 1, 1, gdp.dec_pad), ttnn.float32)
    gdp.dt_bias = _to_tile(dev, dt.reshape(1, 1, 1, gdp.dec_pad), ttnn.float32)
    gdp.o_norm_w = _to_tile(dev, o_norm_cpu.float().reshape(1, H_LOC, 1, DV), ttnn.float32)
    gdp.conv_ring = [_to_tile(dev, r.reshape(1, 1, 1, gdp.c_conv), ttnn.bfloat16) for r in init_ring_cpu]
    gdp.state = _to_tile(dev, init_state_cpu.float().reshape(1, H_LOC, DK, DV), ttnn.float32)
    gdp._ck_f32 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    return gdp


def _run_old_step(gdp: BlackholeGDP, qkv_raw, gate_row, dec_row, bet_row):
    """Execute the shipped BlackholeGDP conv + _recurrence_one path."""
    acc = ttnn.multiply(qkv_raw, gdp.conv_taps[gdp.conv_k - 1])
    for j in range(gdp.conv_k - 1):
        term = ttnn.multiply(gdp.conv_ring[j], gdp.conv_taps[j])
        nxt = ttnn.add(acc, term)
        ttnn.deallocate(acc)
        ttnn.deallocate(term)
        acc = nxt
    for j in range(gdp.conv_k - 2):
        ttnn.copy(gdp.conv_ring[j + 1], gdp.conv_ring[j])
    ttnn.copy(qkv_raw, gdp.conv_ring[gdp.conv_k - 2])
    qkv_c = ttnn.silu(acc)
    ttnn.deallocate(acc)
    out = gdp._recurrence_one(qkv_c, gate_row, dec_row, bet_row)
    ttnn.deallocate(qkv_c)
    return out


def _generate_case(mode: str, n_tokens: int, seed: int):
    """Build deterministic weights, initial state/ring, and per-token inputs."""
    g = torch.Generator().manual_seed(seed)
    c_conv = H_LOC * (DK + U * DK + U * DV)
    g_loc = H_LOC * DV
    dec_pad = ((H_LOC + TILE - 1) // TILE) * TILE
    bet_pad = ((H_LOC * U + TILE - 1) // TILE) * TILE

    conv_taps = [(torch.randn(c_conv, generator=g) * 0.25).to(torch.bfloat16) for _ in range(CONV_K)]
    a_log = torch.randn(H_LOC, generator=g) * 0.5
    dt_bias = torch.randn(H_LOC, generator=g) * 0.5
    o_norm = 1.0 + torch.randn(H_LOC, DV, generator=g) * 0.2
    init_ring = [(torch.randn(c_conv, generator=g) * 0.5).to(torch.bfloat16) for _ in range(CONV_K - 1)]
    init_state = torch.randn(H_LOC, DK, DV, generator=g) * 0.1

    if mode == "large_norms":
        init_ring = [r.float().mul(10.0).to(torch.bfloat16) for r in init_ring]
    elif mode == "tiny_norms":
        init_ring = [torch.full((c_conv,), 1e-4, dtype=torch.bfloat16) for _ in range(CONV_K - 1)]
        init_state = torch.randn(H_LOC, DK, DV, generator=g) * 1e-4
    elif mode == "decay_at_bound":
        a_log = torch.full((H_LOC,), 1.5, dtype=torch.float32)

    tokens = []
    for t in range(n_tokens):
        qkv = torch.randn(c_conv, generator=g) * 0.7
        gate = torch.randn(g_loc, generator=g) * 0.7
        dec = torch.zeros(dec_pad, dtype=torch.float32)
        dec[:H_LOC] = torch.randn(H_LOC, generator=g) * 1.5
        bet = torch.zeros(bet_pad, dtype=torch.float32)
        bet[: H_LOC * U] = torch.randn(H_LOC * U, generator=g) * 1.5

        if mode == "large_norms":
            qkv = qkv * 100.0
            gate = gate * 20.0
        elif mode == "tiny_norms":
            qkv = qkv * 1e-4
            gate = gate * 1e-3
        elif mode == "decay_at_bound":
            # Half the heads clamp hard at -20; the rest test softplus tail below -5.
            dec[: H_LOC // 2] = 25.0 + float(t)
            dec[H_LOC // 2 : H_LOC] = -12.0 - float(t)
        elif mode == "beta_near_0_and_1":
            vals = torch.tensor(
                [-12.0 if ((i + t) % 2 == 0) else 12.0 for i in range(H_LOC * U)],
                dtype=torch.float32,
            )
            bet[: H_LOC * U] = vals
        elif mode != "random":
            raise ValueError(f"unknown mode: {mode}")

        tokens.append((qkv.to(torch.bfloat16), gate.to(torch.bfloat16), dec, bet))

    return conv_taps, a_log, dt_bias, o_norm, init_ring, init_state, tokens


class Exact:
    """The recurrence in FP64 on the same rounded inputs: neither path's rounding, order or operations."""

    def __init__(self, conv_taps, a_log, dt_bias, o_norm, ring, state):
        self.taps = torch.stack(conv_taps).double()
        self.neg_a, self.bias = -torch.exp(a_log.float()).double(), dt_bias.double()
        self.norm_w, self.rows = o_norm.double(), [r.double() for r in ring]
        self.state = state.double().clone()

    def step(self, qkv, gate, dec, bet):
        window = torch.stack([*self.rows, qkv.double()])
        self.rows = [*self.rows[1:], qkv.double()]
        q, k, v = torch.nn.functional.silu((window * self.taps).sum(0)).split([H_LOC * DK, H_LOC * U * DK, H_LOC * U * DV])
        k, v = k.reshape(H_LOC, U, DK), v.reshape(H_LOC, U, DV)
        q = q.reshape(H_LOC, DK)
        unit = lambda x: x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        beta = torch.sigmoid(bet[: H_LOC * U].double()).reshape(H_LOC, U)
        log_decay = (self.neg_a * torch.nn.functional.softplus(dec[:H_LOC].double() + self.bias)).clamp(min=DECAY_LB)
        q, k = unit(q) * DK**-0.5, unit(k)
        for h in range(H_LOC):
            st = self.state[h] * log_decay[h].exp()
            for u in range(U):
                st = st + torch.outer(k[h, u], beta[h, u] * (v[h, u] - k[h, u] @ st))
            self.state[h] = st
        y = torch.einsum("hk,hkv->hv", q, self.state) * torch.nn.functional.silu(gate.double().reshape(H_LOC, DV))
        return y / (y.square().mean(-1, keepdim=True) + RMS_EPS).sqrt() * self.norm_w


def head_error(got: torch.Tensor, exact: torch.Tensor) -> float:
    """Largest relative error of any one head."""
    got, exact = got.double().reshape(H_LOC, -1), exact.reshape(H_LOC, -1)
    return float(((got - exact).norm(dim=-1) / exact.norm(dim=-1)).max())


def _compare_paths(
    device,
    monkeypatch,
    mode: str,
    *,
    n_tokens: int = N_TOKENS,
    seed: int = 42,
    step_order: tuple[int, int, int] = (0, 1, 2),
) -> dict[str, dict[str, float | int]]:
    """Run old path (STRATA_TILE_GDP=1) and fused path over n_tokens and return worst-case stats."""
    monkeypatch.setenv("STRATA_TILE_GDP", "1")
    conv_taps, a_log, dt_bias, o_norm, init_ring, init_state, tokens = _generate_case(mode, n_tokens, seed)

    gdp_old = _make_gdp_harness(
        device,
        conv_taps_cpu=conv_taps,
        a_log_cpu=a_log,
        dt_bias_cpu=dt_bias,
        o_norm_cpu=o_norm,
        init_ring_cpu=init_ring,
        init_state_cpu=init_state,
    )
    gdp_new = _make_gdp_harness(
        device,
        conv_taps_cpu=conv_taps,
        a_log_cpu=a_log,
        dt_bias_cpu=dt_bias,
        o_norm_cpu=o_norm,
        init_ring_cpu=init_ring,
        init_state_cpu=init_state,
    )

    worst = {
        "output": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
        "state": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
        "ring": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
        "error": {"output_old": 0.0, "output_new": 0.0, "state_old": 0.0, "state_new": 0.0},
    }
    exact = Exact(conv_taps, a_log, dt_bias, o_norm, init_ring, init_state)

    def _update(bucket: str, st: dict[str, float | int]):
        for k in ("max_ulp", "max_abs", "rel_l2"):
            if st[k] > worst[bucket][k]:
                worst[bucket][k] = st[k]

    for qkv_cpu, gate_cpu, dec_cpu, bet_cpu in tokens:
        qkv_d = _to_tile(device, qkv_cpu.reshape(1, 1, 1, -1), ttnn.bfloat16)
        gate_d = _to_tile(device, gate_cpu.reshape(1, 1, 1, -1), ttnn.bfloat16)
        dec_d = _to_tile(device, dec_cpu.reshape(1, 1, 1, -1), ttnn.float32)
        bet_d = _to_tile(device, bet_cpu.reshape(1, 1, 1, -1), ttnn.float32)

        out_old_d = _run_old_step(gdp_old, qkv_d, gate_d, dec_d, bet_d)
        out_new_d = bh_gdp_step.gdp_decode_step(
            qkv_d,
            gate_d,
            dec_d,
            bet_d,
            gdp_new.conv_ring,
            gdp_new.state,
            gdp_new.conv_taps,
            gdp_new.neg_exp_a,
            gdp_new.dt_bias,
            gdp_new.o_norm_w,
            n_heads=H_LOC,
            qk_hd=DK,
            v_hd=DV,
            n_u=U,
            decay_lower_bound=DECAY_LB,
            eps=RMS_EPS,
            _step_order=step_order,
        )

        out_old = ttnn.to_torch(out_old_d).to(torch.bfloat16)
        out_new = ttnn.to_torch(out_new_d).to(torch.bfloat16)
        _update("output", diff_stats(out_old, out_new))

        st_old = ttnn.to_torch(gdp_old.state).to(torch.float32)
        st_new = ttnn.to_torch(gdp_new.state).to(torch.float32)
        _update("state", diff_stats(st_old, st_new))

        out_exact = exact.step(qkv_cpu, gate_cpu, dec_cpu, bet_cpu)
        for name, got, want in (("output_old", out_old, out_exact), ("output_new", out_new, out_exact),
                                ("state_old", st_old, exact.state), ("state_new", st_new, exact.state)):
            worst["error"][name] = max(worst["error"][name], head_error(got, want))

        for j in range(CONV_K - 1):
            r_old = ttnn.to_torch(gdp_old.conv_ring[j]).to(torch.bfloat16)
            r_new = ttnn.to_torch(gdp_new.conv_ring[j]).to(torch.bfloat16)
            _update("ring", diff_stats(r_old, r_new))

        for t in (qkv_d, gate_d, dec_d, bet_d, out_old_d, out_new_d):
            ttnn.deallocate(t)

    for gdp in (gdp_old, gdp_new):
        for t in (*gdp.conv_taps, *gdp.conv_ring, gdp.neg_exp_a, gdp.dt_bias, gdp.o_norm_w, gdp.state):
            ttnn.deallocate(t)

    return worst


def _assert_close(mode: str, worst: dict[str, dict[str, float | int]]):
    if e := worst.get("error"):
        print(f"[{mode}] error against FP64, worst head: output old {e['output_old']:.3e} new {e['output_new']:.3e} | "
              f"state old {e['state_old']:.3e} new {e['state_new']:.3e}")
    print(f"[{mode}] old against new: output rel_l2={worst['output']['rel_l2']:.3e} max_abs={worst['output']['max_abs']:.3e} | "
          f"state rel_l2={worst['state']['rel_l2']:.3e} | ring max_ulp={worst['ring']['max_ulp']}")
    assert worst["ring"]["max_ulp"] == 0, f"{mode}: conv_ring mismatch {worst['ring']}"
    if e:
        assert e["output_new"] <= e["output_old"], f"{mode}: output less exact than the old path"
        assert e["state_new"] <= e["state_old"], f"{mode}: state less exact than the old path"
    else:
        assert worst["output"]["rel_l2"] < 2e-2, f"{mode}: {worst['output']}"
        assert worst["state"]["rel_l2"] < 2e-2, f"{mode}: {worst['state']}"


@pytest.mark.parametrize(
    "mode,seed",
    [
        ("random", 101),
        ("large_norms", 202),
        ("tiny_norms", 303),
        ("decay_at_bound", 404),
        ("beta_near_0_and_1", 505),
    ],
)
def test_gdp_step_device_matches_old_path(device, monkeypatch, mode, seed):
    worst = _compare_paths(device, monkeypatch, mode, n_tokens=N_TOKENS, seed=seed)
    _assert_close(mode, worst)


def test_gdp_step_device_catches_wrong_householder_order(device, monkeypatch):
    """Swapping two Householder steps must be less exact than the old path."""
    worst = _compare_paths(device, monkeypatch, "random", n_tokens=N_TOKENS, seed=606, step_order=(0, 2, 1))
    with pytest.raises(AssertionError, match="less exact"):
        _assert_close("wrong_order", worst)


def test_blackhole_gdp_decode_env_switch(device, monkeypatch):
    """Check BlackholeGDP.decode() with STRATA_FUSED_GDP=1 against STRATA_FUSED_GDP=0 over 8 tokens."""
    g = torch.Generator().manual_seed(707)
    in_dim = 128
    q_dim = H_LOC * DK
    k_dim = H_LOC * U * DK
    v_dim = H_LOC * U * DV
    g_dim = H_LOC * DV

    wq = (torch.randn(q_dim, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    wk = (torch.randn(k_dim, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    wv = (torch.randn(v_dim, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    wo_gate = (torch.randn(g_dim, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    wo = (torch.randn(in_dim, g_dim, generator=g) * 0.05).to(torch.bfloat16)
    w_decay = (torch.randn(H_LOC, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    w_beta = (torch.randn(H_LOC * U, in_dim, generator=g) * 0.05).to(torch.bfloat16)
    q_conv1d = (torch.randn(q_dim, CONV_K, generator=g) * 0.25).to(torch.bfloat16)
    k_conv1d = (torch.randn(k_dim, CONV_K, generator=g) * 0.25).to(torch.bfloat16)
    v_conv1d = (torch.randn(v_dim, CONV_K, generator=g) * 0.25).to(torch.bfloat16)
    a_log = torch.randn(H_LOC, generator=g) * 0.5
    dt_bias = torch.randn(H_LOC, generator=g) * 0.5
    o_norm = 1.0 + torch.randn(H_LOC, DV, generator=g) * 0.2

    kw = dict(
        n_heads=H_LOC,
        qk_hd=DK,
        v_hd=DV,
        n_u=U,
        conv_k=CONV_K,
        decay_lower_bound=DECAY_LB,
        eps=RMS_EPS,
        wq=wq,
        wk=wk,
        wv=wv,
        wo_gate=wo_gate,
        wo=wo,
        w_decay=w_decay,
        w_beta=w_beta,
        q_conv1d=q_conv1d,
        k_conv1d=k_conv1d,
        v_conv1d=v_conv1d,
        a_log=a_log,
        dt_bias=dt_bias,
        o_norm=o_norm,
        fmt="bf16",
    )
    gdp_old = BlackholeGDP(device, 1, **kw)
    gdp_new = BlackholeGDP(device, 1, **kw)
    monkeypatch.setenv("STRATA_TILE_GDP", "1")

    worst = {
        "output": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
        "state": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
        "ring": {"max_ulp": 0, "max_abs": 0.0, "rel_l2": 0.0},
    }
    for _ in range(N_TOKENS):
        x_cpu = (torch.randn(1, 1, 1, in_dim, generator=g) * 0.5).to(torch.bfloat16)
        x_d = _to_tile(device, x_cpu, ttnn.bfloat16)

        monkeypatch.setenv("STRATA_FUSED_GDP", "0")
        y_old_d = gdp_old.decode(x_d, reduce=False)
        monkeypatch.setenv("STRATA_FUSED_GDP", "1")
        y_new_d = gdp_new.decode(x_d, reduce=False)

        for bucket, a, b in (
            ("output", ttnn.to_torch(y_old_d).to(torch.bfloat16), ttnn.to_torch(y_new_d).to(torch.bfloat16)),
            ("state", ttnn.to_torch(gdp_old.state).to(torch.float32), ttnn.to_torch(gdp_new.state).to(torch.float32)),
        ):
            st = diff_stats(a, b)
            for k in ("max_ulp", "max_abs", "rel_l2"):
                if st[k] > worst[bucket][k]:
                    worst[bucket][k] = st[k]
        for j in range(CONV_K - 1):
            st = diff_stats(
                ttnn.to_torch(gdp_old.conv_ring[j]).to(torch.bfloat16),
                ttnn.to_torch(gdp_new.conv_ring[j]).to(torch.bfloat16),
            )
            for k in ("max_ulp", "max_abs", "rel_l2"):
                if st[k] > worst["ring"][k]:
                    worst["ring"][k] = st[k]

        ttnn.deallocate(x_d)
        ttnn.deallocate(y_old_d)
        ttnn.deallocate(y_new_d)

    _assert_close("decode_switch", worst)
