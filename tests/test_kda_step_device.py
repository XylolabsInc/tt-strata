# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""KDA decode step on one chip: Ling's path, the shorter auxiliary path and the two-program step against FP64."""

from __future__ import annotations

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_strata.kernels import bh_kda_fast
from tt_strata.runners.bh_kda_mla import BlackholeKDA

D, TILE, TOKENS, EPS, LB = 128, 32, 6, 1e-6, -5.0


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def put(dev, t, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def inputs(heads):
    rng = torch.Generator().manual_seed(1506 + heads)
    ql = heads * D
    rows = torch.randn(TOKENS, 5 * ql + TILE, generator=rng)
    return {
        "rows": rows.bfloat16(),
        "taps": (torch.randn(3 * ql, 4, generator=rng) * 0.5).bfloat16(),
        "ring": torch.randn(3, 3 * ql, generator=rng).bfloat16(),
        "state": torch.randn(heads, D, D, generator=rng) * 0.05,
        "dt": torch.rand(ql, generator=rng) * 5.0 - 7.0,
        "a": 1.0 + 15.0 * torch.rand(heads, generator=rng),
        "norm": (1.0 + 0.2 * torch.randn(D, generator=rng)).bfloat16(),
    }


def reference(data, heads):
    ql = heads * D
    ring, state, out = data["ring"].double(), data["state"].double().clone(), []
    for row in data["rows"].double():
        window = torch.cat([ring, row[None, :3 * ql]])
        ring = window[1:]
        conv = torch.nn.functional.silu((window * data["taps"].double().T).sum(0))
        q, k, v = conv.reshape(3, heads, 1, D)
        q = q / (q.square().sum(-1, keepdim=True) + EPS).sqrt() * D ** -0.5
        k = k / (k.square().sum(-1, keepdim=True) + EPS).sqrt()
        f = (row[3 * ql:4 * ql] + data["dt"].double()).reshape(heads, D) * data["a"].double()[:, None]
        state = state * torch.exp(LB * torch.sigmoid(f))[..., None]
        beta = torch.sigmoid(row[5 * ql:5 * ql + heads]).reshape(heads, 1, 1)
        state = state + k.transpose(1, 2) @ ((v - k @ state) * beta)
        o = (q @ state).squeeze(1)
        o = o / (o.square().mean(-1, keepdim=True) + EPS).sqrt() * data["norm"].double()
        out.append((o * torch.sigmoid(row[4 * ql:5 * ql].reshape(heads, D))).flatten())
    return torch.stack(out), state


def layer(dev, data, heads):
    ql = heads * D
    kda = BlackholeKDA.__new__(BlackholeKDA)
    kda.dev, kda.chips, kda.head_parallel = dev, 1, True
    kda.H = kda.H_loc = heads
    kda.D, kda.qkv_loc, kda.eps = D, ql, EPS
    a = data["a"].reshape(heads, 1).expand(heads, D).reshape(-1)
    kda.conv_state_3d = put(dev, data["ring"][None], ttnn.bfloat16)
    kda.conv_taps_3d = [put(dev, data["taps"][:, j].reshape(1, 1, -1), ttnn.bfloat16) for j in range(4)]
    kda.state = put(dev, data["state"][None], ttnn.float32)
    kda.o_norm_w_3d = put(dev, data["norm"].reshape(1, 1, D).expand(1, TILE, D), ttnn.bfloat16)
    kda.dt_bias_loc = put(dev, data["dt"].reshape(1, 1, 1, ql), ttnn.float32)
    kda.exp_a_loc = put(dev, a.reshape(1, 1, 1, ql), ttnn.float32)
    kda.dt_bias_rm = put(dev, data["dt"].reshape(1, 1, -1, TILE), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    kda.exp_a_rm = put(dev, a.reshape(1, 1, -1, TILE), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    kda.dt_bias_cpu_f32, kda.exp_a_list = torch.zeros(ql), [1.0] * heads
    return kda


def run(dev, data, heads, path, monkeypatch):
    ql = heads * D
    monkeypatch.setenv("STRATA_FAST_AUX", "0" if path == "now" else "1")
    monkeypatch.setenv("STRATA_KDA_1PASS", "0")
    kda, out = layer(dev, data, heads), []
    if path == "step":
        taps = bh_kda_fast.pack_conv_taps_tiles(dev, [data["taps"]], 1)
        dt, ea = bh_kda_fast.pack_dt_ea_tiles(dev, data["dt"], data["a"], 1)
    for row in data["rows"]:
        # Freed memory holds large numbers, so a tile that nobody writes shows up.
        ttnn.deallocate(ttnn.full((1, 1, 32, 32 * 512), 1e30, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                  memory_config=ttnn.L1_MEMORY_CONFIG))
        x = ttnn.to_memory_config(put(dev, row.reshape(1, 1, 1, -1), ttnn.bfloat16), ttnn.L1_MEMORY_CONFIG)
        if path == "step":
            y = bh_kda_fast.kda_step_fused(x, kda.conv_state_3d, taps, dt, ea, kda.state, kda.o_norm_w_3d,
                                           h_loc=heads, eps=EPS, lower_bound=LB)
        else:
            cut = lambda a, b: ttnn.slice(x, [0, 0, 0, a], [1, 1, 1, b])
            f = cut(3 * ql, 4 * ql)
            if path == "now":
                f = ttnn.multiply(ttnn.add(ttnn.typecast(f, ttnn.float32), kda.dt_bias_loc), kda.exp_a_loc)
                f = ttnn.typecast(f, ttnn.bfloat16)
            y = kda._run_fused_kda_chunk(cut(0, 3 * ql), f, cut(4 * ql, 5 * ql), cut(5 * ql, 5 * ql + TILE), 1)
        out.append(ttnn.to_torch(y).double().flatten()[:ql])
    return torch.stack(out), ttnn.to_torch(kda.state).double().reshape(heads, D, D)


@pytest.mark.parametrize("heads", [8, 16], ids=["ling", "hydra"])
def test_step_against_fp64(device, monkeypatch, heads):
    data = inputs(heads)
    want, want_state = reference(data, heads)
    error = {}
    for path in ("now", "aux", "step"):
        got, state = run(device, data, heads, path, monkeypatch)
        assert torch.isfinite(got).all() and torch.isfinite(state).all(), path
        error[path] = [float((got - want).norm() / want.norm()), float((state - want_state).norm() / want_state.norm())]
        each = [round(float((g - w).norm() / w.norm()), 6) for g, w in zip(got, want, strict=True)]
        print(f"heads {heads} {path}: output {error[path][0]:.3e}, state {error[path][1]:.3e}, per token {each}")
    assert max(error["now"]) < 0.02, "the current path doesn't match the formula"
    for path in ("aux", "step"):
        assert error[path][0] <= 1.1 * error["now"][0] and error[path][1] <= 1.1 * error["now"][1], (path, error)
