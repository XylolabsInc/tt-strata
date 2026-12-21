# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check head and Householder ordering in tiled GDP decode."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners.bh_nemochonk import BlackholeGDP


@pytest.mark.parametrize("heads", [6, 10])
def test_batched_qkv_layout(monkeypatch, heads):
    gdp = BlackholeGDP.__new__(BlackholeGDP)
    gdp.H_loc, gdp.U, gdp.Dk, gdp.Dv = heads, 3, 128, 64
    gdp.q_scale = gdp.Dk ** -0.5
    gdp.q_loc = heads * gdp.Dk
    gdp.k_loc = heads * gdp.U * gdp.Dk
    v_loc = heads * gdp.U * gdp.Dv
    gdp.c_conv = gdp.q_loc + gdp.k_loc + v_loc

    def normalize(x):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)

    gdp._l2_f32 = normalize
    tt = SimpleNamespace(
        slice=lambda x, start, end: x[tuple(slice(i, j) for i, j in zip(start, end))],
        typecast=lambda x, dtype: x.to(dtype),
        experimental=SimpleNamespace(view=torch.reshape),
        multiply=torch.multiply,
        float32=torch.float32,
        deallocate=lambda x: None,
        fill_implicit_tile_padding=lambda x, v: x,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    rng = torch.Generator().manual_seed(305)
    row = torch.randn(1, 1, 1, gdp.c_conv, generator=rng, dtype=torch.bfloat16)
    q, k, v = gdp._tiled_qkv(row)
    q0, k0, v0 = row.float().split((gdp.q_loc, gdp.k_loc, v_loc), dim=-1)
    assert torch.equal(q, normalize(q0.reshape(1, heads, 1, gdp.Dk)) * gdp.q_scale)
    for u in range(gdp.U):
        ku = k0.reshape(heads, gdp.U, gdp.Dk)[:, u]
        vu = v0.reshape(heads, gdp.U, gdp.Dv)[:, u]
        assert torch.equal(k[:, u, 0], normalize(ku))
        assert torch.equal(v[:, u, 0], vu)
