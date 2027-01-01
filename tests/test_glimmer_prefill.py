# SPDX-License-Identifier: Apache-2.0
"""Glimmer-only prefill contracts. These tests need no chip or TT-NN installation."""

from types import SimpleNamespace
import sys

import pytest
import torch

from tt_strata.kernels import glimmer_prefill as gp


def pack():
    return dict(
        H=6656, I=1280, E=16, E_loc=4, chips=4, banks=8, gu_ps=2, dn_cpb=10, inv_sxd_unit=True,
        local_ids=object(), local_experts=tuple(tuple(range(i, 16, 4)) for i in range(4)),
        bank_cols=[(26 * i, 26) for i in range(8)], act_mode="swiglu", routed_codecs={3},
    )


@pytest.mark.parametrize("change", [
    dict(local_ids=None), dict(local_experts=None), dict(E_loc=5), dict(E=17), dict(chips=1), dict(sharding="tp4_i"),
    dict(mckp_decode_only=1), dict(gt=4), dict(group_size=32), dict(routed_codecs={2, 3}),
    dict(gu_ps=3), dict(dn_cpb=9), dict(bank_cols=[(0, 208)]), dict(inv_sxd_unit=False),
    dict(act_mode="clamped_relu2"), dict(is_bfp4_only=True), dict(H=4096), dict(I=1536),
])
def test_incompatible_pack(change):
    assert not gp.eligible({**pack(), **change}, 512, SimpleNamespace(x=11, y=10))


def test_prompt_guard(monkeypatch):
    grid = SimpleNamespace(x=11, y=10)
    monkeypatch.delenv("STRATA_MATMUL_SCATTER", raising=False)
    monkeypatch.delenv("STRATA_GLIM_PREFILL", raising=False)
    for rows in (32, 128, 512):
        assert gp.eligible(pack(), rows, grid)
    for rows in (0, 31, 64, 511, 1024):
        assert not gp.eligible(pack(), rows, grid)
    assert not gp.eligible(pack(), 512, SimpleNamespace(x=10, y=10))
    monkeypatch.setenv("STRATA_MATMUL_SCATTER", "1")
    assert not gp.eligible(pack(), 512, grid)
    monkeypatch.setenv("STRATA_MATMUL_SCATTER", "0")
    monkeypatch.setenv("STRATA_GLIM_PREFILL", "0")
    assert not gp.eligible(pack(), 512, grid)


def test_order_and_bf16_boundaries(monkeypatch):
    # Cancellation distinguishes the left fold from a tree, halfway values
    # distinguish one RNE pack from repeated BF16 rounding.
    tt = SimpleNamespace(
        slice=lambda x, start, end: x[:, :, start[2]:end[2], :],
        typecast=lambda x, dtype: x.to(dtype), float32=torch.float32, bfloat16=torch.bfloat16,
        add=torch.add, deallocate=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    x = torch.tensor([
        [2**26, 1, 1, -0., 2**-133],
        [0, 2**-8, 2**-8, -0., 0],
        [-2**26, 0, 2**-7, -0., 0],
        [1, 0, 0, -0., 0],
    ], dtype=torch.bfloat16)
    out = gp.ordered_sum(x.reshape(1, 1, 4, 5), 1).flatten()
    expected = torch.tensor([1, 1, 1 + 2**-6, 0., 2**-133], dtype=torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", [32, 128, 512])
def test_full_buckets(rows):
    experts = pack()["local_experts"]
    hdr, desc = gp._descriptors(experts, rows)
    count = rows // 8
    assert hdr.flatten().tolist() == [count, rows, count] + [0] * 29
    assert desc.shape == (4, 1, count, 64)
    for rank, local in enumerate(experts):
        expected = [[eid, 32] + [0] * 30 + list(range(i, i + 32))
                    for eid in local for i in range(0, rows, 32)]
        assert desc[rank, 0].tolist() == expected
