# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device test of BlackholeSigmoidGroupRouter.route_row's ttnn group-limited path (E > 512) on one chip.

  TENSIX_RUN_SILICON=1 pytest -s tests/test_group_router_device.py
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)


@pytest.fixture(scope="module")
def device():
    import ttnn

    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


def _reference(x, w, bias, top_k, n_group, topk_group, scale):
    s = torch.sigmoid(x.double() @ w.double().T)[0]
    choice = s + bias.double()
    g = choice.reshape(n_group, -1).topk(2, dim=-1).values.sum(-1)
    keep = torch.zeros(n_group, dtype=torch.bool)
    keep[g.topk(topk_group).indices] = True
    masked = torch.where(keep.repeat_interleave(choice.numel() // n_group), choice, torch.tensor(-1e9, dtype=torch.float64))
    ids = masked.topk(top_k).indices
    wts = s[ids] / s[ids].sum() * scale
    return ids, wts


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_group_limited_route_row_matches_reference(device, seed):
    import ttnn

    from tt_strata.runners.bh_kda_mla import BlackholeSigmoidGroupRouter

    E, H, top_k, n_group, topk_group, scale = 544, 256, 8, 8, 4, 2.5
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    x = torch.randn(1, H, generator=g).to(torch.bfloat16)
    # Separate every candidate by at least 0.01 so device rounding cannot reorder the choice.
    bias = torch.randperm(E, generator=g).float() * 0.01
    router = BlackholeSigmoidGroupRouter(
        device, 1, w, bias, top_k=top_k, n_group=n_group, topk_group=topk_group, routed_scaling_factor=scale
    )
    tx = ttnn.from_torch(
        x.reshape(1, 1, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(3):  # repeated calls reuse freed buffers
        ids_t, w_t = router.route_row(tx)
        ids = ttnn.to_torch(ids_t).reshape(-1)[:top_k].to(torch.int64)
        wts = ttnn.to_torch(w_t).float().reshape(-1)[:top_k]
        ttnn.deallocate(ids_t)
        ttnn.deallocate(w_t)
        ref_ids, ref_w = _reference(x.float(), w.float(), bias, top_k, n_group, topk_group, scale)
        assert ids.tolist() == ref_ids.tolist()
        torch.testing.assert_close(wts.double(), ref_w, rtol=2e-2, atol=2e-2)
    ttnn.deallocate(tx)


@pytest.mark.parametrize("bits", ["1", "0"])
def test_fused_router_keeps_all_bits(device, monkeypatch, bits):
    """Neighbouring experts differ by 2e-4 in their logit or by 2e-5 in their bias. With all 23 mantissa bits the fused
    router orders every one of them; with the 10 bits of the plain copy it must fail for both inputs."""
    import ttnn

    from tt_strata.kernels.bh_group_router import pack_dense_bias_f32, sigmoid_group_router_from_logits

    monkeypatch.setenv("STRATA_ROUTER_FULL_BITS", bits)
    E, top_k, scale, right = 288, 8, 2.5, [0, 0]
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(E, generator=g).float()
        logits, bias = torch.full((E,), -3.0), torch.zeros(E)
        if seed % 2:
            bias = 0.3 + 2e-5 * order
        else:
            logits = -5.0 + 2e-4 * order
        want = (torch.sigmoid(logits.double()) + bias.double()).topk(top_k).indices
        put = ttnn.from_torch(logits.reshape(1, 1, 1, E), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device,
                              memory_config=ttnn.L1_MEMORY_CONFIG)
        packed = pack_dense_bias_f32(device, bias)
        ids_t, w_t = sigmoid_group_router_from_logits(put, packed, E=E, top_k=top_k, n_group=1, topk_group=1,
                                                      routed_scaling_factor=scale)
        ids = ttnn.to_torch(ids_t).reshape(-1)[:top_k].to(torch.int64)
        weights = ttnn.to_torch(w_t).float().reshape(-1)[:top_k]
        score = torch.sigmoid(logits.double())[ids]
        torch.testing.assert_close(weights.double(), score / score.sum() * scale, rtol=8e-3 if bits == "0" else 4.5e-3, atol=0)
        right[seed % 2] += ids.tolist() == want.tolist()
        for t in (put, packed, ids_t, w_t):
            ttnn.deallocate(t)
    assert right == [4, 4] if bits == "1" else max(right) < 4, right
