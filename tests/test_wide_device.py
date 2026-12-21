# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare fused wide residuals against the original sequence on all ranks."""

import os

import pytest
import torch


@pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a 1 x 4 mesh")
def test_wide_residual_bf16(monkeypatch):
    import ttnn

    from tt_strata.kernels import bh_wide
    from tt_strata.runners.bh_nemochonk import BlackholeWideResidual
    from tt_strata.runners.bh_tp4_ops import open_mesh

    mesh = open_mesh(4, fabric="FABRIC_1D_RING")
    rng = torch.Generator().manual_seed(147)
    try:
        for h in (3072, 5632):
            tensors = [
                ttnn.from_torch(
                    torch.randn(1, 1, 1, 4 * h, generator=rng, dtype=torch.bfloat16),
                    device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
                )
                for _ in range(4)
            ]
            streams = tensors[:3]
            update_l1 = ttnn.to_memory_config(tensors[3], ttnn.L1_MEMORY_CONFIG)
            for mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
                for i, update in enumerate((tensors[3], update_l1, tensors[3], update_l1)):
                    assert bh_wide.eligible(streams, update)
                    op = BlackholeWideResidual(*(torch.randn(3, generator=rng) for _ in range(3)))
                    if i == 1:
                        # Exactly halfway between two BF16 scalars, even and odd.
                        op.read_w = [0.501953125, 0.505859375, 0.75]
                    outputs = []
                    for path in ("0", "1"):
                        monkeypatch.setenv("STRATA_FUSED_WIDE", path)
                        values = [op.read(streams, memory_config=mc)]
                        values.extend(op.write(streams, update, memory_config=mc, dealloc_old=False))
                        outputs.append(torch.stack([
                            ttnn.to_torch(t).clone() for v in values for t in ttnn.get_device_tensors(v)
                        ]))
                        for v in values:
                            ttnn.deallocate(v)
                    assert torch.equal(*outputs), (h, mc, i)
            for t in [*tensors, update_l1]:
                ttnn.deallocate(t)
    finally:
        ttnn.close_mesh_device(mesh)
