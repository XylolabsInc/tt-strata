# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Validate causal DSA mask selection on independent scores per rank."""

import os

import pytest
import torch


@pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a 1 x 4 mesh")
def test_dsa_row_io(monkeypatch):
    import ttnn

    from tt_strata.kernels.bh_dsa_topk_mask import dsa_topk_mask
    from tt_strata.runners.bh_tp4_ops import open_mesh

    mesh = open_mesh(4, fabric="FABRIC_1D_RING")
    try:
        rng = torch.Generator().manual_seed(170)
        for width, k in ((96, 17), (4224, 2048), (16384, 2048)):
            scores = torch.randn(4, width, generator=rng)
            scores[1].zero_()
            scores[2].round_()
            scores[3] = torch.arange(width).float()
            src = ttnn.from_torch(
                scores.reshape(1, 1, 1, 4 * width), device=mesh, dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
            )
            for pos in (0, k - 1, k, width - 16, width - 1):
                cur = ttnn.from_torch(
                    torch.tensor([pos], dtype=torch.int32), device=mesh, dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
                # Match the kernel's IEEE total order, including distinct +/- zero.
                bits = scores.view(torch.int32).long() & 0xffffffff
                keys = torch.where(bits >> 31 != 0, bits ^ 0xffffffff, bits ^ 0x80000000)
                ids = keys[:, :pos + 1].argsort(dim=-1, descending=True, stable=True)[:, :k]
                ref = torch.full_like(scores, -1e4).scatter_(1, ids, 0.0)
                for path in ("0", "1"):
                    monkeypatch.setenv("STRATA_DSA_ROW_IO", path)
                    mask = dsa_topk_mask(src, cur, max_seq=width, topk=k)
                    out = torch.stack([ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(mask)])
                    assert torch.equal(out, ref), (width, k, pos, path)
                    ttnn.deallocate(mask)
                ttnn.deallocate(cur)
            ttnn.deallocate(src)
    finally:
        ttnn.close_mesh_device(mesh)
