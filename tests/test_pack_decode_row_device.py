# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check both address spaces and face-row parity on a four-chip mesh."""

import os

import pytest
import torch


@pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a 1 x 4 mesh")
def test_pack_decode_row_layout_and_tail():
    import ttnn
    from tt_strata.kernels.bh_fast_aux import pack_decode_row
    from tt_strata.runners.bh_tp4_ops import open_mesh

    mesh = open_mesh(4, fabric="FABRIC_1D_RING")
    try:
        rng = torch.Generator().manual_seed(305)
        for width in (768, 2560, 3072, 4096):
            x = torch.randn(1, 1, 1, 4 * width, generator=rng, dtype=torch.bfloat16)
            for mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
                src = ttnn.from_torch(
                    x, device=mesh, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                    memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
                )
                packed = pack_decode_row(src)
                shards = ttnn.get_device_tensors(packed)
                assert len(shards) == 4
                for shard, ref in zip(shards, x.chunk(4, dim=-1)):
                    rows = ttnn.to_torch(shard).reshape(32, -1, 32)
                    flat = rows.transpose(0, 1).flatten()
                    assert torch.equal(flat[:width], ref.flatten())
                    assert not flat[width:].count_nonzero()
                ttnn.deallocate(packed)
                ttnn.deallocate(src)
    finally:
        ttnn.close_mesh_device(mesh)
