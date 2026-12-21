# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Test the two local MCKP schedules on Flash-sized synthetic expert slices."""

import json
import os

import numpy as np
import pytest
import torch


@pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a 1 x 4 mesh")
def test_mckp_gate_up_schedules(tmp_path, monkeypatch):
    import ttnn

    from tt_strata.kernels import strata_moe as sm
    from tt_strata.runners.bh_tp4_ops import open_mesh

    h, width, experts = 1536, 1792, 24
    rng = np.random.default_rng(3633)
    mode = "clamped_relu2"
    records = []
    prefix = tmp_path / "mixed"
    with prefix.with_suffix(".bin").open("wb") as f:
        for i in range(experts):
            codec = 2 + ((i // 4) % 2)
            sizes = [codec * h * width // 8, h * width // 32] * 2
            records.append(dict(e=i, codec=codec, off=f.tell(), lens=sizes))
            for j, size in enumerate(sizes):
                if j % 2:
                    np.full(size // 2, 0x3c00, dtype=np.uint16).tofile(f)
                else:
                    f.write(rng.bytes(size))
    prefix.with_suffix(".json").write_text(
        json.dumps(dict(H=h, I=width, E=experts, records=records, act_mode=mode))
    )
    mesh = open_mesh(4, fabric="FABRIC_1D_RING")
    try:
        layer = sm.pack_layer_from_mixed_store(
            mesh, str(prefix), H=h, I=width, E=experts, chips=4, dn_cpb=6,
            act_mode=mode, alloc_inv_sxd=False,
        )
        assert layer["gu_ps"] == 2

        def put(x, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
            return ttnn.from_torch(
                x.reshape(1, 1, 1, -1), device=mesh, dtype=dtype, layout=layout,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.L1_MEMORY_CONFIG,
            )

        x = put(torch.randn(h, generator=torch.Generator().manual_seed(19)), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        weights = put(torch.linspace(0.02, 0.2, 32), ttnn.bfloat16)
        # Exercise transitions between 0–6 local experts, including a repeat
        # of the balanced case with the same program cache.
        for route in (list(range(10)), [0, 4, 8, 12, 1, 5, 2, 6, 3, 7],
                      [0, 4, 8, 12, 16, 1, 5, 9, 2, 3], [0, 4, 8, 12, 16, 20, 1, 5, 9, 13],
                      list(range(10))):
            ids = put(torch.tensor(route + [0] * 22, dtype=torch.int32), ttnn.uint16)
            outs = []
            for flag in ("0", "1"):
                monkeypatch.setenv("STRATA_BALANCE_MCKP_GU", flag)
                y = sm.gate_up(x, layer, ids, weights, 10, act_mode=mode, swiglu_limit=10.0)
                outs.append(torch.stack([ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(y)]))
                ttnn.deallocate(y)
            assert outs[0].isfinite().all() and outs[0].abs().max() > 0
            assert torch.equal(*outs), route
            ttnn.deallocate(ids)
    finally:
        ttnn.close_mesh_device(mesh)
