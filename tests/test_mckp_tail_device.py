# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare a 24-tile mixed gate projection to a zero-extended 32-tile one."""

import json
import os

import numpy as np
import pytest
import torch


def _write_store(path, hidden):
    rng = np.random.default_rng(113)
    records = []
    with path.with_suffix(".bin").open("wb") as f:
        for e in range(8):
            cd = 2 + e % 2
            count = 1024 * hidden
            sizes = [cd * count // 8, count // 32] * 2
            records.append(dict(e=e, codec=cd, off=f.tell(), lens=sizes))
            for ratio in ([4] if cd == 2 else [4, 8]):
                raw = rng.integers(0, 256, (1024, 768 // ratio), dtype=np.uint8)
                np.pad(raw, ((0, 0), (0, (hidden - 768) // ratio))).tofile(f)
            scales = rng.integers(0x3b00, 0x3c00, (1024, 12), dtype=np.uint16)
            np.pad(scales, ((0, 0), (0, hidden // 64 - 12))).tofile(f)
            f.write(bytes(sum(sizes[2:])))
    path.with_suffix(".json").write_text(json.dumps(dict(
        H=hidden, I=1024, E=8, records=records, act_mode="clamped_relu2",
    )))


@pytest.mark.skipif(os.getenv("STRATA_RUN_EP1_TESTS") != "1", reason="requires one Blackhole chip")
def test_gate_up_tail(tmp_path):
    import ttnn

    from tt_strata.kernels import strata_moe as sm, strata_moe_prefill as pre
    from tt_strata.runners.bh_tp4_ops import open_mesh

    device = open_mesh(1)

    def upload(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(x, device=device, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    try:
        ids = torch.arange(32, dtype=torch.int32).reshape(1, 1, 1, 32).repeat(1, 1, 32, 1)
        weights = torch.full_like(ids, 0.125, dtype=torch.bfloat16)
        x = torch.randn(1, 1, 32, 768, generator=torch.Generator().manual_seed(69)).bfloat16()
        # A tail-only first token makes dropping the final eight tiles visible.
        x[..., 0, :512] = 0
        outputs = []
        for h in (768, 1024):
            path = tmp_path / str(h)
            _write_store(path, h)
            p = sm.pack_layer_from_mixed_store(
                device, path, H=h, I=1024, E=8, chips=1, dn_cpb=3, alloc_inv_sxd=False,
            )
            z = torch.nn.functional.pad(x, (0, h - 768))
            args = dict(act_mode="clamped_relu2", swiglu_limit=10.0)
            step = sm.gate_up(
                upload(z[:, :, :1], layout=ttnn.TILE_LAYOUT), p,
                upload(ids[:, :, :1], ttnn.uint16), upload(weights[:, :, :1]), 8, **args,
            )
            hdr, desc, _ = pre.bucket_local_experts(
                upload(ids, ttnn.uint16), upload(weights), p, T=17, k=8, max_buckets=8,
            )
            batch = pre._gate_up_mckp_batch(upload(z), p, hdr, desc, max_buckets=8, **args)
            outputs.append((ttnn.to_torch(step).clone(), ttnn.to_torch(batch).clone()))
        for actual, padded in zip(*outputs):
            assert torch.isfinite(actual).all() and actual.abs().max() > 0
            torch.testing.assert_close(actual, padded, rtol=0, atol=0)
    finally:
        ttnn.close_device(device)
