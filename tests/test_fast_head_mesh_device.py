# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""1 x 4 mesh test of lm_head_fast_top1's on-device pick against the host pick it replaced and against the
argmax of the gathered logits, plus the eager cost of each path per token.

  TENSIX_RUN_SILICON=1 TT_MESH_GRAPH_DESC_PATH=<1x4 descriptor> pytest -s tests/test_fast_head_mesh_device.py
"""

import os
import statistics
import time

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test on a 1 x 4 mesh (set TENSIX_RUN_SILICON=1 on a QuietBox 2)",
)


def host_pick(m16, v_loc):
    """The former tp4.decode_local_max16_host for a mesh."""
    import ttnn

    best_val, best_tok = -float("inf"), 0
    for r, sh in enumerate(ttnn.get_device_tensors(m16)):
        arr = ttnn.to_torch(sh).numpy().view(np.uint32).reshape(-1, 16)
        vals = arr[:, 0].view(np.float32)
        bi = int(np.argmax(vals))
        if float(vals[bi]) > best_val:
            best_val, best_tok = float(vals[bi]), r * v_loc + int(arr[bi, 1])
    return best_tok


def test_device_pick_matches_host_pick_and_argmax(monkeypatch):
    import ttnn

    monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
    from tt_strata.kernels import bh_fast_aux as fa
    from tt_strata.runners import bh_tp4_ops as tp4

    dev = tp4.open_mesh(chips=4)
    try:
        vocab, dim = 151936, 2048  # 37,984 columns a chip: STRATA_FL_MODE=opt packs N >= 32,768 with fast_linear
        g = torch.Generator().manual_seed(5)
        w = (torch.randn(vocab, dim, generator=g) * 0.02).to(torch.bfloat16)
        lm = tp4.sharded_col_lm_head(dev, w, "bfp8", 4)
        assert isinstance(lm, (tp4._FLWeight, tp4._DRWeight))
        t_new, t_old = [], []
        for step in range(24):
            h = (torch.randn(1, 1, 1, dim, generator=g) * (1 + step % 3)).to(torch.bfloat16)
            th = ttnn.from_torch(
                h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            )
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            tok_dev, v_loc = tp4.lm_head_fast_top1(th, lm, 4)
            tok = tp4.read_picked_token(tok_dev, 4)
            t1 = time.perf_counter()
            y = tp4.local_linear(th, lm, "hifi2", mc=ttnn.DRAM_MEMORY_CONFIG)
            m16 = fa.local_max16(y, v_loc, cores=32)
            ref = host_pick(m16, v_loc)
            t2 = time.perf_counter()
            logits = torch.cat([ttnn.to_torch(s).float().reshape(-1)[:v_loc] for s in ttnn.get_device_tensors(y)])
            assert tok == ref == int(logits.argmax()), (step, tok, ref, int(logits.argmax()))
            if step >= 4:
                t_new.append((t1 - t0) * 1e3)
                t_old.append((t2 - t1) * 1e3)
            for t in (tok_dev, y, m16, th):
                ttnn.deallocate(t)
        print(
            f"FAST_HEAD_MS device pick median {statistics.median(t_new):.3f} ms, "
            f"host pick median {statistics.median(t_old):.3f} ms (eager, lm_head included in both)",
            flush=True,
        )
    finally:
        ttnn.close_mesh_device(dev)
