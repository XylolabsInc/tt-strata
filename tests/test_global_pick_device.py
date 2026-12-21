# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device tests of the on-device greedy pick (bh_fast_aux.global_pick16) on one chip.

  TENSIX_RUN_SILICON=1 pytest -s tests/test_global_pick_device.py
"""

import os

import numpy as np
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


def host_pick(records, v_loc, chips):
    """The host pick this replaces (tp4.decode_local_max16_host): per chip the first max row, then the first
    chip with a strictly larger value."""
    best_val, best_tok = -float("inf"), 0
    for r in range(chips):
        arr = records[:, r * 16 : (r + 1) * 16]
        vals = arr[:, 0].copy().view(np.float32)
        bi = int(np.argmax(vals))
        if float(vals[bi]) > best_val:
            best_val, best_tok = float(vals[bi]), r * v_loc + int(arr[bi, 1])
    return best_tok


def _bits(x):
    return np.array([x], dtype=np.float32).view(np.uint32)[0]


def _upload(device, a):
    import ttnn

    return ttnn.from_torch(
        torch.from_numpy(a.view(np.int32)).reshape(1, 1, *a.shape),
        dtype=ttnn.int32,  # raw 32-bit words; the kernel reads bits, not values
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _read(t):
    import ttnn

    return int(ttnn.to_torch(t).reshape(-1)[0].item()) & 0xFFFFFFFF


@pytest.mark.parametrize("chips,nc", [(4, 32), (4, 7), (2, 16), (1, 32)])
def test_pick_matches_host_pick(device, chips, nc):
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa

    rng = np.random.default_rng(chips * 100 + nc)
    v_loc = 62080
    for case in range(6):
        vals = rng.standard_normal((nc, chips)).astype(np.float32) * 8 - (20 if case == 1 else 0)
        vals = torch.from_numpy(vals).to(torch.bfloat16).float().numpy()  # BF16 logits, as local_max16 writes
        if case == 2:  # ties across chips and slices
            vals[:] = vals.max()
        if case == 3:  # zeros of both signs
            vals[:] = -1.0
            vals[nc // 2, chips - 1] = -0.0
            vals[0, 0] = 0.0
        rec = np.zeros((nc, 16 * chips), dtype=np.uint32)
        for c in range(chips):
            rec[:, c * 16] = vals[:, c].view(np.uint32)
            rec[:, c * 16 + 1] = rng.integers(0, v_loc, nc)
        t = _upload(device, rec)
        out = fa.global_pick16(t, v_loc, nc, chips)
        assert _read(out) == host_pick(rec, v_loc, chips), f"case {case}"
        ttnn.deallocate(t)
        ttnn.deallocate(out)


@pytest.mark.parametrize("v", [151936, 129280, 4100])
def test_local_max16_then_pick_is_argmax(device, v):
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa

    g = torch.Generator().manual_seed(v)
    logits = (torch.randn(1, 1, 1, v, generator=g) * 4).to(torch.bfloat16)
    t = ttnn.from_torch(
        logits, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    m16 = fa.local_max16(t, v, cores=32)
    out = fa.global_pick16(m16, v, int(m16.shape[-2]), 1)
    assert _read(out) == int(logits.float().reshape(-1).argmax())
    for x in (t, m16, out):
        ttnn.deallocate(x)
