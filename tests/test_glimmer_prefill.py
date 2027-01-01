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


@pytest.mark.parametrize("rows,native_gu,native_dn", [
    (32, True, True), (128, True, True), (512, False, False),
    (512, True, False), (512, False, True), (512, True, True),
])
def test_projection_dispatch(monkeypatch, rows, native_gu, native_dn):
    import tt_strata.kernels as kernels
    from tt_strata.kernels import glimmer_projection

    for part in ("GU", "DN"):
        monkeypatch.delenv("STRATA_GLIM_PREFILL_" + part, raising=False)
    p = pack()
    if native_gu:
        p["native_gu"] = object()
    if native_dn:
        p["native_dn"] = object()
    gu = native_gu and rows == 512
    dn = native_dn and rows == 512
    steps = []
    buckets = {}
    source = SimpleNamespace(shape=(1, 1, rows, 6656), device=lambda: None)

    def rotate(x, h128, *, dim, rows_pad, tile_view, tiled_output, **kw):
        assert tile_view
        if x is source:
            assert (rows_pad, dim, tiled_output) == (rows, 6656, gu)
            return "xrot"
        assert x == "h"
        assert (rows_pad, dim, tiled_output) == (4 * rows, 1280, True)
        return "hrot"

    def project(x, pack, *, down):
        assert pack is p and x == ("hrot" if down else "xrot")
        steps.append("fused" if down else "reuse")
        return "local" if down else "h"

    def gate(x, pack, hdr, desc, *, max_buckets, exp_cpb):
        assert x == "xrot" and max_buckets == rows // 8 and exp_cpb == 6
        steps.append("gu")
        return "h"

    def down(x, prompt, hdr, desc, *, max_buckets):
        assert x == "hrot" and max_buckets == rows // 8 and prompt["dn_cpb"] == 13
        steps.append("down")
        return "blocks"

    def fold(y, n):
        assert y == "blocks" and n == rows
        steps.append("fold")
        return "local"

    sm = SimpleNamespace(_dn_core_slices=lambda *a: (), reduce_sum_mesh=lambda x, chips: (x, chips))
    ops = SimpleNamespace(_fwht128_batched_tile=rotate, _gate_up_mckp_batch=gate, _down_mckp_batch=down)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(deallocate=lambda _: None))
    monkeypatch.setattr(kernels, "strata_moe", sm, raising=False)
    monkeypatch.setattr(kernels, "strata_moe_prefill", ops, raising=False)
    monkeypatch.setattr(gp, "_buckets", lambda *a: (object(), object()))
    monkeypatch.setattr(gp, "ordered_sum", fold)
    monkeypatch.setattr(glimmer_projection, "project", project)
    assert gp.forward(source, p, buckets, object()) == ("local", 4)
    assert steps == ["reuse" if gu else "gu"] + (["fused"] if dn else ["down", "fold"])
    assert (rows in buckets) == (not (gu and dn))
    assert p["dn_cpb"] == 10


@pytest.mark.parametrize("pos,rows", [(2048, 512), (2560, 32), (4096, 128), (15872, 512)])
def test_window_read_view_keeps_global_writes(monkeypatch, pos, rows):
    from tt_strata.runners.prompt_pieces import attend_paged

    device = SimpleNamespace(get_num_devices=lambda: 4)
    block = 32
    cache = SimpleNamespace(shape=(512, 1, block, 128))
    writes = []
    kv = SimpleNamespace(
        k=cache, v=cache, blocks=512, device=device,
        fill=lambda k, v, page_table: writes.append(page_table),
    )
    def read(q, k, v, table, *, chunk_start_idx_tensor, sliding_window_size):
        assert k is v is cache and sliding_window_size == 2048
        return table, chunk_start_idx_tensor

    tt = SimpleNamespace(
        from_torch=lambda x, **kw: x, int32=torch.int32, ROW_MAJOR_LAYOUT="rm",
        ReplicateTensorToMesh=lambda dev: dev,
        transformer=SimpleNamespace(chunked_scaled_dot_product_attention=read),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    q = SimpleNamespace(shape=(1, 8, rows, 128))
    def run(bound):
        return attend_paged(kv, q, None, None, pos, bound_window=bound, sliding_window_size=2048)

    full, absolute = run(False)
    view, offset = run(True)
    assert absolute.item() == pos and offset.item() == 2048
    assert writes[0] is writes[1] and writes[1][0, 0] == pos // block
    assert view is run(True)[0] and view.shape[1] % 8 == 0
    if pos == 2048:
        assert view is full
    else:
        assert view.shape[1] == (2048 + rows + 255) // 256 * 8
    # The first and last queries see the same physical keys after rebasing.
    for i in (0, rows - 1):
        keys = torch.arange(pos + i - 2047, pos + i + 1)
        relative = keys - (pos - offset.item())
        assert torch.equal(view[0, relative // block] * block + relative % block, keys)
