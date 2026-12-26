# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.8's stateful layers and the paged attention: a cut prompt equals the uncut one, and no length builds a kernel."""

import glob
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
DIM = 128


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    yield dev
    ttnn.close_device(dev)


def tiles(device, x):
    import ttnn

    return ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def difference(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return ((a - b).norm() / b.norm()).item()


def built():
    return set(glob.glob(os.environ["TT_METAL_CACHE"] + "/*/kernels/*/*"))


def padded(x, start, count, rows):
    part = torch.full((1, 1, rows, x.shape[-1]), 3.0)  # what follows the prompt must not matter
    part[0, 0, :count] = x[start:start + count]
    return part


# The same 64 tokens: at once, cut at a tile, and cut with a short, padded end.
CUTS = {"one piece": [(0, 64, 64)], "two pieces": [(0, 32, 32), (32, 32, 32)], "padded end": [(0, 32, 32), (32, 21, 32)], "padded": [(0, 53, 64)]}


def test_recurrent_layer(device):
    import ttnn

    from tt_strata.runners.qwen38_runner import BlackholeQwen38GDN

    rng = torch.Generator().manual_seed(21)
    cfg = SimpleNamespace(k_heads=2, v_heads=6, k_dim=64, v_dim=64, dim=DIM, eps=1e-6, conv=4)
    kd, vd = 128, 384

    def get(name):
        shape = {
            "in_proj_qkv.weight": (2 * kd + vd, DIM), "in_proj_z.weight": (vd, DIM), "in_proj_a.weight": (6, DIM),
            "in_proj_b.weight": (6, DIM), "out_proj.weight": (DIM, vd), "conv1d.weight": (2 * kd + vd, 1, 4),
        }.get(name.split("linear_attn.")[1])
        if shape:
            scale = 0.3 if "conv1d" in name else 1.0 / shape[-1] ** 0.5
            return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)
        return {"norm.weight": torch.ones(64), "A_log": torch.full((6,), -2.0), "dt_bias": torch.zeros(6)}[name.split("linear_attn.")[1]]

    formats = {(0, f"linear_attn.{k}"): "bf16" for k in ("in_proj_qkv", "in_proj_a", "out_proj")}
    model = SimpleNamespace(export=SimpleNamespace(prefix="", formats=formats, get=get), device=device, cfg=cfg, chips=1)
    layer = BlackholeQwen38GDN(model, 0)
    x = torch.randn(160, DIM, generator=rng)

    def run(pieces):
        out = [
            ttnn.to_torch(layer.prefill(tiles(device, padded(x, s, n, r)), None, None, n, pos_start=s)).float()[0, 0, :n]
            for s, n, r in pieces
        ]
        return torch.cat(out), ttnn.to_torch(layer.state).float(), ttnn.to_torch(layer.conv_state_3d).float()

    whole = run(CUTS["one piece"])
    cut = run(CUTS["two pieces"])
    for name, a, b in zip(("output", "state", "convolution"), cut, whole):
        print(f"recurrent, two pieces, {name}: {difference(a, b):.2e}")
        assert difference(a, b) < 0.02
    short, end = run(CUTS["padded"]), run(CUTS["padded end"])
    assert difference(short[0], whole[0][:53]) < 0.02
    for name, a, b in zip(("output", "state", "convolution"), end, short):
        print(f"recurrent, padded end, {name}: {difference(a, b):.2e}")
        assert difference(a, b) < 0.02
    before = built()
    for n in (1, 2, 5, 27, 28, 30, 32):
        run([(0, n, 32)]); run([(0, 32, 32), (32, n, 32)])
        assert not built() - before, (n, sorted(built() - before))


def test_text_embedding(device):
    import ttnn
    from tensix_runner import ops

    from tt_strata.runners import bh_tp4_ops as tp4
    from tt_strata.runners.qwen38_runner import PleLayer160

    rng = torch.Generator().manual_seed(22)
    hc, emb = 4, 64
    layer = PleLayer160.__new__(PleLayer160)
    book = torch.randn(4096, emb, generator=rng)

    class Table:
        def reset_history(self, context):
            pass

        def gather_prefill(self, ids, rows):
            row_ids = ttnn.to_torch(ids).reshape(rows, 16).long()
            return tiles(device, book[row_ids % 4096].sum(1).reshape(1, 1, rows, emb) / 4)

    layer.__dict__.update(
        model=SimpleNamespace(device=device, chips=1), dim=DIM, hc_count=hc, eps=1e-6, ngram_size=3, heads_per_ngram=8,
        eos_token_id=0, dilation=3, conv_k=4, state_len=9, prev_context=None, table=Table(), key_fmt="bf16", val_fmt="bf16",
        multipliers=torch.randint(1, 9999, (3,), generator=rng) * 2 + 1, vocab_sizes=torch.full((16,), 4093),
        offsets=torch.arange(16) * 4096,
        key_proj=tp4.replicated_matrix(device, torch.randn(hc * DIM, emb, generator=rng).to(torch.bfloat16) / 8, "bf16", 1),
        value_proj=tp4.replicated_matrix(device, torch.randn(DIM, emb, generator=rng).to(torch.bfloat16) / 8, "bf16", 1),
        conv_ring=[ttnn.zeros([1, 1, hc, DIM], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for _ in range(9)],
        conv_taps_streams=[[tiles(device, torch.randn(1, 1, 1, DIM, generator=rng)) for _ in range(4)] for _ in range(hc)],
    )
    for key in ("norm_k_streams", "norm_q_streams", "norm_c_streams"):
        setattr(layer, key, [ops.norm_weight(device, torch.zeros(DIM), offset=1.0) for _ in range(hc)])
    x = torch.randn(160, DIM, generator=rng)
    ids = torch.randint(1, 5000, (160,), generator=rng).tolist()

    def run(pieces):
        out = []
        for s, n, r in pieces:
            streams = tuple(tiles(device, padded(x, s, n, r)) for _ in range(hc))
            got = layer.prefill(streams, ids[s:s + n], n, pos_start=s)
            out.append(torch.stack([ttnn.to_torch(t).float()[0, 0, :n] for t in got]))
        return torch.cat(out, dim=1), torch.stack([ttnn.to_torch(r).float() for r in layer.conv_ring])

    whole, cut = run(CUTS["one piece"]), run(CUTS["two pieces"])
    short, end = run(CUTS["padded"]), run(CUTS["padded end"])
    for name, a, b in (("two pieces", cut, whole), ("padded end", end, short)):
        print(f"text embedding, {name}: output {difference(a[0], b[0]):.2e}, memory {difference(a[1], b[1]):.2e}")
        assert difference(a[0], b[0]) < 0.02 and difference(a[1], b[1]) < 0.02
    assert difference(run([(0, 32, 32)])[0], whole[0][:, :32]) < 0.02
    before = built()
    for n in (1, 5, 8, 9, 10, 31, 32):
        run([(0, n, 32)]); run([(0, 32, 32), (32, n, 32)])
        assert not built() - before, (n, sorted(built() - before))


@pytest.mark.parametrize("window", [None, 100])
def test_paged_attention(device, window):
    import ttnn
    from tensix_runner import ops
    from tensix_runner.kv import PagedKV

    from tt_strata.runners.prompt_pieces import attend_paged, prompt_pieces

    rng = torch.Generator().manual_seed(23)
    heads, kv_heads, hd, max_seq, length = 4, 2, 64, 1152, 1100
    q, k, v = (torch.randn(1, h, length, hd, generator=rng) for h in (heads, kv_heads, kv_heads))
    kv = PagedKV(device, kv_heads, hd, max_seq)
    kw = dict(
        scale=hd ** -0.5, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=device),
        program_config=ops.sdpa_config(device), **({"sliding_window_size": window} if window else {}),
    )

    def run(n):
        out = []
        for start, count, rows in prompt_pieces(n, max_seq):
            part = []
            for t in (q, k, v):
                p = torch.full((1, t.shape[1], rows, hd), 2.0)
                p[:, :, :count] = t[:, :, start:start + count]
                part.append(tiles(device, p))
            out.append(ttnn.to_torch(attend_paged(kv, *part, start, **kw)).float()[:, :, :count])
        return torch.cat(out, dim=2)

    pos = torch.arange(length)
    seen = pos[None] <= pos[:, None]
    if window:
        seen &= pos[None] > pos[:, None] - window
    k2, v2 = (t.repeat_interleave(heads // kv_heads, dim=1) for t in (k, v))
    reference = torch.nn.functional.scaled_dot_product_attention(q, k2, v2, attn_mask=seen)
    got = run(length)
    for start in (0, 512, 1024):
        error = difference(got[:, :, start:start + 512], reference[:, :, start:start + 512])
        print(f"paged attention, window {window}, rows from {start}: {error:.2e}")
        assert error < 0.03
    run(31); run(127); run(512 + 31); run(512 + 127)
    before = built()
    for n in (1, 30, 100, 512, 513, 600, 1000, 1025, 1100):
        run(n)
        assert not built() - before, (n, sorted(built() - before))
