# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""KDA and latent attention: a padded or split prompt equals the tokens fed one by one, and builds no kernel of its own."""

import glob
import os

import pytest
import torch

from tt_strata.runners.prompt_pieces import later_piece_mask, prompt_pieces

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
DIM, MAX_SEQ = 128, 640


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    yield dev
    ttnn.close_device(dev)


def tiles(device, x):
    import ttnn

    return ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def kda_layer(device, rng):
    from tt_strata.runners.bh_kda_mla import BlackholeKDA

    heads, hd = 2, 64

    def w(rows, scale=1.0):
        return (torch.randn(rows, DIM, generator=rng) * scale / DIM ** 0.5).to(torch.bfloat16)

    def conv():
        return (torch.randn(heads * hd, 1, 4, generator=rng) * 0.3).to(torch.bfloat16)

    layer = BlackholeKDA(
        device, 1, num_heads=heads, head_dim=hd, conv_k=4, lower_bound=-5.0, eps=1e-5, w_q=w(heads * hd), w_k=w(heads * hd),
        w_v=w(heads * hd), q_conv_w=conv(), k_conv_w=conv(), v_conv_w=conv(), w_b=w(heads), a_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads * hd), o_norm_w=torch.ones(hd),
        w_o=(torch.randn(DIM, heads * hd, generator=rng) / 11).to(torch.bfloat16), w_f=w(heads * hd), w_g=w(heads * hd),
    )
    return layer, lambda: [layer.state, layer.conv_state_3d], {}


def mla_layer(device, rng, rope):
    from tt_strata.runners.bh_kda_mla import BlackholeAbsorbedMLA

    heads, lora, nope, v = 4, 64, 32, 32

    def w(rows, cols, scale=1.0):
        return (torch.randn(rows, cols, generator=rng) * scale / cols ** 0.5).to(torch.bfloat16)

    layer = BlackholeAbsorbedMLA(
        device, 1, n_heads=heads, kv_lora_rank=lora, qk_nope_dim=nope, qk_rope_dim=rope, v_dim=v, max_seq=MAX_SEQ, eps=1e-5,
        w_kv_a=w(lora + rope, DIM, 2.0), kv_a_norm_w=torch.ones(lora), w_kv_b=w(heads * (nope + v), lora, 2.0),
        w_o=w(DIM, heads * v), w_q=w(heads * (nope + rope), DIM, 2.0),
    )
    return layer, lambda: [layer.kv_cache], {"mask_tab": None}


LAYERS = {"kda": kda_layer, "mla": lambda d, r: mla_layer(d, r, 0), "mla-rope": lambda d, r: mla_layer(d, r, 32)}


def prefill(device, layer, kw, x):
    import ttnn

    out = []
    for start, count, rows in prompt_pieces(len(x), MAX_SEQ):
        part = torch.full((1, 1, rows, DIM), 3.0)  # what follows the prompt must not matter
        part[0, 0, :count] = x[start:start + count]
        extra = dict(kw)
        if "mask_tab" in kw and start:
            extra["mask"] = later_piece_mask(device, 1, start, rows, MAX_SEQ, hidden_value=-1e4)
        out.append(ttnn.to_torch(layer.prefill(tiles(device, part), count, pos_start=start, **extra)).float()[0, 0, :count])
    return torch.cat(out)


def difference(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("name", LAYERS)
def test_a_split_prompt_equals_one_prompt_per_piece_size(device, name):
    """The rows of a long prompt do not change when the text behind them is cut off, wherever the cut falls."""
    import ttnn

    rng = torch.Generator().manual_seed(5)
    layer, state, kw = LAYERS[name](device, rng)
    x = torch.randn(600, DIM, generator=rng)
    whole = prefill(device, layer, kw, x)
    for length in (2, 13, 28, 29, 40, 127, 130, 512, 515, 560):
        got = prefill(device, layer, kw, x[:length])
        error = difference(got, whole[:length])
        print(f"{name}, {length} tokens: {error:.2e}")
        assert error < 0.02, (name, length, error)
    for s in state():
        assert torch.isfinite(ttnn.to_torch(s).float()).all()


@pytest.mark.parametrize("length", [1, 2, 13, 40])
def test_kda_equals_one_token_at_a_time(device, length):
    import ttnn

    rng = torch.Generator().manual_seed(6)
    layer, state, kw = kda_layer(device, rng)
    x = torch.randn(length + 3, DIM, generator=rng)

    def step(row):
        return ttnn.to_torch(layer.decode(tiles(device, x[row].reshape(1, 1, 1, DIM)))).float().flatten()[:DIM]

    batch = prefill(device, layer, kw, x[:length])
    after = [step(r) for r in range(length, length + 3)]
    prefill(device, layer, kw, x[:1])
    single = [step(r) for r in range(1, length + 3)]
    if length > 1:
        assert difference(batch[1:], torch.stack(single[:length - 1])) < 0.02
    # The three steps after the prompt read all the state it left behind, the convolution's memory included.
    error = difference(torch.stack(after), torch.stack(single[length - 1:]))
    print(f"kda, steps after {length} tokens: {error:.2e}")
    assert error < 0.02


@pytest.mark.parametrize("name", LAYERS)
def test_a_split_prompt_equals_one_token_at_a_time(device, name):
    """One token at a time across the border at 512 is the reference that knows nothing of pieces."""
    import ttnn

    rng = torch.Generator().manual_seed(9)
    layer, _, kw = LAYERS[name](device, rng)
    x = torch.randn(530, DIM, generator=rng)
    split = prefill(device, layer, kw, x)
    prefill(device, layer, kw, x[:505])
    rows = []
    for pos in range(505, 530):
        args = []
        if "mask_tab" in kw:
            p = torch.tensor([pos], dtype=torch.int32)
            args = [
                ttnn.from_torch(p, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
                ttnn.from_torch(p.reshape(1, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device), None,
            ]
        out = layer.decode(tiles(device, x[pos].reshape(1, 1, 1, DIM)), *args)
        rows.append(ttnn.to_torch(out).float().flatten()[:DIM])
    before, after = difference(split[505:512], torch.stack(rows[:7])), difference(split[512:], torch.stack(rows[7:]))
    # Without the first piece the rows behind the border must come out differently, or this test shows nothing.
    alone = difference(prefill(device, layer, kw, x[512:]), torch.stack(rows[7:]))
    print(f"{name}: rows before the border {before:.2e}, behind it {after:.2e}, behind it without the first piece {alone:.2e}")
    # Prefill and decode run different attention kernels, which differ by about 2 % in this small model. The border must not add to it.
    assert before < 0.05 and after < 1.2 * before + 0.002 and alone > 0.1


@pytest.mark.parametrize("name", LAYERS)
def test_no_kernel_depends_on_the_exact_length(device, name):
    def built():
        return set(glob.glob(os.environ["TT_METAL_CACHE"] + "/*/kernels/*/*"))

    rng = torch.Generator().manual_seed(7)
    layer, _, kw = LAYERS[name](device, rng)
    x = torch.randn(640, DIM, generator=rng)
    for length in (31, 127, 511, 512 + 31, 512 + 127):
        prefill(device, layer, kw, x[:length])
    before = built()
    for length in (1, 5, 12, 30, 32, 33, 41, 128, 200, 512, 513, 530, 600):
        prefill(device, layer, kw, x[:length])
        assert not built() - before, (name, length, sorted(built() - before))
