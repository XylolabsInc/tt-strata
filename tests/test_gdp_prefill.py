# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners import bh_nemochonk as gdp_runner, bh_tp4_ops


@pytest.mark.parametrize(("chunks", "heads", "microsteps"), [(1, 24, 1), (1, 24, 3), (16, 6, 3)])
def test_gdp_prefill_decay_copies_keep_same_token_factor_one(monkeypatch, chunks, heads, microsteps):
    released = []

    def select(tensor, start, end):
        assert not any(tensor is freed for freed in released)
        return tensor[tuple(slice(lo, hi) for lo, hi in zip(start, end, strict=True))]

    def repeat(tensor, repeats, dim):
        return tensor if repeats == 1 else tensor.repeat_interleave(repeats, dim)

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(
            ROW_MAJOR_LAYOUT="row_major",
            TILE_LAYOUT="tile",
            to_layout=lambda tensor, layout: tensor.clone(),
            clone=torch.clone,
            repeat_interleave=repeat,
            slice=select,
            deallocate=released.append,
        ),
    )
    tokens = 32
    delta = torch.arange(chunks * heads * tokens, dtype=torch.float32).reshape(chunks, heads, 1, tokens)
    # Blackhole's TF32 matmul input truncates -131156 to -131072.
    token_decay = -131156.0 - delta / 16
    repeated, chunk_end = gdp_runner._gdp_wy_decay_copies(token_decay, microsteps)
    token = torch.arange(tokens).repeat_interleave(microsteps)
    microstep = torch.arange(tokens * microsteps)
    differences = token_decay.transpose(2, 3) - repeated
    same_token = differences[..., token, microstep].exp()
    assert torch.equal(same_token, torch.ones_like(same_token))
    assert torch.equal(chunk_end, token_decay[..., -1:])


@pytest.mark.parametrize(("chunks", "heads", "microsteps"), [(1, 24, 1), (16, 6, 3)])
def test_gdp_prefill_preserves_decay_factors(monkeypatch, chunks, heads, microsteps):
    tokens = 32
    length = chunks * tokens
    gdp = gdp_runner.BlackholeGDP.__new__(gdp_runner.BlackholeGDP)
    gdp.fmt, gdp.dev, gdp.chips = "bf16", None, 4
    gdp.H_loc, gdp.U, gdp.Dk, gdp.Dv = heads, microsteps, 1, 1
    gdp.q_loc, gdp.k_loc = heads, heads * microsteps
    gdp.c_conv, gdp.g_loc = gdp.q_loc + 2 * gdp.k_loc, heads
    gdp.dec_pad, gdp.bet_pad = heads, heads * microsteps
    gdp.w_qkvg = torch.zeros(1, 1, length, gdp.c_conv + gdp.g_loc)
    gdp.w_db = torch.zeros(1, 1, length, gdp.dec_pad + gdp.bet_pad)
    # Each term fits in TF32. The sum -131072 - (84 + chunk) does not.
    decay = gdp.w_db[..., :heads].reshape(chunks, tokens, heads)
    decay.fill_(-1000)
    decay[:, 0] = 131072.0
    decay[:, 1] = 84.0 + torch.arange(chunks)[:, None]
    gdp.conv_k, gdp.conv_taps = 1, [1.0]
    gdp.dt_bias, gdp.neg_exp_a, gdp.decay_lb = 0.0, -1.0, None
    gdp.q_scale, gdp._ck_f32 = 1.0, None
    gdp._l2_f32 = lambda value: value

    class ReachedChunkEnd(Exception):
        pass

    def tf32(value):
        return (value.contiguous().view(torch.int32) & -8192).view(torch.float32)

    def matmul(x, y, *, transpose_b=False, **kwargs):
        return tf32(x) @ tf32(y.transpose(-1, -2) if transpose_b else y)

    checked = False

    def exp(value):
        nonlocal checked
        if value.shape[-2:] == (tokens, tokens * microsteps):
            token = torch.arange(tokens).repeat_interleave(microsteps)
            microstep = torch.arange(tokens * microsteps)
            same_token = value[..., token, microstep]
            assert torch.equal(same_token, torch.zeros_like(same_token))
            checked = True
        if value.shape[-2:] == (1, 1):
            assert checked
            expected = (-131156.0 - torch.arange(chunks)).reshape(chunks, 1, 1, 1)
            assert torch.equal(value, expected.expand(chunks, heads, 1, 1))
            raise ReachedChunkEnd
        return torch.exp(value)

    tt = SimpleNamespace(
        ROW_MAJOR_LAYOUT="row_major",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG=None,
        ReplicateTensorToMesh=lambda mesh: None,
        to_layout=lambda value, layout: value.clone(),
        as_tensor=lambda value, **kwargs: value.clone(),
        slice=lambda value, start, end: value[tuple(slice(i, j) for i, j in zip(start, end, strict=True))],
        clone=torch.clone,
        repeat_interleave=torch.repeat_interleave,
        deallocate=lambda value: None,
        concat=lambda values, dim: torch.cat(values, dim),
        typecast=lambda value, dtype: value.to(dtype),
        float32=torch.float32,
        reshape=torch.reshape,
        permute=torch.permute,
        transpose=torch.transpose,
        multiply=torch.multiply,
        add=torch.add,
        subtract=torch.subtract,
        silu=torch.nn.functional.silu,
        softplus=torch.nn.functional.softplus,
        sigmoid=torch.sigmoid,
        matmul=matmul,
        exp=exp,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace(fidelity_for=lambda fmt: fmt)))
    monkeypatch.setattr(bh_tp4_ops, "local_linear", lambda x, w, fidelity, **kwargs: w)
    monkeypatch.setattr(gdp_runner, "_GDP_WY_MASKS", {})
    with pytest.raises(ReachedChunkEnd):
        gdp.prefill(torch.zeros(1, 1, length, 1), length)
