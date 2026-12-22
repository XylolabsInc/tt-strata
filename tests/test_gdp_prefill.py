# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners.bh_nemochonk import _gdp_wy_decay_copies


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
    repeated, chunk_end = _gdp_wy_decay_copies(token_decay, microsteps)
    token = torch.arange(tokens).repeat_interleave(microsteps)
    microstep = torch.arange(tokens * microsteps)
    differences = token_decay.transpose(2, 3) - repeated
    same_token = differences[..., token, microstep].exp()
    assert torch.equal(same_token, torch.ones_like(same_token))
    assert torch.equal(chunk_end, token_decay[..., -1:])
