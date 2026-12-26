# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""NemoChonk's mixers must not depend on how a prompt is cut into pieces or padded. One chip, or the simulator."""

import os

import pytest
import torch

from tt_strata.runners.prompt_pieces import prompt_pieces

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
DIM, MAX_SEQ = 128, 1152


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    yield dev
    ttnn.close_device(dev)


def weight(rows, cols, rng, scale=1.0):
    return torch.randn(rows, cols, generator=rng) * scale / cols ** 0.5


def run(device, mixer, reset, x, pieces, state):
    """Prefill x in the given pieces and return the output rows and the state left behind."""
    import ttnn

    from tt_strata.runners.bh_nemochonk import BlackholeDSAMQA
    from tt_strata.runners.prompt_pieces import later_piece_mask

    reset()
    out = []
    for start, count, rows in pieces:
        part = torch.zeros(1, 1, rows, DIM, dtype=torch.bfloat16)
        part[0, 0, :count] = x[start:start + count]
        # What follows the prompt must not matter, so make it large.
        part[0, 0, count:] = 3.0
        t = ttnn.from_torch(part, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        kw = {}
        if isinstance(mixer, BlackholeDSAMQA):
            kw = {"pos_start": start, "mask": later_piece_mask(device, 1, start, rows, MAX_SEQ) if start else None}
        out.append(ttnn.to_torch(mixer.prefill(t, count, **kw)).float()[0, 0, :count])
    return torch.cat(out), [ttnn.to_torch(s).float() for s in state()]


def close(a, b, what):
    a, b = a.flatten().double(), b.flatten().double()
    error = ((a - b).norm() / b.norm()).item()
    print(f"{what}: relative difference {error:.2e}")
    assert error < 0.02, (what, error)


# One pass over all rows, as before, against the pieces a server uses.
CASES = [(13, 64), (40, 64), (130, 160), (600, 608), (1030, 1056)]


@pytest.mark.parametrize(("length", "rows"), CASES)
def test_gdp(device, length, rows):
    from tt_strata.runners.bh_nemochonk import BlackholeGDP

    rng, heads, dk, dv, u = torch.Generator().manual_seed(7), 2, 32, 32, 3
    conv = lambda n: torch.randn(n, 1, 4, generator=rng) * 0.3 + torch.tensor([0.0, 0.0, 0.0, 1.0])
    gdp = BlackholeGDP(
        device, 1, n_heads=heads, qk_hd=dk, v_hd=dv, n_u=u, conv_k=4, decay_lower_bound=-20.0, eps=1e-5,
        wq=weight(heads * dk, DIM, rng), wk=weight(heads * u * dk, DIM, rng), wv=weight(heads * u * dv, DIM, rng),
        wo_gate=weight(heads * dv, DIM, rng), wo=weight(DIM, heads * dv, rng), w_decay=weight(heads, DIM, rng, 0.1),
        w_beta=weight(heads * u, DIM, rng), q_conv1d=conv(heads * dk), k_conv1d=conv(heads * u * dk),
        v_conv1d=conv(heads * u * dv), a_log=torch.full((heads,), -3.0), dt_bias=torch.zeros(heads),
        o_norm=torch.ones(heads * dv), fmt="bf16",
    )
    x = torch.randn(length, DIM, generator=rng)
    state = lambda: [gdp.state, *gdp.conv_ring]
    whole = run(device, gdp, gdp.reset_state, x, [(0, length, rows)], state)
    pieces = run(device, gdp, gdp.reset_state, x, prompt_pieces(length, MAX_SEQ), state)
    close(pieces[0], whole[0], f"GDP output, {length} tokens")
    for i, (a, b) in enumerate(zip(pieces[1], whole[1])):
        close(a, b, f"GDP state {i}, {length} tokens")


@pytest.mark.parametrize(("length", "rows"), CASES)
def test_sparse_attention(device, length, rows):
    from tt_strata.runners.bh_nemochonk import BlackholeDSAMQA

    rng, heads, hd = torch.Generator().manual_seed(8), 2, 64
    dsa = BlackholeDSAMQA(
        device, 1, n_heads=heads, head_dim=hd, max_seq=MAX_SEQ, topk=1056, wq=weight(heads * hd, DIM, rng, 3.0),
        wk=weight(hd, DIM, rng, 3.0), wv=weight(hd, DIM, rng), wo=weight(DIM, heads * hd, rng), fmt="bf16",
        idx_heads=8, idx_hd=32, idx_q_norm_w=torch.ones(DIM), idx_q_norm_b=torch.zeros(DIM),
        idx_wq_b=weight(256, DIM, rng), idx_wk=weight(32, DIM, rng), idx_k_norm_w=torch.ones(32),
        idx_k_norm_b=torch.zeros(32), idx_w_proj=weight(8, DIM, rng),
    )
    x = torch.randn(length, DIM, generator=rng)
    state = lambda: [dsa.k_cache, dsa.v_cache, dsa.idx_k_cache]
    whole = run(device, dsa, dsa.reset_cache, x, [(0, length, rows)], state)
    pieces = run(device, dsa, dsa.reset_cache, x, prompt_pieces(length, MAX_SEQ), state)
    close(pieces[0], whole[0], f"attention output, {length} tokens")
    for name, a, b in zip(("k", "v", "index"), pieces[1], whole[1]):
        close(a[0, 0, :length], b[0, 0, :length], f"attention {name} cache, {length} tokens")
