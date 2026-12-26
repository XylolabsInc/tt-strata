# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The fixed decode graph runs directly on the simulator, with no trace support required."""

import os
from pathlib import Path

import pytest
import torch
from test_compressed_attention_device import MAX_SEQ, device  # noqa: F401
from test_warm_up_compressed_device import VOCAB, intellect

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")


def kernel_files():
    return set(Path(os.environ["TT_METAL_CACHE"]).glob("*/kernels/*/*"))


def check_fixed_decode(device, monkeypatch, host, prefill, name, long_prompt):
    import ttnn
    from tt_strata.runners import bh_tp4_ops as tp4

    device.enable_program_cache()
    reset = getattr(host, "reset_states", None) or host.reset
    ids = torch.randint(1, VOCAB, (MAX_SEQ,), generator=torch.Generator().manual_seed(12)).tolist()
    logits, linear = [], tp4.lm_head_linear

    def keep(*args, **kw):
        out = linear(*args, **kw)
        logits.append(ttnn.to_torch(out).reshape(-1)[:VOCAB].clone())
        return out

    monkeypatch.setattr(tp4, "lm_head_linear", keep)
    for what, run in host.warm_up_steps(record=False):
        run()
        print(f"{name} warm-up: {what}, {len(kernel_files())} kernel files", flush=True)
    before = kernel_files()

    def steps(decode, length, count):
        reset()
        token = prefill(ids[:length])
        logits.clear()
        tokens = []
        for pos in range(length, length + count):
            token = decode(token, pos)
            tokens.append(token)
        return tokens, torch.stack(logits)

    try:
        for length in (1, 3, 127, 130, 511, 512, 515, 1030):
            count = 140 if length == long_prompt else 4
            expected, a = steps(host._decode_eager, length, count)
            got, b = steps(host._decode_trace.run, length, count)
            delta = (a.float() - b.float()).abs().max().item()
            print(f"{name} prompt {length}, {count} steps, max |logit delta| {delta:.8g}", flush=True)
            assert got == expected
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
            assert not kernel_files() - before, sorted(kernel_files() - before)
    finally:
        host._decode_trace.release()


def test_intellect_fixed_decode(device, monkeypatch):  # noqa: F811
    host, prefill, _ = intellect(device, monkeypatch, use_trace=True)
    check_fixed_decode(device, monkeypatch, host, prefill, "INTELLECT-4", 1)
