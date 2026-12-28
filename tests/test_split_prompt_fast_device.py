# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-chip Blackhole device parity test for STRATA_SPLIT_PROMPT_FAST.

Packs one chip's TP4_I quarter of GLM-5.3-Flash (H=4096, I_loc=512, E=288, k=8,
mixed S2_K and S3_K experts, swiglu_limit=10.0) and compares STRATA_SPLIT_PROMPT_FAST=0
(old) against STRATA_SPLIT_PROMPT_FAST=1 (new) for 512, 128, and 7 rows.

Checks:
  1. Full moe_prefill_mckp_ep parity (real rows within FP32 reassociation tolerance,
     padded rows exact +0.0, all outputs finite).
  2. Direct bit-exact parity of gate_up (h_bkt) and down (y_bkt) between old and new.
  3. Fast-unpack mode dispatch: stock (mode 0) when flag=0; mode 3 (gate_up) and
     mode 1 (down) when flag=1.
  4. Injected fault: corrupting bank 0 of one active S3_K expert in dn_meta must
     cause the parity check to fail.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    GROUP_G,
    TILE,
    quantize_to_strata_codes,
)
from tt_strata.kernels import mckp_dispatch
from tt_strata.kernels.strata_moe_tp4i import (
    build_tp4i_rank_buffers,
    mckp_bucket_capacity,
    upload_packed_layer,
)

H = 4096
I_LOC = 512
E = 288
E_SRC = 16
K = 8
BANKS = 8
DN_CPB = 10
SWIGLU_LIMIT = 10.0
# The simulator is too slow for hundreds of rows: STRATA_TEST_ROWS=4 there. The first count also gets the bit-exact
# comparison of both projections and the injected fault. Only 512 rows fill a bucket and give one expert two of them.
ROW_COUNTS = tuple(int(n) for n in os.environ.get("STRATA_TEST_ROWS", "512,128,7").split(","))
PARITY_ROWS = ROW_COUNTS[0]

# Allowed drift from FP32 addition order in bh_moe_scatter_mm vs bh_moe_scatter.
MAX_REL_L2 = 1e-3
MAX_ROW_REL_L2 = 2e-3
MIN_PCC = 0.99999


def _u16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _make_glm_quarter_pack(seed: int = 17):
    """Build one chip's TP4_I quarter for GLM-5.3-Flash (mixed S2_K + S3_K, 288 experts)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    experts_gu = []
    experts_dn = []
    # 9/16 S3_K and 7/16 S2_K (~2.56 bpw, matching GLM-5.3-Flash MCKP_2.55).
    src_codecs = [CODEC_S3K if i < 9 else CODEC_S2K for i in range(E_SRC)]
    for codec in src_codecs:
        w_gu = torch.randn((2 * I_LOC, H), generator=gen, dtype=torch.float32) * 0.02
        q_gu, sc_gu = quantize_to_strata_codes(w_gu, codec, group_size=GROUP_G)
        experts_gu.append({"codec": codec, "q": q_gu, "scales": sc_gu.to(torch.bfloat16)})

        w_dn = torch.randn((H, I_LOC), generator=gen, dtype=torch.float32) * 0.02
        q_dn, sc_dn = quantize_to_strata_codes(w_dn, codec, group_size=GROUP_G)
        experts_dn.append({"codec": codec, "q": q_dn, "scales": sc_dn.to(torch.bfloat16)})

    packed = build_tp4i_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_LOC,
        chips=1,
        banks=BANKS,
        dn_cpb=DN_CPB,
        act_mode="swiglu",
        group_size=GROUP_G,
        replicate_to=E,
        workers=4,
    )
    return packed, [src_codecs[e % E_SRC] for e in range(E)]


def _make_inputs(T: int, codecs: list[int], seed: int):
    """Build padded BF16 activations, uint16 top-k expert IDs, and BF16 routing weights."""
    t_pad = ((T + TILE - 1) // TILE) * TILE
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((1, 1, t_pad, H), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    ids = torch.zeros((1, 1, t_pad, 32), dtype=torch.int16)
    w = torch.zeros((1, 1, t_pad, 32), dtype=torch.bfloat16)
    s3_ids = [e for e, c in enumerate(codecs) if c == CODEC_S3K]
    s2_ids = [e for e, c in enumerate(codecs) if c == CODEC_S2K]

    for r in range(t_pad):
        if r == 0:
            # Guarantee both codecs appear on token 0 for deterministic fault injection.
            chosen = [s3_ids[0], s3_ids[1], s2_ids[0], s2_ids[1], s3_ids[2], s2_ids[2], s3_ids[3], s2_ids[3]]
        elif T == 512 and r < 40:
            # Exercise multi-bucket experts (>32 rows per expert) alongside regular buckets.
            hot = [s3_ids[0], s2_ids[0], s3_ids[1], s2_ids[1]]
            rest = torch.randperm(E, generator=gen).tolist()
            chosen = hot + [e for e in rest if e not in hot][: K - len(hot)]
        else:
            chosen = torch.randperm(E, generator=gen)[:K].tolist()
        ids[0, 0, r, :K] = torch.tensor(chosen, dtype=torch.int16)
        raw_w = torch.rand((K,), generator=gen, dtype=torch.float32) + 0.1
        norm_w = (raw_w / raw_w.sum()) * 2.5
        w[0, 0, r, :K] = norm_w.to(torch.bfloat16)

    return t_pad, x.contiguous(), ids.contiguous(), w.contiguous()


def assert_parity(y_old: torch.Tensor, y_new: torch.Tensor, T: int, label: str) -> None:
    """Verify new matches old up to FP32 addition order on rows [0:T] and exact +0.0 on [T:]."""
    assert y_old.shape == y_new.shape, f"{label}: shape mismatch {y_old.shape} vs {y_new.shape}"
    assert torch.isfinite(y_old).all(), f"{label}: non-finite values in old output"
    assert torch.isfinite(y_new).all(), f"{label}: non-finite values in new output"

    t_pad = int(y_old.shape[-2])
    a = y_old.reshape(t_pad, H)[:T].float()
    b = y_new.reshape(t_pad, H)[:T].float()
    diff = b - a
    rel_l2 = float(diff.norm() / a.norm().clamp_min(1e-12))
    row_rel_l2 = float((diff.norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)).max())
    ac = a.reshape(-1) - a.mean()
    bc = b.reshape(-1) - b.mean()
    pcc = float((ac * bc).sum() / (ac.norm() * bc.norm()).clamp_min(1e-12))

    assert rel_l2 <= MAX_REL_L2, f"{label}: rel_l2={rel_l2:.6g} > {MAX_REL_L2}"
    assert row_rel_l2 <= MAX_ROW_REL_L2, f"{label}: max_row_rel_l2={row_rel_l2:.6g} > {MAX_ROW_REL_L2}"
    assert pcc >= MIN_PCC, f"{label}: pcc={pcc:.8f} < {MIN_PCC}"

    if T < t_pad:
        pad_old = _u16_bits(y_old.reshape(t_pad, H)[T:])
        pad_new = _u16_bits(y_new.reshape(t_pad, H)[T:])
        assert torch.equal(pad_old, torch.zeros_like(pad_old)), f"{label}: old padded rows non-zero"
        assert torch.equal(pad_new, torch.zeros_like(pad_new)), f"{label}: new padded rows non-zero"


def _run_device_suite() -> None:
    import ttnn
    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels import strata_moe_prefill as smp

    # A scatter or transform choice from outside would make both sides of the comparison run the same path.
    names = ("STRATA_FAST_MCKP_DEQUANT", "STRATA_SPLIT_PROMPT_FAST", "STRATA_MATMUL_SCATTER", "STRATA_TILE_FWHT")
    before = {name: os.environ.pop(name, None) for name in names}
    os.environ["STRATA_FAST_MCKP_DEQUANT"] = "1"
    os.environ["STRATA_SPLIT_PROMPT_FAST"] = "0"

    packed, codecs = _make_glm_quarter_pack(seed=17)
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=0)
    dev.enable_program_cache()
    allocate = ttnn.allocate_tensor_on_device

    def allocate_nan(shape, dtype, layout, device, memory_config):
        # A new tensor can land where the old path's right answer was. NaN there shows a tile that nobody writes.
        t = allocate(shape, dtype, layout, device, memory_config)
        if dtype == ttnn.bfloat16 and layout == ttnn.TILE_LAYOUT:
            nan = torch.full(tuple(shape), float("nan"), dtype=torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(nan, dtype=dtype, layout=layout), t)
        return t

    ttnn.allocate_tensor_on_device = allocate_nan
    try:
        P = upload_packed_layer(
            dev, packed, dn_cpb_override=DN_CPB, prefill=(K, (32, 128, 512)),
        )
        # Attach a TP4_I selector matching the four-chip GLM runner so launch() exercises fast unpack.
        selector = mckp_dispatch.ModeSelector("glm53", "tp4_i", 4, default=True)
        P["fast_mckp_selector"] = selector
        h128 = sm.fwht128_matrix(dev)

        def to_dev(tensor, dtype, layout):
            return ttnn.from_torch(
                tensor, dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        saved = None
        for idx, T in enumerate(ROW_COUNTS):
            t_pad, x_h, ids_h, w_h = _make_inputs(T, codecs, seed=100 + idx)
            x_d = to_dev(x_h, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            ids_d = to_dev(ids_h, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
            w_d = to_dev(w_h, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            try:
                os.environ["STRATA_SPLIT_PROMPT_FAST"] = "0"
                y_old_d = smp.moe_prefill_mckp_ep(
                    x_d, P, ids_d, w_d, T=T, k=K, h128=h128,
                    gu_exp_cpb=8, swiglu_limit=SWIGLU_LIMIT, act_mode="swiglu", reduce=False,
                )
                ttnn.synchronize_device(dev)
                y_old = ttnn.to_torch(y_old_d).to(torch.bfloat16).contiguous()
                ttnn.deallocate(y_old_d)
                if idx == 0:
                    assert selector.choices == {}, f"flag=0 unexpectedly prepared fast choices: {selector.choices}"

                os.environ["STRATA_SPLIT_PROMPT_FAST"] = "1"
                y_new_d = smp.moe_prefill_mckp_ep(
                    x_d, P, ids_d, w_d, T=T, k=K, h128=h128,
                    gu_exp_cpb=8, swiglu_limit=SWIGLU_LIMIT, act_mode="swiglu", reduce=False,
                )
                ttnn.synchronize_device(dev)
                y_new = ttnn.to_torch(y_new_d).to(torch.bfloat16).contiguous()
                ttnn.deallocate(y_new_d)

                assert_parity(y_old, y_new, T, f"T={T}")
                if T == PARITY_ROWS:
                    saved = (t_pad, x_h, ids_h, w_h, y_old)
            finally:
                ttnn.deallocate(x_d)
                ttnn.deallocate(ids_d)
                ttnn.deallocate(w_d)

        # Verify fast-unpack choices recorded for batched TP4_I gate_up (mode 3) and down (mode 1).
        gu_modes = [c.mode for k_key, c in selector.choices.items() if k_key[0] == "strata_bmgu_mckp"]
        dn_modes = [c.mode for k_key, c in selector.choices.items() if k_key[0] == "strata_bmdn_mckp_split"]
        assert gu_modes and all(m == mckp_dispatch.FAST_PAIRED for m in gu_modes), f"unexpected gate_up modes: {gu_modes}"
        assert dn_modes and all(m == mckp_dispatch.FAST_UNPACK for m in dn_modes), f"unexpected down modes: {dn_modes}"

        # Direct bit-exact parity of gate_up (h_bkt) and down (y_bkt) on PARITY_ROWS rows.
        assert saved is not None
        t_pad, x_h, ids_h, w_h, y_old_saved = saved
        x_d = to_dev(x_h, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        ids_d = to_dev(ids_h, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        w_d = to_dev(w_h, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        max_b = mckp_bucket_capacity(E, K, t_pad)
        hdr, desc, bw = smp.bucket_local_experts(ids_d, w_d, P, T=PARITY_ROWS, k=K, max_buckets=max_b, padded_rows=t_pad)
        try:
            n_b = int(ttnn.to_torch(hdr).reshape(-1)[0].item())
            os.environ["STRATA_SPLIT_PROMPT_FAST"] = "0"
            x_rot_old = smp._fwht128_batched_tile(x_d, h128, rows_pad=t_pad, dim=H, tile_view=False)
            h_old_d = smp._gate_up_mckp_batch(
                x_rot_old, P, hdr, desc, max_buckets=max_b, exp_cpb=8, swiglu_limit=SWIGLU_LIMIT, act_mode="swiglu",
            )
            ttnn.deallocate(x_rot_old)
            h_old = ttnn.to_torch(h_old_d).to(torch.bfloat16).reshape(max_b * TILE, I_LOC)[: n_b * TILE].contiguous()
            hr_old = smp._fwht128_batched_tile(
                h_old_d, h128, rows_pad=max_b * TILE, dim=I_LOC, tiled_output=True, deallocate_input=True, tile_view=False,
            )
            yb_old_d = smp._down_mckp_batch(hr_old, P, hdr, desc, max_buckets=max_b)
            ttnn.deallocate(hr_old)
            yb_old = ttnn.to_torch(yb_old_d).to(torch.bfloat16).reshape(max_b * TILE, H)[: n_b * TILE].contiguous()
            ttnn.deallocate(yb_old_d)

            os.environ["STRATA_SPLIT_PROMPT_FAST"] = "1"
            x_rot_new = smp._fwht128_batched_tile(x_d, h128, rows_pad=t_pad, dim=H, tile_view=True)
            h_new_d = smp._gate_up_mckp_batch(
                x_rot_new, P, hdr, desc, max_buckets=max_b, exp_cpb=8, swiglu_limit=SWIGLU_LIMIT, act_mode="swiglu",
            )
            ttnn.deallocate(x_rot_new)
            h_new = ttnn.to_torch(h_new_d).to(torch.bfloat16).reshape(max_b * TILE, I_LOC)[: n_b * TILE].contiguous()
            hr_new = smp._fwht128_batched_tile(
                h_new_d, h128, rows_pad=max_b * TILE, dim=I_LOC, tiled_output=True, deallocate_input=True, tile_view=True,
            )
            yb_new_d = smp._down_mckp_batch(hr_new, P, hdr, desc, max_buckets=max_b)
            # hydra has no selector unless STRATA_FAST_MCKP_DEQUANT=1, so its down kernel runs in mode 0.
            P_stock = {key: value for key, value in P.items() if key != "fast_mckp_selector"}
            yb0_d = smp._down_mckp_batch(hr_new, P_stock, hdr, desc, max_buckets=max_b)
            ttnn.deallocate(hr_new)
            yb0 = ttnn.to_torch(yb0_d).to(torch.bfloat16).reshape(max_b * TILE, H)[: n_b * TILE].contiguous()
            ttnn.deallocate(yb0_d)
            yb_new = ttnn.to_torch(yb_new_d).to(torch.bfloat16).reshape(max_b * TILE, H)[: n_b * TILE].contiguous()
            ttnn.deallocate(yb_new_d)

            assert torch.equal(_u16_bits(h_old), _u16_bits(h_new)), "gate_up h_bkt is not bit-exact"
            assert torch.equal(_u16_bits(yb_old), _u16_bits(yb_new)), "down y_bkt is not bit-exact"
            assert torch.equal(_u16_bits(yb_old), _u16_bits(yb0)), "down y_bkt without fast unpack is not bit-exact"

            # Injected fault: swap bank 0 dn_meta offsets of one active S3_K expert with another S3_K expert.
            e_fault = int(ids_h[0, 0, 0, 0].item())
            assert codecs[e_fault] == CODEC_S3K
            e_other = next(e for e in range(E) if codecs[e] == CODEC_S3K and (e % E_SRC) != (e_fault % E_SRC))
            dn_meta_bad = packed["dn_meta"][0].copy()
            dn_meta_u32 = dn_meta_bad.view(np.uint32).reshape(E, BANKS, 16)
            dn_meta_u32[e_fault, 0, 1:4] = dn_meta_u32[e_other, 0, 1:4]
            dn_meta_bad_d = ttnn.from_torch(
                torch.from_numpy(dn_meta_bad),
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            P_fault = dict(P, dn_meta=dn_meta_bad_d)
            try:
                os.environ["STRATA_SPLIT_PROMPT_FAST"] = "1"
                y_fault_d = smp.moe_prefill_mckp_ep(
                    x_d, P_fault, ids_d, w_d, T=PARITY_ROWS, k=K, h128=h128,
                    gu_exp_cpb=8, swiglu_limit=SWIGLU_LIMIT, act_mode="swiglu", reduce=False,
                )
                ttnn.synchronize_device(dev)
                y_fault = ttnn.to_torch(y_fault_d).to(torch.bfloat16).contiguous()
                ttnn.deallocate(y_fault_d)
            finally:
                ttnn.deallocate(dn_meta_bad_d)

            caught = False
            try:
                assert_parity(y_old_saved, y_fault, PARITY_ROWS, "injected_fault")
            except AssertionError:
                caught = True
            assert caught, "Injected 1-expert 1-bank dn_meta fault was NOT caught by assert_parity"
        finally:
            ttnn.deallocate(hdr)
            ttnn.deallocate(desc)
            ttnn.deallocate(bw)
            ttnn.deallocate(x_d)
            ttnn.deallocate(ids_d)
            ttnn.deallocate(w_d)
    finally:
        ttnn.allocate_tensor_on_device = allocate
        ttnn.close_device(dev)
        for name, value in before.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def test_split_prompt_fast_glm_quarter_device():
    pytest.importorskip("ttnn")
    _run_device_suite()


if __name__ == "__main__":
    _run_device_suite()
    print("test_split_prompt_fast_device.py: PASSED", flush=True)
    sys.exit(0)
