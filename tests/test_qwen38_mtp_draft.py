# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-chip device & unit tests for Step 7: Qwen3.8-Flash-Next MTP drafter (layer 48) and KV rollback.

Run on ttsim or a Blackhole device:
  pytest tree/tests/test_qwen38_mtp_draft.py
  python tree/tests/test_qwen38_mtp_draft.py [--case small|qwen38-tp4]

Checks:
1. Off-by-default switch guard: STRATA_Q38_MTP_DRAFT=0 blocks all MTP drafter and KV rollback entry points.
2. Pack store routing and dense tensor name validation.
3. Bit-for-bit parity of R = 2 and R = 3 speculative draft + KV rollback cycles against the clean
   1-row path (random and extreme inputs, crossing KV block boundaries) on both small shape and the
   real Qwen3.8 per-chip TP4 shape (H=2560, 6Q/1KV, head_dim=256).
4. Both bfloat8_b and bfloat16 branches of bh_kv_rollback.cpp verified bit-for-bit.
5. Single-trace replay with changing inputs (hidden, token, position, and kv_ctrl rollback ranges)
   and device-to-device token chaining via bh_mtp_token_id.cpp (skipped under TT_METAL_SLOW_DISPATCH_MODE).
6. Injected fault (skipping KV rollback on a rejected draft) MUST be caught by the bit-exact comparator.
"""

from __future__ import annotations

import importlib.util
import types
import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_TREE_ROOT = Path(__file__).resolve().parents[1]
if str(_TREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_TREE_ROOT))

from tt_strata.runners import paths as _paths

TILE = 32

# (H, heads_loc, kv_heads_loc, head_dim, block_size, blocks, vocab)
CASES = {
    "small": (128, 4, 1, 64, 32, 4, 256),
    # Real Qwen3.8-Flash-Next per-chip TP4 width/attention geometry (H=2560, 6Q/1KV, d=256 est.).
    "qwen38-tp4": (2560, 6, 1, 256, 64, 4, 512),
}


def _import_tt():
    import ttnn

    _paths.ensure_kernels_on_path("attention")
    import prep as attn_prep
    import prep_kv
    from tt_strata.kernels import kv_rollback as kvr
    from tt_strata.runners import bh_tp4_ops as tp4

    return ttnn, prep_kv, attn_prep, kvr, tp4


def _words(ttnn, t) -> torch.Tensor:
    h = ttnn.to_torch(t).contiguous()
    if h.dtype == torch.bfloat16:
        return h.view(torch.int16)
    if h.dtype == torch.int32:
        return h
    return h.float().view(torch.int32)


def _assert_bit_equal(what: str, ref_w: torch.Tensor, got_w: torch.Tensor) -> None:
    if ref_w.shape != got_w.shape:
        raise AssertionError(f"{what}: shape mismatch ref={tuple(ref_w.shape)} got={tuple(got_w.shape)}")
    diff = int((ref_w != got_w).sum().item())
    if diff != 0:
        first = int((ref_w != got_w).flatten().nonzero()[0].item())
        raise AssertionError(f"{what}: {diff} of {ref_w.numel()} words differ (first flat idx {first})")


def _to_tile(ttnn, t: torch.Tensor, dtype, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _to_rm(ttnn, t: torch.Tensor, dtype, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _make_rope_tables(max_seq: int, head_dim: int):
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq, dtype=torch.float32)[:, None]
    ang = pos * inv[None, :]
    cos = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1).to(torch.bfloat16)
    sin = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1).to(torch.bfloat16)
    return cos, sin


def _make_step_tensors(H: int, seed: int, *, extreme: bool = False):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(1, 1, 1, H, generator=g).to(torch.bfloat16)
    if extreme:
        # Large finite values + sign flips + zeros to expose any un-scrubbed rejected KV row.
        scale = torch.where(torch.rand(1, 1, 1, H, generator=g) > 0.5, 4096.0, -4096.0)
        mask = (torch.arange(H) % 7 == 0).reshape(1, 1, 1, H)
        h = torch.where(mask, torch.zeros_like(h), (h.float() * 0.25 + scale).to(torch.bfloat16))
    return h


def _build_draft_step_weights(ttnn, tp4, device, H: int, heads: int, kv_heads: int, D: int, vocab: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    qkv_out = (2 * heads + 2 * kv_heads) * D
    emb_w = (torch.randn(vocab, H, generator=g) * 0.1).to(torch.bfloat16)
    w_qkv = (torch.randn(qkv_out, H, generator=g) * (H ** -0.5)).to(torch.bfloat16)
    w_o = (torch.randn(H, heads * D, generator=g) * ((heads * D) ** -0.5)).to(torch.bfloat16)
    w_head = (torch.randn(vocab, H, generator=g) * (H ** -0.5)).to(torch.bfloat16)
    qw = (1.0 + 0.1 * torch.randn(1, 1, 1, D, generator=g)).to(torch.bfloat16)
    kw = (1.0 + 0.1 * torch.randn(1, 1, 1, D, generator=g)).to(torch.bfloat16)

    emb_dev = _to_rm(ttnn, emb_w, ttnn.bfloat16, device)
    wqkv_fl = tp4._pack_fl_ranks(device, [w_qkv], "bfp8", 1, replicated=True, sharded_col=False, force=True)
    wo_fl = tp4._pack_fl_ranks(device, [w_o], "bfp8", 1, replicated=True, sharded_col=False, force=True)
    lm_fl = tp4._pack_fl_ranks(device, [w_head], "bfp8", 1, replicated=True, sharded_col=False, force=True)
    qw_dev = _to_tile(ttnn, qw, ttnn.bfloat16, device)
    kw_dev = _to_tile(ttnn, kw, ttnn.bfloat16, device)
    return emb_dev, wqkv_fl, wo_fl, lm_fl, qw_dev, kw_dev


def _run_one_draft_body(
    ttnn, prep_kv, attn_prep, kvr, tp4,
    *,
    hidden_dev,
    tok_ids_dev,
    cos_dev,
    sin_dev,
    pos_dev,
    kv_ctrl_dev,
    page_table_dev,
    cache_k,
    cache_v,
    emb_dev,
    wqkv_fl,
    wo_fl,
    lm_fl,
    qw_dev,
    kw_dev,
    H: int,
    heads: int,
    kv_heads: int,
    D: int,
    sdpa_cfg,
    ck_hifi4,
    run_rollback: bool,
):
    """Single-step on-device MTP attention + full-head draft body (pure TT-NN + tensix-kernels)."""
    if run_rollback:
        kvr.kv_rollback(cache_k, cache_v, kv_ctrl_dev, page_table_dev)

    e = ttnn.embedding(tok_ids_dev, emb_dev, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    e4 = ttnn.reshape(e, (1, 1, int(e.shape[-2]), int(e.shape[-1])))
    emb_row = ttnn.slice(e4, [0, 0, 0, 0], [1, 1, 1, H])
    ttnn.deallocate(e4)
    joined = ttnn.add(hidden_dev, emb_row)
    ttnn.deallocate(emb_row)

    raw = tp4.local_linear(joined, wqkv_fl, "hifi2", ttnn.L1_MEMORY_CONFIG)
    q_dram, gate_l1 = prep_kv.attn_prep_kv(
        raw, qw_dev, kw_dev, cos_dev, sin_dev,
        cache_k, cache_v, pos_dev, page_table_dev,
        kv_src=None, eps=1e-6, heads=heads, kv_heads=kv_heads,
        head_dim=D, rotary_dim=D, q_then_gate=True, batch4=True,
    )
    ttnn.deallocate(raw)

    blocks, _, bs, _ = (int(v) for v in cache_k.shape)
    k_flat = ttnn.reshape(cache_k, (1, kv_heads, blocks * bs, D))
    v_flat = ttnn.reshape(cache_v, (1, kv_heads, blocks * bs, D))
    ctx = ttnn.transformer.scaled_dot_product_attention_decode(
        q_dram,
        k_flat,
        v_flat,
        is_causal=True,
        cur_pos_tensor=pos_dev,
        scale=1.0 / math.sqrt(D),
        program_config=sdpa_cfg,
        compute_kernel_config=ck_hifi4,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.deallocate(q_dram)
    y_attn = attn_prep.gated_join(
        ctx, gate_l1, heads=heads, head_dim=D, gate_mode="vector", memory_config=ttnn.L1_MEMORY_CONFIG
    )
    ttnn.deallocate(ctx)
    ttnn.deallocate(gate_l1)
    y_proj = tp4.local_linear(y_attn, wo_fl, "hifi2", ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(y_attn)
    h_next = ttnn.add(joined, y_proj)
    ttnn.deallocate(joined)
    ttnn.deallocate(y_proj)

    tok_dev, _ = tp4.lm_head_fast_top1(h_next, lm_fl, 1, "hifi2")
    return tok_dev, h_next


def run_mtp_draft_vs_one_row(
    device,
    *,
    case_name: str,
    R: int,
    accept_schedule: list[int],
    seed: int = 100,
    extreme: bool = False,
    inject_fault: str | None = None,
) -> None:
    """Compare R-row (R=2,3) speculative draft + KV rollback cycles bit-for-bit against clean 1-row path."""
    ttnn, prep_kv, attn_prep, kvr, tp4 = _import_tt()
    H, heads, kv_heads, D, bs, blocks, vocab = CASES[case_name]
    max_seq = bs * blocks
    # Start 2 positions before the first block boundary so every run crosses block 0 -> block 1.
    start_pos = bs - 2

    cos_tab, sin_tab = _make_rope_tables(max_seq, D)
    emb_dev, wqkv_fl, wo_fl, lm_fl, qw_dev, kw_dev = _build_draft_step_weights(
        ttnn, tp4, device, H, heads, kv_heads, D, vocab, seed=seed
    )

    # Seed identical prefix [0..start_pos-1] in both speculative and clean reference paged KV caches.
    g_kv = torch.Generator().manual_seed(seed + 11)
    init_k = torch.zeros(blocks, kv_heads, bs, D, dtype=torch.bfloat16)
    init_v = torch.zeros(blocks, kv_heads, bs, D, dtype=torch.bfloat16)
    init_k[0, :, :start_pos, :] = (torch.randn(kv_heads, start_pos, D, generator=g_kv) * 0.25).to(torch.bfloat16)
    init_v[0, :, :start_pos, :] = (torch.randn(kv_heads, start_pos, D, generator=g_kv) * 0.25).to(torch.bfloat16)

    spec_k = _to_tile(ttnn, init_k, ttnn.bfloat8_b, device)
    spec_v = _to_tile(ttnn, init_v, ttnn.bfloat8_b, device)
    ref_k = _to_tile(ttnn, init_k, ttnn.bfloat8_b, device)
    ref_v = _to_tile(ttnn, init_v, ttnn.bfloat8_b, device)
    pt_dev = _to_rm(ttnn, torch.arange(blocks, dtype=torch.int32).reshape(1, blocks), ttnn.int32, device)
    kv_ctrl = kvr.make_kv_ctrl(device, 0, 0, chips=1)

    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=min(bs, 64),
        exp_approx_mode=False,
    )
    ck_hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    cur_pos = start_pos
    pending_scrub = (0, 0)
    try:
        for step, acc in enumerate(accept_schedule):
            assert 1 <= acc <= R
            n_drafts = R - 1
            n_draft_acc = acc - 1
            assert cur_pos + n_drafts < max_seq

            # Backbone accepted hidden + token for this verify cycle.
            h_base_h = _make_step_tensors(H, seed + 1000 + step * 31, extreme=False)
            tok0 = (seed + step * 13 + 1) % vocab
            h_spec = _to_tile(ttnn, h_base_h, ttnn.bfloat16, device)
            tok_ids_0 = torch.zeros((1, TILE), dtype=torch.int32)
            tok_ids_0[0, 0] = tok0
            tok_ids_dev = _to_rm(ttnn, tok_ids_0, ttnn.uint32, device)

            spec_toks = []
            spec_h_words = []
            written_end = cur_pos
            try:
                for d_idx in range(n_drafts):
                    p = cur_pos + d_idx
                    # Inject extreme hidden inputs on drafts that will be rejected when extreme=True.
                    if extreme and d_idx >= n_draft_acc:
                        ttnn.deallocate(h_spec)
                        h_spec = _to_tile(ttnn, _make_step_tensors(H, seed + 5000 + step * 17 + d_idx, extreme=True), ttnn.bfloat16, device)

                    s_start, s_end = pending_scrub
                    pending_scrub = (0, 0)
                    kvr.write_kv_ctrl(kv_ctrl, s_start, s_end, chips=1)
                    cos_d = _to_tile(ttnn, cos_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                    sin_d = _to_tile(ttnn, sin_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                    pos_d = _to_rm(ttnn, torch.tensor([p], dtype=torch.int32), ttnn.int32, device)

                    tok_dev, h_next = _run_one_draft_body(
                        ttnn, prep_kv, attn_prep, kvr, tp4,
                        hidden_dev=h_spec, tok_ids_dev=tok_ids_dev,
                        cos_dev=cos_d, sin_dev=sin_d, pos_dev=pos_d,
                        kv_ctrl_dev=kv_ctrl, page_table_dev=pt_dev,
                        cache_k=spec_k, cache_v=spec_v,
                        emb_dev=emb_dev, wqkv_fl=wqkv_fl, wo_fl=wo_fl, lm_fl=lm_fl,
                        qw_dev=qw_dev, kw_dev=kw_dev,
                        H=H, heads=heads, kv_heads=kv_heads, D=D,
                        sdpa_cfg=sdpa_cfg, ck_hifi4=ck_hifi4, run_rollback=True,
                    )
                    ttnn.deallocate(cos_d)
                    ttnn.deallocate(sin_d)
                    ttnn.deallocate(pos_d)
                    written_end = p + 1

                    picked = tp4.read_picked_token(tok_dev, 1)
                    spec_toks.append(picked)
                    spec_h_words.append(_words(ttnn, h_next)[:, :, :1, :H])

                    # Chain d1 -> d2 directly on device via bh_mtp_token_id.cpp (no host token write).
                    if d_idx + 1 < n_drafts:
                        next_tok_ids = kvr.extract_token_id_32(tok_dev)
                        ttnn.deallocate(tok_ids_dev)
                        tok_ids_dev = next_tok_ids
                        ttnn.deallocate(h_spec)
                        h_spec = h_next
                    else:
                        ttnn.deallocate(h_next)
                    ttnn.deallocate(tok_dev)
            finally:
                ttnn.deallocate(h_spec)
                ttnn.deallocate(tok_ids_dev)

            # Reference clean 1-row path: ONLY executes the n_draft_acc accepted draft rows.
            ref_toks = []
            ref_h_words = []
            if n_draft_acc > 0:
                h_ref = _to_tile(ttnn, h_base_h, ttnn.bfloat16, device)
                r_ids_0 = torch.zeros((1, TILE), dtype=torch.int32)
                r_ids_0[0, 0] = tok0
                r_tok_ids = _to_rm(ttnn, r_ids_0, ttnn.uint32, device)
                try:
                    for d_idx in range(n_draft_acc):
                        p = cur_pos + d_idx
                        cos_d = _to_tile(ttnn, cos_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                        sin_d = _to_tile(ttnn, sin_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                        pos_d = _to_rm(ttnn, torch.tensor([p], dtype=torch.int32), ttnn.int32, device)

                        tok_dev, h_next = _run_one_draft_body(
                            ttnn, prep_kv, attn_prep, kvr, tp4,
                            hidden_dev=h_ref, tok_ids_dev=r_tok_ids,
                            cos_dev=cos_d, sin_dev=sin_d, pos_dev=pos_d,
                            kv_ctrl_dev=kv_ctrl, page_table_dev=pt_dev,
                            cache_k=ref_k, cache_v=ref_v,
                            emb_dev=emb_dev, wqkv_fl=wqkv_fl, wo_fl=wo_fl, lm_fl=lm_fl,
                            qw_dev=qw_dev, kw_dev=kw_dev,
                            H=H, heads=heads, kv_heads=kv_heads, D=D,
                            sdpa_cfg=sdpa_cfg, ck_hifi4=ck_hifi4, run_rollback=False,
                        )
                        ttnn.deallocate(cos_d)
                        ttnn.deallocate(sin_d)
                        ttnn.deallocate(pos_d)
                        ref_toks.append(tp4.read_picked_token(tok_dev, 1))
                        ref_h_words.append(_words(ttnn, h_next)[:, :, :1, :H])

                        if d_idx + 1 < n_draft_acc:
                            next_tok_ids = kvr.extract_token_id_32(tok_dev)
                            ttnn.deallocate(r_tok_ids)
                            r_tok_ids = next_tok_ids
                            ttnn.deallocate(h_ref)
                            h_ref = h_next
                        else:
                            ttnn.deallocate(h_next)
                        ttnn.deallocate(tok_dev)
                finally:
                    ttnn.deallocate(h_ref)
                    ttnn.deallocate(r_tok_ids)

            # Bit-for-bit parity on every accepted draft token and hidden state.
            for d_idx in range(n_draft_acc):
                assert spec_toks[d_idx] == ref_toks[d_idx], (
                    f"R={R} step {step} draft {d_idx}: token mismatch ref={ref_toks[d_idx]} got={spec_toks[d_idx]}"
                )
                _assert_bit_equal(f"R={R} step {step} draft {d_idx} hidden", ref_h_words[d_idx], spec_h_words[d_idx])

            # Rollback rejected draft KV rows [new_pos, written_end).
            new_pos = cur_pos + n_draft_acc
            if new_pos < written_end:
                if inject_fault == "skip_kv_rollback" and step in (2, len(accept_schedule) - 1):
                    pending_scrub = (0, 0)  # Fault: fail to scrub rejected KV rows.
                else:
                    pending_scrub = (new_pos, written_end)
            cur_pos = new_pos

        # Flush any final pending scrub and verify the ENTIRE KV cache is bit-identical to 1-row clean ref.
        if pending_scrub[0] < pending_scrub[1]:
            kvr.write_kv_ctrl(kv_ctrl, pending_scrub[0], pending_scrub[1], chips=1)
            kvr.kv_rollback(spec_k, spec_v, kv_ctrl, pt_dev)
        _assert_bit_equal(f"R={R} final cache_k", _words(ttnn, ref_k), _words(ttnn, spec_k))
        _assert_bit_equal(f"R={R} final cache_v", _words(ttnn, ref_v), _words(ttnn, spec_v))
    finally:
        for t in (spec_k, spec_v, ref_k, ref_v, pt_dev, kv_ctrl, emb_dev, qw_dev, kw_dev):
            ttnn.deallocate(t)
        for fl in (wqkv_fl, wo_fl, lm_fl):
            ttnn.deallocate(fl.packed["w"])


def run_single_trace_replay(device, *, case_name: str, R: int, accept_schedule: list[int], seed: int = 300) -> None:
    """Capture ONE draft+rollback trace and replay across changing hidden, token, position, and kv_ctrl."""
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        return
    ttnn, prep_kv, attn_prep, kvr, tp4 = _import_tt()
    H, heads, kv_heads, D, bs, blocks, vocab = CASES[case_name]
    max_seq = bs * blocks
    start_pos = bs - 2

    cos_tab, sin_tab = _make_rope_tables(max_seq, D)
    emb_dev, wqkv_fl, wo_fl, lm_fl, qw_dev, kw_dev = _build_draft_step_weights(
        ttnn, tp4, device, H, heads, kv_heads, D, vocab, seed=seed
    )

    g_kv = torch.Generator().manual_seed(seed + 19)
    init_k = torch.zeros(blocks, kv_heads, bs, D, dtype=torch.bfloat16)
    init_v = torch.zeros(blocks, kv_heads, bs, D, dtype=torch.bfloat16)
    init_k[0, :, :start_pos, :] = (torch.randn(kv_heads, start_pos, D, generator=g_kv) * 0.25).to(torch.bfloat16)
    init_v[0, :, :start_pos, :] = (torch.randn(kv_heads, start_pos, D, generator=g_kv) * 0.25).to(torch.bfloat16)

    pt_dev = _to_rm(ttnn, torch.arange(blocks, dtype=torch.int32).reshape(1, blocks), ttnn.int32, device)
    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=min(bs, 64),
        exp_approx_mode=False,
    )
    ck_hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    # Precompute clean eager 1-row reference.
    ref_k = _to_tile(ttnn, init_k, ttnn.bfloat8_b, device)
    ref_v = _to_tile(ttnn, init_v, ttnn.bfloat8_b, device)
    dummy_ctrl = kvr.make_kv_ctrl(device, 0, 0, chips=1)
    ref_accepted_toks = []
    ref_accepted_h = []
    steps_host = [
        (_make_step_tensors(H, seed + 2000 + s * 29, extreme=False), (seed + s * 7 + 3) % vocab)
        for s in range(len(accept_schedule))
    ]
    ref_pos = start_pos
    for (h_h, tok0), acc in zip(steps_host, accept_schedule):
        n_acc = acc - 1
        if n_acc > 0:
            h_d = _to_tile(ttnn, h_h, ttnn.bfloat16, device)
            t0 = torch.zeros((1, TILE), dtype=torch.int32); t0[0, 0] = tok0
            ids_d = _to_rm(ttnn, t0, ttnn.uint32, device)
            for d_idx in range(n_acc):
                p = ref_pos + d_idx
                c_d = _to_tile(ttnn, cos_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                s_d = _to_tile(ttnn, sin_tab[p].reshape(1, 1, 1, D), ttnn.bfloat16, device)
                p_d = _to_rm(ttnn, torch.tensor([p], dtype=torch.int32), ttnn.int32, device)
                tok_d, h_n = _run_one_draft_body(
                    ttnn, prep_kv, attn_prep, kvr, tp4,
                    hidden_dev=h_d, tok_ids_dev=ids_d, cos_dev=c_d, sin_dev=s_d, pos_dev=p_d,
                    kv_ctrl_dev=dummy_ctrl, page_table_dev=pt_dev, cache_k=ref_k, cache_v=ref_v,
                    emb_dev=emb_dev, wqkv_fl=wqkv_fl, wo_fl=wo_fl, lm_fl=lm_fl,
                    qw_dev=qw_dev, kw_dev=kw_dev, H=H, heads=heads, kv_heads=kv_heads, D=D,
                    sdpa_cfg=sdpa_cfg, ck_hifi4=ck_hifi4, run_rollback=False,
                )
                ttnn.deallocate(c_d); ttnn.deallocate(s_d); ttnn.deallocate(p_d)
                ref_accepted_toks.append(tp4.read_picked_token(tok_d, 1))
                ref_accepted_h.append(_words(ttnn, h_n)[:, :, :1, :H])
                if d_idx + 1 < n_acc:
                    nxt_ids = kvr.extract_token_id_32(tok_d)
                    ttnn.deallocate(ids_d); ids_d = nxt_ids
                    ttnn.deallocate(h_d); h_d = h_n
                else:
                    ttnn.deallocate(h_n)
                ttnn.deallocate(tok_d)
            ttnn.deallocate(h_d); ttnn.deallocate(ids_d)
        ref_pos += n_acc
    ref_k_w = _words(ttnn, ref_k)
    ref_v_w = _words(ttnn, ref_v)
    ttnn.deallocate(ref_k); ttnn.deallocate(ref_v); ttnn.deallocate(dummy_ctrl)

    # Fixed trace buffers for speculative path.
    spec_k = _to_tile(ttnn, init_k, ttnn.bfloat8_b, device)
    spec_v = _to_tile(ttnn, init_v, ttnn.bfloat8_b, device)
    h_buf = _to_tile(ttnn, steps_host[0][0], ttnn.bfloat16, device)
    tok_buf = _to_rm(ttnn, torch.zeros((1, TILE), dtype=torch.int32), ttnn.uint32, device)
    cos_buf = _to_tile(ttnn, cos_tab[start_pos].reshape(1, 1, 1, D), ttnn.bfloat16, device)
    sin_buf = _to_tile(ttnn, sin_tab[start_pos].reshape(1, 1, 1, D), ttnn.bfloat16, device)
    pos_buf = _to_rm(ttnn, torch.tensor([start_pos], dtype=torch.int32), ttnn.int32, device)
    kv_ctrl = kvr.make_kv_ctrl(device, 0, 0, chips=1)

    # Warm compile once, then reset caches to initial state before trace capture.
    tok_w, h_w = _run_one_draft_body(
        ttnn, prep_kv, attn_prep, kvr, tp4,
        hidden_dev=h_buf, tok_ids_dev=tok_buf, cos_dev=cos_buf, sin_dev=sin_buf, pos_dev=pos_buf,
        kv_ctrl_dev=kv_ctrl, page_table_dev=pt_dev, cache_k=spec_k, cache_v=spec_v,
        emb_dev=emb_dev, wqkv_fl=wqkv_fl, wo_fl=wo_fl, lm_fl=lm_fl,
        qw_dev=qw_dev, kw_dev=kw_dev, H=H, heads=heads, kv_heads=kv_heads, D=D,
        sdpa_cfg=sdpa_cfg, ck_hifi4=ck_hifi4, run_rollback=True,
    )
    ttnn.deallocate(tok_w); ttnn.deallocate(h_w)
    k0_tmp = _to_tile(ttnn, init_k, ttnn.bfloat8_b, device)
    v0_tmp = _to_tile(ttnn, init_v, ttnn.bfloat8_b, device)
    ttnn.copy(k0_tmp, spec_k); ttnn.copy(v0_tmp, spec_v)
    ttnn.deallocate(k0_tmp); ttnn.deallocate(v0_tmp)

    trace_out = None
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            trace_out = _run_one_draft_body(
                ttnn, prep_kv, attn_prep, kvr, tp4,
                hidden_dev=h_buf, tok_ids_dev=tok_buf, cos_dev=cos_buf, sin_dev=sin_buf, pos_dev=pos_buf,
                kv_ctrl_dev=kv_ctrl, page_table_dev=pt_dev, cache_k=spec_k, cache_v=spec_v,
                emb_dev=emb_dev, wqkv_fl=wqkv_fl, wo_fl=wo_fl, lm_fl=lm_fl,
                qw_dev=qw_dev, kw_dev=kw_dev, H=H, heads=heads, kv_heads=kv_heads, D=D,
                sdpa_cfg=sdpa_cfg, ck_hifi4=ck_hifi4, run_rollback=True,
            )
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)

        tok_out, h_out = trace_out
        cur_pos = start_pos
        pending_scrub = (0, 0)
        ref_cursor = 0
        for step, ((h_h, tok0), acc) in enumerate(zip(steps_host, accept_schedule)):
            n_drafts = R - 1
            n_acc = acc - 1
            written_end = cur_pos
            for d_idx in range(n_drafts):
                p = cur_pos + d_idx
                if d_idx == 0:
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(h_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                        h_buf,
                    )
                    t_host = torch.zeros((1, TILE), dtype=torch.int32); t_host[0, 0] = tok0
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(t_host.contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                        tok_buf,
                    )
                else:
                    # Feed previous trace output directly into next trace replay on device.
                    ttnn.copy(h_out, h_buf)
                    kvr.extract_token_id_32(tok_out, out=tok_buf)

                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(cos_tab[p].reshape(1, 1, 1, D).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    cos_buf,
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sin_tab[p].reshape(1, 1, 1, D).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                    sin_buf,
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                    pos_buf,
                )
                s0, s1 = pending_scrub
                pending_scrub = (0, 0)
                kvr.write_kv_ctrl(kv_ctrl, s0, s1, chips=1)
                ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                written_end = p + 1

                if d_idx < n_acc:
                    got_tok = tp4.read_picked_token(tok_out, 1)
                    assert got_tok == ref_accepted_toks[ref_cursor], (
                        f"trace step {step} d={d_idx}: token ref={ref_accepted_toks[ref_cursor]} got={got_tok}"
                    )
                    _assert_bit_equal(
                        f"trace step {step} d={d_idx} hidden",
                        ref_accepted_h[ref_cursor],
                        _words(ttnn, h_out)[:, :, :1, :H],
                    )
                    ref_cursor += 1

            new_pos = cur_pos + n_acc
            if new_pos < written_end:
                pending_scrub = (new_pos, written_end)
            cur_pos = new_pos

        if pending_scrub[0] < pending_scrub[1]:
            kvr.write_kv_ctrl(kv_ctrl, pending_scrub[0], pending_scrub[1], chips=1)
            kvr.kv_rollback(spec_k, spec_v, kv_ctrl, pt_dev)
        _assert_bit_equal("trace final cache_k", ref_k_w, _words(ttnn, spec_k))
        _assert_bit_equal("trace final cache_v", ref_v_w, _words(ttnn, spec_v))
    finally:
        ttnn.release_trace(device, tid)
        if trace_out is not None:
            for t in trace_out:
                ttnn.deallocate(t)
        for t in (spec_k, spec_v, h_buf, tok_buf, cos_buf, sin_buf, pos_buf, kv_ctrl, pt_dev, emb_dev, qw_dev, kw_dev):
            ttnn.deallocate(t)
        for fl in (wqkv_fl, wo_fl, lm_fl):
            ttnn.deallocate(fl.packed["w"])


@pytest.fixture(autouse=True)
def _ttnn_stand_in(monkeypatch):
    """The host tests only import modules that need TT-NN's name; without the package an empty module is enough."""
    if importlib.util.find_spec("ttnn") is None:
        monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
        yield
        for name in ("tt_strata.kernels.kv_rollback", "tt_strata.runners.qwen38_mtp"):
            sys.modules.pop(name, None)
    else:
        yield


def test_switch_off_by_default(monkeypatch):
    """With STRATA_Q38_MTP_DRAFT off (default), all MTP drafter & KV rollback entry points refuse."""
    monkeypatch.delenv("STRATA_Q38_MTP_DRAFT", raising=False)
    from tt_strata.kernels import kv_rollback as kvr
    from tt_strata.runners import qwen38_mtp
    from tt_strata.runners.qwen38_runner import Qwen38StageHost

    stage = object.__new__(Qwen38StageHost)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        stage.init_mtp_drafter()
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        stage.draft(None, 0, 0)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        stage.rollback_mtp(0)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        qwen38_mtp.Qwen38MTPDrafter(stage)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        qwen38_mtp.MtpStoreView(None)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        kvr.kv_rollback(None, None, None, None)
    with pytest.raises(RuntimeError, match="STRATA_Q38_MTP_DRAFT"):
        kvr.extract_token_id_32(None)


def test_mtp_store_view_and_wiring(tmp_path, monkeypatch):
    """MtpStoreView routes mtp.* -> dense/mtp.safetensors and layer 0 -> experts/layer_48.bfp4.bin."""
    from safetensors.torch import save_file
    from tt_strata.runners.qwen38_mtp import MTP_DENSE_NAMES, MTP_LAYER, MtpStoreView
    from tt_strata.runners.qwen38_runner import Qwen38Store

    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    (tmp_path / "dense").mkdir()
    (tmp_path / "experts").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 2560}}))
    w_mtp = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    w_glob = torch.ones((4, 4), dtype=torch.float32)
    save_file({name: w_mtp.clone() for name in MTP_DENSE_NAMES}, str(tmp_path / "dense/mtp.safetensors"))
    save_file({"lm_head.weight": w_glob}, str(tmp_path / "dense/global.safetensors"))
    (tmp_path / f"experts/layer_{MTP_LAYER:02d}.bfp4.bin").write_bytes(b"\x00" * 64)

    store = Qwen38Store(tmp_path)
    view = MtpStoreView(store)
    assert view.prefix == "mtp."
    assert torch.equal(view.get("mtp.layers.0.self_attn.q_proj.weight"), w_mtp)
    assert torch.equal(view.get("mtp.fc_embedding.weight"), w_mtp)
    assert torch.equal(view.get("lm_head.weight"), w_glob)
    assert view.expert_path(0) == tmp_path / "experts/layer_48.bfp4.bin"
    assert view.expert_path(48) == tmp_path / "experts/layer_48.bfp4.bin"


def test_mtp_dense_names_with_fake_stores(tmp_path, monkeypatch):
    from tt_strata.runners import qwen38_mtp as mtp

    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    (tmp_path / "dense").mkdir()
    (tmp_path / "dense/mtp.safetensors").touch()
    store = SimpleNamespace(
        root=tmp_path, cfg_raw={}, text_config={}, embed_name="", head_name="",
        head_format="bf16", formats={},
    )
    names = set(mtp.MTP_DENSE_NAMES)
    keys = names | {"mtp.layers.0.mlp.experts.0.weight"}
    monkeypatch.setattr(mtp, "WeightsFile", lambda _path: SimpleNamespace(keys=lambda: keys))
    mtp.MtpStoreView(store)
    missing = mtp.MTP_DENSE_NAMES[0]
    keys.remove(missing)
    with pytest.raises(ValueError, match="missing=.*mtp.fc_embedding.weight"):
        mtp.MtpStoreView(store)
    keys.add(missing)
    keys.add("mtp.unexpected.weight")
    with pytest.raises(ValueError, match="unexpected=.*mtp.unexpected.weight"):
        mtp.MtpStoreView(store)


def test_mtp_prompt_pairs_each_row_with_the_next_token(monkeypatch):
    """Host check of the piece bookkeeping: pairs, positions, the row kept for the first draft, and no expert layer."""
    from tt_strata.runners import qwen38_mtp as mtp

    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    ttnn = sys.modules["ttnn"] if "ttnn" in sys.modules else pytest.importorskip("ttnn")
    for name, value in {
        "deallocate": lambda *_: None, "clone": lambda x: x, "ROW_MAJOR_LAYOUT": "rm", "TILE_LAYOUT": "tile",
        "concat": lambda xs, dim: ("hyper", tuple(xs)), "to_layout": lambda x, _layout: x,
    }.items():
        monkeypatch.setattr(ttnn, name, value, raising=False)
    monkeypatch.setattr(mtp, "prefill_rope", lambda _rope, start, rows: (("cos", start, rows), "sin"))
    monkeypatch.setattr(mtp, "one_row", lambda x, row, layout: (x.name, row))
    calls = []
    drafter = object.__new__(mtp.Qwen38MTPDrafter)
    drafter._pending_scrub, drafter._written_end, drafter._committed_pos = (3, 9), 700, 650  # an earlier request
    drafter.last_hidden, drafter._own_last_hidden = None, False
    drafter.stage = SimpleNamespace(
        rope=None, _make_ids_tensor=lambda ids, device: list(ids), _embed_from_ids=lambda ids, rows: (ids, rows),
    )
    drafter._join_prompt = lambda streams, emb: calls.append(("join", emb)) or streams
    drafter.layer = SimpleNamespace(attn_hc=SimpleNamespace(prefill=lambda x: ("mixed", ("i0",))))  # .mlp would raise
    drafter.attn = SimpleNamespace(
        prefill=lambda h, cos, sin, n, pos_start=0: calls.append(("attn", cos, n, pos_start)) or "out")

    prompt = list(range(100, 100 + 70))
    streams = [SimpleNamespace(name=f"s{i}", shape=(1, 1, 64, 8)) for i in range(4)]
    drafter.prefill(streams, prompt[1:65], 0, last=False)
    drafter.prefill(streams, prompt[65:], 64, last=True)
    assert calls[0] == ("join", (prompt[1:65], 64))
    assert calls[1] == ("attn", ("cos", 0, 64), 64, 0)
    assert calls[2] == ("join", (prompt[65:] + [0] * 59, 64))
    assert calls[3] == ("attn", ("cos", 64, 64), 5, 64)
    assert drafter.last_hidden == ("hyper", tuple((f"s{i}", 5) for i in range(4)))  # row 69, the prompt's last
    assert drafter._written_end == 69 and drafter._pending_scrub == (0, 0)
    with pytest.raises(ValueError, match="rows are written"):
        drafter.prefill(streams, prompt[1:9], 128, last=False)
    with pytest.raises(ValueError, match="65 rows"):
        drafter.prefill(streams, prompt[:64], 0, last=True)

    calls.clear()  # a prompt of one token has nothing to write yet
    drafter.prefill(streams, [], 0, last=True)
    assert not calls and drafter._written_end == 0 and drafter.last_hidden[1][0] == ("s0", 0)


@pytest.fixture(scope="module")
def bh_device():
    ttnn = pytest.importorskip("ttnn")
    kw = {} if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") else {"trace_region_size": 16 * 1024 * 1024}
    dev = ttnn.open_device(device_id=0, **kw)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


@pytest.mark.parametrize("kind,large_stream", [("one", False), ("one", True), ("each", False), ("each", True)])
def test_mtp_join_hidden_norm(bh_device, kind, large_stream):
    ttnn = pytest.importorskip("ttnn")
    _paths.ensure_kernels_on_path()
    from tensix_runner import ops
    from tt_strata.runners import bh_tp4_ops as tp4
    from tt_strata.runners.qwen38_mtp import Qwen38MTPDrafter

    dim = 2560
    rng = torch.Generator().manual_seed(42)
    hidden = torch.randn(1, 1, 4, dim, generator=rng)
    if large_stream:
        hidden[:, :, 0, :] *= 100
    hidden = hidden.to(torch.bfloat16)
    emb = torch.randn(1, 1, 1, dim, generator=rng).to(torch.bfloat16)
    ew = (torch.randn(dim, dim, generator=rng) / math.sqrt(dim)).to(torch.bfloat16)
    hw = (torch.randn(dim, dim, generator=rng) / math.sqrt(dim)).to(torch.bfloat16)
    eg = (torch.randn(dim, generator=rng) * 0.1).to(torch.bfloat16)
    hg = (torch.randn(4 * dim, generator=rng) * 0.1).to(torch.bfloat16)
    drafter = object.__new__(Qwen38MTPDrafter)
    drafter.cfg = SimpleNamespace(hc_count=4, dim=dim, eps=1e-6)
    drafter.enorm = ops.norm_weight(bh_device, eg, offset=1.0)
    drafter.device = bh_device
    drafter._load_hidden_norm(hg, kind)
    drafter.fc_embedding = tp4.replicated_matrix(bh_device, ew, "bf16", 1)
    drafter.fc_hidden = tp4.replicated_matrix(bh_device, hw, "bf16", 1)
    hd = _to_tile(ttnn, hidden, ttnn.bfloat16, bh_device)
    ed = _to_tile(ttnn, emb, ttnn.bfloat16, bh_device)
    out = None
    try:
        out = drafter._join(hd, ed)
        got = ttnn.to_torch(out).double()
        h = hidden.double()
        e = emb.double()
        eg64 = (eg.float() + 1).to(torch.bfloat16).double()
        hg64 = (hg.float() + 1).to(torch.bfloat16).double().reshape(1, 1, 4, dim)
        en = e * torch.rsqrt(e.square().mean(dim=-1, keepdim=True) + 1e-6) * eg64
        normed = {"one": h * torch.rsqrt(h.square().mean(dim=(-2, -1), keepdim=True) + 1e-6) * hg64,
                  "each": h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6) * hg64}
        expected = en @ ew.double().T + normed[kind] @ hw.double().T
        assert torch.linalg.vector_norm(got - expected) / torch.linalg.vector_norm(expected) < 0.01
        rows = 40  # the same row between different ones, in the second tile
        other = torch.randn(4, rows, dim, generator=rng).to(torch.bfloat16)
        other[:, 35] = hidden[0, 0]
        emb_rows = torch.randn(1, 1, rows, dim, generator=rng).to(torch.bfloat16)
        emb_rows[0, 0, 35] = emb[0, 0, 0]
        streams = [_to_tile(ttnn, x.reshape(1, 1, rows, dim), ttnn.bfloat16, bh_device) for x in other]
        joined = drafter._join_prompt(streams, _to_tile(ttnn, emb_rows, ttnn.bfloat16, bh_device))
        prompt_row = torch.stack([ttnn.to_torch(x)[0, 0, 35].double() for x in joined]).reshape(1, 1, 4, dim)
        for x in (*streams, *joined):
            ttnn.deallocate(x)
        assert torch.linalg.vector_norm(prompt_row - expected) / torch.linalg.vector_norm(expected) < 0.01
        if large_stream:
            other_kind = normed["each" if kind == "one" else "one"]
            wrong = en @ ew.double().T + other_kind @ hw.double().T
            assert torch.linalg.vector_norm(got - wrong) / torch.linalg.vector_norm(wrong) > 0.2
    finally:
        for tensor in (hd, out, drafter.enorm, drafter.hnorm, *getattr(drafter, "hnorm_rows", ())):
            if tensor is not None:
                ttnn.deallocate(tensor)
        for weight in (drafter.fc_embedding, drafter.fc_hidden):
            if isinstance(weight, tp4._FLWeight):
                ttnn.deallocate(weight.packed["w"])
            elif isinstance(weight, tp4._DRWeight):
                ttnn.deallocate(weight.t)
            else:
                ttnn.deallocate(weight)


def test_kv_rollback_bf16_block_boundary(bh_device, monkeypatch):
    """Exercise the IS_BFP8=0 (bfloat16) branch of bh_kv_rollback.cpp across a block boundary."""
    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    ttnn, _, _, kvr, _ = _import_tt()
    blocks, kv_heads, bs, D = 3, 1, 32, 64
    g = torch.Generator().manual_seed(42)
    k_h = (torch.randn(blocks, kv_heads, bs, D, generator=g) * 100.0).to(torch.bfloat16)
    v_h = (torch.randn(blocks, kv_heads, bs, D, generator=g) * 100.0).to(torch.bfloat16)
    # Extreme values on rejected rows 31 (block 0) and 32 (block 1).
    k_h[0, :, 31, :] = 65000.0
    v_h[0, :, 31, :] = -65000.0
    k_h[1, :, 0, :] = -65000.0
    v_h[1, :, 0, :] = 65000.0

    k_exp = k_h.clone(); v_exp = v_h.clone()
    k_exp[0, :, 31, :] = 0.0; v_exp[0, :, 31, :] = 0.0
    k_exp[1, :, 0, :] = 0.0; v_exp[1, :, 0, :] = 0.0

    ck = _to_tile(ttnn, k_h, ttnn.bfloat16, bh_device)
    cv = _to_tile(ttnn, v_h, ttnn.bfloat16, bh_device)
    pt = _to_rm(ttnn, torch.arange(blocks, dtype=torch.int32).reshape(1, blocks), ttnn.int32, bh_device)
    ctrl = kvr.make_kv_ctrl(bh_device, 31, 33, chips=1)
    try:
        kvr.kv_rollback(ck, cv, ctrl, pt)
        _assert_bit_equal("bf16 rollback cache_k", k_exp.view(torch.int16), _words(ttnn, ck))
        _assert_bit_equal("bf16 rollback cache_v", v_exp.view(torch.int16), _words(ttnn, cv))
    finally:
        for t in (ck, cv, pt, ctrl):
            ttnn.deallocate(t)


@pytest.mark.parametrize(
    "R,schedule,extreme",
    [
        (2, [1] * 6, False),                    # R=2, 0 drafts accepted (random)
        (2, [2] * 6, False),                    # R=2, 1 draft accepted (random)
        (2, [1, 2, 1, 2, 2, 1], True),          # R=2, mixed + extreme rejected drafts
        (3, [1] * 6, False),                    # R=3, 0 drafts accepted (random)
        (3, [2] * 6, False),                    # R=3, 1 draft accepted (random)
        (3, [3] * 6, False),                    # R=3, 2 drafts accepted (random)
        (3, [1, 3, 2, 1, 2, 3], True),          # R=3, mixed + extreme rejected drafts
    ],
)
def test_mtp_draft_small_bit_exact(bh_device, monkeypatch, R: int, schedule: list[int], extreme: bool):
    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    run_mtp_draft_vs_one_row(
        bh_device, case_name="small", R=R, accept_schedule=schedule,
        seed=100 + R * 10 + sum(schedule), extreme=extreme,
    )


def test_mtp_draft_real_shape_once(bh_device, monkeypatch):
    """Real Qwen3.8 per-chip TP4 geometry (H=2560, 6Q/1KV, d=256) once across block boundary."""
    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    run_mtp_draft_vs_one_row(
        bh_device, case_name="qwen38-tp4", R=3, accept_schedule=[1, 3, 2, 1, 2, 3],
        seed=409, extreme=True,
    )


def test_mtp_draft_injected_fault_caught(bh_device, monkeypatch):
    """Injected fault (skipping KV rollback on a rejected draft) MUST be caught."""
    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    with pytest.raises(AssertionError, match="differ"):
        run_mtp_draft_vs_one_row(
            bh_device, case_name="small", R=3, accept_schedule=[1, 2, 1, 2, 3, 1],
            seed=777, extreme=True, inject_fault="skip_kv_rollback",
        )


def test_mtp_draft_single_trace(bh_device, monkeypatch):
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.skip("trace capture requires fast dispatch (skipped on ttsim)")
    monkeypatch.setenv("STRATA_Q38_MTP_DRAFT", "1")
    run_single_trace_replay(
        bh_device, case_name="small", R=3, accept_schedule=[1, 3, 2, 1, 2, 3], seed=901,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), default="small")
    args = ap.parse_args()
    os.environ["STRATA_Q38_MTP_DRAFT"] = "1"

    ttnn, _, _, _, _ = _import_tt()
    kw = {} if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") else {"trace_region_size": 16 * 1024 * 1024}
    dev = ttnn.open_device(device_id=0, **kw)
    try:
        for R, sched, ext in (
            (2, [1] * 6, False),
            (2, [2] * 6, False),
            (2, [1, 2, 1, 2, 2, 1], True),
            (3, [1] * 6, False),
            (3, [2] * 6, False),
            (3, [3] * 6, False),
            (3, [1, 3, 2, 1, 2, 3], True),
        ):
            run_mtp_draft_vs_one_row(dev, case_name=args.case, R=R, accept_schedule=sched, seed=100 + R * 10 + sum(sched), extreme=ext)
            print(f"[PASS] case={args.case} R={R} extreme={ext} schedule={sched} bit-identical", flush=True)

        caught = False
        try:
            run_mtp_draft_vs_one_row(
                dev, case_name=args.case, R=3, accept_schedule=[1, 2, 1, 2, 3, 1],
                seed=777, extreme=True, inject_fault="skip_kv_rollback",
            )
        except AssertionError as exc:
            caught = True
            print(f"[PASS] injected fault caught: {exc}", flush=True)
        if not caught:
            raise RuntimeError("Injected KV rollback fault was NOT caught!")

        if not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
            run_single_trace_replay(dev, case_name=args.case, R=3, accept_schedule=[1, 3, 2, 1, 2, 3], seed=901)
            print(f"[PASS] single-trace replay case={args.case} R=3 bit-identical", flush=True)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
