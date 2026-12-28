# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-chip device parity and fault-injection tests for STRATA_DS_FUSED_ATTN=1."""

from __future__ import annotations

import os

import pytest
import torch

from tt_strata.kernels.bh_ds_fused_attn import CB_BYTES_PER_CORE, ds_fused_decode_attn
from tt_strata.runners.compressed_decode import DecodeInputs, read_window, rope_rows, window_pages, write_row
from tt_strata.runners.deepseek_v41_runner import (
    BlackholeDeepSeekV41Attention,
    _apply_trailing_rope_npu,
    _make_j64_dev,
    _precompute_freqs_cos_sin,
)
from tt_strata.runners.prompt_pieces import TILE, window_span

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")

H_LOC = 16
O_GROUPS_LOC = 2
HEADS_PER_GROUP = H_LOC // O_GROUPS_LOC
HEAD_DIM = 512
ROPE_DIM = 64
WINDOW = 128
MAX_SEQ = 1024
SCALE = HEAD_DIM ** -0.5


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, trace_region_size=0)
    dev.enable_program_cache()
    yield dev
    ttnn.close_device(dev)


def _bf16_ordered(t: torch.Tensor) -> torch.Tensor:
    u = t.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    u = torch.where(u == 0x8000, torch.zeros_like(u), u)
    return torch.where((u & 0x8000) != 0, -(u & 0x7FFF), u)


def max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Return the largest elementwise distance in BF16 units of the last place (ULP)."""
    a_bf = a.to(torch.bfloat16).reshape(-1)
    b_bf = b.to(torch.bfloat16).reshape(-1)
    if torch.isnan(a_bf).any() or torch.isnan(b_bf).any():
        return 1 << 30
    return int((_bf16_ordered(a_bf) - _bf16_ordered(b_bf)).abs().max().item())


def _apply_trailing_rope_ref(
    x: torch.Tensor, cos_row: torch.Tensor, sin_row: torch.Tensor, *, inverse: bool = False, dtype=torch.float32
) -> torch.Tensor:
    x_f, c, s = x.to(dtype), cos_row.to(dtype), sin_row.to(dtype)
    x_pass = x_f[..., :-ROPE_DIM]
    x_rot = x_f[..., -ROPE_DIM:]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    c_h = c[0::2]
    s_h = s[0::2]
    if inverse:
        y_even = x_even * c_h + x_odd * s_h
        y_odd = x_odd * c_h - x_even * s_h
    else:
        y_even = x_even * c_h - x_odd * s_h
        y_odd = x_odd * c_h + x_even * s_h
    y_rot = torch.stack([y_even, y_odd], dim=-1).reshape(*x_rot.shape)
    y = torch.cat([x_pass, y_rot], dim=-1)
    return y if dtype == torch.float64 else y.to(torch.bfloat16)


def _cpu_fp32_reference(
    qb_flat: torch.Tensor,
    kv_row_in: torch.Tensor,
    cos_row: torch.Tensor,
    sin_row: torch.Tensor,
    kv_pages_host: torch.Tensor,
    first: int,
    span: int,
    kv_row_idx: int,
    window_mask_host: torch.Tensor,
    sinks_host: torch.Tensor,
    comp_pages_host: torch.Tensor | None = None,
    comp_mask_host: torch.Tensor | None = None,
    *,
    dtype=torch.float32,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """FP32 with the BF16 roundings of the device path, or FP64 without them (the key/value row is stored as BF16 in both)."""
    q_heads = qb_flat.reshape(H_LOC, HEAD_DIM)
    q_rot = _apply_trailing_rope_ref(q_heads, cos_row, sin_row, dtype=dtype).to(dtype)
    kv_rot = _apply_trailing_rope_ref(kv_row_in.reshape(1, HEAD_DIM), cos_row, sin_row, inverse=False)

    kv_seq = kv_pages_host.clone().reshape(-1, HEAD_DIM)
    kv_seq[kv_row_idx] = kv_rot[0]
    kv_win = kv_seq[first : first + span]
    mask = window_mask_host.reshape(-1).to(dtype)
    if comp_pages_host is not None and comp_mask_host is not None:
        c_pad = comp_mask_host.numel()
        kv_comp = comp_pages_host.reshape(-1, HEAD_DIM)[:c_pad]
        kv_all = torch.cat([kv_win, kv_comp], dim=0).to(dtype)
        mask = torch.cat([mask, comp_mask_host.reshape(-1).to(dtype)], dim=0)
    else:
        kv_all = kv_win.to(dtype)

    logits = (q_rot @ kv_all.T) * SCALE + mask[None, :]
    sinks = sinks_host.reshape(H_LOC, 1).to(dtype)
    m = torch.maximum(logits.max(dim=-1, keepdim=True).values, sinks)
    e_l = torch.exp(logits - m)
    e_s = torch.exp(sinks - m)
    probs = e_l / (e_l.sum(dim=-1, keepdim=True) + e_s)
    ao = probs @ kv_all
    ao_unrot = _apply_trailing_rope_ref(ao if dtype == torch.float64 else ao.to(torch.bfloat16), cos_row, sin_row, inverse=True, dtype=dtype)
    groups = [
        ao_unrot[g * HEADS_PER_GROUP : (g + 1) * HEADS_PER_GROUP].reshape(1, 1, 1, HEADS_PER_GROUP * HEAD_DIM)
        for g in range(O_GROUPS_LOC)
    ]
    return groups, kv_rot.reshape(1, 1, 1, HEAD_DIM)


def _errors(got: torch.Tensor, exact: torch.Tensor) -> tuple[float, float]:
    """Error against FP64: over all values, and the largest one relative to the largest value."""
    d, e = got.double().reshape(-1) - exact.reshape(-1), exact.reshape(-1)
    return float(d.norm() / e.norm().clamp_min(1e-30)), float(d.abs().max() / e.abs().max().clamp_min(1e-30))


def _to_dev(dev, t: torch.Tensor, *, dtype=None, layout=None):
    import ttnn

    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        layout=layout or ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _make_stub_attn(dev, kv_pages_dev, sinks_dev, cos_rm, sin_rm, j64, n_kv_pages):
    import ttnn
    from tensix_runner import ops

    attn = BlackholeDeepSeekV41Attention.__new__(BlackholeDeepSeekV41Attention)
    attn.dev = dev
    attn.chips = 1
    attn.H_loc = H_LOC
    attn.D = HEAD_DIM
    attn.R = ROPE_DIM
    attn.o_groups_loc = O_GROUPS_LOC
    attn.window = WINDOW
    attn.scale = SCALE
    attn.n_kv_pages = n_kv_pages
    attn.kv_pages = kv_pages_dev
    attn.kv_table = _to_dev(dev, torch.arange(n_kv_pages, dtype=torch.int32)[None], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    attn.cache_shard = ttnn.create_sharded_memory_config(
        shape=(TILE, HEAD_DIM),
        core_grid=ops.user_grid(dev, 1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    attn.sinks_dev = sinks_dev
    attn.cos_rm = cos_rm
    attn.sin_rm = sin_rm
    attn.j64 = j64
    return attn


def _run_old_path(
    attn,
    qb_flat_dev,
    kv_dev,
    decode,
    *,
    comp_pages_dev=None,
    comp_mask_dev=None,
    n_comp_pages: int = 0,
    c_pad: int = 0,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    import ttnn

    qb_rm = ttnn.to_layout(qb_flat_dev, ttnn.ROW_MAJOR_LAYOUT)
    qb_4 = ttnn.permute(ttnn.reshape(qb_rm, (1, 1, H_LOC, HEAD_DIM)), (0, 2, 1, 3))
    ttnn.deallocate(qb_rm)
    q_t = ttnn.to_layout(qb_4, ttnn.TILE_LAYOUT)
    ttnn.deallocate(qb_4)

    cos_q, sin_q = rope_rows(attn.cos_rm, attn.sin_rm, decode.pos)
    q_rot = _apply_trailing_rope_npu(q_t, cos_q, sin_q, attn.j64)
    ttnn.deallocate(q_t)
    kv_rot = _apply_trailing_rope_npu(kv_dev, cos_q, sin_q, attn.j64)
    kv_rot_host = ttnn.to_torch(kv_rot).to(torch.bfloat16).reshape(1, 1, 1, HEAD_DIM)

    write_row(attn.kv_pages, attn.kv_table, attn.cache_shard, kv_rot, decode.kv_row)
    ttnn.deallocate(kv_rot)
    kv_all_tile = read_window(attn, decode)

    mask_dev = decode.window_mask
    own_mask = False
    if c_pad > 0 and comp_pages_dev is not None and comp_mask_dev is not None:
        c_seq_t = ttnn.reshape(comp_pages_dev, (1, 1, n_comp_pages * TILE, HEAD_DIM))
        c_tile = ttnn.slice(c_seq_t, [0, 0, 0, 0], [1, 1, c_pad, HEAD_DIM])
        del c_seq_t
        kv_both = ttnn.concat([kv_all_tile, c_tile], dim=2)
        ttnn.deallocate(kv_all_tile)
        ttnn.deallocate(c_tile)
        kv_all_tile = kv_both
        mask_dev = ttnn.concat([mask_dev, comp_mask_dev], dim=3)
        own_mask = True

    ao = attn._sink_attn_npu(q_rot, kv_all_tile, mask_dev)
    ttnn.deallocate(q_rot)
    ttnn.deallocate(kv_all_tile)
    if own_mask:
        ttnn.deallocate(mask_dev)

    ao_unrot = _apply_trailing_rope_npu(ao, cos_q, sin_q, attn.j64, inverse=True)
    ttnn.deallocate(ao)
    ttnn.deallocate(cos_q)
    ttnn.deallocate(sin_q)

    ao_rm = ttnn.to_layout(ao_unrot, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(ao_unrot)
    ao_p = ttnn.permute(ao_rm, (0, 2, 1, 3))
    ttnn.deallocate(ao_rm)
    ao_flat = ttnn.reshape(ao_p, (1, 1, 1, H_LOC * HEAD_DIM))
    grp_w = HEADS_PER_GROUP * HEAD_DIM
    out_host = []
    for gl in range(O_GROUPS_LOC):
        g_rm = ttnn.slice(ao_flat, [0, 0, 0, gl * grp_w], [1, 1, 1, (gl + 1) * grp_w])
        g_tile = ttnn.to_layout(g_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(g_rm)
        out_host.append(ttnn.to_torch(g_tile).to(torch.bfloat16).reshape(1, 1, 1, grp_w))
        ttnn.deallocate(g_tile)
    del ao_flat
    ttnn.deallocate(ao_p)
    return out_host, kv_rot_host


def _compare_case(
    dev,
    name: str,
    *,
    pos: int,
    qb_host: torch.Tensor,
    kv_host: torch.Tensor,
    kv_pages_host: torch.Tensor,
    sinks_host: torch.Tensor,
    comp_pages_host: torch.Tensor | None = None,
    comp_mask_override: torch.Tensor | None = None,
    window_mask_override: torch.Tensor | None = None,
    comp_ratio: int = 0,
    c_pad: int = 0,
    max_ulp_vs_ref: int = 4,
    max_abs_vs_old: float = 0.05,
    corrupt_sinks_delta: float = 0.0,
) -> tuple[int, int]:
    import ttnn

    n_kv_pages = int(kv_pages_host.shape[0])
    pad_seq = MAX_SEQ + TILE
    cos_bf, sin_bf = _precompute_freqs_cos_sin(ROPE_DIM, pad_seq, 0, 10000.0, 16.0, 32.0, 1.0)
    cos_rm = _to_dev(dev, cos_bf, layout=ttnn.ROW_MAJOR_LAYOUT)
    sin_rm = _to_dev(dev, sin_bf, layout=ttnn.ROW_MAJOR_LAYOUT)
    j64 = _make_j64_dev(dev, 1, ROPE_DIM)

    caps = ((comp_ratio, c_pad, c_pad),) if c_pad > 0 else ()
    decode = DecodeInputs(dev, 1, WINDOW, HEAD_DIM, caps, overlap=0)
    decode.write(pos)
    if window_mask_override is not None:
        decode.window_mask = decode.put("window mask", window_mask_override.to(torch.bfloat16), tiled=True)

    qb_dev = _to_dev(dev, qb_host)
    kv_dev = _to_dev(dev, kv_host)
    sinks_dev = _to_dev(dev, sinks_host.reshape(1, H_LOC, 1, 1))
    sinks_fused_dev = (
        _to_dev(dev, (sinks_host.float() + corrupt_sinks_delta).to(torch.bfloat16).reshape(1, H_LOC, 1, 1))
        if corrupt_sinks_delta != 0.0
        else sinks_dev
    )

    kv_pages_old = _to_dev(dev, kv_pages_host)
    kv_pages_new = _to_dev(dev, kv_pages_host)
    comp_pages_dev = _to_dev(dev, comp_pages_host) if comp_pages_host is not None else None
    n_comp_pages = int(comp_pages_host.shape[0]) if comp_pages_host is not None else 0

    comp_mask_dev = None
    comp_mask_host = None
    if c_pad > 0:
        if comp_mask_override is not None:
            comp_mask_host = comp_mask_override.to(torch.bfloat16)
            comp_mask_dev = _to_dev(dev, comp_mask_host)
        else:
            comp_mask_dev = decode.groups[comp_ratio].mask
            comp_mask_host = ttnn.to_torch(comp_mask_dev).to(torch.bfloat16)

    window_mask_host = ttnn.to_torch(decode.window_mask).to(torch.bfloat16)
    first, span, lead = window_span(pos, 1, WINDOW)

    attn_old = _make_stub_attn(dev, kv_pages_old, sinks_dev, cos_rm, sin_rm, j64, n_kv_pages)
    attn_new = _make_stub_attn(dev, kv_pages_new, sinks_fused_dev, cos_rm, sin_rm, j64, n_kv_pages)

    old_groups, old_kv_rot = _run_old_path(
        attn_old,
        qb_dev,
        kv_dev,
        decode,
        comp_pages_dev=comp_pages_dev,
        comp_mask_dev=comp_mask_dev,
        n_comp_pages=n_comp_pages,
        c_pad=c_pad,
    )

    # The new outputs land where the old ones were just freed. NaN there shows a tile that nobody writes.
    junk = [ttnn.from_torch(torch.full(shape, float("nan"), dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            for shape in [(1, 1, TILE, HEADS_PER_GROUP * HEAD_DIM)] * O_GROUPS_LOC + [(1, 1, TILE, HEAD_DIM)] * 2]
    for t in junk:
        ttnn.deallocate(t)

    new_groups_dev, new_kv_rot_dev = ds_fused_decode_attn(
        qb_dev,
        kv_dev,
        cos_rm,
        sin_rm,
        decode.pos,
        decode.first,
        decode.kv_row,
        kv_pages_new,
        decode.window_mask,
        sinks_fused_dev,
        comp_pages=comp_pages_dev,
        comp_mask=comp_mask_dev,
        h_loc=H_LOC,
        o_groups_loc=O_GROUPS_LOC,
        window_span=decode.span,
        c_pad=c_pad,
        scale=SCALE,
    )
    write_row(attn_new.kv_pages, attn_new.kv_table, attn_new.cache_shard, new_kv_rot_dev, decode.kv_row)
    new_groups = [ttnn.to_torch(g).to(torch.bfloat16).reshape(1, 1, 1, HEADS_PER_GROUP * HEAD_DIM) for g in new_groups_dev]
    new_kv_rot = ttnn.to_torch(new_kv_rot_dev).to(torch.bfloat16).reshape(1, 1, 1, HEAD_DIM)

    given = (
        qb_host, kv_host, cos_bf[pos], sin_bf[pos], kv_pages_host, first, span, pos + lead,
        window_mask_host, sinks_host, comp_pages_host, comp_mask_host,
    )
    ref_groups, ref_kv_rot = _cpu_fp32_reference(*given)
    exact = torch.cat(_cpu_fp32_reference(*given, dtype=torch.float64)[0], dim=-1)

    old_cat = torch.cat(old_groups, dim=-1)
    new_cat = torch.cat(new_groups, dim=-1)
    ref_cat = torch.cat(ref_groups, dim=-1)

    (l2_old, top_old), (l2_new, top_new) = _errors(old_cat, exact), _errors(new_cat, exact)
    ulp_old_new = max_bf16_ulp(old_cat, new_cat)
    ulp_new_ref = max_bf16_ulp(new_cat, ref_cat)
    ulp_kv = max_bf16_ulp(new_kv_rot, ref_kv_rot)
    abs_old_new = float((old_cat.float() - new_cat.float()).abs().max().item())
    abs_new_ref = float((new_cat.float() - ref_cat.float()).abs().max().item())
    print(
        f"[ds_fused_attn] {name}: max_ulp(old,new)={ulp_old_new}, max_ulp(new,fp32_ref)={ulp_new_ref}, "
        f"max_ulp(kv_rot)={ulp_kv}, max_abs(old,new)={abs_old_new:.5g}, max_abs(new,ref)={abs_new_ref:.5g} | "
        f"error against FP64: old={l2_old:.3e} new={l2_new:.3e} largest old={top_old:.3e} new={top_new:.3e}",
        flush=True,
    )

    for g in new_groups_dev:
        ttnn.deallocate(g)
    ttnn.deallocate(new_kv_rot_dev)
    for t in (qb_dev, kv_dev, sinks_dev, kv_pages_old, kv_pages_new, cos_rm, sin_rm, j64, attn_old.kv_table, attn_new.kv_table):
        ttnn.deallocate(t)
    if sinks_fused_dev is not sinks_dev:
        ttnn.deallocate(sinks_fused_dev)
    if comp_pages_dev is not None:
        ttnn.deallocate(comp_pages_dev)
    if comp_mask_override is not None and comp_mask_dev is not None:
        ttnn.deallocate(comp_mask_dev)
    decode.release()

    assert ulp_kv <= 1, f"{name}: kv_rot ULP {ulp_kv} > 1"
    # Values that cancel to nearly zero change sign within the rounding of both paths, so a ULP count alone can't judge them.
    assert ulp_new_ref <= max_ulp_vs_ref or (l2_new <= 1.05 * l2_old + 1e-6 and top_new <= 1.5 * top_old + 1e-6), (
        f"{name}: fused path is further from FP64 than the old one: {l2_new} against {l2_old}, largest {top_new} against {top_old}"
    )
    assert abs_old_new <= max_abs_vs_old, (
        f"{name}: old vs fused max_abs={abs_old_new} > {max_abs_vs_old} (max_ulp={ulp_old_new})"
    )
    return ulp_old_new, ulp_new_ref


def test_random_window_and_compressed(device):
    """Compare old and fused decode attention on random inputs across window-only, rate-2, and rate-1."""
    assert CB_BYTES_PER_CORE == 391_168
    rng = torch.Generator().manual_seed(202604)
    n_kv_pages = window_pages(MAX_SEQ, WINDOW, trace=True)
    kv_pages = (torch.randn((n_kv_pages, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    qb = (torch.randn((1, 1, 1, H_LOC * HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    kv = (torch.randn((1, 1, 1, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    sinks = (torch.randn((H_LOC,), generator=rng) * 2.0).to(torch.bfloat16)

    # Window-only across cur_r = 0, 31, 1, 31 (both upper and lower tile halves).
    for pos in (0, 31, 129, 159):
        _compare_case(device, f"random_win_pos{pos}", pos=pos, qb_host=qb, kv_host=kv, kv_pages_host=kv_pages, sinks_host=sinks)

    # Rate-2 compressed cache (c_pad = 512, S = 672).
    comp_pages_r2 = (torch.randn((512 // TILE + 1, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    _compare_case(
        device,
        "random_comp_r2_s672",
        pos=512,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages,
        sinks_host=sinks,
        comp_pages_host=comp_pages_r2,
        comp_ratio=2,
        c_pad=512,
    )

    # Rate-1 compressed cache (c_pad = 1024, S = 1184) with sparse indexer-style mask (-1e9 and -3e9).
    comp_pages_r1 = (torch.randn((1024 // TILE + 1, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    idx_mask = torch.full((1, 1, 1, 1024), -3e9, dtype=torch.bfloat16)
    idx_mask[..., :512] = -1e9
    selected = torch.randperm(512, generator=rng)[:128]
    idx_mask[..., selected] = 0.0
    _compare_case(
        device,
        "random_comp_r1_s1184_sparse",
        pos=512,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages,
        sinks_host=sinks,
        comp_pages_host=comp_pages_r1,
        comp_mask_override=idx_mask,
        comp_ratio=1,
        c_pad=1024,
    )


def test_extreme_inputs(device):
    """Verify sink, max-before-exp stability, and masked extreme values."""
    rng = torch.Generator().manual_seed(999)
    n_kv_pages = window_pages(MAX_SEQ, WINDOW, trace=True)
    kv_pages = (torch.randn((n_kv_pages, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    qb = (torch.randn((1, 1, 1, H_LOC * HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    kv = (torch.randn((1, 1, 1, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)

    # 1. All keys masked -> exact zero output (0 ULP).
    all_masked = torch.full((1, 1, 1, 160), -1e9, dtype=torch.bfloat16)
    sinks_zero = torch.linspace(-5.0, 5.0, H_LOC, dtype=torch.bfloat16)
    ulp_old, ulp_ref = _compare_case(
        device,
        "extreme_all_masked",
        pos=64,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages,
        sinks_host=sinks_zero,
        window_mask_override=all_masked,
        max_ulp_vs_ref=0,
        max_abs_vs_old=0.0,
    )
    assert ulp_old == 0 and ulp_ref == 0

    # 2. Dominant positive sink (+40.0) absorbs probability mass.
    _compare_case(
        device,
        "extreme_dominant_sink",
        pos=64,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages,
        sinks_host=torch.full((H_LOC,), 40.0, dtype=torch.bfloat16),
        max_ulp_vs_ref=4,
        max_abs_vs_old=1e-3,
    )

    # 3. Deep negative sink (-100.0) contributes zero weight.
    _compare_case(
        device,
        "extreme_neg_sink",
        pos=64,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages,
        sinks_host=torch.full((H_LOC,), -100.0, dtype=torch.bfloat16),
    )

    # 4. Large positive logits (~+180) testing max-before-exp against overflow.
    qb_hi = torch.full((1, 1, 1, H_LOC * HEAD_DIM), 3.0, dtype=torch.bfloat16)
    kv_hi = torch.full((1, 1, 1, HEAD_DIM), 3.0, dtype=torch.bfloat16)
    kv_pages_hi = kv_pages.clone()
    kv_pages_hi[:] = 2.5
    _compare_case(
        device,
        "extreme_large_pos_logits",
        pos=64,
        qb_host=qb_hi,
        kv_host=kv_hi,
        kv_pages_host=kv_pages_hi,
        sinks_host=torch.full((H_LOC,), 10.0, dtype=torch.bfloat16),
        max_ulp_vs_ref=4,
        max_abs_vs_old=0.1,
    )

    # 5. Masked slots inside the live window [64, 224) filled with huge values (65504.0) must contribute exact 0.0.
    # At pos=64 with lead=128, first=64 (page 2); pages 2 and 3 hold key < 0 and are masked with -1e9.
    kv_pages_masked_huge = kv_pages.clone()
    kv_pages_masked_huge[2] = 65504.0
    _compare_case(
        device,
        "extreme_masked_huge_values",
        pos=64,
        qb_host=qb,
        kv_host=kv,
        kv_pages_host=kv_pages_masked_huge,
        sinks_host=sinks_zero,
    )


def test_dynamic_position_reuse_program_cache(device):
    """Updating DecodeInputs in place across positions must reuse the compiled program with zero cache misses."""
    import ttnn

    rng = torch.Generator().manual_seed(77)
    n_kv_pages = window_pages(MAX_SEQ, WINDOW, trace=True)
    kv_pages_host = (torch.randn((n_kv_pages, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    qb_host = (torch.randn((1, 1, 1, H_LOC * HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    kv_host = (torch.randn((1, 1, 1, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    sinks_host = torch.zeros((H_LOC,), dtype=torch.bfloat16)

    pad_seq = MAX_SEQ + TILE
    cos_bf, sin_bf = _precompute_freqs_cos_sin(ROPE_DIM, pad_seq, 0, 10000.0, 16.0, 32.0, 1.0)
    cos_rm = _to_dev(device, cos_bf, layout=ttnn.ROW_MAJOR_LAYOUT)
    sin_rm = _to_dev(device, sin_bf, layout=ttnn.ROW_MAJOR_LAYOUT)
    kv_pages = _to_dev(device, kv_pages_host)
    qb_dev = _to_dev(device, qb_host)
    kv_dev = _to_dev(device, kv_host)
    sinks_dev = _to_dev(device, sinks_host.reshape(1, H_LOC, 1, 1))

    decode = DecodeInputs(device, 1, WINDOW, HEAD_DIM, (), overlap=0)
    decode.write(10)
    out1, kr1 = ds_fused_decode_attn(
        qb_dev, kv_dev, cos_rm, sin_rm, decode.pos, decode.first, decode.kv_row,
        kv_pages, decode.window_mask, sinks_dev, h_loc=H_LOC, o_groups_loc=O_GROUPS_LOC,
        window_span=decode.span, c_pad=0, scale=SCALE,
    )
    entries_after_first = device.num_program_cache_entries()

    decode.write(145)
    out2, kr2 = ds_fused_decode_attn(
        qb_dev, kv_dev, cos_rm, sin_rm, decode.pos, decode.first, decode.kv_row,
        kv_pages, decode.window_mask, sinks_dev, h_loc=H_LOC, o_groups_loc=O_GROUPS_LOC,
        window_span=decode.span, c_pad=0, scale=SCALE,
    )
    assert device.num_program_cache_entries() == entries_after_first

    got2 = torch.cat([ttnn.to_torch(g).to(torch.bfloat16).reshape(1, 1, 1, HEADS_PER_GROUP * HEAD_DIM) for g in out2], dim=-1)
    first, span, lead = window_span(145, 1, WINDOW)
    given = (kv_pages_host, first, span, 145 + lead, ttnn.to_torch(decode.window_mask).to(torch.bfloat16), sinks_host)
    exact = torch.cat(_cpu_fp32_reference(qb_host, kv_host, cos_bf[145], sin_bf[145], *given, dtype=torch.float64)[0], dim=-1)
    stale = torch.cat(_cpu_fp32_reference(qb_host, kv_host, cos_bf[10], sin_bf[10], *given, dtype=torch.float64)[0], dim=-1)
    print(f"[ds_fused_attn] reused program: error against FP64 {_errors(got2, exact)}, with the rotation of the first call {_errors(stale, exact)}", flush=True)
    assert _errors(got2, exact)[0] <= 2e-2 < _errors(stale, exact)[0] / 4

    for t in (*out1, kr1, *out2, kr2, cos_rm, sin_rm, kv_pages, qb_dev, kv_dev, sinks_dev):
        ttnn.deallocate(t)
    decode.release()


def test_injected_fault_caught(device):
    """Injecting a sink-bias fault (+5.0) into the new path must be caught by the ULP/parity check."""
    rng = torch.Generator().manual_seed(1234)
    n_kv_pages = window_pages(MAX_SEQ, WINDOW, trace=True)
    kv_pages = (torch.randn((n_kv_pages, 1, TILE, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    qb = (torch.randn((1, 1, 1, H_LOC * HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    kv = (torch.randn((1, 1, 1, HEAD_DIM), generator=rng) * 0.5).to(torch.bfloat16)
    sinks = torch.zeros((H_LOC,), dtype=torch.bfloat16)

    with pytest.raises(AssertionError):
        _compare_case(
            device,
            "injected_sink_fault",
            pos=64,
            qb_host=qb,
            kv_host=kv,
            kv_pages_host=kv_pages,
            sinks_host=sinks,
            corrupt_sinks_delta=5.0,
        )
