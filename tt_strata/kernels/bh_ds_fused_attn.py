# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-program fused single-token decode attention for DeepSeek-V4.1-Flash on Blackhole.

Replaces the unfused decode attention core (~53-57 ops/layer) with one 0-semaphore program:
  - Trailing-64 interleaved RoPE on Q (H_loc heads) and the current KV row
  - Online FP32 softmax attention with per-head sink over sliding-window and compressed KV pages
    using dynamic device position, window start, cache write row, and additive masks
  - Inverse trailing-64 interleaved RoPE on the attention output
  - Repack into o_groups_loc row tensors [1, 1, 1, (H_loc // o_groups_loc) * 512] for wo_a,
    plus rotated kv_rot [1, 1, 1, 512] for the separate paged cache write_row op.
"""

from __future__ import annotations

import struct

from ._source import load_cpp, path_in_use

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096
HEAD_DIM = 512
ROPE_DIM = 64
RSCR_BYTES = 8192
WSCR_BYTES = 4096
# Base per-worker CB total (live_rate adds 20 KiB): 99 * 2048 + 43 * 4096 + 8192 + 4096 = 391,168 bytes (382.0 KiB).
CB_BYTES_PER_CORE = 99 * BF_TILE + 43 * FP32_TILE + RSCR_BYTES + WSCR_BYTES

_PROGRAMS: dict = {}
_FP32_UNPACK_CBS = (10, 11, 13, 14, 15, 16, 17, 22, 26)


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _dev_key(dev) -> int:
    return int(dev.id()) if hasattr(dev, "id") else id(dev)


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _choose_heads_per_core(h_loc: int, o_groups_loc: int, max_cores: int) -> int:
    heads_per_group = h_loc // o_groups_loc
    for cand in (2, 4, 1, 8):
        if heads_per_group % cand == 0 and cand <= 15 and (h_loc // cand) <= max_cores:
            return cand
    raise ValueError(
        f"ds_fused_decode_attn: cannot split h_loc={h_loc}, o_groups_loc={o_groups_loc} onto {max_cores} cores"
    )


def ds_fused_decode_attn(
    qb_flat,
    kv,
    cos_rm,
    sin_rm,
    pos_u32,
    first_u32,
    kv_row_i32,
    kv_pages,
    window_mask,
    sinks_dev,
    *,
    comp_pages=None,
    comp_mask=None,
    h_loc: int = 16,
    o_groups_loc: int = 2,
    window_span: int = 160,
    c_pad: int = 0,
    live_rate: int = 0,
    single_head_io: bool = False,
    scale: float = HEAD_DIM ** -0.5,
    memory_config=None,
    split_rate=None,
):
    """Run serial attention or a pair of QK and PV programs.

    Returns ``(out_groups, kv_rot)`` where:
      - ``out_groups`` is a list of ``o_groups_loc`` BF16 TILE tensors of shape
        ``[1, 1, 1, (h_loc // o_groups_loc) * 512]`` ready for ``wo_a``.
      - ``kv_rot`` is a BF16 TILE tensor of shape ``[1, 1, 1, 512]`` ready for ``write_row``,
        or None when the split path already updated the cache.
    """
    import ttnn

    # INTELLECT-4 normalizes each head first. Each head still occupies
    # HEAD_DIM/32 consecutive tiles with its only live row at offset zero.
    per_head = (tuple(qb_flat.shape) == (1, h_loc, 1, HEAD_DIM)
                and tuple(qb_flat.padded_shape) == (1, h_loc, TILE, HEAD_DIM))
    if (not per_head and int(qb_flat.shape[-1]) != h_loc * HEAD_DIM) or int(kv.shape[-1]) != HEAD_DIM:
        raise ValueError(
            f"ds_fused_decode_attn: expected qb_flat width {h_loc * HEAD_DIM} and kv width {HEAD_DIM}, "
            f"got {tuple(qb_flat.shape)} and {tuple(kv.shape)}"
        )
    if h_loc <= 0 or o_groups_loc <= 0 or h_loc % o_groups_loc != 0:
        raise ValueError(f"ds_fused_decode_attn: invalid h_loc={h_loc}, o_groups_loc={o_groups_loc}")
    if window_span <= 0 or window_span % TILE != 0:
        raise ValueError(f"ds_fused_decode_attn: window_span={window_span} must be a positive multiple of {TILE}")
    if c_pad < 0 or c_pad % TILE != 0:
        raise ValueError(f"ds_fused_decode_attn: c_pad={c_pad} must be a non-negative multiple of {TILE}")
    if c_pad > 0 and (comp_pages is None or comp_mask is None):
        raise ValueError("ds_fused_decode_attn: comp_pages and comp_mask are required when c_pad > 0")

    dev = qb_flat.device()
    mc = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    w_tiles = window_span // TILE
    c_tiles = c_pad // TILE
    total_tiles = w_tiles + c_tiles
    heads_per_group = h_loc // o_groups_loc
    grp_width = heads_per_group * HEAD_DIM

    grid = dev.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    if (split_rate is not None and h_loc == 16 and o_groups_loc == 2 and gx * gy >= 48
            and total_tiles <= 64 and (not c_tiles or split_rate > 0)):
        path_in_use("STRATA_I4_SINK")
        return _split_attention(
            qb_flat, kv, cos_rm, sin_rm, pos_u32, first_u32, kv_row_i32, kv_pages, window_mask,
            sinks_dev, comp_pages if c_tiles else kv_pages, comp_mask if c_tiles else window_mask,
            heads=h_loc, groups=o_groups_loc, wt=w_tiles, ct=c_tiles, rate=max(1, split_rate), scale=scale, mc=mc,
        )
    if single_head_io and (not per_head or h_loc > gx * gy):
        raise ValueError("I4 attention I/O requires one worker per normalized head")
    h_per = 1 if single_head_io else _choose_heads_per_core(h_loc, o_groups_loc, gx * gy)
    n_cores = h_loc // h_per
    coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]

    out_groups = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, grp_width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
        for _ in range(o_groups_loc)
    ]
    kv_rot = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    comp_pages_t = comp_pages if c_tiles > 0 else kv_pages
    comp_mask_t = comp_mask if c_tiles > 0 else window_mask
    scale_bits = _bits(scale)

    key = (
        "bh_ds_fused_attn_v1",
        _dev_key(dev),
        h_loc,
        o_groups_loc,
        h_per,
        w_tiles,
        c_tiles,
        scale_bits,
        per_head, str(qb_flat.memory_config()),
        str(kv.memory_config()),
        str(cos_rm.memory_config()),
        str(sin_rm.memory_config()),
        str(pos_u32.memory_config()),
        str(first_u32.memory_config()),
        str(kv_row_i32.memory_config()),
        str(kv_pages.memory_config()),
        str(comp_pages_t.memory_config()),
        str(window_mask.memory_config()),
        str(comp_mask_t.memory_config()),
        str(sinks_dev.memory_config()),
        str(mc),
    )

    # Only for a chronological cache masked after floor((position+1)/rate).
    prefix = ""
    if live_rate:
        if live_rate not in (1, 2) or not c_tiles:
            raise ValueError("expected compressed DeepSeek pages at rate 1 or 2")
        key += ("live", live_rate)
        prefix = f"#define STRATA_LIVE_RATE {int(live_rate)}u\n"
        path_in_use("STRATA_CARRY_SINK")

    if single_head_io:
        key += ("single_head_io",)
        prefix += "#define STRATA_SINGLE_HEAD_IO 1\n"
        path_in_use("STRATA_I4_ATTN_IO")

    qb_a = qb_flat.buffer_address()
    kv_a = kv.buffer_address()
    cos_a = cos_rm.buffer_address()
    sin_a = sin_rm.buffer_address()
    pos_a = pos_u32.buffer_address()
    first_a = first_u32.buffer_address()
    kvrow_a = kv_row_i32.buffer_address()
    kvp_a = kv_pages.buffer_address()
    compp_a = comp_pages_t.buffer_address()
    wmask_a = window_mask.buffer_address()
    cmask_a = comp_mask_t.buffer_address()
    kvrot_a = kv_rot.buffer_address()
    sink_a = sinks_dev.buffer_address()
    out_addrs = [g.buffer_address() for g in out_groups]

    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        bf, fp = ttnn.bfloat16, ttnn.float32
        cbs = [
            _cb(crs, 0, bf, BF_TILE, 16),          # cb_q
            _cb(crs, 1, bf, BF_TILE, 32),          # cb_kv (double-buffered 2 * 16)
            _cb(crs, 2, bf, BF_TILE, 16),          # cb_kt
            _cb(crs, 3, bf, BF_TILE, 2),           # cb_mask
            _cb(crs, 4, bf, BF_TILE, 2),           # cb_fwd_x
            _cb(crs, 5, bf, BF_TILE, 2),           # cb_fwd_j
            _cb(crs, 6, bf, BF_TILE, 2),           # cb_cos
            _cb(crs, 7, bf, BF_TILE, 2),           # cb_sin
            _cb(crs, 8, bf, BF_TILE, 1),           # cb_one
            _cb(crs, 9, fp, FP32_TILE, 1),         # cb_scores_w (Default)
            _cb(crs, 10, fp, FP32_TILE, 1),        # cb_mnew (UnpackToDestFp32)
            _cb(crs, 11, fp, FP32_TILE, 1),        # cb_mdiff (UnpackToDestFp32)
            _cb(crs, 12, fp, FP32_TILE, 1),        # cb_eb (Default)
            _cb(crs, 13, fp, FP32_TILE, 1),        # cb_rho (UnpackToDestFp32)
            _cb(crs, 14, fp, FP32_TILE, 1),        # cb_z_a (UnpackToDestFp32)
            _cb(crs, 15, fp, FP32_TILE, 1),        # cb_invz (UnpackToDestFp32)
            _cb(crs, 16, fp, FP32_TILE, 16),       # cb_acc_a (UnpackToDestFp32)
            _cb(crs, 17, fp, FP32_TILE, 16),       # cb_acc_b (UnpackToDestFp32)
            _cb(crs, 18, bf, BF_TILE, 2),          # cb_fwd_rope_out
            _cb(crs, 19, bf, BF_TILE, 16),         # cb_out
            _cb(crs, 20, ttnn.uint8, RSCR_BYTES, 1),  # cb_rscr
            _cb(crs, 21, ttnn.uint8, WSCR_BYTES, 1),  # cb_wscr
            _cb(crs, 22, fp, FP32_TILE, 2),        # cb_scores_c (UnpackToDestFp32)
            _cb(crs, 23, bf, BF_TILE, 2),          # cb_inv_rope_out
            _cb(crs, 24, bf, BF_TILE, 2),          # cb_inv_x
            _cb(crs, 25, bf, BF_TILE, 2),          # cb_inv_j
            _cb(crs, 26, fp, FP32_TILE, 1),        # cb_z_b (UnpackToDestFp32)
            _cb(crs, 27, fp, FP32_TILE, 1),        # cb_z_out (Default)
        ]

        if live_rate:
            # One count per consumer and eight reusable, zero-padded output pages.
            cbs.extend(_cb(crs, i, ttnn.uint32, FP32_TILE, 1) for i in (28, 29))
        if live_rate or single_head_io:
            cbs[21] = _cb(crs, 21, ttnn.uint8, 8 * BF_TILE, 1)

        ct_r = [h_per, w_tiles, c_tiles]
        for t in (
            qb_flat, kv, cos_rm, sin_rm, pos_u32, first_u32, kv_row_i32,
            kv_pages, comp_pages_t, window_mask, comp_mask_t, kv_rot,
        ):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        ct_c = [total_tiles, scale_bits]

        ct_w = [h_per, total_tiles]
        for t in (sinks_dev, out_groups[0]):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rd = ttnn.RuntimeArgs()
        wr = ttnn.RuntimeArgs()
        cp = ttnn.RuntimeArgs()
        for ci, c in enumerate(coords):
            h0 = ci * h_per
            gl = h0 // heads_per_group
            out_tile0 = (h0 % heads_per_group) * (HEAD_DIM // TILE)
            rd[c.x][c.y] = [
                qb_a, kv_a, cos_a, sin_a, pos_a, first_a, kvrow_a,
                kvp_a, compp_a, wmask_a, cmask_a, kvrot_a, h0, int(ci == 0),
            ]
            wr[c.x][c.y] = [sink_a, out_addrs[gl], h0, out_tile0]
            cp[c.x][c.y] = []

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for idx in _FP32_UNPACK_CBS:
            utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=prefix + load_cpp("bh_ds_fused_attn.cpp", "STRATA_DS_ATTN_READER", experimental=bool(prefix)),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=prefix + load_cpp("bh_ds_fused_attn.cpp", "STRATA_DS_ATTN_WRITER", experimental=bool(prefix)),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=prefix + load_cpp("bh_ds_fused_attn.cpp", "STRATA_DS_ATTN_COMPUTE", experimental=bool(prefix)),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        for ci, c in enumerate(coords):
            h0 = ci * h_per
            gl = h0 // heads_per_group
            out_tile0 = (h0 % heads_per_group) * (HEAD_DIM // TILE)
            r = rd[c.x][c.y]
            r[0], r[1], r[2], r[3] = qb_a, kv_a, cos_a, sin_a
            r[4], r[5], r[6], r[7] = pos_a, first_a, kvrow_a, kvp_a
            r[8], r[9], r[10], r[11] = compp_a, wmask_a, cmask_a, kvrot_a
            r[12], r[13] = h0, int(ci == 0)
            w = wr[c.x][c.y]
            w[0], w[1], w[2], w[3] = sink_a, out_addrs[gl], h0, out_tile0

    raw_ios = [
        qb_flat, kv, cos_rm, sin_rm, pos_u32, first_u32, kv_row_i32,
        kv_pages, comp_pages_t, window_mask, comp_mask_t, sinks_dev, kv_rot,
        *out_groups,
    ]
    seen = set()
    ios = [t for t in raw_ios if not (id(t) in seen or seen.add(id(t)))]
    ttnn.generic_op(ios, prog)
    return out_groups, kv_rot


def _split_attention(q, kv, cos, sin, pos, first, row, window, wmask, sinks, comp, cmask, *,
                     heads, groups, wt, ct, rate, scale, mc):
    """Parallelize scores over key blocks, then the online recurrence over D.

    One copy of each substituted KV block survives in L1 between programs.
    Only PV writes the window, after every QK reader has finished with it.
    """
    import ttnn

    dev = q.device()
    grid = dev.compute_with_storage_grid_size()
    per = 4
    teams = heads // per
    blocks = wt + ct
    lanes = min(blocks, 12)
    scores = ttnn.allocate_tensor_on_device(
        ttnn.Shape([teams, 1, blocks * TILE, TILE]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG,
    )
    values = ttnn.allocate_tensor_on_device(
        ttnn.Shape([blocks, 1, TILE, HEAD_DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG,
    )
    group_width = heads // groups * HEAD_DIM
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, group_width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
        for _ in range(groups)
    ]

    def launch(qk, readers, writers):
        stripes = lanes if qk else 8
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(teams * stripes)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        # Retain the same CB numbers and source/destination formats as the serial path.
        if qk:
            bf = {0: 16, 1: 32, 2: 16, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 18: 2}
            fp = {9: 1, 22: 2}
        else:
            bf = {1: 4, 6: 2, 7: 2, 8: 1, 19: 2, 23: 2, 24: 2, 25: 2}
            fp = {10: 2, 11: 2, 12: 1, 13: 1, 14: 1, 15: 1, 16: 2, 17: 2, 22: 2, 26: 1, 27: 1}
        cbs = [_cb(cores, i, ttnn.bfloat16, BF_TILE, n) for i, n in bf.items()]
        cbs.extend(_cb(cores, i, ttnn.float32, FP32_TILE, n) for i, n in fp.items())
        cbs.extend(_cb(cores, i, ttnn.uint32, FP32_TILE, 1) for i in (28, 29))
        # The QK reader stages four heads and the new key concurrently.
        cbs.append(_cb(cores, 20, ttnn.uint8, 12288 if qk else RSCR_BYTES, 1))
        if not qk:
            cbs.append(_cb(cores, 21, ttnn.uint8, per * 2 * BF_TILE, 1))

        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ra = [t.buffer_address() for t in readers]
        wa = [t.buffer_address() for t in writers]
        for i, c in enumerate(coords):
            team, lane = divmod(i, stripes)
            h0 = team * per
            rd[c.x][c.y] = [*ra, h0, lane]
            if qk:
                wr[c.x][c.y] = [*wa, team * blocks + lane]
            else:
                gl, h = divmod(h0, heads // groups)
                wr[c.x][c.y] = [wa[0], outs[gl].buffer_address(), h0, h * 16 + lane * 2,
                                wa[2], team * blocks, lane]

        def accessors(tensors):
            return [v for t in tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

        def kernel(role, ct_args, args, config):
            stage = "DS_SPLIT_QK" if qk else "DS_SPLIT_PV"
            src = load_cpp("bh_ds_fused_attn.cpp", "STRATA_DS_ATTN_" + role, experimental=True)
            return ttnn.KernelDescriptor(
                kernel_source=f"#define {stage} 1\n" + src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=cores,
                compile_time_args=ct_args, runtime_args=args, config=config,
            )

        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp.keys() & set(_FP32_UNPACK_CBS):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode = utd
        kernels = [
            kernel("READER", [per, wt, ct, rate, stripes, *accessors(readers)], rd, ttnn.ReaderConfigDescriptor()),
            kernel("WRITER", [per, stripes, *accessors(writers)], wr, ttnn.WriterConfigDescriptor()),
            kernel("COMPUTE", [blocks, _bits(scale)], ttnn.RuntimeArgs(), compute),
        ]
        ios = {id(t): t for t in [*readers, *writers, *([] if qk else outs[1:])]}
        ttnn.generic_op(list(ios.values()), ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))

    launch(True, [q, kv, cos, sin, pos, first, row, window, comp, wmask, cmask, values], [scores])
    launch(False, [pos, first, row, cos, sin, values, window], [sinks, outs[0], scores])
    ttnn.deallocate(scores)
    ttnn.deallocate(values)
    return outs, None
