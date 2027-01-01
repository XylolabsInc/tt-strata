#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""0-semaphore Blackhole auxiliary fused kernels for 4-chip Strata models.

All kernels have semaphores=[] and zero NOC multicast:
  1. softmax_topk_router:   [1,1,R,E] FP32 logits -> (ids_u16 [1,1,R,32], w_bf16 [1,1,R,32]) in L1/DRAM
                            (replaces 13 router ops on Qwen3.8-Flash-Next x 48L = 624 ops eliminated!)
  2. gdn_gates_fused:       (ab_bf16, dt_bias_rm, a_neg_rm) -> (gdec_f32, beta_f32)
                            (replaces 8 GDN gate ops on Qwen3.8-Flash-Next x 36L = 288 ops eliminated!)
  3. kda_fscale_concat:     (conv_3d, f_raw, dt_rm, ea_rm) -> x_kda [1, 1, 4*QL] BF16 TILE
                            (replaces 5 KDA f-scale+concat ops on Ling-3.2/GLM-5.3 x 35L/34L!)
  4. mhc_rms_flat:          hyper_4xh [1,1,4,H] -> flat_n [1,1,1,4*H] BF16 TILE
                            (reuses wave4 fast_rmsnorm_compute + writer; replaces 12 ops x 90 = 1,080 ops on GLM-5.3!)
  5. mhc_collapse:          (pre_row [1,1,1,4], hyper_4xh [1,1,4,H]) -> [1,1,1,H] BF16 TILE (32-core FPU)
  6. mhc_inject:            (hyper_4xh, branch, post, comb_t) -> [1,1,4,H] BF16 TILE (32-core FPU fused!)
"""

from __future__ import annotations

import math
import struct
import sys

from ._source import load_cpp, path_in_use

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096

_SRCS: dict[str, str] = {}
_PROGRAMS: dict = {}


def _src(name: str) -> str:
    return load_cpp(name)


def _mhc_partial_reader(h_dim: int) -> str:
    """The reader of the partial mHC projection. GLM-5.3 (H=4096) keeps its released build. Other widths read back each
    buffer that a RISC fills before handing it over."""
    src = _src("bh_mhc_proj_partial_reader.cpp")
    if h_dim == 4096:
        return src
    flags = ("STRATA_CB_MHC_PARTIAL_ONES", "STRATA_CB_MHC_PARTIAL_HPACK", "STRATA_CB_MHC_PARTIAL_H")
    return "".join(f"#define {flag} 1\n" for flag in flags if f"#define {flag} 1\n" not in src.split("#include", 1)[0]) + src


def _wave4_src(name: str) -> str:
    k = "w4:" + name
    if k not in _SRCS:
        from tt_strata.kernels._source import load_cpp
        _SRCS[k] = load_cpp(name)
    return _SRCS[k]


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


def softmax_topk_router(logits_f32_tile, *, E: int, top_k: int, real_n: int = 1, sg_slot_id: int = 0, memory_config=None, split_search=False):
    """Fused 0-semaphore BRISC Softmax-TopK router: logits [1,1,R,E] FP32 TILE -> (ids_u16, w_bf16) [1,1,real_n,32] RM."""
    import ttnn

    dev = logits_f32_tile.device()
    mc = memory_config if memory_config is not None else (ttnn.L1_MEMORY_CONFIG if real_n == 1 else ttnn.DRAM_MEMORY_CONFIG)
    ids_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, real_n, 32]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    w_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, real_n, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    if split_search and (real_n, E, top_k) == (1, 512, 10) and sg_slot_id in (0, E):
        # Each page carries ten original FP32 bit patterns and ten global IDs.
        pages = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 8, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
        )
        try:
            _router_pass(logits_f32_tile, pages, w_out, E, top_k, 8, sg_slot_id, "Q38_LOCAL")
            _router_pass(pages, ids_out, w_out, E, top_k, 1, sg_slot_id, "Q38_MERGE")
            path_in_use("STRATA_Q38_ROUTER_SPLIT")
        finally:
            ttnn.deallocate(pages)
    else:
        _router_pass(logits_f32_tile, ids_out, w_out, E, top_k, real_n, sg_slot_id)
    return ids_out, w_out


def _router_pass(logits_f32_tile, ids_out, w_out, E, top_k, real_n, sg_slot_id, phase=""):
    import ttnn

    dev = logits_f32_tile.device()
    g = dev.compute_with_storage_grid_size()
    ncores = 1 if real_n == 1 else min(real_n, g.x * g.y, 64)
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(ncores)]
    base_r, rem_r = divmod(real_n, ncores)
    splits = [(i * base_r + min(i, rem_r), base_r + (1 if i < rem_r else 0)) for i in range(ncores)]

    key = (
        "bh_softmax_topk", phase,
        _dev_key(dev),
        int(E),
        int(top_k),
        int(sg_slot_id),
        int(real_n),
        int(ncores),
        str(logits_f32_tile.memory_config()),
        str(ids_out.memory_config()), str(w_out.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    la, ia, wa = logits_f32_tile.buffer_address(), ids_out.buffer_address(), w_out.buffer_address()
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(crs, 0, ttnn.float32, FP32_TILE, 2)]
        ct = [int(E), int(top_k), int(sg_slot_id)]
        for t in (logits_f32_tile, ids_out, w_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, (r0, rc) in zip(coords, splits):
            ra[c.x][c.y] = [la, ia, wa, r0, rc]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=(f"#define {phase} 1\n" if phase else "") + load_cpp("bh_softmax_topk.cpp", experimental=bool(phase)),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=ra,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        ra = prog.kernels[0].runtime_args
        for c, (r0, rc) in zip(coords, splits):
            r = ra[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4] = la, ia, wa, r0, rc

    ttnn.generic_op([logits_f32_tile, ids_out, w_out], prog)


def gdn_gates_fused(ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, *, nv: int):
    """Fused 0-semaphore 1-core BRISC GDN gates: (ab [1,1,1,64], dt_rm, an_rm) -> (gdec [1,1,1,32], beta [1,1,1,32]) FP32 TILE."""
    import ttnn

    dev = ab_bf16_tile.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    gdec_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    beta_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_gdn_gates",
        _dev_key(dev),
        int(nv),
        str(ab_bf16_tile.memory_config()),
        str(dt_bias_f32_rm.memory_config()),
        str(a_neg_f32_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    rt = [
        ab_bf16_tile.buffer_address(),
        dt_bias_f32_rm.buffer_address(),
        a_neg_f32_rm.buffer_address(),
        gdec_out.buffer_address(),
        beta_out.buffer_address(),
    ]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [_cb(crs, 0, ttnn.float32, FP32_TILE, 3)]
        ct = [int(nv)]
        for t in (ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, gdec_out, beta_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=ra,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        prog.kernels[0].runtime_args[0][0] = rt

    ttnn.generic_op([ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, gdec_out, beta_out], prog)
    return gdec_out, beta_out


def kda_fscale_concat(conv_3d, f_raw, dt_rm, ea_rm, *, ql: int, cores: int = 32, f_tile_off: int = 0, memory_config=None):
    """Fused 0-semaphore multicore KDA f-scale + concat: (conv [1,1,3*ql], f_raw [1,1,1,ql], dt_rm, ea_rm) -> x_kda [1,1,4*ql] BF16 TILE."""
    import ttnn

    dev = conv_3d.device()
    qt = ql // TILE
    tot_t = 4 * qt
    mc = ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4 * ql]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), tot_t, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(tot_t, nc)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    key = (
        "bh_kda_fscale_concat",
        _dev_key(dev),
        int(qt),
        int(nc),
        str(conv_3d.memory_config()),
        str(f_raw.memory_config()),
        str(dt_rm.memory_config()),
        str(ea_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    addrs = [
        conv_3d.buffer_address(),
        f_raw.buffer_address(),
        dt_rm.buffer_address(),
        ea_rm.buffer_address(),
        out.buffer_address(),
    ]
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(crs, 0, ttnn.bfloat16, BF_TILE, 2)]
        ct = [int(qt)]
        for t in (conv_3d, f_raw, dt_rm, ea_rm, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, (t0, nt) in zip(coords, splits):
            ra[c.x][c.y] = addrs + [t0, nt, int(f_tile_off)]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_fscale_concat.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=ra,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        ra = prog.kernels[0].runtime_args
        for c, (t0, nt) in zip(coords, splits):
            r = ra[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7] = addrs[0], addrs[1], addrs[2], addrs[3], addrs[4], t0, nt, int(f_tile_off)

    ttnn.generic_op([conv_3d, f_raw, dt_rm, ea_rm, out], prog)
    return out


def mhc_rms_flat(hyper_4xh, eps: float, *, hc: int = 4, cores: int = 32, memory_config=None):
    """Fused 0-semaphore multicore 4-stream RMSNorm + Flatten: [1,1,4,H] -> [1,1,1,4*H] BF16 TILE.

    Reuses wave4 fast_rmsnorm_compute.cpp + fast_rmsnorm_writer.cpp verbatim (FP32 FPU sum-of-squares + SFPU rsqrt).
    """
    import ttnn

    dev = hyper_4xh.device()
    h_dim = int(hyper_4xh.shape[-1])
    kt_h = h_dim // TILE
    kt_flat = hc * kt_h
    np_tiles = math.ceil(kt_flat / TILE)
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, hc * h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), kt_flat, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt_flat, nc)
    max_own = base + (1 if rem else 0)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / (hc * h_dim))
    one_b = _bits(1.0)
    x_addr, y_addr = hyper_4xh.buffer_address(), y.buffer_address()

    key = (
        "bh_mhc_rms_flat",
        _dev_key(dev),
        int(kt_h),
        int(hc),
        int(nc),
        str(hyper_4xh.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        scr_bytes = kt_h * (2 * hc * 32)
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, max_own),
            _cb(crs, 3, ttnn.uint8, scr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_tiles),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, max_own),
            _cb(crs, 17, ttnn.bfloat16, BF_TILE, max_own),
        ]
        ct_r = [int(kt_h), int(hc), int(np_tiles)] + list(ttnn.TensorAccessorArgs(hyper_4xh).get_compile_time_args())
        ct_w = [0] + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ct_c = [int(np_tiles), 0, 0, 0, 0]  # NP, HAS_W=0, HAS_RES=0, HAS_SCALAR=0, OUT_FP32=0

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [x_addr, t0, n_own]
            wr[c.x][c.y] = [y_addr, t0, n_own]
            cp[c.x][c.y] = [n_own, eps_b, inv_k_b, one_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_rms_flat_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_compute.cpp"),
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
        cp = prog.kernels[2].runtime_args
        for c, (t0, n_own) in zip(coords, splits):
            r = rd[c.x][c.y]
            r[0], r[1], r[2] = x_addr, t0, n_own
            w = wr[c.x][c.y]
            w[0], w[1], w[2] = y_addr, t0, n_own
            k = cp[c.x][c.y]
            k[0], k[1], k[2], k[3] = n_own, eps_b, inv_k_b, one_b

    ttnn.generic_op([hyper_4xh, y], prog)
    return y


def _mhc_mix_op(a_tile, hyper_4xh, *, post_tile=None, branch_1xh=None, n_branch: int | None = None, out_rows: int = 1, cores: int = 32, memory_config=None, packed=False):
    import ttnn

    dev = hyper_4xh.device()
    has_branch = (post_tile is not None and branch_1xh is not None)
    nb = (int(n_branch) if n_branch is not None else (1 if has_branch else 0)) if has_branch else 0
    h_dim = int(hyper_4xh.shape[-1])
    kt = h_dim // TILE
    if packed:
        if (
            nb != 4
            or tuple(branch_1xh.shape) != (1, 1, TILE, 4 * ((kt + 31) // 32) * TILE)
            or branch_1xh.memory_config().buffer_type != ttnn.BufferType.L1
            or branch_1xh.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            raise ValueError("Expected four packed interleaved L1 decode rows for mHC injection")
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, out_rows, h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), kt, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt, nc)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    p_t = post_tile if has_branch else a_tile
    b_t = branch_1xh if has_branch else hyper_4xh
    a_addr, h_addr = a_tile.buffer_address(), hyper_4xh.buffer_address()
    p_addr, b_addr = p_t.buffer_address(), b_t.buffer_address()
    o_addr = out.buffer_address()

    key = (
        "bh_mhc_mix_v2",
        _dev_key(dev),
        packed,
        int(nb),
        int(kt),
        int(nc),
        str(a_tile.memory_config()),
        str(hyper_4xh.memory_config()),
        str(p_t.memory_config()),
        str(b_t.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        na = 2 if nb > 0 else 1
        nh = 1 + nb
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, na),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, 2 * nh),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, 2),
        ]
        ct_r = [int(nb), int(kt), int(packed)]
        for t in (a_tile, hyper_4xh, p_t, b_t):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        ct_c = [int(nb)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [a_addr, h_addr, p_addr, b_addr, t0, n_own]
            wr[c.x][c.y] = [o_addr, t0, n_own]
            cp[c.x][c.y] = [n_own]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_compute.cpp"),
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
        cp = prog.kernels[2].runtime_args
        for c, (t0, n_own) in zip(coords, splits):
            r = rd[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5] = a_addr, h_addr, p_addr, b_addr, t0, n_own
            w = wr[c.x][c.y]
            w[0], w[1], w[2] = o_addr, t0, n_own
            cp[c.x][c.y][0] = n_own

    ios = [a_tile, hyper_4xh, post_tile, branch_1xh, out] if has_branch else [a_tile, hyper_4xh, out]
    ttnn.generic_op(ios, prog)
    return out


def mhc_collapse(pre_row, hyper_4xh, *, cores: int = 32, memory_config=None):
    """32-core 0-semaphore FPU collapse: pre_row [1,1,1,4] @ hyper_4xh [1,1,4,H] -> [1,1,1,H] BF16 TILE."""
    return _mhc_mix_op(pre_row, hyper_4xh, out_rows=1, cores=cores, memory_config=memory_config)


def mhc_inject(hyper_4xh, branch_1xh, post_col, comb_t, *, cores: int = 32, memory_config=None):
    """32-core 0-semaphore FPU fused inject: comb_t @ hyper_4xh + post_col @ branch_1xh -> [1,1,4,H] BF16 TILE."""
    return _mhc_mix_op(
        comb_t, hyper_4xh, post_tile=post_col, branch_1xh=branch_1xh,
        out_rows=int(hyper_4xh.shape[-2]), cores=cores, memory_config=memory_config,
    )


def mhc_inject_reduce4(hyper_4xh, y_all_1x4h, post_col, comb_t, *, cores: int = 64, memory_config=None, packed=False):
    """0-semaphore FPU fused 4-chip reduce4 + inject: comb_t @ hyper + post_col @ sum_r(y_all[r]) -> [1,1,4,H]."""
    return _mhc_mix_op(
        comb_t, hyper_4xh, post_tile=post_col, branch_1xh=y_all_1x4h, n_branch=4, packed=packed,
        out_rows=int(hyper_4xh.shape[-2]), cores=cores, memory_config=memory_config,
    )


def mhc_proj_sinkhorn(hyper_4xh, fn_t, params_rm, *, iters: int = 20, rms_eps: float = 1e-5, hc_eps: float = 1e-6, hc: int = 4, cores: int | None = None, use_fpu: bool | None = None):
    """Algebraic 2-kernel 0-semaphore MHC collapse:
      1) N-core FPU bh_mhc_proj_partial: computes partial (hyper @ W_fn^T) and partial sum(hyper^2)
      2) 1-core reduce + inv_rms + Q3.29 Sinkhorn (20 iters), FPU/SFPU or BRISC
    Returns (pre_row [1,1,1,4], post_bf [1,1,4,1], comb_t [1,1,4,4]) BF16 TILE.
    """
    import os
    import struct
    import ttnn

    dev = hyper_4xh.device()
    H = int(hyper_4xh.shape[-1])
    kt_h = H // TILE
    env_cores = os.environ.get("STRATA_MHC_PROJ_CORES", "").strip()
    if cores is not None:
        n_cores = int(cores)
    elif env_cores:
        n_cores = int(env_cores)
    elif kt_h % 8 == 0 and 1 <= (kt_h // 8) <= 32:
        n_cores = kt_h // 8
    elif kt_h % 4 == 0 and 1 <= (kt_h // 4) <= 32:
        n_cores = kt_h // 4
    else:
        n_cores = 16
    k_per = kt_h // n_cores if (n_cores > 0 and kt_h % n_cores == 0) else 0
    assert hc == 4 and H % TILE == 0 and 1 <= n_cores <= 32 and k_per in (4, 8), (
        f"mhc_proj_sinkhorn unsupported H={H} (kt_h={kt_h}), cores={n_cores}"
    )
    n_tiles = hc * k_per     # 32 or 16

    part_buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n_cores, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG,
    )
    w_dt = fn_t.dtype
    w_tb = 1088 if w_dt == ttnn.bfloat8_b else BF_TILE

    grid = dev.compute_with_storage_grid_size()
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n_cores)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

    h_addr = hyper_4xh.buffer_address()
    w_addr = fn_t.buffer_address()
    o_addr = part_buf.buffer_address()

    key1 = (
        "bh_mhc_proj_partial_v2", _dev_key(dev), kt_h, hc, n_cores, w_tb,
        str(hyper_4xh.memory_config()), str(fn_t.memory_config()), str(part_buf.memory_config()),
    )
    prog1 = _PROGRAMS.get(key1)
    if prog1 is None:
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, 8),     # cb_h
            _cb(crs, 1, w_dt, w_tb, 8),                 # cb_w
            _cb(crs, 2, ttnn.bfloat16, BF_TILE, 1),     # cb_hpack
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, 1),     # cb_one
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),     # cb_scr (2 KB = 1 BF16 tile)
            _cb(crs, 5, ttnn.float32, FP32_TILE, 1),    # cb_sq
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),    # cb_rsum
            _cb(crs, 16, ttnn.float32, FP32_TILE, 1),   # cb_proj
            _cb(crs, 17, ttnn.float32, FP32_TILE, 1),   # cb_ssq
            _cb(crs, 18, ttnn.float32, 128, 1),         # cb_out
        ]
        ct_r = (
            [kt_h, hc, k_per, w_tb]
            + list(ttnn.TensorAccessorArgs(hyper_4xh).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(fn_t).get_compile_time_args())
        )
        ct_w = list(ttnn.TensorAccessorArgs(part_buf).get_compile_time_args())
        ct_c = [n_tiles]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for ci, c in enumerate(coords):
            rd[c.x][c.y] = [h_addr, w_addr, ci * k_per]
            wr[c.x][c.y] = [o_addr, ci]
            cp[c.x][c.y] = []
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        prog1 = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_mhc_partial_reader(H),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_proj_partial_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_proj_partial_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c, runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key1] = prog1
    else:
        rd = prog1.kernels[0].runtime_args
        wr = prog1.kernels[1].runtime_args
        for ci, c in enumerate(coords):
            r = rd[c.x][c.y]
            r[0], r[1], r[2] = h_addr, w_addr, ci * k_per
            wr[c.x][c.y][0] = o_addr

    ttnn.generic_op([hyper_4xh, fn_t, part_buf], prog1)

    # Kernel 2: 1-core reduce + inv_rms + Q3.29 Sinkhorn
    pre_row = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    post_bf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    comb_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

    c0 = ttnn.CoreCoord(0, 0)
    crs0 = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
    inv_n_bits = struct.unpack("<I", struct.pack("<f", 1.0 / float(hc * H)))[0]
    eps_bits = struct.unpack("<I", struct.pack("<f", float(rms_eps)))[0]

    want_fpu = (os.environ.get("STRATA_SINKHORN_FPU", "0") == "1") if use_fpu is None else bool(use_fpu)
    max_fpu_cores = 16 if (H == 4096 and use_fpu is None) else 32
    if want_fpu and n_cores <= max_fpu_cores:
        hc_eps_bits = struct.unpack("<I", struct.pack("<f", float(hc_eps)))[0]
        key2 = (
            "bh_sinkhorn_fpu_4x4", _dev_key(dev), n_cores, int(iters), eps_bits,
            str(part_buf.memory_config()), str(params_rm.memory_config()),
        )
        prog2 = _PROGRAMS.get(key2)
        ra_r = [part_buf.buffer_address(), params_rm.buffer_address(), inv_n_bits]
        ra_w = [pre_row.buffer_address(), post_bf.buffer_address(), comb_t.buffer_address(), hc_eps_bits]
        if prog2 is None:
            use_legacy_reader = (n_cores <= 16)
            scr_pages = 1 if use_legacy_reader else 2
            reader_src = _src("bh_sinkhorn_fpu_reader.cpp") if use_legacy_reader else _src("bh_sinkhorn_fpu_reader_n32.cpp")
            ct_r2 = (
                [n_cores]
                + list(ttnn.TensorAccessorArgs(part_buf).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(params_rm).get_compile_time_args())
            )
            ct_w2 = (
                [int(iters)]
                + list(ttnn.TensorAccessorArgs(pre_row).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(post_bf).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(comb_t).get_compile_time_args())
            )
            rt_r2, rt_w2, rt_c2 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            rt_r2[0][0] = ra_r
            rt_w2[0][0] = ra_w
            rt_c2[0][0] = []
            ccfg2 = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            utd = [ttnn.UnpackToDestMode.Default] * 64
            utd[3] = utd[4] = utd[18] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg2.unpack_to_dest_mode = utd
            cbs2 = [
                _cb(crs0, 0, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 1, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 2, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 3, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 4, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 5, ttnn.float32, FP32_TILE, scr_pages),
                _cb(crs0, 16, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 17, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 18, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 19, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 20, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 21, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 22, ttnn.float32, FP32_TILE, 1),
                _cb(crs0, 23, ttnn.bfloat16, BF_TILE, 3),
            ]
            prog2 = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=reader_src,
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs0, compile_time_args=ct_r2, runtime_args=rt_r2,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_src("bh_sinkhorn_fpu_writer.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs0, compile_time_args=ct_w2, runtime_args=rt_w2,
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_src("bh_sinkhorn_fpu_compute.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs0, compile_time_args=[eps_bits], runtime_args=rt_c2,
                        config=ccfg2,
                    ),
                ],
                semaphores=[], cbs=cbs2,
            )
            _PROGRAMS[key2] = prog2
        else:
            r2 = prog2.kernels[0].runtime_args[0][0]
            for idx, val in enumerate(ra_r): r2[idx] = val
            w2 = prog2.kernels[1].runtime_args[0][0]
            for idx, val in enumerate(ra_w): w2[idx] = val
    else:
        key2 = (
            "bh_sinkhorn_reduce_4x4", _dev_key(dev), n_cores, int(iters),
            str(part_buf.memory_config()), str(params_rm.memory_config()),
        )
        prog2 = _PROGRAMS.get(key2)
        ra2 = [
            part_buf.buffer_address(), params_rm.buffer_address(),
            pre_row.buffer_address(), post_bf.buffer_address(), comb_t.buffer_address(),
            inv_n_bits, eps_bits,
        ]
        if prog2 is None:
            ct2 = (
                [n_cores, int(iters)]
                + list(ttnn.TensorAccessorArgs(part_buf).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(params_rm).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(pre_row).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(post_bf).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(comb_t).get_compile_time_args())
            )
            rt2 = ttnn.RuntimeArgs()
            rt2[0][0] = ra2
            prog2 = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_src("bh_sinkhorn_reduce_4x4.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs0, compile_time_args=ct2, runtime_args=rt2,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                ],
                semaphores=[],
                cbs=[_cb(crs0, 0, ttnn.float32, FP32_TILE, 4)],
            )
            _PROGRAMS[key2] = prog2
        else:
            r2 = prog2.kernels[0].runtime_args[0][0]
            for idx, val in enumerate(ra2):
                r2[idx] = val

    ttnn.generic_op([part_buf, params_rm, pre_row, post_bf, comb_t], prog2)
    ttnn.deallocate(part_buf)
    return pre_row, post_bf, comb_t


def gdn_gates_fused_sfpu(ab_tile, dt_bias_tile, a_neg_tile, *, out_mem=None, ab_tile_off: int = 0):
    """1-core 0-semaphore hardware SFPU GDN gates:
      gdec = a_neg * softplus(a + dt_bias), beta = sigmoid(b) -> (gdec [1,1,1,32], beta [1,1,1,32]) FP32 TILE.
    """
    import ttnn
    dev = ab_tile.device()
    mc = out_mem or ttnn.DRAM_MEMORY_CONFIG
    gdec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    beta = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_gdn_gates_sfpu",
        id(dev),
        str(ab_tile.memory_config()),
        str(dt_bias_tile.memory_config()),
        str(a_neg_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, 2048, 1),
            _cb(crs, 1, ttnn.bfloat16, 2048, 1),
            _cb(crs, 2, ttnn.float32, 4096, 1),
            _cb(crs, 3, ttnn.float32, 4096, 1),
            _cb(crs, 16, ttnn.float32, 4096, 1),
            _cb(crs, 17, ttnn.float32, 4096, 1),
        ]
        ct_r = []
        for t in (ab_tile, dt_bias_tile, a_neg_tile):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = []
        for t in (gdec, beta):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd_rt = ttnn.RuntimeArgs(); rd_rt[0][0] = [0, 0, 0, 0]
        wr_rt = ttnn.RuntimeArgs(); wr_rt[0][0] = [0, 0]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=[],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog

    prog.kernels[0].runtime_args[0][0][0] = ab_tile.buffer_address()
    prog.kernels[0].runtime_args[0][0][1] = dt_bias_tile.buffer_address()
    prog.kernels[0].runtime_args[0][0][2] = a_neg_tile.buffer_address()
    prog.kernels[0].runtime_args[0][0][3] = int(ab_tile_off)
    prog.kernels[2].runtime_args[0][0][0] = gdec.buffer_address()
    prog.kernels[2].runtime_args[0][0][1] = beta.buffer_address()
    ttnn.generic_op([ab_tile, dt_bias_tile, a_neg_tile, gdec, beta], prog)
    return gdec, beta


def _src_dense(name: str, role: str | None = None) -> str:
    k = f"sd:{name}:{role or ''}"
    if k not in _SRCS:
        from tt_strata.kernels._source import load_cpp
        _SRCS[k] = load_cpp(name, role)
    return _SRCS[k]


def _grid_coords(dev, n: int, *, skip_zero: bool = False):
    import ttnn
    g = dev.compute_with_storage_grid_size()
    out = []
    for y in range(int(g.y)):
        for x in range(int(g.x)):
            if skip_zero and x == 0 and y == 0:
                continue
            out.append(ttnn.CoreCoord(x, y))
            if len(out) == n:
                return out
    raise RuntimeError(f"Need {n} cores on grid {g.x}x{g.y}")


def pack_decode_row(y):
    """Pack [1,1,1,H] into ceil(H/1024) dense BF16 tiles, zeroing the tail."""
    import ttnn

    dev = y.device()
    kt = int(y.shape[-1]) // TILE
    nt = (kt + TILE - 1) // TILE
    packed = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, TILE, nt * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
        dev, ttnn.L1_MEMORY_CONFIG,
    )
    coords = _grid_coords(dev, nt)
    key = ("pack_decode_row", _dev_key(dev), kt, str(y.memory_config()))
    prog = _PROGRAMS.get(key)
    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        dram = y.memory_config().buffer_type == ttnn.BufferType.DRAM
        ct = [kt, int(dram)]
        for tensor in (y, packed):
            ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=_src("bh_pack_decode_row.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cr, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.ReaderConfigDescriptor(),
            )],
            semaphores=[], cbs=[_cb(cr, 0, ttnn.bfloat16, BF_TILE, 2 if dram else 1)],
        )
        _PROGRAMS[key] = prog
    for i, c in enumerate(coords):
        prog.kernels[0].runtime_args[c.x][c.y] = [y.buffer_address(), packed.buffer_address(), i]
    ttnn.generic_op([y, packed], prog)
    return packed


def reduce4_post_pre_rmsnorm(y_all, residual, post_w, next_w, width: int, post_eps: float, next_eps: float):
    """Reduce four packed rows, apply post-RMSNorm, add residual and apply the next RMSNorm."""
    import ttnn

    dev = y_all.device()
    mc = ttnn.L1_MEMORY_CONFIG
    kt = width // TILE
    np = (kt + TILE - 1) // TILE
    packed_shape = (1, 1, TILE, np * TILE)
    if (
        width <= 0 or width % TILE
        or tuple(y_all.shape) != (1, 1, TILE, 4 * np * TILE)
        or y_all.memory_config() != mc or residual.memory_config() != mc
        or any(tuple(t.shape) != packed_shape for t in (residual, post_w, next_w))
        or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
               for t in (y_all, residual, post_w, next_w))
    ):
        raise ValueError("Expected four packed BF16 L1 partials, a packed L1 residual and two packed BF16 gammas")

    # A worker unpacks at most two rows of one dense tile. One worker per
    # dense tile publishes the full residual tile for the next half-layer.
    slices = [(t, min(2, kt - t)) for t in range(0, kt, 2)]
    coords = _grid_coords(dev, len(slices))
    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape(list(packed_shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_next = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    args = (y_all, residual, post_w, next_w, x_new, h_next)
    key = ("reduce4_post_pre_rmsnorm", _dev_key(dev), width, *(str(t.memory_config()) for t in args))
    prog = _PROGRAMS.get(key)
    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            *[_cb(cr, cb, ttnn.bfloat16, BF_TILE, pages) for cb, pages in (
                (0, 2 * np), (1, 2 * np), (2, np), (3, np), (4, 1), (5, 1),
                (6, np), (7, np), (16, 1), (17, 1), (18, 2),
            )],
            _cb(cr, 8, ttnn.float32, FP32_TILE, np),
            _cb(cr, 9, ttnn.float32, FP32_TILE, 1),
            _cb(cr, 10, ttnn.float32, FP32_TILE, 1),
        ]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        kernels = []
        for role, tensors, config in (
            ("GLIMMER_NORM_READER", (y_all, residual), ttnn.ReaderConfigDescriptor()),
            ("GLIMMER_NORM_WRITER", (y_all, post_w, next_w, x_new, h_next), ttnn.WriterConfigDescriptor()),
        ):
            ct = [kt, np]
            for tensor in tensors:
                ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=load_cpp("bh_glimmer_norm_data.cpp", role),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cr, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(), config=config,
            ))
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=_src("bh_glimmer_norm_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cr, compile_time_args=[np], runtime_args=ttnn.RuntimeArgs(), config=ccfg,
        ))
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        _PROGRAMS[key] = prog

    ya, xa, wp, wn, ox, oh = (t.buffer_address() for t in args)
    scalars = [_bits(post_eps), _bits(next_eps), _bits(1.0 / width)]
    rd, wr, compute = (kernel.runtime_args for kernel in prog.kernels)
    for c, (start, count) in zip(coords, slices):
        rd[c.x][c.y] = [ya, xa]
        wr[c.x][c.y] = [ya, wp, wn, ox, oh, start, count]
        compute[c.x][c.y] = [start // TILE, int(start % TILE == 0), *scalars]
    ttnn.generic_op(list(args), prog)
    return x_new, h_next


def _norm_tile_peer_xy(dev, coords):
    try:
        translated = [dev.worker_core_from_logical_core(c) for c in coords]
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None
    return tuple((int(nc.x) << 16) | int(nc.y) for nc in translated)


def can_use_norm_tiles(dev, width: int) -> bool:
    kt = width // TILE
    np = (kt + TILE - 1) // TILE
    if width <= 0 or width % TILE or np > 32:
        return False
    coords = _grid_coords(dev, np)
    return _norm_tile_peer_xy(dev, coords) is not None


def reduce4_post_pre_rmsnorm_tiles(
    y_all, residual, norm_bank, post_slot: int, next_slot: int, width: int, post_eps: float, next_eps: float,
    *, dma: bool = False, ones_slot: int | None = None,
):
    """Tile-owned NP-core reduce4 + post-RMSNorm + residual add + next RMSNorm reading weights from norm_bank."""
    import ttnn

    dev = y_all.device()
    mc = ttnn.L1_MEMORY_CONFIG
    kt = width // TILE
    np = (kt + TILE - 1) // TILE
    packed_shape = (1, 1, TILE, np * TILE)
    if (
        width <= 0 or width % TILE or np > 32
        or tuple(y_all.shape) != (1, 1, TILE, 4 * np * TILE)
        or y_all.memory_config() != mc or residual.memory_config() != mc
        or tuple(residual.shape) != packed_shape
        or tuple(norm_bank.shape)[:-1] != (1, 1, TILE)
        or int(norm_bank.shape[-1]) % (np * TILE) != 0
        or post_slot < 0 or next_slot < 0
        or (post_slot + 1) * np * TILE > int(norm_bank.shape[-1])
        or (next_slot + 1) * np * TILE > int(norm_bank.shape[-1])
        or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
               for t in (y_all, residual, norm_bank))
    ):
        raise ValueError("Expected four packed BF16 L1 partials, a packed L1 residual and a packed norm bank")

    coords = _grid_coords(dev, np)
    peer_xy = _norm_tile_peer_xy(dev, coords)
    if peer_xy is None:
        raise RuntimeError("reduce4_post_pre_rmsnorm_tiles requires uniform worker coordinates across the mesh")

    if ones_slot is not None and not 0 <= ones_slot < int(norm_bank.shape[-1]) // (np * TILE):
        raise ValueError("Invalid all-ones slot in the Glimmer norm bank")

    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape(list(packed_shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_next = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    args = (y_all, residual, norm_bank, x_new, h_next)
    key = ("reduce4_post_pre_rmsnorm_tiles", _dev_key(dev), width, peer_xy, *(str(t.memory_config()) for t in args))
    if dma or ones_slot is not None:
        key = (*key, bool(dma), ones_slot is not None)
    prog = _PROGRAMS.get(key)
    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        mail_bytes = ((2 * np * 64) + 63) & ~63
        cbs = [
            *[_cb(cr, cb, ttnn.bfloat16, BF_TILE, pages) for cb, pages in (
                (0, 2), (1, 2), (2, 1), (3, 1), (4, 1), (5, 1),
                (6, 1), (7, 1), (16, 1), (17, 1), (18, 16),
            )],
            *[_cb(cr, cb, ttnn.float32, FP32_TILE, 1) for cb in (8, 9, 10, 11, 12, 13, 14)],
            _cb(cr, 15, ttnn.uint8, mail_bytes, 1),
        ]
        semaphores = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cr, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cr, initial_value=0),
        ]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        kernels = []
        defines = ""
        if ones_slot is not None:
            defines += "#define STRATA_GLIM_NORM_ONES 1\n"
        if dma:
            defines += "#define STRATA_GLIM_NORM_DMA 1\n"
        for role, tensors, config in (
            ("GLIMMER_NORM_TILES_READER", (y_all, residual), ttnn.ReaderConfigDescriptor()),
            ("GLIMMER_NORM_TILES_WRITER", (y_all, norm_bank, x_new, h_next), ttnn.WriterConfigDescriptor()),
        ):
            ct = [kt, np]
            for tensor in tensors:
                ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=defines + load_cpp("bh_glimmer_norm_data.cpp", role),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cr, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(), config=config,
            ))
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=load_cpp("bh_glimmer_norm_compute.cpp", "GLIMMER_NORM_TILES_COMPUTE"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cr, compile_time_args=[np], runtime_args=ttnn.RuntimeArgs(), config=ccfg,
        ))
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
        _PROGRAMS[key] = prog

    ya, xa, nb, ox, oh = (t.buffer_address() for t in args)
    post_base, next_base = post_slot * np, next_slot * np
    scalars = [_bits(post_eps), _bits(next_eps), _bits(1.0 / width)]
    rd, wr, compute = (kernel.runtime_args for kernel in prog.kernels)
    for p, c in enumerate(coords):
        rd[c.x][c.y] = [ya, xa, p, *peer_xy]
        writer_args = [ya, nb, ox, oh, p, post_base, next_base]
        if ones_slot is not None:
            writer_args.append(ones_slot * np)
        wr[c.x][c.y] = writer_args
        compute[c.x][c.y] = scalars
    ttnn.generic_op(list(args), prog)
    return x_new, h_next


def reduce_add_rmsnorm(
    y_in,
    x_res,
    w_norm,
    eps: float,
    *,
    n_chips: int = 1,
    cores: int = 16,
    memory_config=None,
):
    """0-sem multicore Fused (Reduce4 or Single) + Residual Add + RMSNorm -> (x_new, h_norm) in L1!"""
    import ttnn
    dev = y_in.device()
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(x_res.shape[-1])
    assert int(y_in.shape[-1]) == n_chips * H and H % TILE == 0
    kt = H // TILE
    np_cnt = (kt + 31) // 32
    nc = min(int(cores), kt)

    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_norm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_rar", _dev_key(dev), H, n_chips, nc,
        str(y_in.memory_config()), str(x_res.memory_config()), str(w_norm.memory_config()), str(mc),
    )
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, nc)
    q, rem = divmod(kt, nc)
    slices = []
    cur = 0
    for i in range(nc):
        cnt = q + (1 if i < rem else 0)
        slices.append((coords[i], cur, cnt))
        cur += cnt

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(H))

    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        max_own = max(cnt for _, _, cnt in slices)
        max_nd = (max_own + 31) // 32
        scr_bytes = ((n_chips + 1) * kt * 128 + max_own * 64 + 63) & ~63
        cbs = [
            _cb(cr, 0, ttnn.bfloat16, BF_TILE, np_cnt),              # cb_xall
            _cb(cr, 1, ttnn.bfloat16, BF_TILE, n_chips * np_cnt),    # cb_yall
            _cb(cr, 2, ttnn.bfloat16, BF_TILE, max_nd),              # cb_xown
            _cb(cr, 3, ttnn.bfloat16, BF_TILE, n_chips * max_nd),    # cb_yown
            _cb(cr, 4, ttnn.bfloat16, BF_TILE, max_nd),              # cb_w
            _cb(cr, 5, ttnn.bfloat16, BF_TILE, 1),                   # cb_one
            _cb(cr, 6, ttnn.uint8, scr_bytes, 1),                    # cb_scr
            _cb(cr, 7, ttnn.float32, FP32_TILE, np_cnt),             # cb_sq
            _cb(cr, 8, ttnn.float32, FP32_TILE, 1),                  # cb_rsum
            _cb(cr, 9, ttnn.float32, FP32_TILE, 1),                  # cb_f
            _cb(cr, 16, ttnn.bfloat16, BF_TILE, max_nd),             # cb_out_x
            _cb(cr, 17, ttnn.bfloat16, BF_TILE, max_nd),             # cb_out_h
            _cb(cr, 18, ttnn.bfloat16, BF_TILE, 2 * max_own),        # cb_wscr
        ]
        ct_r = [kt, np_cnt, n_chips, 1, 1, 0]
        for t in (y_in, x_res, w_norm):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [1]
        for t in (x_new, h_norm):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [np_cnt, n_chips, 1, 1]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, t0, cnt in slices:
            rd[c.x][c.y] = [y_in.buffer_address(), x_res.buffer_address(), w_norm.buffer_address(), t0, cnt]
            wr[c.x][c.y] = [x_new.buffer_address(), h_norm.buffer_address(), t0, cnt]
            cp[c.x][c.y] = [cnt, eps_b, inv_k_b]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_reduce_add_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_reduce_add_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_reduce_add_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_c, runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=False,
                    ),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, t0, cnt in slices:
            prog.kernels[0].runtime_args[c.x][c.y] = [y_in.buffer_address(), x_res.buffer_address(), w_norm.buffer_address(), t0, cnt]
            prog.kernels[1].runtime_args[c.x][c.y] = [x_new.buffer_address(), h_norm.buffer_address(), t0, cnt]
            prog.kernels[2].runtime_args[c.x][c.y] = [cnt, eps_b, inv_k_b]
    ttnn.generic_op([y_in, x_res, w_norm, x_new, h_norm], prog)
    return x_new, h_norm


def reduce4(y_all, *, x_res=None, cores: int = 16, memory_config=None, packed_width=None):
    """0-sem multicore ultra-fast L1 reduce4: y0 + y1 + y2 + y3 (+ optional x_res) -> [1,1,1,H] L1!"""
    import ttnn
    dev = y_all.device()
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(y_all.shape[-1]) // 4 if packed_width is None else packed_width
    expected = H if packed_width is None else ((H + 1023) // 1024) * TILE
    assert int(y_all.shape[-1]) == 4 * expected and H % TILE == 0
    kt = H // TILE
    nc = min(int(cores), kt)
    has_res = 1 if x_res is not None else 0
    x_ref = x_res if x_res is not None else y_all

    y_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    key = ("bh_r4", _dev_key(dev), H, nc, has_res, packed_width, str(y_all.memory_config()), str(x_ref.memory_config()), str(mc))
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, nc)
    q, rem = divmod(kt, nc)
    slices = []
    cur = 0
    for i in range(nc):
        cnt = q + (1 if i < rem else 0)
        slices.append((coords[i], cur, cnt))
        cur += cnt

    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        max_own = max(cnt for _, _, cnt in slices)
        max_nd = (max_own + 31) // 32
        scr_bytes = (((4 + has_res) * max_own * 128) + 63) & ~63
        cbs = [
            _cb(cr, 2, ttnn.bfloat16, BF_TILE, max_nd),
            _cb(cr, 3, ttnn.bfloat16, BF_TILE, 4 * max_nd),
            _cb(cr, 6, ttnn.uint8, scr_bytes, 1),
            _cb(cr, 16, ttnn.bfloat16, BF_TILE, max_nd),
            _cb(cr, 18, ttnn.bfloat16, BF_TILE, max_own),
        ]
        ct_r = [kt, 1, 4, 0, has_res, int(packed_width is not None)]
        for t in (y_all, x_ref, y_all):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [0]
        for t in (y_out, y_out):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [1, 4, 0, has_res]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, t0, cnt in slices:
            rd[c.x][c.y] = [y_all.buffer_address(), x_ref.buffer_address(), y_all.buffer_address(), t0, cnt]
            wr[c.x][c.y] = [y_out.buffer_address(), y_out.buffer_address(), t0, cnt]
            cp[c.x][c.y] = [cnt, 0, 0]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_reduce_add_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_reduce_add_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_reduce_add_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_c, runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=False,
                    ),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, t0, cnt in slices:
            prog.kernels[0].runtime_args[c.x][c.y] = [y_all.buffer_address(), x_ref.buffer_address(), y_all.buffer_address(), t0, cnt]
            prog.kernels[1].runtime_args[c.x][c.y] = [y_out.buffer_address(), y_out.buffer_address(), t0, cnt]
    ins = [y_all, x_res, y_out] if x_res is not None else [y_all, y_out]
    ttnn.generic_op(ins, prog)
    return y_out


def mla_prep_pack(
    all_in,
    cos_row,
    sin_row,
    kv_a_norm_w,
    eps: float,
    kv_shard,
    *,
    h_loc: int = 8,
    kv_lora: int = 512,
    qk_rope: int = 64,
):
    """18-core 0-sem Ling-3.2 Algebraic Fused MLA prep: all_in [1,1,1,5216] L1 -> (q_in [1,1,8,576] L1, kv_sh sharded L1)."""
    import ttnn
    dev = all_in.device()
    assert kv_lora == 512 and qk_rope == 64 and h_loc <= 16
    l_tiles = kv_lora // TILE   # 16
    stride_t = (kv_lora + qk_rope) // TILE  # 18
    kv_tile_off = h_loc * stride_t  # 144

    q_in = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, h_loc, kv_lora + qk_rope]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    kv_sh = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, kv_lora + qk_rope]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, kv_shard
    )

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(kv_lora))
    key = (
        "bh_mla_prep", _dev_key(dev), h_loc, kv_lora, qk_rope,
        str(all_in.memory_config()), str(cos_row.memory_config()), str(sin_row.memory_config()),
        str(kv_a_norm_w.memory_config()), str(kv_shard),
    )
    prog = _PROGRAMS.get(key)
    c_kv = ttnn.CoreCoord(0, 0)
    other = _grid_coords(dev, l_tiles + 1, skip_zero=True)
    c_copy = other[:l_tiles]
    c_qrope = other[l_tiles]

    if prog is None:
        cr_kv = ttnn.CoreRangeSet([ttnn.CoreRange(c_kv, c_kv)])
        cr_qr = ttnn.CoreRangeSet([ttnn.CoreRange(c_qrope, c_qrope)])
        cr_cp = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in c_copy])

        scr_kv = (l_tiles * 128 + l_tiles * 64 + 63) & ~63
        cbs = [
            # QCOPY cores: cb 0 scratch tile
            _cb(cr_cp, 0, ttnn.bfloat16, BF_TILE, 1),
            # QROPE core: cb 0..3 inputs, cb 16 out (2 tiles)
            _cb(cr_qr, 0, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_qr, 1, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_qr, 2, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_qr, 3, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_qr, 16, ttnn.bfloat16, BF_TILE, 2),
            # KV core (0,0): cb 0 pack, 1 w, 2 one, 3 scr, 4..7 rope, 8..10 fp32 norm, 16 out_c, 17 out_k
            _cb(cr_kv, 0, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 1, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 2, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 3, ttnn.uint8, scr_kv, 1),
            _cb(cr_kv, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 5, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 6, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 7, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 8, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 9, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 10, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 16, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 17, ttnn.bfloat16, BF_TILE, 2),
        ]

        ct_cp = [h_loc, stride_t]
        for t in (all_in, q_in):
            ct_cp.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_qr_r = [h_loc, stride_t, l_tiles]
        for t in (all_in, cos_row, sin_row):
            ct_qr_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_qr_w = [l_tiles]
        ct_qr_w.extend(ttnn.TensorAccessorArgs(q_in).get_compile_time_args())
        ct_kv_r = [kv_tile_off, l_tiles, 1]
        for t in (all_in, kv_a_norm_w, cos_row, sin_row):
            ct_kv_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rd_cp = ttnn.RuntimeArgs()
        for t_idx, c in enumerate(c_copy):
            rd_cp[c.x][c.y] = [all_in.buffer_address(), q_in.buffer_address(), t_idx]
        rd_qr, wr_qr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rd_qr[c_qrope.x][c_qrope.y] = [all_in.buffer_address(), cos_row.buffer_address(), sin_row.buffer_address()]
        wr_qr[c_qrope.x][c_qrope.y] = [q_in.buffer_address()]
        rd_kv, cp_kv, wr_kv = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rd_kv[0][0] = [all_in.buffer_address(), kv_a_norm_w.buffer_address(), cos_row.buffer_address(), sin_row.buffer_address()]
        cp_kv[0][0] = [eps_b, inv_k_b]
        wr_kv[0][0] = [kv_sh.buffer_address()]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_QCOPY_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_cp, compile_time_args=ct_cp, runtime_args=rd_cp,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_QROPE_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_qr, compile_time_args=ct_qr_r, runtime_args=rd_qr,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_QROPE_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_qr, compile_time_args=[], runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_QROPE_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_qr, compile_time_args=ct_qr_w, runtime_args=wr_qr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=ct_kv_r, runtime_args=rd_kv,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=[1], runtime_args=cp_kv,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=[l_tiles, 1], runtime_args=wr_kv,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for t_idx, c in enumerate(c_copy):
            prog.kernels[0].runtime_args[c.x][c.y] = [all_in.buffer_address(), q_in.buffer_address(), t_idx]
        prog.kernels[1].runtime_args[c_qrope.x][c_qrope.y] = [all_in.buffer_address(), cos_row.buffer_address(), sin_row.buffer_address()]
        prog.kernels[3].runtime_args[c_qrope.x][c_qrope.y] = [q_in.buffer_address()]
        prog.kernels[4].runtime_args[0][0] = [all_in.buffer_address(), kv_a_norm_w.buffer_address(), cos_row.buffer_address(), sin_row.buffer_address()]
        prog.kernels[5].runtime_args[0][0] = [eps_b, inv_k_b]
        prog.kernels[6].runtime_args[0][0] = [kv_sh.buffer_address()]
    ttnn.generic_op([all_in, cos_row, sin_row, kv_a_norm_w, q_in, kv_sh], prog)
    return q_in, kv_sh


def decode_norms(x, segments, eps, *, closing=None, row_io=False):
    """RMSNorm on disjoint slices of one decode row, with one group of cores per slice.

    For compression each core owns exactly one output tile. The RoPE writer
    consumes that tile directly and the three kernels skip unfinished groups.
    """
    import ttnn
    from ._source import load_cpp

    if int(x.shape[-1]) != sum(width for width, _ in segments):
        raise ValueError("decode norm input width mismatch")
    dev = x.device()
    coords = _grid_coords(dev, 16 * len(segments))
    kernels, cbs, outputs = [], [], []
    tensors = [x]
    offset = 0

    def accessors(*ts):
        return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    for idx, (width, weight) in enumerate(segments):
        if width % TILE or (closing and width != 512):
            raise ValueError("decode norm needs complete tiles")
        tiles = width // TILE
        np = (tiles + 31) // 32
        team = coords[16 * idx:16 * idx + min(16, tiles)]
        chunk, extra = divmod(tiles, len(team))
        own = chunk + int(extra != 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in team])
        for cb, depth in ((0, np), (1, 1), (2, 1), (4, 1), (16, 1), (17, 3 if closing else own)):
            cbs.append(_cb(cores, cb, ttnn.bfloat16, BF_TILE, depth))
        for cb in (5, 6, 7):
            cbs.append(_cb(cores, cb, ttnn.float32, FP32_TILE, np if cb == 5 else 1))
        cbs.append(_cb(cores, 3, ttnn.uint8, tiles * 128 + own * 64, 1))
        tensors.append(weight)
        prefix = f"#define STRATA_RMS_OFFSET {offset}\n"
        ct_rd = [tiles, np, 1, 0, 0, *accessors(x, weight, x)]
        control = []
        if closing:
            attn, group = closing
            prefix += f"#define STRATA_RMS_CLOSE {attn.max_comp}\n"
            cbs.append(_cb(cores, 18, ttnn.uint32, FP32_TILE, 1))
            ct_rd.extend(accessors(group.row))
            control = [group.row.buffer_address()]
            wr_inputs = [group.row, group.rope, x, attn.cos_c_rm, attn.sin_c_rm, attn.comp_pages]
            tensors.extend(t for t in wr_inputs if t is not x)
            wr_src = load_cpp("bh_compressed.cpp", "V4_ROPE_WRITE", experimental=True)
            if row_io:
                wr_src = "#define STRATA_COMP_ROW_IO 1\n" + wr_src
            ct_wr = [tiles, attn.max_comp, *accessors(*wr_inputs)]
        else:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG,
            )
            outputs.append(out)
            wr_src = _wave4_src("fast_rmsnorm_writer.cpp")
            ct_wr = [0, *accessors(out)]
        rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(team):
            start, count = i * chunk + min(extra, i), chunk + int(i < extra)
            rd[c.x][c.y] = [x.buffer_address(), weight.buffer_address(), x.buffer_address(), start, count, *control]
            cp[c.x][c.y] = [count, _bits(eps), _bits(1.0 / width), 0]
            wr[c.x][c.y] = ([i, *(t.buffer_address() for t in wr_inputs)] if closing
                            else [out.buffer_address(), start, count])
        compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                               fp32_dest_acc_en=True, dst_full_sync_en=False)
        for src, ct, args, config in (
            (_wave4_src("fast_rmsnorm_reader.cpp"), ct_rd, rd, ttnn.ReaderConfigDescriptor()),
            (_wave4_src("fast_rmsnorm_compute.cpp"), [np, 1, 0, 0, 0], cp, compute),
            (wr_src, ct_wr, wr, ttnn.WriterConfigDescriptor()),
        ):
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=prefix + src, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores, compile_time_args=ct, runtime_args=args, config=config,
            ))
        offset += tiles
    ttnn.generic_op(tensors + outputs, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    return outputs


def glm53_mla_norms(qa_kva, qa_norm_w, kv_a_norm_w, eps: float, kv_shard, *, qa_dim: int = 2048, kv_lora: int = 512, cores: int = 16):
    """17-core 0-sem GLM-5.3 parallel RMSNorm(q_a[2048]) + RMSNorm(kv_a[512])->sharded L1 kv_sh in 1 launch!"""
    import ttnn
    dev = qa_kva.device()
    kt_q = qa_dim // TILE
    np_q = (kt_q + 31) // 32
    l_tiles = kv_lora // TILE
    nc = min(int(cores), kt_q)

    q_a_n = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, qa_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    kv_sh = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, kv_lora]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, kv_shard
    )
    eps_b = _bits(eps)
    inv_q_b = _bits(1.0 / float(qa_dim))
    inv_k_b = _bits(1.0 / float(kv_lora))

    key = (
        "bh_g53_mlan", _dev_key(dev), qa_dim, kv_lora, nc,
        str(qa_kva.memory_config()), str(qa_norm_w.memory_config()), str(kv_a_norm_w.memory_config()), str(kv_shard),
    )
    prog = _PROGRAMS.get(key)
    c_kv = ttnn.CoreCoord(0, 0)
    c_q = _grid_coords(dev, nc, skip_zero=True)
    q_s, r_s = divmod(kt_q, nc)
    slices = []
    cur = 0
    for i in range(nc):
        cnt = q_s + (1 if i < r_s else 0)
        slices.append((c_q[i], cur, cnt))
        cur += cnt

    if prog is None:
        cr_kv = ttnn.CoreRangeSet([ttnn.CoreRange(c_kv, c_kv)])
        cr_q = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in c_q])
        max_own = max(cnt for _, _, cnt in slices)
        max_nd = (max_own + 31) // 32
        scr_q = (kt_q * 128 + max_own * 64 + 63) & ~63
        scr_kv = (l_tiles * 128 + l_tiles * 64 + 63) & ~63
        cbs = [
            # Wave-5 fast_rmsnorm on cr_q
            _cb(cr_q, 0, ttnn.bfloat16, BF_TILE, np_q),
            _cb(cr_q, 1, ttnn.bfloat16, BF_TILE, max_nd),
            _cb(cr_q, 2, ttnn.bfloat16, BF_TILE, max_nd),
            _cb(cr_q, 3, ttnn.uint8, scr_q, 1),
            _cb(cr_q, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_q, 5, ttnn.float32, FP32_TILE, np_q),
            _cb(cr_q, 6, ttnn.float32, FP32_TILE, 1),
            _cb(cr_q, 7, ttnn.float32, FP32_TILE, 1),
            _cb(cr_q, 16, ttnn.bfloat16, BF_TILE, max_nd),
            _cb(cr_q, 17, ttnn.bfloat16, BF_TILE, max_own),
            # STRATA_MLA_KV (HAS_ROPE=0) on cr_kv (0,0)
            _cb(cr_kv, 0, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 1, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 2, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr_kv, 3, ttnn.uint8, scr_kv, 1),
            _cb(cr_kv, 8, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 9, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 10, ttnn.float32, FP32_TILE, 1),
            _cb(cr_kv, 16, ttnn.bfloat16, BF_TILE, 1),
        ]
        ct_qr = [kt_q, np_q, 1, 0, 0]
        for t in (qa_kva, qa_norm_w, qa_kva):
            ct_qr.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_qw = [0]
        ct_qw.extend(ttnn.TensorAccessorArgs(q_a_n).get_compile_time_args())
        ct_kvr = [kt_q, l_tiles, 0]
        for t in (qa_kva, kv_a_norm_w, qa_kva, qa_kva):
            ct_kvr.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rd_q, cp_q, wr_q = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, t0, cnt in slices:
            rd_q[c.x][c.y] = [qa_kva.buffer_address(), qa_norm_w.buffer_address(), qa_kva.buffer_address(), t0, cnt]
            cp_q[c.x][c.y] = [cnt, eps_b, inv_q_b, 0]
            wr_q[c.x][c.y] = [q_a_n.buffer_address(), t0, cnt]
        rd_kv, cp_kv, wr_kv = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rd_kv[0][0] = [qa_kva.buffer_address(), kv_a_norm_w.buffer_address(), qa_kva.buffer_address(), qa_kva.buffer_address()]
        cp_kv[0][0] = [eps_b, inv_k_b]
        wr_kv[0][0] = [kv_sh.buffer_address()]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_q, compile_time_args=ct_qr, runtime_args=rd_q,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_q, compile_time_args=[np_q, 1, 0, 0, 0], runtime_args=cp_q,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_q, compile_time_args=ct_qw, runtime_args=wr_q,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=ct_kvr, runtime_args=rd_kv,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=[0], runtime_args=cp_kv,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr_kv, compile_time_args=[l_tiles, 0], runtime_args=wr_kv,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, t0, cnt in slices:
            prog.kernels[0].runtime_args[c.x][c.y] = [qa_kva.buffer_address(), qa_norm_w.buffer_address(), qa_kva.buffer_address(), t0, cnt]
            prog.kernels[1].runtime_args[c.x][c.y] = [cnt, eps_b, inv_q_b, 0]
            prog.kernels[2].runtime_args[c.x][c.y] = [q_a_n.buffer_address(), t0, cnt]
        prog.kernels[3].runtime_args[0][0] = [qa_kva.buffer_address(), kv_a_norm_w.buffer_address(), qa_kva.buffer_address(), qa_kva.buffer_address()]
        prog.kernels[4].runtime_args[0][0] = [eps_b, inv_k_b]
        prog.kernels[5].runtime_args[0][0] = [kv_sh.buffer_address()]
    ttnn.generic_op([qa_kva, qa_norm_w, kv_a_norm_w, q_a_n, kv_sh], prog)
    return q_a_n, kv_sh


def pack_rows_mla(q_abs_flat, *, h_loc: int = 16, head_dim: int = 512):
    """16-core 0-sem pack [1,1,1,h_loc*head_dim] L1 -> [1,1,h_loc,head_dim] L1 TILE (replaces to_layout+reshape)."""
    import ttnn
    dev = q_abs_flat.device()
    assert h_loc <= 16 and head_dim % TILE == 0
    nt = head_dim // TILE
    q_in = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, h_loc, head_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = ("bh_pack_rows_mla", _dev_key(dev), h_loc, head_dim, str(q_abs_flat.memory_config()))
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, nt)
    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(cr, 0, ttnn.bfloat16, BF_TILE, 1)]
        ct_r = [h_loc, nt]
        for t in (q_abs_flat, q_in):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd = ttnn.RuntimeArgs()
        for t_idx, c in enumerate(coords):
            rd[c.x][c.y] = [q_abs_flat.buffer_address(), q_in.buffer_address(), t_idx]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_mla_prep_pack.cpp", "STRATA_MLA_QCOPY_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for t_idx, c in enumerate(coords):
            prog.kernels[0].runtime_args[c.x][c.y] = [q_abs_flat.buffer_address(), q_in.buffer_address(), t_idx]
    ttnn.generic_op([q_abs_flat, q_in], prog)
    return q_in


def gated_add(yr_loc, sh_loc, sg_tile, *, sg_tile_off: int = 0, cores: int = 40, memory_config=None):
    """16-core 0-sem fused y = yr + sigmoid(sg[sg_tile_off, 0]) * sh in L1."""
    import ttnn
    dev = yr_loc.device()
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(yr_loc.shape[-1])
    assert H % TILE == 0
    kt = H // TILE
    nc = min(int(cores), kt)
    sg_fp32 = 1 if sg_tile.dtype == ttnn.float32 else 0
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    key = ("bh_gadd", _dev_key(dev), H, nc, sg_fp32, str(yr_loc.memory_config()), str(sh_loc.memory_config()), str(sg_tile.memory_config()), str(mc))
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, nc)
    q, rem = divmod(kt, nc)
    slices = []
    cur = 0
    for i in range(nc):
        cnt = q + (1 if i < rem else 0)
        slices.append((coords[i], cur, cnt))
        cur += cnt

    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        max_own = max(cnt for _, _, cnt in slices)
        scr_b = (((64 + 2 * max_own * 128 + 63) & ~63) + max_own * BF_TILE + 63) & ~63
        cbs = [_cb(cr, 0, ttnn.uint8, scr_b, 1)]
        ct_r = [sg_fp32]
        for t in (yr_loc, sh_loc, sg_tile, out):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd = ttnn.RuntimeArgs()
        for c, t0, cnt in slices:
            rd[c.x][c.y] = [yr_loc.buffer_address(), sh_loc.buffer_address(), sg_tile.buffer_address(), out.buffer_address(), t0, cnt, int(sg_tile_off)]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gated_add.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, t0, cnt in slices:
            prog.kernels[0].runtime_args[c.x][c.y] = [yr_loc.buffer_address(), sh_loc.buffer_address(), sg_tile.buffer_address(), out.buffer_address(), t0, cnt, int(sg_tile_off)]
    ttnn.generic_op([yr_loc, sh_loc, sg_tile, out], prog)
    return out


def gated_add_pack(yr_loc, sh_loc, sg_tile, *, sg_tile_off: int = 0, memory_config=None):
    """0-sem fused y = yr + sigmoid(sg[sg_tile_off, 0]) * sh packed directly to [1,1,32,ceil(kt/32)*32] L1."""
    import ttnn
    dev = yr_loc.device()
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(yr_loc.shape[-1])
    if H <= 0 or H % TILE != 0 or int(sh_loc.shape[-1]) != H:
        raise ValueError(f"gated_add_pack: invalid widths yr={tuple(yr_loc.shape)} sh={tuple(sh_loc.shape)}")
    if math.prod(tuple(yr_loc.shape)[:-1]) != 1 or math.prod(tuple(sh_loc.shape)[:-1]) != 1:
        raise ValueError("gated_add_pack: requires single-row inputs")
    if yr_loc.dtype != ttnn.bfloat16 or sh_loc.dtype != ttnn.bfloat16:
        raise ValueError("gated_add_pack: yr_loc and sh_loc must be bfloat16")
    if yr_loc.layout != ttnn.TILE_LAYOUT or sh_loc.layout != ttnn.TILE_LAYOUT or sg_tile.layout != ttnn.TILE_LAYOUT:
        raise ValueError("gated_add_pack: inputs must be TILE_LAYOUT")
    if sg_tile.dtype not in (ttnn.float32, ttnn.bfloat16):
        raise ValueError(f"gated_add_pack: sg_tile must be float32 or bfloat16, got {sg_tile.dtype}")
    sg_tiles = (
        math.prod(tuple(sg_tile.shape)[:-2])
        * math.ceil(int(sg_tile.shape[-2]) / TILE)
        * math.ceil(int(sg_tile.shape[-1]) / TILE)
    )
    if not (0 <= int(sg_tile_off) < sg_tiles):
        raise ValueError(f"gated_add_pack: sg_tile_off={sg_tile_off} out of range [0, {sg_tiles})")

    kt = H // TILE
    np_cnt = (kt + TILE - 1) // TILE
    sg_fp32 = 1 if sg_tile.dtype == ttnn.float32 else 0
    yr_dram = 1 if yr_loc.memory_config().buffer_type == ttnn.BufferType.DRAM else 0
    sh_dram = 1 if sh_loc.memory_config().buffer_type == ttnn.BufferType.DRAM else 0
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, TILE, np_cnt * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc
    )

    key = (
        "bh_gadd_pack",
        _dev_key(dev),
        kt,
        sg_fp32,
        yr_dram,
        sh_dram,
        str(yr_loc.memory_config()),
        str(sh_loc.memory_config()),
        str(sg_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, np_cnt)
    ya, sa, ga, oa = (
        yr_loc.buffer_address(),
        sh_loc.buffer_address(),
        sg_tile.buffer_address(),
        out.buffer_address(),
    )
    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        # Total L1 CBs per core: 2048 + 2048 + 4096 + 4160 + 2048 = 14,400 B (14.06 KiB).
        cbs = [
            _cb(cr, 0, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr, 1, ttnn.bfloat16, BF_TILE, 1),
            _cb(cr, 2, ttnn.float32, FP32_TILE, 1),
            _cb(cr, 3, ttnn.uint8, 4160, 1),
            _cb(cr, 16, ttnn.bfloat16, BF_TILE, 1),
        ]
        ct_r = [kt, sg_fp32, yr_dram, sh_dram]
        for t in (yr_loc, sh_loc, sg_tile):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for pt, c in enumerate(coords):
            rd[c.x][c.y] = [ya, sa, ga, pt, int(sg_tile_off)]
            wr[c.x][c.y] = [oa, pt]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        # The gate stays FP32. Through SrcA it would keep only 10 mantissa bits.
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gated_add_pack_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_gated_add_pack_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=[],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ccfg,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gated_add_pack_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for pt, c in enumerate(coords):
            prog.kernels[0].runtime_args[c.x][c.y] = [ya, sa, ga, pt, int(sg_tile_off)]
            prog.kernels[2].runtime_args[c.x][c.y] = [oa, pt]
    ttnn.generic_op([yr_loc, sh_loc, sg_tile, out], prog)
    return out


def local_max16(y_loc, v_loc: int, *, cores: int = 32):
    """16-core 0-sem exact TP4 local argmax over [1, 1, 1, >=v_loc] BF16 TILE -> [1, 1, 16, 16] uint32 RM."""
    import ttnn
    dev = y_loc.device()
    nt = (int(v_loc) + TILE - 1) // TILE
    nc = min(int(cores), nt)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, nc, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = ("bh_lmax16", _dev_key(dev), int(v_loc), nc, str(y_loc.memory_config()))
    prog = _PROGRAMS.get(key)
    coords = _grid_coords(dev, nc)
    q, rem = divmod(nt, nc)
    slices = []
    cur = 0
    for i in range(nc):
        cnt = q + (1 if i < rem else 0)
        slices.append((coords[i], i, cur, cnt))
        cur += cnt

    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(cr, 0, ttnn.uint8, 4224, 1)]
        ct_r = [int(v_loc)]
        for t in (y_loc, out):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd = ttnn.RuntimeArgs()
        for c, cid, t0, cnt in slices:
            rd[c.x][c.y] = [y_loc.buffer_address(), out.buffer_address(), cid, t0, cnt]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_local_max16.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, cid, t0, cnt in slices:
            prog.kernels[0].runtime_args[c.x][c.y] = [y_loc.buffer_address(), out.buffer_address(), cid, t0, cnt]
    ttnn.generic_op([y_loc, out], prog)
    return out



def global_pick16(m16_all, v_loc: int, nc: int, chips: int):
    """One-core greedy pick over gathered local_max16 records [1, 1, nc, 16 * chips] uint32 RM -> [1, 1, 1, 16]
    uint32 RM (word 0 = global token id = chip * v_loc + local column, word 1 = FP32 bits of its logit)."""
    import ttnn
    dev = m16_all.device()
    if int(m16_all.shape[-2]) != int(nc) or int(m16_all.shape[-1]) != 16 * int(chips):
        raise ValueError(f"global_pick16: records {tuple(m16_all.shape)} != [.., {nc}, {16 * chips}]")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = ("bh_gpick16", _dev_key(dev), int(v_loc), int(nc), int(chips), str(m16_all.memory_config()))
    prog = _PROGRAMS.get(key)
    if prog is None:
        coords = _grid_coords(dev, 1)
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(coords[0], coords[0])])
        cbs = [_cb(cr, 0, ttnn.uint8, int(nc) * 64 * int(chips) + 64, 1)]
        ct = [int(v_loc), int(nc), int(chips)]
        for t in (m16_all, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd = ttnn.RuntimeArgs()
        rd[coords[0].x][coords[0].y] = [m16_all.buffer_address(), out.buffer_address()]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_global_pick16.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = (prog, coords[0])
    else:
        prog, c0 = prog
        prog.kernels[0].runtime_args[c0.x][c0.y] = [m16_all.buffer_address(), out.buffer_address()]
    ttnn.generic_op([m16_all, out], prog)
    return out

def clamped_swiglu(gu, limit: float, *, clamp_after_silu: bool = False, memory_config=None):
    """Fused clamped SwiGLU for a [1, 1, 1, 2*I] BF16 gate/up row."""
    import struct, ttnn
    dev = gu.device()
    two_i = int(gu.shape[-1])
    assert two_i % 64 == 0, f"clamped_swiglu: width {two_i} must be multiple of 64"
    i_dim = two_i // 2
    nt = i_dim // 32
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, i_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    lim_bits = 0 if (limit is None or float(limit) <= 0.0) else struct.unpack("<I", struct.pack("<f", float(limit)))[0]
    key = ("bh_clamped_swiglu_v1", id(dev), nt, lim_bits, clamp_after_silu, str(gu.memory_config()), str(mc))
    prog = _PROGRAMS.get(key)
    a_gu = gu.buffer_address()
    a_out = out.buffer_address()
    g_sz = dev.compute_with_storage_grid_size()
    gx = int(g_sz.x)
    coords = [ttnn.CoreCoord(t % gx, t // gx) for t in range(nt)]
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, 2048, 1),
            _cb(crs, 1, ttnn.bfloat16, 2048, 1),
            _cb(crs, 16, ttnn.bfloat16, 2048, 1),
        ]
        ct_r = [nt] + list(ttnn.TensorAccessorArgs(gu).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        ct_c = [lim_bits, int(clamp_after_silu)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for t, c in enumerate(coords):
            rd[c.x][c.y] = [a_gu, t]
            wr[c.x][c.y] = [a_out, t]
            cp[c.x][c.y] = []
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_clamped_swiglu_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_clamped_swiglu_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_clamped_swiglu_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c, runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        for t, c in enumerate(coords):
            rd[c.x][c.y][0] = a_gu
            wr[c.x][c.y][0] = a_out
    ttnn.generic_op([gu, out], prog)
    return out


def reduce_add_rmsnorm_v2(
    y_all,
    x_res,
    w_norm,
    eps: float,
    *,
    cores: int | None = None,
    memory_config=None,
    packed=False,
):
    """Dual-NOC zero-copy direct-to-dense 0-sem Fused Reduce4 + Residual Add + RMSNorm -> (x_new, h_norm) in L1!"""
    import ttnn
    dev = y_all.device()
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(x_res.shape[-1])
    expected = ((H + 1023) // 1024) * TILE if packed else H
    assert int(y_all.shape[-1]) == 4 * expected and H % TILE == 0
    if (
        y_all.memory_config().buffer_type != ttnn.BufferType.L1
        or x_res.memory_config().buffer_type != ttnn.BufferType.L1
        or mc.buffer_type != ttnn.BufferType.L1
    ):
        if packed:
            raise ValueError("Packed RMSNorm requires interleaved L1 tensors")
        return reduce_add_rmsnorm(y_all, x_res, w_norm, eps, n_chips=4, cores=(cores or 16), memory_config=mc)

    kt = H // TILE
    np_cnt = (kt + 31) // 32
    # Partition each 32-tile group cleanly so EVERY core stays inside ONE single dense tile (my_pt = t0 >> 5)!
    if cores is None:
        nc_target = 10 if kt == 80 else (16 if kt == 128 else 16)
    else:
        nc_target = int(cores)
    slices = []
    # Split each dense tile group [g0, g1) into equal-sized chunks (e.g. 8 or 4 tiles/core)
    if kt == 80 and nc_target in (5, 10, 20):
        step = kt // nc_target
        for i in range(nc_target):
            slices.append((i * step, step))
    elif kt % nc_target == 0 and (kt // nc_target) <= 32 and all(((i * (kt // nc_target)) >> 5) == (((i + 1) * (kt // nc_target) - 1) >> 5) for i in range(nc_target)):
        step = kt // nc_target
        for i in range(nc_target):
            slices.append((i * step, step))
    else:
        # Generic boundary-safe partition (splits at 32-tile boundaries)
        for pt in range(np_cnt):
            g0 = pt * 32
            g1 = min(kt, g0 + 32)
            glen = g1 - g0
            step = 8 if glen >= 8 else glen
            pos = g0
            while pos < g1:
                cnt = min(step, g1 - pos)
                slices.append((pos, cnt))
                pos += cnt

    nc = len(slices)
    coords = _grid_coords(dev, nc)
    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_norm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_rar_v2", _dev_key(dev), H, nc, tuple(slices), packed,
        str(y_all.memory_config()), str(x_res.memory_config()), str(w_norm.memory_config()), str(mc),
    )
    prog = _PROGRAMS.get(key)
    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(H))
    ya, xa, wa = y_all.buffer_address(), x_res.buffer_address(), w_norm.buffer_address()
    oxa, oha = x_new.buffer_address(), h_norm.buffer_address()

    if prog is None:
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        max_own = max(cnt for _, cnt in slices)
        cbs = [
            _cb(cr, 0, ttnn.bfloat16, BF_TILE, np_cnt),         # cb_y0
            _cb(cr, 1, ttnn.bfloat16, BF_TILE, np_cnt),         # cb_y1
            _cb(cr, 2, ttnn.bfloat16, BF_TILE, np_cnt),         # cb_x
            _cb(cr, 3, ttnn.bfloat16, BF_TILE, np_cnt),         # cb_y2
            _cb(cr, 4, ttnn.bfloat16, BF_TILE, np_cnt),         # cb_y3
            _cb(cr, 5, ttnn.bfloat16, BF_TILE, 1),              # cb_w
            _cb(cr, 6, ttnn.bfloat16, BF_TILE, 1),              # cb_one
            _cb(cr, 7, ttnn.float32, FP32_TILE, np_cnt),        # cb_sq
            _cb(cr, 8, ttnn.float32, FP32_TILE, 1),             # cb_rsum
            _cb(cr, 9, ttnn.float32, FP32_TILE, 1),             # cb_f
            _cb(cr, 10, ttnn.bfloat16, BF_TILE, 1),             # cb_xnew
            _cb(cr, 16, ttnn.bfloat16, BF_TILE, 1),             # cb_out_x
            _cb(cr, 17, ttnn.bfloat16, BF_TILE, 1),             # cb_out_h
            _cb(cr, 18, ttnn.bfloat16, BF_TILE, 2 * max_own + 1), # cb_wscr
        ]
        ct_r = [kt, np_cnt, int(packed)]
        ct_w = [kt, np_cnt, int(packed)] + list(ttnn.TensorAccessorArgs(w_norm).get_compile_time_args())
        ct_c = [np_cnt]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, xa]
            wr[c.x][c.y] = [ya, wa, oxa, oha, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, eps_b, inv_k_b]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_rar_v2_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_rar_v2_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src_dense("bh_rar_v2_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr, compile_time_args=ct_c, runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=False,
                    ),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, (t0, cnt) in zip(coords, slices):
            prog.kernels[0].runtime_args[c.x][c.y] = [ya, xa]
            prog.kernels[1].runtime_args[c.x][c.y] = [ya, wa, oxa, oha, t0, cnt]
            prog.kernels[2].runtime_args[c.x][c.y] = [t0 >> 5, eps_b, inv_k_b]
    ttnn.generic_op([y_all, x_res, w_norm, x_new, h_norm], prog)
    return x_new, h_norm


def q38_gdn_rows(qkvz, decay, beta, start, rows):
    """Produce the same padded tiles as three row-major slice + tilize pairs."""
    import ttnn

    dev = qkvz.device()
    grid = dev.compute_with_storage_grid_size()
    n = min(130, grid.x * grid.y)
    inputs = [qkvz, decay, beta]
    outputs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), x.dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for x, shape in zip(inputs, ([1, 1, rows, 4096], [1, rows, 32], [1, rows, 32]))
    ]
    tensors = inputs + outputs
    key = ("q38_gdn_rows", _dev_key(dev), n, *(str(t.memory_config()) for t in inputs))
    prog = _PROGRAMS.get(key)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        ct = [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kernel = ttnn.KernelDescriptor(
            kernel_source=_src("q38_gdn_rows.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=crs, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ReaderConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[kernel], semaphores=[], cbs=[_cb(crs, 0, ttnn.uint32, 4096, 1)]
        )
        _PROGRAMS[key] = prog
    rt = prog.kernels[0].runtime_args
    args = [t.buffer_address() for t in tensors] + [start, rows]
    for i, c in enumerate(coords):
        rt[c.x][c.y] = [*args, i, n]
    ttnn.generic_op(tensors, prog)
    return outputs
