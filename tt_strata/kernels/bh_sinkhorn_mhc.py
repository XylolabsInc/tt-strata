#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Python wrapper for 1-core Blackhole BRISC Sinkhorn-Knopp mHC kernel."""

from __future__ import annotations

from pathlib import Path
import ttnn

KERNELS = Path(__file__).parent / "cpp"
_KERNEL_SRC = (KERNELS / "bh_sinkhorn_mhc.cpp").read_text()
_PROGRAMS: dict = {}


def sinkhorn_mhc_4x4(proj_f32_tile, params_f32_rm, *, iters: int = 20):
    """Fused 1-core BRISC Sinkhorn-Knopp mHC for hc=4.

    Inputs:
      proj_f32_tile: [1, 1, 1, 32] FP32 TILE (row 0 cols 0..23 = pre(4), post(4), comb(16))
      params_f32_rm: [1, 1, 1, 32] FP32 ROW_MAJOR (base(24), pre_s, post_s, comb_s, hc_eps, 0..0)
    Returns:
      (pre_row [1,1,1,4] BF16 TILE, post_col [1,1,4,1] BF16 TILE, comb_t [1,1,4,4] BF16 TILE)
    """
    dev = proj_f32_tile.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    out_pre = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    out_post = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    out_comb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_sinkhorn_mhc_4x4",
        id(dev),
        int(iters),
        str(proj_f32_tile.memory_config()),
        str(params_f32_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    rt = [
        proj_f32_tile.buffer_address(),
        params_f32_rm.buffer_address(),
        out_pre.buffer_address(),
        out_post.buffer_address(),
        out_comb.buffer_address(),
    ]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [
            ttnn.CBDescriptor(
                total_size=4 * 4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
                ],
            )
        ]
        ct = [int(iters)]
        for t in (proj_f32_tile, params_f32_rm, out_pre, out_post, out_comb):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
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

    ttnn.generic_op([proj_f32_tile, params_f32_rm, out_pre, out_post, out_comb], prog)
    return out_pre, out_post, out_comb


_BATCH_SRC = None


def sinkhorn_mhc_4x4_batch(proj_f32_tile, params_f32_rm, *, t_pad: int, iters: int = 20):
    """Multicore batched BRISC Sinkhorn-20 mHC for t_pad rows -> mhc_out [24, 1, t_pad, 1] BF16 TILE."""
    global _BATCH_SRC
    if _BATCH_SRC is None:
        _BATCH_SRC = (KERNELS / "bh_sinkhorn_mhc_batch.cpp").read_text()

    assert t_pad % 32 == 0 and t_pad >= 32
    rt_total = t_pad // 32
    dev = proj_f32_tile.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([24, 1, t_pad, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    ncores = min(rt_total, g.x * g.y)
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:ncores]
    q, rem = divmod(rt_total, ncores)
    spans = []
    r0 = 0
    for i, c in enumerate(all_cores):
        rc = q + (1 if i < rem else 0)
        spans.append((c, r0, rc))
        r0 += rc

    key = ("bh_sinkhorn_mhc_4x4_batch", id(dev), int(iters), int(t_pad))
    prog = _PROGRAMS.get(key)
    p_a, par_a, o_a = proj_f32_tile.buffer_address(), params_f32_rm.buffer_address(), out.buffer_address()
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores])
        cbs = [
            ttnn.CBDescriptor(
                total_size=16 * 4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
                ],
            )
        ]
        ct = [int(iters)]
        for t in (proj_f32_tile, params_f32_rm, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, rs, rc in spans:
            ra[c.x][c.y] = [p_a, par_a, o_a, rt_total, rs, rc]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_BATCH_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct, runtime_args=ra, config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        ra = prog.kernels[0].runtime_args
        for c, rs, rc in spans:
            ra[c.x][c.y] = [p_a, par_a, o_a, rt_total, rs, rc]

    ttnn.generic_op([proj_f32_tile, params_f32_rm, out], prog)
    return out


_FUSED_COL_SRC: dict[str, str] = {}
_FUSED_INJ_SRC: str | None = None


def _col_source(role_define: str) -> str:
    if role_define not in _FUSED_COL_SRC:
        txt = (KERNELS / "bh_glm53_mhc_collapse.cpp").read_text()
        if '#include "strata_compat.h"' in txt:
            compat = (KERNELS / "strata_compat.h").read_text()
            txt = txt.replace('#include "strata_compat.h"', compat)
        _FUSED_COL_SRC[role_define] = f"#define {role_define} 1\n{txt}"
    return _FUSED_COL_SRC[role_define]


def _inj_source() -> str:
    global _FUSED_INJ_SRC
    if _FUSED_INJ_SRC is None:
        _FUSED_INJ_SRC = (KERNELS / "bh_glm53_mhc_inject.cpp").read_text()
    return _FUSED_INJ_SRC


def _mhc16_cores(dev):
    coords = [ttnn.CoreCoord(x, y) for y in range(2) for x in range(8)]
    return coords, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))])


def glm53_mhc_collapse_fused(hyper_4xh, fn_sh, params_f32_rm, *, iters: int = 20, rms_eps: float = 1e-5):
    """16-core fused RMSNorm + fn_t matmul + Sinkhorn-20 + 4-stream collapse (replaces 15 TT-NN ops -> 1 op!).

    Inputs:
      hyper_4xh:     [1, 1, 4, 4096] BF16 TILE
      fn_sh:         [1, 1, 16384, 32] BF16 TILE (permuted [16 cores, 4 streams, 8 tiles, 32, 32])
      params_f32_rm: [1, 1, 1, 32] FP32 RM
    Returns:
      (mhc_pack [1, 1, 1, 32] FP32 RM, collapsed [1, 1, 1, 4096] BF16 TILE)
    """
    import struct
    dev = hyper_4xh.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    collapsed = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 4096]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    mhc_pack = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    eps_bits = struct.unpack("<I", struct.pack("<f", float(rms_eps)))[0]
    key = ("bh_glm53_mhc_collapse_fused", id(dev), int(iters), eps_bits)
    prog = _PROGRAMS.get(key)
    coords, cores = _mhc16_cores(dev)
    noc_xy = []
    for c in coords:
        nc = dev.worker_core_from_logical_core(c)
        noc_xy.append((int(nc.x) << 16) | int(nc.y))
    c0_x = noc_xy[0] >> 16
    c0_y = noc_xy[0] & 0xFFFF

    h_a, fn_a, par_a, col_a, pk_a = (
        hyper_4xh.buffer_address(), fn_sh.buffer_address(), params_f32_rm.buffer_address(),
        collapsed.buffer_address(), mhc_pack.buffer_address(),
    )

    if prog is None:
        def _cb(idx, dt, ps, npg):
            return ttnn.CBDescriptor(
                total_size=ps * npg, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )
        cbs = [
            _cb(0, ttnn.bfloat16, 2048, 8),
            _cb(1, ttnn.bfloat16, 2048, 32),
            _cb(2, ttnn.bfloat16, 2048, 32),
            _cb(3, ttnn.float32, 4096, 1),
            _cb(4, ttnn.float32, 64, 1),
            _cb(5, ttnn.float32, 4096, 1),
            _cb(6, ttnn.bfloat16, 2048, 8),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0),
        ]
        ct_r = []
        for t in (hyper_4xh, fn_sh):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [int(iters), eps_bits]
        for t in (params_f32_rm, collapsed, mhc_pack):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cid, c in enumerate(coords):
            rd[c.x][c.y] = [h_a, fn_a, cid]
            w_args = [par_a, col_a, pk_a, cid, c0_x, c0_y]
            if cid == 0:
                w_args.extend(noc_xy)
            wr[c.x][c.y] = w_args
            cp[c.x][c.y] = []
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_col_source("MHC_COL_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_col_source("MHC_COL_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_col_source("MHC_COL_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=[], runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for cid, c in enumerate(coords):
            rd[c.x][c.y] = [h_a, fn_a, cid]
            w_args = [par_a, col_a, pk_a, cid, c0_x, c0_y]
            if cid == 0:
                w_args.extend(noc_xy)
            wr[c.x][c.y] = w_args

    ttnn.generic_op([hyper_4xh, fn_sh, params_f32_rm, collapsed, mhc_pack], prog)
    return mhc_pack, collapsed


def glm53_mhc_inject_fused(hyper_4xh, branch_1xh, mhc_pack):
    """16-core fused 4-stream mHC residual inject (replaces 3 TT-NN ops with 1 op)."""
    dev = hyper_4xh.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 4096]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    coords, cores = _mhc16_cores(dev)
    key = ("bh_glm53_mhc_inject_fused", id(dev))
    prog = _PROGRAMS.get(key)
    h_a, b_a, p_a, o_a = hyper_4xh.buffer_address(), branch_1xh.buffer_address(), mhc_pack.buffer_address(), out.buffer_address()

    if prog is None:
        cbs = [
            ttnn.CBDescriptor(
                total_size=13 * 4096, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)],
            )
        ]
        ct = []
        for t in (hyper_4xh, branch_1xh, mhc_pack, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for cid, c in enumerate(coords):
            ra[c.x][c.y] = [h_a, b_a, p_a, o_a, cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_inj_source(),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct, runtime_args=ra, config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        ra = prog.kernels[0].runtime_args
        for cid, c in enumerate(coords):
            ra[c.x][c.y] = [h_a, b_a, p_a, o_a, cid]

    ttnn.generic_op([hyper_4xh, branch_1xh, mhc_pack, out], prog)
    return out
