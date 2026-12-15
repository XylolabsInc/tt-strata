# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Zero-semaphore 100% hardware-FPU/SFPU multicore KDA decode step (32c Ling-3.2, 64c GLM-5.3) + L1 gated RMSNorm.
Replaces gdn_conv + kda_fscale_concat + gdn_verify(kda)
with two hardware-FPU/SFPU 0-semaphore ops.
Compatible 100% with gdn_conv conv_state_3d [1, 3, 3*ql] BF16 TILE and self.state [1, H_loc, 128, 128] FP32 TILE!
"""
from __future__ import annotations

import struct
from pathlib import Path
import torch

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096
KDIR = Path(__file__).parent / "cpp"

_SRCS: dict[str, str] = {}
_PROGS: dict[tuple, object] = {}


def _src(name: str) -> str:
    if name not in _SRCS:
        _SRCS[name] = (KDIR / name).read_text()
    return _SRCS[name]


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _grid_coords(dev, n: int):
    import ttnn
    g = dev.compute_with_storage_grid_size()
    assert n <= g.x * g.y, f"Need {n} cores, device has {g.x}x{g.y}"
    return [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n)]


def _cb(crs, idx: int, dt, page_bytes: int, pages: int):
    import ttnn
    return ttnn.CBDescriptor(
        total_size=page_bytes * pages,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page_bytes)],
    )


def pack_conv_taps_tiles(dev, cw_ranks: list[torch.Tensor], chips: int):
    """Pack per-rank conv weights [3*ql, 4] -> [1, 1, 32, 3*ql] BF16 TILE (rows 0..3 = w0..w3, rest 0)."""
    import ttnn
    per_rank = []
    for cw in cw_ranks:
        c_tot = int(cw.shape[0])
        assert c_tot % TILE == 0 and int(cw.shape[1]) == 4
        t = torch.zeros((1, 1, TILE, c_tot), dtype=torch.bfloat16)
        t[0, 0, :4, :] = cw.to(torch.bfloat16).T  # [4, 3*ql]
        per_rank.append(t)
    if chips <= 1:
        return ttnn.from_torch(
            per_rank[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    stacked = torch.cat(per_rank, dim=-1).contiguous()
    return ttnn.from_torch(
        stacked, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
    )


def pack_dt_ea_tiles(dev, dt_bias_full: torch.Tensor, exp_a_full: torch.Tensor, chips: int):
    """Pack per-rank dt_bias [qkv_dim] & exp_a [H] -> two [1, 1, 1, ql] FP32 TILE tensors (sharded across mesh)."""
    import ttnn
    qkv_dim = int(dt_bias_full.numel())
    H = int(exp_a_full.numel())
    D = qkv_dim // H
    assert D == 128 and qkv_dim % (TILE * chips) == 0
    dt_t = dt_bias_full.float().reshape(1, 1, 1, qkv_dim).contiguous()
    ea_t = exp_a_full.float().reshape(H, 1).expand(H, D).reshape(1, 1, 1, qkv_dim).contiguous()
    kw = {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if chips > 1 else {}
    dt_dev = ttnn.from_torch(dt_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
    ea_dev = ttnn.from_torch(ea_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
    return dt_dev, ea_dev


def kda_step_fused(
    all6,
    conv_state_3d,
    taps_tile,
    dt_tile,
    ea_tile,
    state,
    o_norm_w_3d,
    *,
    h_loc: int,
    eps: float = 1e-6,
    lower_bound: float = -5.0,
    out_mc=None,
):
    """Run 2-kernel 0-semaphore pure-hardware-FPU/SFPU multicore KDA decode step -> [1, 1, 1, ql] BF16 L1."""
    import os, ttnn
    if os.environ.get("STRATA_KDA_1PASS", "0") == "1":
        return kda_step_1pass(all6, conv_state_3d, taps_tile, dt_tile, ea_tile, state, o_norm_w_3d, h_loc=h_loc, eps=eps, lower_bound=lower_bound, out_mc=out_mc)
    dev = all6.device()
    ql = h_loc * 128
    qt = ql // TILE
    n_step = h_loc * 4
    o_raw = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, ql]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    eps_b = _f32_bits(eps)
    lb_b = _f32_bits(lower_bound)

    # --- Kernel 1: bh_kda_step (h_loc * 4 cores, pure FPU/SFPU!) ---
    coords1 = _grid_coords(dev, n_step)
    key1 = (
        "bh_kda_step_v8", id(dev), qt, eps_b, lb_b,
        str(all6.memory_config()), str(conv_state_3d.memory_config()),
        str(taps_tile.memory_config()), str(dt_tile.memory_config()),
        str(ea_tile.memory_config()), str(state.memory_config()), str(o_raw.memory_config()),
    )
    p1 = _PROGS.get(key1)
    a_all6, a_cs, a_tp, a_dt, a_ea, a_st, a_or = (
        all6.buffer_address(), conv_state_3d.buffer_address(), taps_tile.buffer_address(),
        dt_tile.buffer_address(), ea_tile.buffer_address(), state.buffer_address(), o_raw.buffer_address(),
    )
    if p1 is None:
        crs1 = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords1])
        cbs1 = [
            _cb(crs1, 0, ttnn.float32, FP32_TILE, 4),   # cb_s0
            _cb(crs1, 1, ttnn.bfloat16, BF_TILE, 9),    # cb_win
            _cb(crs1, 2, ttnn.bfloat16, BF_TILE, 9),    # cb_tap
            _cb(crs1, 3, ttnn.bfloat16, BF_TILE, 4),    # cb_f
            _cb(crs1, 4, ttnn.float32, FP32_TILE, 4),   # cb_dt
            _cb(crs1, 5, ttnn.float32, FP32_TILE, 4),   # cb_ea
            _cb(crs1, 6, ttnn.bfloat16, BF_TILE, 1),    # cb_b
            _cb(crs1, 7, ttnn.float32, FP32_TILE, 3),   # cb_c
            _cb(crs1, 8, ttnn.uint8, 20480, 1),         # cb_scr
            _cb(crs1, 12, ttnn.float32, FP32_TILE, 1),  # cb_sc1
            _cb(crs1, 13, ttnn.float32, FP32_TILE, 1),  # cb_tmp1
            _cb(crs1, 14, ttnn.float32, FP32_TILE, 4),  # cb_sd_mm
            _cb(crs1, 15, ttnn.float32, FP32_TILE, 1),  # cb_o
            _cb(crs1, 16, ttnn.float32, FP32_TILE, 4),  # cb_tmp
            _cb(crs1, 17, ttnn.float32, FP32_TILE, 4),  # cb_q
            _cb(crs1, 18, ttnn.float32, FP32_TILE, 4),  # cb_k
            _cb(crs1, 19, ttnn.float32, FP32_TILE, 1),  # cb_v
            _cb(crs1, 20, ttnn.float32, FP32_TILE, 4),  # cb_sq
            _cb(crs1, 21, ttnn.float32, FP32_TILE, 4),  # cb_sc
            _cb(crs1, 22, ttnn.float32, FP32_TILE, 4),  # cb_qr
            _cb(crs1, 23, ttnn.float32, FP32_TILE, 4),  # cb_kr
            _cb(crs1, 24, ttnn.float32, FP32_TILE, 4),  # cb_kc
            _cb(crs1, 25, ttnn.float32, FP32_TILE, 4),  # cb_e
            _cb(crs1, 26, ttnn.float32, FP32_TILE, 1),  # cb_bt
            _cb(crs1, 27, ttnn.float32, FP32_TILE, 4),  # cb_sd
            _cb(crs1, 28, ttnn.float32, FP32_TILE, 1),  # cb_kv
            _cb(crs1, 29, ttnn.float32, FP32_TILE, 1),  # cb_dl
            _cb(crs1, 30, ttnn.float32, FP32_TILE, 4),  # cb_sn
            _cb(crs1, 31, ttnn.float32, FP32_TILE, 4),  # cb_sout
        ]
        ct_r = [qt]
        for t in (all6, conv_state_3d, taps_tile, dt_tile, ea_tile):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = []
        for t in (state, o_raw):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra_r = ttnn.RuntimeArgs()
        ra_w = ttnn.RuntimeArgs()
        for idx, c in enumerate(coords1):
            hh, vc = divmod(idx, 4)
            ra_r[c.x][c.y] = [a_all6, a_cs, a_tp, a_dt, a_ea, hh, vc]
            ra_w[c.x][c.y] = [a_st, a_or, hh, vc]
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for cb_i in (0, 4, 5, 19, 25, 26, 27, 28):
            utd[cb_i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        ccfg.unpack_to_dest_mode = utd
        p1 = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_step_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs1, compile_time_args=ct_r, runtime_args=ra_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_step_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs1, compile_time_args=[eps_b, lb_b], runtime_args=ttnn.RuntimeArgs(),
                    config=ccfg,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_step_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs1, compile_time_args=ct_w, runtime_args=ra_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs1,
        )
        _PROGS[key1] = p1
    else:
        ra_r, ra_w = p1.kernels[0].runtime_args, p1.kernels[2].runtime_args
        for idx, c in enumerate(coords1):
            hh, vc = divmod(idx, 4)
            r = ra_r[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5], r[6] = a_all6, a_cs, a_tp, a_dt, a_ea, hh, vc
            w = ra_w[c.x][c.y]
            w[0], w[1], w[2], w[3] = a_st, a_or, hh, vc

    ttnn.generic_op([all6, conv_state_3d, taps_tile, dt_tile, ea_tile, state, o_raw], p1)

    # --- Kernel 2: bh_kda_gnorm (h_loc cores, pure FPU/SFPU, 100% L1!) ---
    mc_out = out_mc or ttnn.L1_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, ql]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out
    )
    coords2 = _grid_coords(dev, h_loc)
    g_tile_off = 4 * qt
    key2 = (
        "bh_kda_gnorm_v8", id(dev), h_loc, eps_b,
        str(o_raw.memory_config()), str(all6.memory_config()),
        str(o_norm_w_3d.memory_config()), str(mc_out),
    )
    p2 = _PROGS.get(key2)
    a_nw, a_y = o_norm_w_3d.buffer_address(), y.buffer_address()
    if p2 is None:
        crs2 = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords2])
        cbs2 = [
            _cb(crs2, 0, ttnn.float32, FP32_TILE, 4),   # cb_o
            _cb(crs2, 1, ttnn.bfloat16, BF_TILE, 4),    # cb_g
            _cb(crs2, 2, ttnn.bfloat16, BF_TILE, 4),    # cb_w
            _cb(crs2, 3, ttnn.float32, FP32_TILE, 2),   # cb_c
            _cb(crs2, 16, ttnn.float32, FP32_TILE, 4),  # cb_sq
            _cb(crs2, 17, ttnn.float32, FP32_TILE, 1),  # cb_tmp
            _cb(crs2, 18, ttnn.float32, FP32_TILE, 1),  # cb_inv
            _cb(crs2, 19, ttnn.bfloat16, BF_TILE, 4),   # cb_y
            _cb(crs2, 20, ttnn.float32, FP32_TILE, 4),  # cb_ow
            _cb(crs2, 21, ttnn.float32, FP32_TILE, 4),  # cb_sg
        ]
        ct2_r = []
        for t in (o_raw, all6, o_norm_w_3d):
            ct2_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct2_w = list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ra2_r, ra2_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for hh, c in enumerate(coords2):
            ra2_r[c.x][c.y] = [a_or, a_all6, a_nw, hh, g_tile_off]
            ra2_w[c.x][c.y] = [a_y, hh]
        utd2 = [ttnn.UnpackToDestMode.Default] * 64
        # All gnorm inputs use FPU mul_tiles / Default unpack
        ccfg2 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        ccfg2.unpack_to_dest_mode = utd2
        p2 = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_gnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs2, compile_time_args=ct2_r, runtime_args=ra2_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_gnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs2, compile_time_args=[eps_b], runtime_args=ttnn.RuntimeArgs(),
                    config=ccfg2,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_gnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs2, compile_time_args=ct2_w, runtime_args=ra2_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs2,
        )
        _PROGS[key2] = p2
    else:
        ra2_r, ra2_w = p2.kernels[0].runtime_args, p2.kernels[2].runtime_args
        for hh, c in enumerate(coords2):
            r = ra2_r[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4] = a_or, a_all6, a_nw, hh, g_tile_off
            w = ra2_w[c.x][c.y]
            w[0], w[1] = a_y, hh

    ttnn.generic_op([o_raw, all6, o_norm_w_3d, y], p2)
    ttnn.deallocate(o_raw)
    return y


def kda_step_1pass(
    all6,
    conv_state_3d,
    taps_tile,
    dt_tile,
    ea_tile,
    state,
    o_norm_w_3d,
    *,
    h_loc: int,
    eps: float = 1e-6,
    lower_bound: float = -5.0,
    out_mc=None,
):
    """Single-kernel 0-semaphore H_loc-core fused KDA + GatedRMSNorm -> [1, 1, 1, ql] BF16 L1!"""
    import ttnn
    dev = all6.device()
    ql = h_loc * 128
    qt = ql // TILE
    mc = out_mc or ttnn.L1_MEMORY_CONFIG
    y_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, ql]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    coords = _grid_coords(dev, h_loc)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    eps_b = _f32_bits(eps)
    lb_b  = _f32_bits(lower_bound)

    key = (
        "bh_kda_1pass_v1", id(dev), h_loc, eps_b, lb_b,
        str(all6.memory_config()), str(conv_state_3d.memory_config()),
        str(taps_tile.memory_config()), str(dt_tile.memory_config()),
        str(ea_tile.memory_config()), str(state.memory_config()),
        str(o_norm_w_3d.memory_config()), str(y_out.memory_config()),
    )
    prog = _PROGS.get(key)
    a_all6 = all6.buffer_address()
    a_cs   = conv_state_3d.buffer_address()
    a_taps = taps_tile.buffer_address()
    a_dt   = dt_tile.buffer_address()
    a_ea   = ea_tile.buffer_address()
    a_ow   = o_norm_w_3d.buffer_address()
    a_st   = state.buffer_address()
    a_y    = y_out.buffer_address()

    if prog is None:
        BF, FP = 2048, 4096
        cbs = [
            _cb(crs, 0,  ttnn.float32,  FP, 8),
            _cb(crs, 1,  ttnn.bfloat16, BF, 12),
            _cb(crs, 2,  ttnn.bfloat16, BF, 12),
            _cb(crs, 3,  ttnn.bfloat16, BF, 4),
            _cb(crs, 4,  ttnn.float32,  FP, 4),
            _cb(crs, 5,  ttnn.float32,  FP, 4),
            _cb(crs, 6,  ttnn.bfloat16, BF, 1),
            _cb(crs, 7,  ttnn.float32,  FP, 3),
            _cb(crs, 8,  ttnn.uint8,    5120, 1),
            _cb(crs, 9,  ttnn.bfloat16, BF, 4),
            _cb(crs, 10, ttnn.bfloat16, BF, 4),
            _cb(crs, 11, ttnn.float32,  FP, 4),
            _cb(crs, 12, ttnn.float32,  FP, 1),
            _cb(crs, 13, ttnn.float32,  FP, 1),
            _cb(crs, 14, ttnn.float32,  FP, 4),
            _cb(crs, 15, ttnn.float32,  FP, 4),
            _cb(crs, 16, ttnn.float32,  FP, 4),
            _cb(crs, 17, ttnn.float32,  FP, 4),
            _cb(crs, 18, ttnn.float32,  FP, 4),
            _cb(crs, 19, ttnn.float32,  FP, 4),
            _cb(crs, 20, ttnn.float32,  FP, 4),
            _cb(crs, 21, ttnn.float32,  FP, 4),
            _cb(crs, 22, ttnn.float32,  FP, 4),
            _cb(crs, 23, ttnn.float32,  FP, 1),
            _cb(crs, 24, ttnn.float32,  FP, 4),
            _cb(crs, 25, ttnn.float32,  FP, 1),
            _cb(crs, 26, ttnn.float32,  FP, 1),
            _cb(crs, 27, ttnn.float32,  FP, 4),
            _cb(crs, 28, ttnn.float32,  FP, 4),
            _cb(crs, 29, ttnn.float32,  FP, 4),
            _cb(crs, 30, ttnn.float32,  FP, 8),
            _cb(crs, 31, ttnn.bfloat16, BF, 4),
        ]
        ct_r = [qt]
        for t in (all6, conv_state_3d, taps_tile, dt_tile, ea_tile, o_norm_w_3d):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = []
        for t in (state, y_out):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [eps_b, lb_b]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(coords):
            rd[c.x][c.y] = [a_all6, a_cs, a_taps, a_dt, a_ea, a_ow, h]
            wr[c.x][c.y] = [a_st, a_y, h]
            cp[c.x][c.y] = []
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 4, 5, 18, 22, 23, 24, 25):
            utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_1pass_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_1pass_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_1pass_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c, runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        for h, c in enumerate(coords):
            r = rd[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5], r[6] = a_all6, a_cs, a_taps, a_dt, a_ea, a_ow, h
            w = wr[c.x][c.y]
            w[0], w[1], w[2] = a_st, a_y, h
    ttnn.generic_op([all6, conv_state_3d, taps_tile, dt_tile, ea_tile, o_norm_w_3d, state, y_out], prog)
    return y_out
