# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% On-NPU Batched Expert-Grouped Strata BFP4_R MoE Prefill for Blackhole (EP1 / EP2 / EP4).

Reuses the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 DRAM weight tensors as decode (zero extra DRAM weights!).
Eliminates the 512x serial token loop during pp512 by:
  1) 1-core BRISC local-expert bucketing (bh_moe_bucket.cpp) -> <=32 tokens/bucket
  2) Batched FWHT-128 via 1 TT-NN matmul
  3) 80-core batched 32-row BFP4_R gate_up + SwiGLU (strata_moe_gu_bfp4_batch.cpp)
  4) Batched FWHT-128 on H_bkt via 1 TT-NN matmul
  5) 80-core batched 32-row BFP4_R down_proj (strata_moe_dn_bfp4_batch.cpp)
  6) 80-core direct TILE->TILE weighted FP32 scatter-add (bh_moe_scatter.cpp)
"""

from __future__ import annotations

import math
import os
import struct
import sys
import ttnn

from tt_strata.format.mckp_metadata import BATCHED_MCKP_CODECS, MAX_PREFILL_BUCKETS, MAX_PREFILL_TOKENS
from tt_strata.format.tensix_format import CODEC_NAME, CODEC_S2K, CODEC_S3K
from tt_strata.kernels import bucket_layout as bkl
from tt_strata.kernels import mckp_dispatch
from tt_strata.kernels import scatter_mm_layout as sml
from tt_strata.kernels import strata_moe as sm
from tt_strata.kernels._source import path_in_use
from tt_strata.kernels.strata_moe import _uses_trits
from tt_strata.kernels.strata_moe_tp4i import mckp_bucket_capacity

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096
U32_TILE = 4096
BFP4_TB = 576
BFP8_TB = 1088

_SOURCES: dict[tuple[str, str], str] = {}
_PROGRAMS: dict = {}


def _source(filename: str, role_define: str | None = None) -> str:
    key = (filename, role_define or "")
    if key not in _SOURCES:
        txt = sm._kernel_text(filename)
        _SOURCES[key] = f"#define {role_define} 1\n{txt}" if role_define else txt
    return _SOURCES[key]


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _accessor_args(*tensors):
    return tuple(arg for tensor in tensors for arg in ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def _bucket_upper_bound(P, assignments):
    """Bound the number of local buckets given at most `assignments` routes."""
    global_experts = int(P["E"])
    chips = int(P.get("chips", 1))
    local = int(P.get("E_loc", global_experts))
    # Appended experts can all land on one rank, even for an uneven decode-only
    # EP image whose E_loc records the actual largest routed expert count.
    local += max(int(P.get("mckp_decode_only", 0)), global_experts - local * chips)
    active = min(local, global_experts, assignments)
    return active + (assignments - active) // TILE


def _check_bucket_capacity(hdr, max_buckets):
    # Read only the 128-byte header on each rank. The kernel flags an overflow
    # and publishes no buckets on the rank where it occurred.
    for rank, shard in enumerate(ttnn.get_device_tensors(hdr)):
        needed = int(ttnn.to_torch(shard).reshape(-1)[2])
        if needed > max_buckets:
            raise ValueError(
                f"Strata MoE prefill rank {rank} needs {needed} expert buckets, capacity is {max_buckets}. "
                "Use smaller prompt pieces."
            )


def _fwht128_batched_tile(
    x_tile, h128, *, rows_pad: int, dim: int, tiled_output: bool = False, deallocate_input: bool = False,
    tile_view: bool = False, tile_groups: int | None = None, l1_output: bool = False,
):
    """Apply FWHT independently to each 128-column group of a padded batch."""
    n_blk = dim // 128
    mat_shape = (1, rows_pad // TILE, TILE * n_blk, 128)
    out_shape = (1, 1, rows_pad, dim)
    env_tile_fwht = os.environ.get("STRATA_TILE_FWHT")
    want_tile_view = (env_tile_fwht == "1") if env_tile_fwht in ("0", "1") else bool(tile_view)
    tile_view = (
        want_tile_view
        and rows_pad % TILE == dim % 128 == 0
        and tuple(x_tile.shape) == out_shape
        and x_tile.layout == ttnn.TILE_LAYOUT
        and not x_tile.memory_config().is_sharded()
    )
    placement = {}
    if tile_view:
        path_in_use("STRATA_TILE_FWHT")
        if tile_groups is not None:
            # A group must contain whole 32-row tiles. Grouping can
            # affect matmul rounding, so only opt in for measured shapes.
            vectors = rows_pad * n_blk
            if tile_groups < 1 or vectors % (TILE * tile_groups):
                raise ValueError("Each Hadamard group must contain whole tiles")
            mat_shape = (1, tile_groups, vectors // tile_groups, 128)
        if l1_output and tiled_output:
            placement["memory_config"] = ttnn.L1_MEMORY_CONFIG
        # Four consecutive tiles cover 32 independent 128-element vectors.
        # The view permutes whole vectors. The inverse view undoes this
        # permutation because the same matrix acts on every vector.
        t_in = ttnn.experimental.view(x_tile, mat_shape)
    else:
        rm = ttnn.to_layout(x_tile, ttnn.ROW_MAJOR_LAYOUT)
        if deallocate_input:
            # The row-major copy now owns the data. Free the bucket before retiling.
            ttnn.deallocate(x_tile)
        r4 = ttnn.reshape(rm, mat_shape)
        t_in = ttnn.to_layout(r4, ttnn.TILE_LAYOUT)
        ttnn.deallocate(rm)
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    t_out = ttnn.matmul(t_in, h128, compute_kernel_config=ck, **placement)
    if tile_view:
        # t_in aliases x_tile until matmul consumes it.
        if deallocate_input:
            ttnn.deallocate(x_tile)
        out = ttnn.experimental.view(t_out, out_shape)
        if tiled_output:
            return out
        rm_o = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(t_out)
        return rm_o
    ttnn.deallocate(t_in)
    rm_o = ttnn.to_layout(t_out, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(t_out)
    out = ttnn.reshape(rm_o, out_shape)
    if not tiled_output:
        return out
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    ttnn.deallocate(out)
    return tiled


def bucket_local_experts(ids_rm, w_rm, P: dict, *, T: int, k: int, max_buckets: int, padded_rows: int | None = None):
    """1-core BRISC on-NPU local expert bucketer -> (bkt_hdr, bkt_desc, bkt_w)."""
    dev = ids_rm.device()
    E, banks = int(P["E"]), int(P["banks"])
    max_tokens = ((int(T) + TILE - 1) // TILE) * TILE if padded_rows is None else int(padded_rows)
    if not (
        1 <= E <= bkl.MAX_BUCKET_EXPERTS
        and 1 <= T <= max_tokens <= MAX_PREFILL_TOKENS
        and max_tokens % TILE == 0
        and 1 <= k <= 32
        and 1 <= max_buckets <= MAX_PREFILL_BUCKETS
    ):
        raise ValueError(
            f"Invalid Strata bucket dimensions E={E}, T={T}, padded_rows={max_tokens}, k={k}, capacity={max_buckets}"
        )
    lay = bkl.bucket_scratch_layout(max_tokens, int(max_buckets), E)
    scr_pages = lay["pages"]
    check_capacity = _bucket_upper_bound(P, T * k) > max_buckets
    if check_capacity and ttnn.is_trace_capture_active(dev):
        raise ValueError("Strata MoE bucket capacity cannot be verified during trace capture. Use smaller prompt pieces.")
    hdr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    desc = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, max_buckets, 64]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    bw = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, max_buckets, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    key = (
        "bh_moe_bucket", id(dev), E, k, banks, int(max_buckets), max_tokens, scr_pages,
        str(ids_rm.memory_config()), str(w_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    rt = [
        ids_rm.buffer_address(), w_rm.buffer_address(), P["gu_meta"].buffer_address(),
        hdr.buffer_address(), desc.buffer_address(), bw.buffer_address(), int(T),
    ]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [_cb(cores, 0, ttnn.uint32, bkl.SCR_PAGE, scr_pages)]
        ct = [E, int(k), banks, int(max_buckets), max_tokens, scr_pages]
        for t in (ids_rm, w_rm, P["gu_meta"], hdr, desc, bw):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("bh_moe_bucket.cpp"),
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

    ttnn.generic_op([ids_rm, w_rm, P["gu_meta"], hdr, desc, bw], prog)
    if check_capacity:
        try:
            _check_bucket_capacity(hdr, max_buckets)
        except Exception:
            for tensor in (hdr, desc, bw):
                ttnn.deallocate(tensor)
            raise
    return hdr, desc, bw


def _gate_up_bfp4_batch(x_rot_rm, P: dict, hdr, desc, *, max_buckets: int, exp_cpb: int = 10,
                        swiglu_limit: float | None = None, clamp_after_silu: bool = False):
    dev = x_rot_rm.device()
    H, I, banks = int(P["H"]), int(P["I"]), int(P["banks"])
    kt, pairs = H // TILE, I // TILE
    kw = 8
    nc = 6
    assert kt % kw == 0
    lim_bits = 0 if (swiglu_limit is None or swiglu_limit <= 0.0) else struct.unpack("<I", struct.pack("<f", float(swiglu_limit)))[0]

    h_bkt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * TILE, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    work = sm._place_cores(dev, banks, exp_cpb)
    gu_ps = int(P.get("gu_ps", 1))
    key = ("strata_bgu_bfp4", id(dev), H, I, banks, exp_cpb, max_buckets, lim_bits, gu_ps, clamp_after_silu)
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        x_row_bytes = kt * 64
        scr_pages = (1024 + 32 * x_row_bytes + 4095) // 4096
        w_step = kw * nc
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
            _cb(cores, 2, ttnn.bfloat4_b, BFP4_TB, w_step),
            _cb(cores, 10, ttnn.bfloat16, BF_TILE, 4),
            _cb(cores, 11, ttnn.uint32, 4096, scr_pages),
            _cb(cores, 12, ttnn.uint32, 4096, 1),
            _cb(cores, 13, ttnn.bfloat4_b, BFP4_TB, w_step),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, 6),
        ]
        ct_r = [kt, kw, nc, exp_cpb, banks, pairs, gu_ps]
        for t in (x_rot_rm, P["gu_meta"], hdr, desc):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [exp_cpb, banks, pairs, gu_ps]
        for t in (h_bkt, hdr, desc):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [kt, kw, lim_bits, gu_ps, int(clamp_after_silu)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, b, j in work:
            rd[c.x][c.y] = [x_rot_rm.buffer_address(), P["gu"].buffer_address(), P["gu_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, j, b & 3]
            wr[c.x][c.y] = [h_bkt.buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, j]
            cp[c.x][c.y] = []
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_c, runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=sm._moe_fidelity(), math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for c, b, j in work:
            rd[c.x][c.y] = [x_rot_rm.buffer_address(), P["gu"].buffer_address(), P["gu_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, j, b & 3]
            wr[c.x][c.y] = [h_bkt.buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, j]

    ttnn.generic_op([x_rot_rm, P["gu"], P["gu_meta"], hdr, desc, h_bkt], prog)
    return h_bkt


def _down_bfp4_batch(h_rot_bkt, P: dict, hdr, desc, *, max_buckets: int):
    dev = h_rot_bkt.device()
    H, I, banks, cpb = int(P["H"]), int(P["I"]), int(P["banks"]), int(P["dn_cpb"])
    it, ht = I // TILE, H // TILE
    # With a single output column there is no interleaving across cores.
    # Deliver the same twenty K tiles in order in one 11,520-byte request.
    whole = (
        os.environ.get("STRATA_Q38_PP_COLUMN") == "1"
        and (H, I, banks, P.get("chips")) == (2560, 640, 8, 4)
        and max(nc for _, _, nc, _ in P["core_slices"]) == 1
    )
    if whole:
        path_in_use("STRATA_Q38_PP_COLUMN")
    kw = it if whole else 4
    assert it % kw == 0
    core_slices = P["core_slices"]
    max_nc = max(s[2] for s in core_slices)
    assert max_nc <= 4

    y_bkt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * TILE, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    work = sm._place_cores(dev, banks, cpb)
    key = ("strata_bdn_bfp4", id(dev), H, I, banks, cpb, max_buckets, kw, str(h_rot_bkt.memory_config()))
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        w_step = kw * max_nc
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, it),
            _cb(cores, 2, ttnn.bfloat4_b, BFP4_TB, w_step),
            _cb(cores, 10, ttnn.bfloat16, BF_TILE, 2),
            _cb(cores, 11, ttnn.uint32, 4096, 1),
            _cb(cores, 12, ttnn.uint32, 4096, 1),
            _cb(cores, 13, ttnn.bfloat4_b, BFP4_TB, w_step),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, max(2 * max_nc, 4)),
        ]
        ct_r = [it, kw, max_nc, banks]
        for t in (h_rot_bkt, P["dn_meta"], hdr, desc):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [ht]
        for t in (y_bkt, hdr):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [it, kw, max_nc]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, b, _j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
            assert sb == b
            rd[c.x][c.y] = [h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, coff, ncols, b & 3]
            wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, ncols]
            cp[c.x][c.y] = []
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_dn_bfp4_batch.cpp", "STRATA_BDN_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_dn_bfp4_batch.cpp", "STRATA_BDN_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_moe_dn_bfp4_batch.cpp", "STRATA_BDN_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_c, runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=sm._moe_fidelity(), math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for (c, b, _j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
            rd[c.x][c.y] = [h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, coff, ncols, b & 3]
            wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, ncols]

    ttnn.generic_op([h_rot_bkt, P["dn"], P["dn_meta"], hdr, desc, y_bkt], prog)
    return y_bkt


def _scatter_add_buckets_mm(y_bkt, hdr, desc, bw, *, T: int, t_pad: int, H: int, max_buckets: int):
    if not (
        0 <= T <= t_pad <= sml.MAX_SCATTER_MM_T
        and t_pad >= TILE
        and t_pad % TILE == 0
        and H >= TILE
        and H % TILE == 0
        and 1 <= max_buckets <= sml.MAX_SCATTER_MM_BUCKETS
    ):
        raise ValueError(
            f"Invalid scatter_mm dimensions T={T}, t_pad={t_pad}, H={H}, max_buckets={max_buckets}"
        )
    dev = y_bkt.device()
    ht = H // TILE
    rt_cnt = t_pad // TILE
    y_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, t_pad, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    plan = sml.plan_scatter_mm_work(ht, rt_cnt, int(g.x), int(g.y))
    scr_pages = sml.scratch_pages(max_buckets)

    read_accessors = _accessor_args(y_bkt, hdr, desc, bw)
    write_accessors = _accessor_args(y_out)
    key = (
        "bh_moe_scatter_mm", id(dev), ht, rt_cnt, int(max_buckets),
        int(g.x), int(g.y), plan.max_seg_rt, read_accessors, write_accessors,
    )
    prog = _PROGRAMS.get(key)
    yb_a = y_bkt.buffer_address()
    h_a = hdr.buffer_address()
    d_a = desc.buffer_address()
    bw_a = bw.buffer_address()
    yo_a = y_out.buffer_address()
    if prog is None:
        cores = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(cw.x, cw.y), ttnn.CoreCoord(cw.x, cw.y))
            for cw in plan.cores
        ])
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, sml.S_SLOTS),
            _cb(cores, 1, ttnn.bfloat16, BF_TILE, 2 * sml.K_GRP),
            _cb(cores, 2, ttnn.float32, FP32_TILE, plan.max_seg_rt),
            _cb(cores, 10, ttnn.bfloat16, BF_TILE, sml.META_PAGES),
            _cb(cores, 11, ttnn.uint32, sml.SCR_PAGE, scr_pages),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, sml.OUT_PAGES),
        ]
        ct_r = [ht, int(max_buckets), int(scr_pages), *read_accessors]
        ct_w = [ht, *write_accessors]
        ct_c = [int(plan.max_seg_rt)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cw in plan.cores:
            rd[cw.x][cw.y] = [yb_a, h_a, d_a, bw_a, int(T), rt_cnt, cw.tile_start, cw.tile_count]
            wr[cw.x][cw.y] = [yo_a, rt_cnt, cw.tile_start, cw.tile_count]
            cp[cw.x][cw.y] = [rt_cnt, cw.tile_start, cw.tile_count]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("bh_moe_scatter_mm.cpp", "STRATA_SCATTER_MM_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("bh_moe_scatter_mm.cpp", "STRATA_SCATTER_MM_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("bh_moe_scatter_mm.cpp", "STRATA_SCATTER_MM_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_c, runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for cw in plan.cores:
            rd[cw.x][cw.y] = [yb_a, h_a, d_a, bw_a, int(T), rt_cnt, cw.tile_start, cw.tile_count]
            wr[cw.x][cw.y] = [yo_a, rt_cnt, cw.tile_start, cw.tile_count]

    ttnn.generic_op([y_bkt, hdr, desc, bw, y_out], prog)
    return y_out


def _scatter_add_buckets(y_bkt, hdr, desc, bw, *, T: int, t_pad: int, H: int, max_buckets: int, use_mm: bool = False):
    # The BRISC loop kernel (bh_moe_scatter.cpp) has fixed 64-page scratch sized for t_pad <= 512 and max_buckets <= 768.
    if (
        use_mm
        or os.environ.get("STRATA_MATMUL_SCATTER", "0") == "1"
        or T > 512
        or t_pad > 512
        or max_buckets > 768
    ):
        return _scatter_add_buckets_mm(y_bkt, hdr, desc, bw, T=T, t_pad=t_pad, H=H, max_buckets=max_buckets)
    dev = y_bkt.device()
    ht = H // TILE
    y_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, t_pad, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    ncores = min(ht, g.x * g.y)
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:ncores]
    q, rem = divmod(ht, ncores)
    spans = []
    c0 = 0
    for i, c in enumerate(all_cores):
        cnt = q + (1 if i < rem else 0)
        spans.append((c, c0, cnt))
        c0 += cnt

    key = ("bh_moe_scatter", id(dev), ht, max_buckets, t_pad, str(y_bkt.memory_config()))
    prog = _PROGRAMS.get(key)
    yb_a, h_a, d_a, bw_a, yo_a = y_bkt.buffer_address(), hdr.buffer_address(), desc.buffer_address(), bw.buffer_address(), y_out.buffer_address()
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores])
        cbs = [_cb(cores, 0, ttnn.uint32, 4096, 64)]
        ct = [ht, int(max_buckets)]
        for t in (y_bkt, hdr, desc, bw, y_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, ct0, cnt in spans:
            ra[c.x][c.y] = [yb_a, h_a, d_a, bw_a, yo_a, int(T), int(t_pad), ct0, cnt]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("bh_moe_scatter.cpp"),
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
        for c, ct0, cnt in spans:
            ra[c.x][c.y] = [yb_a, h_a, d_a, bw_a, yo_a, int(T), int(t_pad), ct0, cnt]

    ttnn.generic_op([y_bkt, hdr, desc, bw, y_out], prog)
    return y_out


def moe_prefill_bfp4_ep(
    x_tile,
    P: dict,
    ids_rm,
    w_rm,
    *,
    T: int,
    k: int,
    h128=None,
    gu_exp_cpb: int = 10,
    swiglu_limit: float | None = None,
    clamp_after_silu: bool = False,
    reduce: bool = True,
    qwen38_defaults: bool = False,
):
    """100% on-NPU batched expert-grouped BFP4_R Strata MoE prefill for T <= 2048 tokens.

    x_tile: [1, 1, t_pad, H] BF16 TILE_LAYOUT (replicated across chips)
    ids_rm: [1, 1, T, 32] uint16 ROW_MAJOR_LAYOUT (replicated)
    w_rm:   [1, 1, T, 32] bfloat16 ROW_MAJOR_LAYOUT (replicated)
    Returns: [1, 1, t_pad, H] BF16 TILE_LAYOUT (reduced if reduce=True, or local partial if reduce=False).
    """
    dev = x_tile.device()
    H, I = int(P["H"]), int(P["I"])
    E_loc = int(P["E_loc"])
    chips = int(P.get("chips", 1))
    t_pad = int(x_tile.shape[-2])
    if h128 is None:
        h128 = sm.fwht128_matrix(dev)

    max_buckets = mckp_bucket_capacity(E_loc, k, t_pad)

    hdr, desc, bw = bucket_local_experts(ids_rm, w_rm, P, T=T, k=k, max_buckets=max_buckets, padded_rows=t_pad)
    x_rot_rm = _fwht128_batched_tile(x_tile, h128, rows_pad=t_pad, dim=H, tile_view=qwen38_defaults)
    h_bkt = _gate_up_bfp4_batch(
        x_rot_rm, P, hdr, desc, max_buckets=max_buckets, exp_cpb=gu_exp_cpb,
        swiglu_limit=swiglu_limit, clamp_after_silu=clamp_after_silu,
    )
    ttnn.deallocate(x_rot_rm)

    h_rot_bkt = _fwht128_batched_tile(
        h_bkt, h128, rows_pad=max_buckets * TILE, dim=I, tiled_output=True, deallocate_input=True, tile_view=qwen38_defaults,
    )

    if (os.environ.get("STRATA_Q38_PP_L1", "1" if qwen38_defaults else "0") == "1" and (H, I, chips, k) == (2560, 640, 4, 10)
            and t_pad == 512 and max_buckets <= 304):
        # One copy per layer replaces the same DRAM read on every output worker.
        local = ttnn.to_memory_config(h_rot_bkt, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(h_rot_bkt)
        h_rot_bkt = local
        path_in_use("STRATA_Q38_PP_L1")
    y_bkt = _down_bfp4_batch(h_rot_bkt, P, hdr, desc, max_buckets=max_buckets)
    ttnn.deallocate(h_rot_bkt)

    y_loc = _scatter_add_buckets(y_bkt, hdr, desc, bw, T=T, t_pad=t_pad, H=H, max_buckets=max_buckets)
    ttnn.deallocate(y_bkt); ttnn.deallocate(hdr); ttnn.deallocate(desc); ttnn.deallocate(bw)

    if not reduce or chips <= 1:
        return y_loc
    return sm.reduce_sum_mesh(y_loc, chips)


def _gate_up_mckp_batch(
    x_rot_rm,
    P: dict,
    hdr,
    desc,
    *,
    max_buckets: int,
    exp_cpb: int = 3,
    swiglu_limit: float | None = None,
    act_mode: str = "swiglu",
):
    if _uses_trits(P, "gu"):
        from tt_strata.kernels.v2 import trit

        return trit.gate_up_batch(x_rot_rm, P, hdr, desc, max_buckets=max_buckets,
                                  exp_cpb=exp_cpb, swiglu_limit=swiglu_limit, act_mode=act_mode)
    dev = x_rot_rm.device()
    H, I, banks, gu_ps = int(P["H"]), int(P["I"]), int(P["banks"]), int(P["gu_ps"])
    gt = int(P.get("gt", 2))
    kt = H // TILE
    act_code = 1 if act_mode == "clamped_relu2" else 0
    pairs = (I // TILE) // 2 if act_code == 1 else (I // TILE)
    nc = 6
    sm._check_gu_width(P, act_mode)
    assert kt % gt == 0 and (16 % gt == 0), f"MCKP batched gate_up expects KT%gt==0 and 16%gt==0, got kt={kt}, gt={gt}"
    np_cnt = ((kt // gt) + 31) // 32
    lim_bits = 0 if (swiglu_limit is None or swiglu_limit <= 0.0) else struct.unpack("<I", struct.pack("<f", float(swiglu_limit)))[0]
    two_inv_bits = 0 if (swiglu_limit is None or swiglu_limit <= 0.0) else struct.unpack("<I", struct.pack("<f", 2.0 / float(swiglu_limit)))[0]
    if mckp_dispatch.split_prompt_fast() and P.get("sharding") == "tp4_i":
        g_sz = dev.compute_with_storage_grid_size()
        exp_cpb = max(1, (int(g_sz.x) * int(g_sz.y)) // (banks * max(gu_ps, 1)))
    else:
        exp_cpb = min(int(exp_cpb), max(1, 12 // max(gu_ps, 1)))

    h_bkt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * TILE, I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    cpb = gu_ps * exp_cpb
    work = sm._place_cores(dev, banks, cpb)
    read_accessors = _accessor_args(x_rot_rm, P["gu_meta"], hdr, desc)
    write_accessors = _accessor_args(h_bkt, hdr, desc)
    fidelity = sm._moe_fidelity()
    key = ("strata_bmgu_mckp", id(dev), H, I, banks, gu_ps, exp_cpb, max_buckets, lim_bits, act_code, gt,
           read_accessors, write_accessors, str(fidelity))

    def build_program(fast_mode):
        cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
        prog = _PROGRAMS.get(cache_key)
        if prog is None:
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
            x_row_bytes = kt * 64
            scr_pages = (1024 + 12288 + 4096 + 16 * x_row_bytes + 4095) // 4096
            out_pages = 12 if act_code == 1 else 6
            wu_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            wdeq_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
                _cb(cores, 4, ttnn.uint32, U32_TILE, 6),
                _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages),
                _cb(cores, 6, ttnn.bfloat16, BF_TILE, np_cnt * nc),
                _cb(cores, 13, ttnn.bfloat8_b, BFP8_TB, 16),
                _cb(cores, 7, ttnn.bfloat16, BF_TILE, wdeq_pages),
                _cb(cores, 8, ttnn.float32, FP32_TILE, nc),
                _cb(cores, 10, ttnn.bfloat16, BF_TILE, 4),
                _cb(cores, 11, ttnn.uint32, 4096, scr_pages),
                _cb(cores, 12, ttnn.uint32, 4096, 1),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, out_pages),
            ]
            ct_r = [kt, nc, exp_cpb, banks, pairs, gu_ps, gt, *read_accessors]
            ct_w = [exp_cpb, banks, pairs, gu_ps, act_code, *write_accessors]
            ct_c = [kt, lim_bits, two_inv_bits, act_code, gt]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for c, b, j in work:
                ps, j_exp = divmod(j, exp_cpb)
                rd[c.x][c.y] = [x_rot_rm.buffer_address(), P["gu"].buffer_address(), P["gu_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, ps, j_exp, b & 3]
                wr[c.x][c.y] = [h_bkt.buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, ps, j_exp]
                cp[c.x][c.y] = []
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_gu_mckp_batch.cpp", "STRATA_BMGU_READER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_gu_mckp_batch.cpp", "STRATA_BMGU_WRITER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=mckp_dispatch.compute_source(_source("strata_moe_gu_mckp_batch.cpp", "STRATA_BMGU_COMPUTE"), fast_mode),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode), runtime_args=cp,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                        ),
                    ),
                ],
                semaphores=[],
                cbs=cbs,
            )
            _PROGRAMS[cache_key] = prog
        else:
            rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
            for c, b, j in work:
                ps, j_exp = divmod(j, exp_cpb)
                rd[c.x][c.y] = [x_rot_rm.buffer_address(), P["gu"].buffer_address(), P["gu_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, ps, j_exp, b & 3]
                wr[c.x][c.y] = [h_bkt.buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, ps, j_exp]
        return prog

    try:
        mckp_dispatch.launch(P, key, kt, [x_rot_rm, P["gu"], P["gu_meta"], hdr, desc, h_bkt], build_program,
                             batched=True)
    except Exception:
        ttnn.deallocate(h_bkt)
        raise
    return h_bkt


def _down_mckp_split_batch(h_rot_bkt, P: dict, hdr, desc, *, max_buckets: int):
    """Bucket-parallel S2_K/S3_K batched down_proj for TP4_I (STRATA_SPLIT_PROMPT_FAST=1)."""
    dev = h_rot_bkt.device()
    H, I, banks = int(P["H"]), int(P["I"]), int(P["banks"])
    gt = int(P.get("gt", 2))
    it, ht = I // TILE, H // TILE
    assert it % 8 == 0, f"MCKP batched down_proj expects IT % 8 == 0, got {it}"
    assert it % gt == 0 and (8 % gt == 0), f"MCKP batched down_proj expects IT%gt==0 and 8%gt==0, got it={it}, gt={gt}"
    np_cnt = ((it // gt) + 31) // 32
    bank_cols = P["bank_cols"]
    nc_chunk = 4

    use_l1 = (
        os.environ.get("STRATA_MCKP_L1_BUCKETS", "0") == "1"
        and int(P.get("chips", 1)) == 4
        and max_buckets * H <= 272 * 4096
        and I <= 1280
    )
    y_mc = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
    y_bkt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * TILE, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, y_mc
    )
    g_sz = dev.compute_with_storage_grid_size()
    exp_cpb = max(1, (int(g_sz.x) * int(g_sz.y)) // banks)
    work = sm._place_cores(dev, banks, exp_cpb)
    read_accessors = _accessor_args(h_rot_bkt, P["dn_meta"], hdr, desc)
    write_accessors = _accessor_args(y_bkt, hdr)
    fidelity = sm._moe_fidelity()
    key = ("strata_bmdn_mckp_split", id(dev), H, I, banks, exp_cpb, max_buckets, gt, nc_chunk,
           read_accessors, write_accessors, str(fidelity))

    def build_program(fast_mode):
        cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
        prog = _PROGRAMS.get(cache_key)
        if prog is None:
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
            wu_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            wdeq_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, it),
                _cb(cores, 4, ttnn.uint32, U32_TILE, 6),
                _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages),
                _cb(cores, 6, ttnn.bfloat16, BF_TILE, np_cnt * nc_chunk),
                _cb(cores, 7, ttnn.bfloat16, BF_TILE, wdeq_pages),
                _cb(cores, 8, ttnn.float32, FP32_TILE, nc_chunk),
                _cb(cores, 10, ttnn.bfloat16, BF_TILE, 4),
                _cb(cores, 11, ttnn.uint32, 4096, 4),
                _cb(cores, 12, ttnn.uint32, 4096, 1),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, 2 * nc_chunk),
            ]
            ct_r = [it, nc_chunk, exp_cpb, banks, gt, *read_accessors]
            ct_w = [ht, nc_chunk, exp_cpb, *write_accessors]
            ct_c = [it, nc_chunk, gt]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for c, b, j_exp in work:
                gcol0, bcols = bank_cols[b]
                rd[c.x][c.y] = [
                    h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(),
                    hdr.buffer_address(), desc.buffer_address(), b, j_exp, bcols, b & 3,
                ]
                wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, bcols, j_exp]
                cp[c.x][c.y] = []
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_dn_mckp_split_batch.cpp", "STRATA_BMDNS_READER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_dn_mckp_split_batch.cpp", "STRATA_BMDNS_WRITER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=mckp_dispatch.compute_source(
                            _source("strata_moe_dn_mckp_split_batch.cpp", "STRATA_BMDNS_COMPUTE"), fast_mode
                        ),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode), runtime_args=cp,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                        ),
                    ),
                ],
                semaphores=[],
                cbs=cbs,
            )
            _PROGRAMS[cache_key] = prog
        else:
            rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
            for c, b, j_exp in work:
                gcol0, bcols = bank_cols[b]
                rd[c.x][c.y] = [
                    h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(),
                    hdr.buffer_address(), desc.buffer_address(), b, j_exp, bcols, b & 3,
                ]
                wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, bcols, j_exp]
        return prog

    try:
        mckp_dispatch.launch(P, key, it, [h_rot_bkt, P["dn"], P["dn_meta"], hdr, desc, y_bkt], build_program,
                             batched=True)
    except Exception:
        ttnn.deallocate(y_bkt)
        raise
    return y_bkt


def _down_mckp_batch(h_rot_bkt, P: dict, hdr, desc, *, max_buckets: int):
    if _uses_trits(P, "dn"):
        from tt_strata.kernels.v2 import trit

        return trit.down_batch(h_rot_bkt, P, hdr, desc, max_buckets=max_buckets)
    routed_codecs = P.get("routed_codecs")
    if (
        mckp_dispatch.split_prompt_fast()
        and P.get("sharding") == "tp4_i"
        and routed_codecs is not None
        and set(routed_codecs).issubset({CODEC_S2K, CODEC_S3K})
        and max(bnc for _, bnc in P["bank_cols"]) >= 1
    ):
        path_in_use("STRATA_SPLIT_PROMPT_FAST")
        return _down_mckp_split_batch(h_rot_bkt, P, hdr, desc, max_buckets=max_buckets)
    dev = h_rot_bkt.device()
    H, I, banks, cpb = int(P["H"]), int(P["I"]), int(P["banks"]), int(P["dn_cpb"])
    gt = int(P.get("gt", 2))
    it, ht = I // TILE, H // TILE
    assert it % 8 == 0, f"MCKP batched down_proj expects IT % 8 == 0, got {it}"
    assert it % gt == 0 and (8 % gt == 0), f"MCKP batched down_proj expects IT%gt==0 and 8%gt==0, got it={it}, gt={gt}"
    np_cnt = ((it // gt) + 31) // 32
    core_slices = P["core_slices"]
    bank_cols = P["bank_cols"]
    max_nc = max(s[2] for s in core_slices)
    assert max_nc <= 4

    # The scatter reads this temporary exactly once. Limit L1 placement
    # to the maximum tested 272 x 32 x 4096 BF16 bucket allocation on TP4.
    use_l1 = (
        os.environ.get("STRATA_MCKP_L1_BUCKETS", "0") == "1"
        and int(P.get("chips", 1)) == 4
        and max_buckets * H <= 272 * 4096
        and I <= 1280
    )
    y_mc = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
    y_bkt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * TILE, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, y_mc
    )
    work = sm._place_cores(dev, banks, cpb)
    # The writer reads ncols contiguous pages. Every worker's stride must divide
    # the ring size, including EP banks split between different worker widths.
    stride = math.lcm(*(ncols for _, _, ncols, _ in core_slices if ncols))
    out_pages = ((max(2 * max_nc, 4) + stride - 1) // stride) * stride
    read_accessors = _accessor_args(h_rot_bkt, P["dn_meta"], hdr, desc)
    write_accessors = _accessor_args(y_bkt, hdr)
    fidelity = sm._moe_fidelity()
    key = ("strata_bmdn_mckp", id(dev), H, I, banks, cpb, max_buckets, gt, max_nc, out_pages,
           read_accessors, write_accessors, str(fidelity))

    def build_program(fast_mode):
        cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
        prog = _PROGRAMS.get(cache_key)
        if prog is None:
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
            wu_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            wdeq_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, it),
                _cb(cores, 4, ttnn.uint32, U32_TILE, 6),
                _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages),
                _cb(cores, 6, ttnn.bfloat16, BF_TILE, np_cnt * max_nc),
                _cb(cores, 13, ttnn.bfloat8_b, BFP8_TB, 16),
                _cb(cores, 7, ttnn.bfloat16, BF_TILE, wdeq_pages),
                _cb(cores, 8, ttnn.float32, FP32_TILE, max_nc),
                _cb(cores, 10, ttnn.bfloat16, BF_TILE, 4),
                _cb(cores, 11, ttnn.uint32, 4096, 4),
                _cb(cores, 12, ttnn.uint32, 4096, 1),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, out_pages),
            ]
            ct_r = [it, max_nc, banks, gt, *read_accessors]
            ct_w = [ht, *write_accessors]
            ct_c = [it, max_nc, gt]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for (c, b, _j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
                assert sb == b
                rd[c.x][c.y] = [h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, coff, ncols, bank_cols[b][1], b & 3]
                wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, ncols]
                cp[c.x][c.y] = []
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_dn_mckp_batch.cpp", "STRATA_BMDN_READER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_r, runtime_args=rd, config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("strata_moe_dn_mckp_batch.cpp", "STRATA_BMDN_WRITER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=ct_w, runtime_args=wr, config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=mckp_dispatch.compute_source(_source("strata_moe_dn_mckp_batch.cpp", "STRATA_BMDN_COMPUTE"), fast_mode),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores, compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode), runtime_args=cp,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                        ),
                    ),
                ],
                semaphores=[],
                cbs=cbs,
            )
            _PROGRAMS[cache_key] = prog
        else:
            rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
            for (c, b, _j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
                rd[c.x][c.y] = [h_rot_bkt.buffer_address(), P["dn"].buffer_address(), P["dn_meta"].buffer_address(), hdr.buffer_address(), desc.buffer_address(), b, coff, ncols, bank_cols[b][1], b & 3]
                wr[c.x][c.y] = [y_bkt.buffer_address(), hdr.buffer_address(), gcol0, ncols]
        return prog

    try:
        mckp_dispatch.launch(P, key, it, [h_rot_bkt, P["dn"], P["dn_meta"], hdr, desc, y_bkt], build_program,
                             batched=True)
    except Exception:
        ttnn.deallocate(y_bkt)
        raise
    return y_bkt


def moe_prefill_mckp_ep(
    x_tile,
    P: dict,
    ids_rm,
    w_rm,
    *,
    T: int,
    k: int,
    h128=None,
    gu_exp_cpb: int = 3,
    swiglu_limit: float | None = None,
    act_mode: str = "swiglu",
    reduce: bool = True,
    precomputed: tuple | None = None,
):
    """100% on-NPU batched expert-grouped mixed S2_K + S3_K Strata MoE prefill (SwiGLU & ClampedReLU^2, T <= 2048)."""
    if P.get("mckp_decode_only"):
        raise ValueError("Batched MCKP prefill needs a pack view without the appended decode-only experts")
    if P.get("is_bfp4_only"):
        if precomputed is not None or act_mode != "swiglu":
            raise ValueError("BFP4_R prefill requires its own buckets and SwiGLU")
        return moe_prefill_bfp4_ep(
            x_tile, P, ids_rm, w_rm, T=T, k=k, h128=h128,
            gu_exp_cpb=gu_exp_cpb, swiglu_limit=swiglu_limit, reduce=reduce,
        )
    routed_codecs = P.get("routed_codecs")
    if routed_codecs is not None and not routed_codecs.issubset(BATCHED_MCKP_CODECS):
        names = ", ".join(CODEC_NAME[c] for c in sorted(routed_codecs - BATCHED_MCKP_CODECS))
        raise ValueError(f"Mixed-codec batched prefill cannot dispatch {names} from this expert view")
    H, I = int(P["H"]), int(P["I"])
    E_loc = int(P["E_loc"])
    chips = int(P.get("chips", 1))
    split_fast = mckp_dispatch.split_prompt_fast() and P.get("sharding") == "tp4_i"

    if precomputed is not None:
        hdr, desc, bw, x_rot_rm, max_buckets = precomputed
        dev = x_rot_rm.device()
        t_pad = int(x_rot_rm.shape[-2])
        own_pre = False
    else:
        dev = x_tile.device()
        t_pad = int(x_tile.shape[-2])
        if h128 is None:
            h128 = sm.fwht128_matrix(dev)
        max_buckets = mckp_bucket_capacity(E_loc, k, t_pad)
        hdr, desc, bw = bucket_local_experts(ids_rm, w_rm, P, T=T, k=k, max_buckets=max_buckets, padded_rows=t_pad)
        x_rot_rm = _fwht128_batched_tile(x_tile, h128, rows_pad=t_pad, dim=H, tile_view=split_fast)
        own_pre = True
    if h128 is None:
        h128 = sm.fwht128_matrix(dev)

    h_bkt = _gate_up_mckp_batch(
        x_rot_rm, P, hdr, desc,
        max_buckets=max_buckets, exp_cpb=gu_exp_cpb,
        swiglu_limit=swiglu_limit, act_mode=act_mode,
    )
    if own_pre:
        ttnn.deallocate(x_rot_rm)

    h_rot_bkt = _fwht128_batched_tile(
        h_bkt, h128, rows_pad=max_buckets * TILE, dim=I, tiled_output=True, deallocate_input=True,
        tile_view=split_fast,
    )

    y_bkt = _down_mckp_batch(h_rot_bkt, P, hdr, desc, max_buckets=max_buckets)
    ttnn.deallocate(h_rot_bkt)

    use_mm_scatter = (
        split_fast
        and T <= sml.MAX_SCATTER_MM_T
        and t_pad <= sml.MAX_SCATTER_MM_T
        and max_buckets <= sml.MAX_SCATTER_MM_BUCKETS
    )
    y_loc = _scatter_add_buckets(y_bkt, hdr, desc, bw, T=T, t_pad=t_pad, H=H, max_buckets=max_buckets, use_mm=use_mm_scatter)
    ttnn.deallocate(y_bkt)
    if own_pre:
        ttnn.deallocate(hdr); ttnn.deallocate(desc); ttnn.deallocate(bw)

    if not reduce or chips <= 1:
        return y_loc
    return sm.reduce_sum_mesh(y_loc, chips)
