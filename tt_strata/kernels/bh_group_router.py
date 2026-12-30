#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Python wrapper for ultra-fast Blackhole BRISC Group-Limited Top-K Router (1-row decode & multicore batched prefill)."""

from __future__ import annotations

import os
import struct
import ttnn

from ._source import load_cpp, path_in_use

_KERNEL_SRC = load_cpp("bh_group_router.cpp")
_PROGRAMS: dict = {}


def sigmoid_group_router_fused(
    scores_f32_tile,
    choice_f32_tile,
    *,
    E: int,
    top_k: int = 8,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 2.5,
):
    """Fused 1-core BRISC group-limited top-k router -> (ids_u16 [1,1,1,32] L1 RM, w_bf16 [1,1,1,32] L1 RM)."""
    return sigmoid_group_router_batched(
        scores_f32_tile,
        choice_f32_tile,
        T=1,
        E=E,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def sigmoid_group_router_batched(
    scores_f32_tile,
    choice_f32_tile,
    *,
    T: int,
    E: int,
    top_k: int = 8,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 2.5,
    memory_config=None,
):
    """Multicore BRISC group-limited top-k router for T rows -> (ids_u16 [1,1,T,32] RM, w_bf16 [1,1,T,32] RM)."""
    assert E <= 512 and E % 32 == 0 and top_k <= 32 and T >= 1
    dev = scores_f32_tile.device()
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if T == 1 else ttnn.DRAM_MEMORY_CONFIG)
    out_ids = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, 32]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    out_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    ncores = min(T, min(64, g.x * g.y))
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:ncores]
    q, rem = divmod(T, ncores)
    spans = []
    r0 = 0
    for i, c in enumerate(all_cores):
        rc = q + (1 if i < rem else 0)
        spans.append((c, r0, rc))
        r0 += rc

    scale_bits = struct.unpack("<I", struct.pack("<f", float(routed_scaling_factor)))[0]
    key = (
        "bh_group_router_v3",
        id(dev),
        int(T),
        int(E),
        int(top_k),
        int(n_group),
        int(topk_group),
        scale_bits,
        str(scores_f32_tile.memory_config()),
        str(choice_f32_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    s_addr = scores_f32_tile.buffer_address()
    c_addr = choice_f32_tile.buffer_address()
    i_addr = out_ids.buffer_address()
    w_addr = out_w.buffer_address()
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores])
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
                ],
            )
        ]
        ct = [int(E), int(top_k), int(n_group), int(topk_group), scale_bits]
        for t in (scores_f32_tile, choice_f32_tile, out_ids, out_w):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, rs, rc in spans:
            ra[c.x][c.y] = [s_addr, c_addr, i_addr, w_addr, rs, rc]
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
        ra = prog.kernels[0].runtime_args
        for c, rs, rc in spans:
            ra[c.x][c.y] = [s_addr, c_addr, i_addr, w_addr, rs, rc]

    ttnn.generic_op([scores_f32_tile, choice_f32_tile, out_ids, out_w], prog)
    return out_ids, out_w


_GRL_PROGS: dict = {}


def _grl_src(role: str, extra_defines: str = "") -> str:
    return extra_defines + load_cpp("bh_group_router_logits.cpp", role, experimental="STRATA_GRL_SPLIT4" in extra_defines)


def pack_dense_bias_f32(dev, bias, chips: int = 1):
    """Pre-pack bias [E <= 512] into a single [1, 1, 32, 32] FP32 TILE (row t = bias[t*32..(t+1)*32])."""
    import torch, ttnn
    E = int(bias.numel())
    assert E <= 512 and E % 32 == 0, E
    nt = E // 32
    mat = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    mat[0, 0, :nt, :] = bias.float().reshape(nt, 32)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}
    return ttnn.as_tensor(mat.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)


def sigmoid_group_router_from_logits(
    logits_f32_tile,
    bias_dense_f32,
    *,
    E: int,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    extra_cnt: int = 0,
    extra_id0: int = 0,
    score_mode: str = "sigmoid",
    split_gate: bool = False,
):
    """Fused SFPU score, bias and group-limited top-k from FP32 TILE logits.

    logit_bias selects by logits + bias and weights by sigmoid(logits).
    """
    import struct
    import ttnn
    if score_mode not in ("sigmoid", "sqrt_softplus", "logit_bias"):
        raise ValueError(f"Unsupported router score_mode {score_mode!r}; "
                         "expected 'sigmoid', 'sqrt_softplus' or 'logit_bias'")
    assert E <= 512 and E % 32 == 0 and top_k <= 32
    # Without this the sigmoid path copies logits and bias through SrcA, which keeps 10 of the 23 mantissa bits.
    full_bits = score_mode != "sigmoid" or os.environ.get("STRATA_ROUTER_FULL_BITS", "1") == "1"
    if split_gate:
        if score_mode != "sigmoid" or tuple(logits_f32_tile.shape) != (1, 1, 128, 32):
            raise ValueError("expected four packed sigmoid gate partials")
        full_bits = True
    elif full_bits and score_mode == "sigmoid":
        path_in_use("STRATA_ROUTER_FULL_BITS")
    dev = logits_f32_tile.device()
    ids_l1 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 32]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    w_l1 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    scale_bits = struct.unpack("<I", struct.pack("<f", float(routed_scaling_factor)))[0]
    key = (
        "bh_grl", id(dev), E, top_k, n_group, topk_group, scale_bits, int(extra_cnt), int(extra_id0),
        score_mode, full_bits, str(logits_f32_tile.memory_config()), str(bias_dense_f32.memory_config()),
    )
    if split_gate:
        key += ("split4",)
    prog = _GRL_PROGS.get(key)
    core = ttnn.CoreCoord(0, 0)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        def _cb(idx, dt, ps, npg):
            return ttnn.CBDescriptor(
                total_size=ps * npg, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )
        cbs = [
            _cb(0, ttnn.float32, 4096, 4 if split_gate else 1),
            _cb(1, ttnn.float32, 4096, 1),
            _cb(2, ttnn.float32, 4096, 1),
            _cb(3, ttnn.float32, 4096, 1),
            _cb(4, ttnn.uint32, 4096, 2),
        ]
        ct_r = [E]
        for t in (logits_f32_tile, bias_dense_f32):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [E, top_k, n_group, topk_group, scale_bits, int(extra_cnt), int(extra_id0)]
        for t in (ids_l1, w_l1):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rd[0][0] = [logits_f32_tile.buffer_address(), bias_dense_f32.buffer_address()]
        wr[0][0] = [ids_l1.buffer_address(), w_l1.buffer_address()]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=split_gate,  # five FP32 Dst tiles for four partials and bias
        )
        defines = ""
        if full_bits:
            defines = "#define INP_FLOAT32 1\n#define STRATA_GRL_FULL_BITS 1\n"
            # Keep full 23-bit FP32 logits and bias in Dst without TF32 truncation.
            ccfg.unpack_to_dest_mode = [
                ttnn.UnpackToDestMode.UnpackToDestFp32 if i in (0, 1) else ttnn.UnpackToDestMode.Default
                for i in range(64)
            ]
        if score_mode == "sqrt_softplus":
            defines += "#define STRATA_GRL_SQRT_SOFTPLUS 1\n"
        row_bias = "#define STRATA_GRL_LOGIT_BIAS 1\n" if score_mode == "logit_bias" else ""
        if split_gate:
            row_bias += "#define STRATA_GRL_SPLIT4 1\n"
        defines += row_bias
        comp_src = _grl_src("STRATA_GRL_COMPUTE", defines)
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_grl_src("STRATA_GRL_READER", row_bias),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_grl_src("STRATA_GRL_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=comp_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=[], runtime_args=ttnn.RuntimeArgs(),
                    config=ccfg,
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        _GRL_PROGS[key] = prog
    else:
        prog.kernels[0].runtime_args[0][0] = [logits_f32_tile.buffer_address(), bias_dense_f32.buffer_address()]
        prog.kernels[1].runtime_args[0][0] = [ids_l1.buffer_address(), w_l1.buffer_address()]
    ttnn.generic_op([logits_f32_tile, bias_dense_f32, ids_l1, w_l1], prog)
    return ids_l1, w_l1


def split_gate_logits(x, weight, experts):
    """Use the existing tiled prefill gate. Decline packed or sharded layouts."""
    import ttnn

    hidden = int(x.shape[-1])
    if ((hidden, experts) not in ((4096, 288), (6144, 256))
            or tuple(x.shape) != (1, 1, 1, hidden)
            or tuple(getattr(weight, "shape", ())) != (hidden, experts)):
        return None
    for tensor in (x, weight):
        if (tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT
                or tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
            return None

    dev = x.device()
    grid = dev.compute_with_storage_grid_size()
    depth, cols = hidden // (32 * 4), experts // 32
    if grid.x * grid.y < 4 * cols:
        return None
    partials = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 4 * 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(4 * cols)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(coords):
        part, col = divmod(i, cols)
        rd[c.x][c.y] = [x.buffer_address(), weight.buffer_address(), part * depth, col]
        wr[c.x][c.y] = [partials.buffer_address(), part, col]

    def buffer(index, dtype, size, count):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=size * count, core_ranges=cores, format_descriptors=[fmt])

    def kernel(role, args, runtime, config):
        return ttnn.KernelDescriptor(
            kernel_source=load_cpp("bh_router_partial.cpp", "STRATA_RP_" + role),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=cores,
            compile_time_args=args, runtime_args=runtime, config=config,
        )

    read = [depth, cols]
    for tensor in (x, weight):
        read.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    write = ttnn.TensorAccessorArgs(partials).get_compile_time_args()
    math = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                        fp32_dest_acc_en=True, dst_full_sync_en=False)
    prog = ttnn.ProgramDescriptor(
        kernels=[kernel("READER", read, rd, ttnn.ReaderConfigDescriptor()),
                 kernel("WRITER", write, wr, ttnn.WriterConfigDescriptor()),
                 kernel("COMPUTE", [depth], ttnn.RuntimeArgs(), math)],
        semaphores=[], cbs=[buffer(0, ttnn.bfloat16, 2048, depth), buffer(1, ttnn.bfloat16, 2048, depth),
                            buffer(2, ttnn.float32, 4096, 1)],
    )
    ttnn.generic_op([x, weight, partials], prog)
    path_in_use("STRATA_CARRY_ROUTER")
    return partials
