#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Python wrapper for ultra-fast Blackhole BRISC Group-Limited Top-K Router (1-row decode & multicore batched prefill)."""

from __future__ import annotations

from pathlib import Path
import struct
import ttnn

KERNELS = Path(__file__).parent / "cpp"
_KERNEL_SRC = (KERNELS / "bh_group_router.cpp").read_text()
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


_GRL_SRC: dict[str, str] = {}
_GRL_PROGS: dict = {}


def _grl_src(role: str) -> str:
    if role not in _GRL_SRC:
        p = KERNELS / "bh_group_router_logits.cpp"
        _GRL_SRC[role] = f"#define {role} 1\n" + p.read_text()
    return _GRL_SRC[role]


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
):
    """1-core 0-sem Fused SFPU sigmoid + bias + group-limited top-k directly from FP32 TILE logits!"""
    import struct
    import ttnn
    assert E <= 512 and E % 32 == 0 and top_k <= 32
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
        str(logits_f32_tile.memory_config()), str(bias_dense_f32.memory_config()),
    )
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
            _cb(0, ttnn.float32, 4096, 1),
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
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_grl_src("STRATA_GRL_READER"),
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
                    kernel_source=_grl_src("STRATA_GRL_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores, compile_time_args=[], runtime_args=ttnn.RuntimeArgs(),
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
        _GRL_PROGS[key] = prog
    else:
        prog.kernels[0].runtime_args[0][0] = [logits_f32_tile.buffer_address(), bias_dense_f32.buffer_address()]
        prog.kernels[1].runtime_args[0][0] = [ids_l1.buffer_address(), w_l1.buffer_address()]
    ttnn.generic_op([logits_f32_tile, bias_dense_f32, ids_l1, w_l1], prog)
    return ids_l1, w_l1
