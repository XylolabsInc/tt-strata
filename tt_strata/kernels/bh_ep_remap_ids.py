#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% on-NPU EP rank remapper for uint16 expert IDs (global e -> local e // chips or 0xFFFF)."""

from __future__ import annotations

from pathlib import Path
import torch
import ttnn

KERNELS = Path(__file__).parent / "cpp"
_SRC: str | None = None
_PROGRAMS: dict = {}


def _source() -> str:
    global _SRC
    if _SRC is None:
        _SRC = (KERNELS / "bh_ep_remap_ids.cpp").read_text()
    return _SRC


def make_rank_tensor(dev, chips: int):
    """Per-chip `[1]` uint32 tensor holding rank `0..chips-1` on each mesh device."""
    if chips <= 1:
        return ttnn.from_torch(
            torch.tensor([0], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return ttnn.from_torch(
        torch.arange(chips, dtype=torch.int32).reshape(chips, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )


def ep_remap_ids(ids_u16_rm, rank_u32_rm, *, chips: int, k: int, memory_config=None):
    """Remap `[1, 1, T, 32]` uint16 global IDs -> per-chip local IDs (`e // chips` or `0xFFFF`)."""
    T = int(ids_u16_rm.shape[-2])
    assert int(ids_u16_rm.shape[-1]) == 32 and k <= 32
    dev = ids_u16_rm.device()
    mc = memory_config or ids_u16_rm.memory_config()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, 32]),
        ttnn.uint16,
        ttnn.ROW_MAJOR_LAYOUT,
        dev,
        mc,
    )
    key = (
        "bh_ep_remap_ids_v1",
        id(dev),
        T,
        int(k),
        int(chips),
        str(ids_u16_rm.memory_config()),
        str(rank_u32_rm.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    rt = [ids_u16_rm.buffer_address(), rank_u32_rm.buffer_address(), out.buffer_address()]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [
            ttnn.CBDescriptor(
                total_size=4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4096)
                ],
            )
        ]
        ct = [T, int(k), int(chips)]
        for t in (ids_u16_rm, rank_u32_rm, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source(),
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

    ttnn.generic_op([ids_u16_rm, rank_u32_rm, out], prog)
    return out
