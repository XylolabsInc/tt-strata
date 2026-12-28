# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Trace-safe on-device paged KV cache rollback and token-ID adapter for Qwen3.8 MTP drafting.

All entry points are gated behind STRATA_Q38_MTP_DRAFT=1 (off by default).
"""

from __future__ import annotations

import os

import torch
import ttnn

from ._source import load_cpp

MTP_DRAFT_ENV = "STRATA_Q38_MTP_DRAFT"
TILE = 32
CTRL_WORDS = 16  # 64 B aligned DRAM control page: [scrub_start, scrub_end, 0, ...]
KV_L1_MARGIN = 256 * 1024

_PROGRAMS: dict = {}


def _require_enabled(caller: str) -> None:
    if os.environ.get(MTP_DRAFT_ENV, "0") != "1":
        raise RuntimeError(f"{caller} requires {MTP_DRAFT_ENV}=1")


def _dev_key(dev) -> int:
    return int(dev.id()) if hasattr(dev, "id") else id(dev)


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _grid_coords(dev, n: int) -> list:
    g = dev.compute_with_storage_grid_size()
    coords = []
    for y in range(int(g.y)):
        for x in range(int(g.x)):
            coords.append(ttnn.CoreCoord(x, y))
            if len(coords) == n:
                return coords
    raise ValueError(f"kv_rollback: need {n} cores on {g.x}x{g.y} grid")


def make_kv_ctrl(device, scrub_start: int = 0, scrub_end: int = 0, *, chips: int = 1):
    """Allocate a fixed 64-byte DRAM uint32 ROW_MAJOR control buffer [scrub_start, scrub_end, ...]."""
    _require_enabled("make_kv_ctrl")
    host = torch.zeros((1, 1, CTRL_WORDS), dtype=torch.int32)
    host[0, 0, 0] = int(scrub_start)
    host[0, 0, 1] = int(scrub_end)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if chips > 1 else {}
    return ttnn.from_torch(
        host.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **kw,
    )


def write_kv_ctrl(ctrl_dev, scrub_start: int, scrub_end: int, *, chips: int = 1) -> None:
    """Update [scrub_start, scrub_end] on device via copy_host_to_device_tensor (trace-safe)."""
    _require_enabled("write_kv_ctrl")
    host = torch.zeros((1, 1, CTRL_WORDS), dtype=torch.int32)
    host[0, 0, 0] = int(scrub_start)
    host[0, 0, 1] = int(scrub_end)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(ctrl_dev.device())} if chips > 1 else {}
    src = ttnn.from_torch(
        host.contiguous(),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        **kw,
    )
    ttnn.copy_host_to_device_tensor(src, ctrl_dev)


def kv_rollback(cache_k, cache_v, kv_ctrl, page_table) -> None:
    """Scrub rejected rows [kv_ctrl[0], kv_ctrl[1]) in paged cache_k and cache_v in place.

    Supports both bfloat8_b and bfloat16 TILE caches [blocks, kv_heads, block_size, head_dim].
    No-op on device when kv_ctrl[0] >= kv_ctrl[1].
    """
    _require_enabled("kv_rollback")
    device = cache_k.device()
    if tuple(cache_k.shape) != tuple(cache_v.shape):
        raise ValueError(f"kv_rollback: cache_k {cache_k.shape} != cache_v {cache_v.shape}")
    if cache_k.dtype != cache_v.dtype or cache_k.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16):
        raise ValueError(f"kv_rollback: expected matching bfloat8_b or bfloat16 caches, got {cache_k.dtype}/{cache_v.dtype}")
    if cache_k.layout != ttnn.TILE_LAYOUT or cache_v.layout != ttnn.TILE_LAYOUT:
        raise ValueError("kv_rollback: caches must be TILE_LAYOUT")
    if cache_k.memory_config() != cache_v.memory_config():
        raise ValueError("kv_rollback: cache_k and cache_v must share memory_config")
    if kv_ctrl.dtype != ttnn.uint32 or kv_ctrl.layout != ttnn.ROW_MAJOR_LAYOUT or int(kv_ctrl.shape[-1]) < CTRL_WORDS:
        raise ValueError(f"kv_rollback: invalid kv_ctrl {kv_ctrl.shape} {kv_ctrl.dtype} {kv_ctrl.layout}")
    if page_table.dtype != ttnn.int32 or page_table.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"kv_rollback: invalid page_table {page_table.shape} {page_table.dtype} {page_table.layout}")

    blocks, kv_heads, bs, head_dim = (int(v) for v in cache_k.shape)
    if head_dim <= 0 or head_dim % TILE != 0 or bs <= 0 or bs % TILE != 0 or kv_heads <= 0:
        raise ValueError(f"kv_rollback: invalid cache shape {(blocks, kv_heads, bs, head_dim)}")

    dt = head_dim // TILE
    is_bfp8 = 1 if cache_k.dtype == ttnn.bfloat8_b else 0
    cbytes = 1088 if is_bfp8 else 2048
    pt_bytes = int(page_table.shape[-1]) * 4
    pt_aligned = (pt_bytes + 63) & ~63
    scr_bytes = ((64 + pt_aligned + dt * cbytes) + 63) & ~63

    ncores = 2 * kv_heads
    coords = _grid_coords(device, ncores)

    key = (
        "bh_kv_rollback",
        _dev_key(device),
        dt,
        bs,
        kv_heads,
        is_bfp8,
        pt_bytes,
        str(cache_k.memory_config()),
        str(kv_ctrl.memory_config()),
        str(page_table.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    ka = cache_k.buffer_address()
    va = cache_v.buffer_address()
    ca = kv_ctrl.buffer_address()
    pa = page_table.buffer_address()

    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(crs, 0, ttnn.uint8, scr_bytes, 1)]
        ct = [dt, bs, kv_heads, is_bfp8, pt_bytes]
        for t in (cache_k, kv_ctrl, page_table):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for h in range(kv_heads):
            ck = coords[h]
            cv = coords[kv_heads + h]
            ra[ck.x][ck.y] = [ka, ca, pa, h, blocks]
            ra[cv.x][cv.y] = [va, ca, pa, h, blocks]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_kv_rollback.cpp"),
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
        for h in range(kv_heads):
            ck = coords[h]
            cv = coords[kv_heads + h]
            ra[ck.x][ck.y] = [ka, ca, pa, h, blocks]
            ra[cv.x][cv.y] = [va, ca, pa, h, blocks]

    ttnn.generic_op([cache_k, cache_v, kv_ctrl, page_table], prog)


def extract_token_id_32(tok_dev, *, out=None):
    """Copy word 0 of a device uint32 RM token tensor into [1, 32] uint32 RM [tok_id, 0..0] on device."""
    _require_enabled("extract_token_id_32")
    device = tok_dev.device()
    if tok_dev.dtype != ttnn.uint32 or tok_dev.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"extract_token_id_32: expected uint32 ROW_MAJOR, got {tok_dev.dtype} {tok_dev.layout}")
    in_page = int(tok_dev.shape[-1]) * 4
    if in_page < 64:
        raise ValueError(f"extract_token_id_32: input row bytes {in_page} < 64")

    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, TILE]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    elif tuple(out.shape) != (1, TILE) or out.dtype != ttnn.uint32 or out.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"extract_token_id_32: invalid out tensor {out.shape} {out.dtype} {out.layout}")

    c0 = _grid_coords(device, 1)[0]
    in_aligned = (in_page + 63) & ~63
    scr_bytes = in_aligned + 128
    key = (
        "bh_mtp_token_id",
        _dev_key(device),
        in_page,
        str(tok_dev.memory_config()),
        str(out.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    ia, oa = tok_dev.buffer_address(), out.buffer_address()
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [_cb(crs, 0, ttnn.uint8, scr_bytes, 1)]
        ct = [in_page]
        for t in (tok_dev, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[c0.x][c0.y] = [ia, oa]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_mtp_token_id.cpp"),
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
        prog.kernels[0].runtime_args[c0.x][c0.y] = [ia, oa]

    ttnn.generic_op([tok_dev, out], prog)
    return out
