# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""strata_moe.py: Generalized 100% on-NPU mixed-precision Strata v1.2 MoE ops for Blackhole.

Supports arbitrary (H, I, E, k) shapes (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Ling-3.2-air, GLM-5.3-Flash),
8 DRAM banks on Blackhole, Fix A compact G=64 scale tiles, and zero-waste S2_K/S3_K tail packing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from tt_strata.kernels import ccl, mckp_dispatch, weight_sums
from tt_strata.kernels._source import load_cpp, path_in_use
from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S15,
    CODEC_S15_5TRIT,
    CODEC_S2K,
    CODEC_S3K,
    TILE,
    bfp4_tiles_bytes as _bfp4_tiles_bytes,
    get_h128,
    pack_bfp2c_tiles,
    pack_s15_5trit_tiles,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
)

KERNELS = Path(__file__).parent / "cpp"

BF_TILE = 2048
FP32_TILE = 4096
U32_TILE = 4096
BFP4_TB = 576
BFP8_TB = 1088
BFP2_TB = 320
BFP2_DB = 256
S15_5TRIT_DB = 208
_BH_L1_BYTES = 1_530_976
_DN_MIN_FREE_L1 = 256 * 1024
_DN_MAX_STAGE_BYTES = 17_600
_DN_MAX_SPLITS = 8
_DN_READ_BACKS = tuple(
    f"STRATA_CB_DN_{name} 1" for name in ("S15_EXP", "COMPACT_SCALES", "ONES", "META", "5TRIT_READER", "5TRIT_WRITER")
)

_SOURCES: Dict[Tuple[str, str], str] = {}
_PROGRAMS: Dict[tuple, ttnn.ProgramDescriptor] = {}
_H128_DEV: Dict[int, object] = {}
_ROW_SPLIT_XY: Dict[tuple, object] = {}


# (H, I) of the models that ran faster on the chips with STRATA_GU_SPREAD, with the same tokens: Ling-3.2-flash and
# DeepSeek-V4.1-Flash.
SPREAD_SHAPES = {(4096, 1280), (5120, 2304)}


def _kernel_text(filename: str, *, experimental=False) -> str:
    return load_cpp(filename, experimental=experimental)


def _source(filename: str, role_define: str, *, experimental=False) -> str:
    key = (filename, role_define, experimental)
    if key not in _SOURCES:
        txt = _kernel_text(filename, experimental=experimental)
        _SOURCES[key] = f"#define {role_define} 1\n{txt}"
    return _SOURCES[key]


def _row_split_source(source: str, codecs: int) -> str:
    role, sep, body = source.partition("\n")
    return f"{role}{sep}#define STRATA_GU_ROW_SPLIT {codecs}u\n{body}"


def _dn_expert_split_enabled() -> bool:
    val = os.environ.get("STRATA_DN_EXPERT_SPLIT", "0").strip()
    if val not in ("0", "1"):
        raise ValueError(f"STRATA_DN_EXPERT_SPLIT must be 0 or 1, got {val!r}")
    return val == "1"


def _prepend_defines(src: str, defines: Sequence[str]) -> str:
    if not defines:
        return src
    role, sep, body = src.partition("\n")
    prefix = "".join(f"#define {name}\n" for name in defines)
    return f"{role}{sep}{prefix}{body}"


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _dram_banks(device, max_banks: Optional[int] = None) -> int:
    g = device.dram_grid_size()
    n = int(g.x * g.y)
    return min(n, max_banks) if max_banks else n


def _bank_grid(banks: int):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))])


def _place_cores(device, banks: int, cpb: int) -> List[Tuple[ttnn.CoreCoord, int, int]]:
    g = device.compute_with_storage_grid_size()
    assert g.x * g.y >= banks * cpb, f"Grid {g.x}x{g.y} too small for {banks}*{cpb}"
    try:
        best = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    except (RuntimeError, AttributeError):
        best = None
    if best is None or len(best) < banks:
        all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        out: List[Tuple[ttnn.CoreCoord, int, int]] = []
        idx = 0
        for b in range(banks):
            for j in range(cpb):
                out.append((all_cores[idx], b, j))
                idx += 1
        return out
    free = {(cx, cy) for cx in range(g.x) for cy in range(g.y)}
    per_bank: List[List[ttnn.CoreCoord]] = [[] for _ in range(banks)]
    for _j in range(cpb):
        for b in range(banks):
            o = best[b]
            cx, cy = min(free, key=lambda f, o=o: (abs(f[0] - o.x) + abs(f[1] - o.y), f[1], f[0]))
            free.discard((cx, cy))
            per_bank[b].append(ttnn.CoreCoord(cx, cy))
    out = []
    for b in range(banks):
        for j in range(cpb):
            out.append((per_bank[b][j], b, j))
    return out


def _place_row_split_cores(device, banks: int, n_workers: int) -> List[Tuple[ttnn.CoreCoord, int]]:
    """Place `n_workers` cores grouped contiguously by nearest DRAM bank `0..banks-1`."""
    g = device.compute_with_storage_grid_size()
    assert g.x * g.y >= n_workers, f"Grid {g.x}x{g.y} too small for {n_workers} workers"
    q, r = divmod(n_workers, banks)
    bank_counts = [q + (1 if b < r else 0) for b in range(banks)]
    try:
        best = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    except (RuntimeError, AttributeError):
        best = None
    if best is None or len(best) < banks:
        all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        out: List[Tuple[ttnn.CoreCoord, int]] = []
        idx = 0
        for b in range(banks):
            for _ in range(bank_counts[b]):
                out.append((all_cores[idx], b))
                idx += 1
        return out
    free = {(cx, cy) for cx in range(g.x) for cy in range(g.y)}
    per_bank: List[List[ttnn.CoreCoord]] = [[] for _ in range(banks)]
    max_cnt = max(bank_counts)
    for j in range(max_cnt):
        for b in range(banks):
            if j >= bank_counts[b]:
                continue
            o = best[b]
            cx, cy = min(free, key=lambda f, o=o: (abs(f[0] - o.x) + abs(f[1] - o.y), f[1], f[0]))
            free.discard((cx, cy))
            per_bank[b].append(ttnn.CoreCoord(cx, cy))
    out = []
    for b in range(banks):
        for c in per_bank[b]:
            out.append((c, b))
    return out


def _row_split_xy_table(device, coords: Sequence[ttnn.CoreCoord]):
    """Build or reuse a 512-byte DRAM lookup table of packed `(noc_x << 16) | noc_y` worker coords."""
    is_mesh = hasattr(device, "get_num_devices") and int(device.get_num_devices()) > 1
    if is_mesh and hasattr(device, "get_device_ids") and len(device.get_device_ids()) != int(device.get_num_devices()):
        return None
    key = (id(device), tuple((int(c.x), int(c.y)) for c in coords))
    cached = _ROW_SPLIT_XY.get(key)
    if cached is not None and cached.is_allocated():
        return cached
    try:
        translated = [device.worker_core_from_logical_core(c) for c in coords]
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None
    xy_i32 = torch.zeros(128, dtype=torch.int32)
    for idx, nc in enumerate(translated):
        xy_i32[idx] = (int(nc.x) << 16) | int(nc.y)
    xy_u8 = xy_i32.view(torch.uint8).reshape(1, 512).contiguous()
    tbl = ttnn.from_torch(
        xy_u8,
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **({"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if is_mesh else {}),
    )
    _ROW_SPLIT_XY[key] = tbl
    return tbl


def _place_spread(device, banks: int, workers: int) -> List[Tuple[ttnn.CoreCoord, int]]:
    g = device.compute_with_storage_grid_size()
    try:
        best = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
    except (RuntimeError, AttributeError):
        best = None
    if best is None or len(best) < banks:
        return [(ttnn.CoreCoord(i % g.x, i // g.x), i * banks // workers) for i in range(workers)]

    free = {(x, y) for x in range(g.x) for y in range(g.y)}
    per_bank = [[] for _ in range(banks)]
    limits = [(b * workers + banks - 1) // banks for b in range(banks + 1)]
    for j in range((workers + banks - 1) // banks):
        for b in range(banks):
            if j >= limits[b + 1] - limits[b]:
                continue
            origin = best[b]
            x, y = min(free, key=lambda f: (abs(f[0] - origin.x) + abs(f[1] - origin.y), f[1], f[0]))
            free.remove((x, y))
            per_bank[b].append(ttnn.CoreCoord(x, y))
    return [(core, b) for b, cores in enumerate(per_bank) for core in cores]


def _fwht_work_x(device, n_blocks: int) -> List[Tuple[ttnn.CoreCoord, int, int]]:
    g = device.compute_with_storage_grid_size()
    ncores = min(n_blocks, g.x * g.y)
    while (n_blocks + ncores - 1) // ncores > 16:
        ncores += 1
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    q, r = divmod(n_blocks, ncores)
    out = []
    cur = 0
    for i in range(ncores):
        cnt = q + (1 if i < r else 0)
        out.append((all_cores[i], cur, cnt))
        cur += cnt
    return out


def _fwht_work_sxd(device, k: int, I: int) -> List[Tuple[ttnn.CoreCoord, int, int]]:
    """Assign each core <= 4 blocks belonging to EXACTLY ONE expert so inv_sxd read is 1 page and write is 1 barrier!"""
    g = device.compute_with_storage_grid_size()
    bpe = I // 128
    splits = (bpe + 3) // 4
    while k * splits > g.x * g.y and splits > 1:
        splits -= 1
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    out = []
    idx = 0
    for s in range(k):
        q, r = divmod(bpe, splits)
        off = s * bpe
        for sp in range(splits):
            cnt = q + (1 if sp < r else 0)
            out.append((all_cores[idx], off, cnt))
            off += cnt
            idx += 1
    return out


def _align64(n: int) -> int:
    return (n + 63) & ~63


def default_gu_ps(I: int, banks: int) -> int:
    pairs = I // TILE
    max_bp = (pairs + banks - 1) // banks
    if max_bp <= 3:
        return 1
    if max_bp == 8:
        return 4  # exact 2 pairs/core uniform!
    return (max_bp + 2) // 3


def default_dn_kw(I: int) -> int:
    it = I // TILE
    for kw in (8, 10, 6, 4):
        if it % kw == 0 and (it // kw) % 2 == 0:
            return kw
    raise ValueError(f"Cannot pick even-NCH KW for I={I} (IT={it})")


def bfp4_dequant_ref(bfp4_bytes: torch.Tensor) -> torch.Tensor:
    kt, nt, _ = bfp4_bytes.shape
    head = bfp4_bytes[..., :64].to(torch.int32)
    body = bfp4_bytes[..., 64:]
    lo = body & 0x0F
    hi = body >> 4
    nibs = torch.stack([lo, hi], dim=-1).reshape(kt, nt, 64, 16)
    sgn = torch.where((nibs & 8) != 0, -1.0, 1.0)
    mag = (nibs & 7).float()
    scale = torch.where(head > 0, torch.pow(2.0, head.float() - 129.0), torch.zeros_like(head.float()))
    vals = sgn * mag * scale.unsqueeze(-1)
    return (
        vals.reshape(kt, nt, 2, 2, 16, 16)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(kt * 32, nt * 32)
        .contiguous()
    )


def fwht128_matrix(device):
    key = id(device)
    if key not in _H128_DEV:
        h = get_h128("cpu", torch.bfloat16).reshape(1, 1, 128, 128).contiguous()
        is_mesh = hasattr(device, "get_num_devices") and int(device.get_num_devices()) > 1
        _H128_DEV[key] = ttnn.from_torch(
            h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **({"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if is_mesh else {}),
        )
    return _H128_DEV[key]


def _moe_fidelity():
    # On Blackhole FPU, HiFi3 is 100% bit-identical to HiFi4 for BFP4/S2_K/S3_K (3-bit SrcA mantissa -> SrcA_lo==0)
    # while eliminating the no-op 4th FPU phase (+13-27% speedup, max_diff=0.0).
    f = os.environ.get("STRATA_FIDELITY", "hifi3").strip().lower()
    if f == "hifi4":
        return ttnn.MathFidelity.HiFi4
    if f == "hifi3":
        return ttnn.MathFidelity.HiFi3
    if f == "hifi2":
        return ttnn.MathFidelity.HiFi2
    return ttnn.MathFidelity.LoFi


def fwht128(x, h128=None, *, memory_config=None):
    dev = x.device()
    if h128 is None:
        h128 = fwht128_matrix(dev)
    H = int(x.shape[-1])
    assert H % 128 == 0, H
    n_blocks = H // 128
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    work = _fwht_work_x(dev, n_blocks)
    key = ("fwht128_bh", id(dev), H, len(work), str(x.memory_config()), str(h128.memory_config()), str(mc))
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, 4),
            _cb(cores, 1, ttnn.bfloat16, BF_TILE, 16),
            _cb(cores, 4, ttnn.bfloat16, BF_TILE, 28),
            _cb(cores, 5, ttnn.bfloat16, BF_TILE, 16),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, 4),
        ]
        ct_r = [0, 1, 1, 0, 1024]
        for t in (x, h128, x, x):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [0]
        ct_w = [*ttnn.TensorAccessorArgs(y).get_compile_time_args()]
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, sblk, nblk in work:
            rd[c.x][c.y] = [x.buffer_address(), h128.buffer_address(), x.buffer_address(), x.buffer_address(), sblk, nblk]
            wr[c.x][c.y] = [y.buffer_address(), sblk, nblk]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_c,
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, sblk, nblk in work:
            prog.kernels[0].runtime_args[c.x][c.y] = [
                x.buffer_address(), h128.buffer_address(), x.buffer_address(), x.buffer_address(), sblk, nblk
            ]
            prog.kernels[1].runtime_args[c.x][c.y] = [y.buffer_address(), sblk, nblk]
    ttnn.generic_op([x, h128, y], prog)
    return y


def fwht128_sxd(h, inv_sxd, ids, k: int, I: int, h128=None, *, ids32: bool = False, memory_config=None):
    dev = h.device()
    if h128 is None:
        h128 = fwht128_matrix(dev)
    assert I % 128 == 0
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, k * I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    work = _fwht_work_sxd(dev, k, I)
    key = ("fwht128_sxd_bh", id(dev), k, I, len(work), bool(ids32), str(h.memory_config()), str(inv_sxd.memory_config()), str(ids.memory_config()), str(mc))
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, 4),
            _cb(cores, 1, ttnn.bfloat16, BF_TILE, 16),
            _cb(cores, 2, ttnn.bfloat16, BF_TILE, 4),
            _cb(cores, 3, ttnn.bfloat16, BF_TILE, 4),
            _cb(cores, 4, ttnn.bfloat16, BF_TILE, 28),
            _cb(cores, 5, ttnn.bfloat16, BF_TILE, 16),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, 4),
        ]
        ct_r = [1, I // 128, k, int(ids32), I * 2]
        for t in (h, h128, inv_sxd, ids):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [1]
        ct_w = [*ttnn.TensorAccessorArgs(y).get_compile_time_args()]
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, sblk, nblk in work:
            rd[c.x][c.y] = [h.buffer_address(), h128.buffer_address(), inv_sxd.buffer_address(), ids.buffer_address(), sblk, nblk]
            wr[c.x][c.y] = [y.buffer_address(), sblk, nblk]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_READER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_WRITER"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("strata_fwht128.cpp", "STRATA_FWHT_COMPUTE"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_c,
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        for c, sblk, nblk in work:
            prog.kernels[0].runtime_args[c.x][c.y] = [
                h.buffer_address(), h128.buffer_address(), inv_sxd.buffer_address(), ids.buffer_address(), sblk, nblk
            ]
            prog.kernels[1].runtime_args[c.x][c.y] = [y.buffer_address(), sblk, nblk]
    ttnn.generic_op([h, h128, inv_sxd, ids, y], prog)
    return y


def _dn_bank_cols(H: int, banks: int) -> List[Tuple[int, int]]:
    nt = H // TILE
    q, r = divmod(nt, banks)
    out = []
    c0 = 0
    for b in range(banks):
        nc = q + (1 if b < r else 0)
        out.append((c0, nc))
        c0 += nc
    return out


def _dn_core_slices(bank_cols: List[Tuple[int, int]], cpb: int) -> List[Tuple[int, int, int, int]]:
    out = []
    for b, (gc0, bnc) in enumerate(bank_cols):
        q, r = divmod(bnc, cpb)
        off = 0
        for j in range(cpb):
            nc = q + (1 if j < r else 0)
            out.append((b, off, nc, gc0 + off))
            off += nc
    return out


def _bank_pages(arr, rows: int, width: int, banks: int):
    """The bytes of every DRAM bank unchanged, in pages of at most 32 KiB, and the memory config for them."""
    from tt_strata.kernels.strata_moe_tp4i import small_page_sharded_layout

    arr = arr.numpy() if isinstance(arr, torch.Tensor) else arr
    arr, rows, width = small_page_sharded_layout(arr, rows, width, banks)
    spec = ttnn.ShardSpec(_bank_grid(banks), (rows, width), ttnn.ShardOrientation.ROW_MAJOR)
    return torch.from_numpy(arr), ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def _dn_layout_width(cpb: int, bank_cols: List[Tuple[int, int]]) -> int:
    """Number of nonempty slices in the widest bank of a down projection.

    Extra workers past the last tile receive zero columns. The BFP4 packer
    skips these slices when writing the bank, so they do not affect layout.
    """
    if cpb < 1:
        raise ValueError("Down projection needs at least one worker per bank")
    return min(cpb, max(width for _, width in bank_cols))


def pack_layer(
    device,
    experts_gu: Sequence[dict],
    experts_dn: Sequence[dict],
    inv_sxd: torch.Tensor,
    *,
    H: int,
    I: int,
    banks: Optional[int] = None,
    gu_ps: Optional[int] = None,
    dn_cpb: int = 5,
    replicate_to: Optional[int] = None,
    act_mode: str = "swiglu",
    group_size: int = 64,
) -> dict:
    """Pack E mixed-codec experts into Blackhole DRAM with Fix A compact scales & zero-waste tails.

    If `replicate_to` (e.g. 512) > len(experts_gu), packs unique experts first then physically tiles
    their bank buffers to full `replicate_to` size so DRAM footprint & bank offsets match full E!
    Set `act_mode="clamped_relu2"` for non-gated ClampedReLU^2 MoE where each expert has a single
    up projection [I, H] (I % 64 == 0) packed as pairs = I // 64 consecutive tile pairs.
    """
    assert act_mode in ("swiglu", "clamped_relu2"), f"Unsupported act_mode={act_mode!r}"
    E_src = len(experts_gu)
    E = replicate_to or E_src
    assert len(experts_dn) == E_src and inv_sxd.shape == (E_src, I)
    banks = banks or _dram_banks(device)
    kt, it = H // TILE, I // TILE
    if act_mode == "clamped_relu2":
        assert I % (2 * TILE) == 0, f"clamped_relu2 requires I % 64 == 0, got I={I}"
        pairs = it // 2
    else:
        pairs = it
    gu_ps = gu_ps or default_gu_ps(pairs * TILE, banks)
    q_p, r_p = divmod(pairs, banks)
    assert ((pairs + banks - 1) // banks + gu_ps - 1) // gu_ps <= 3, "gu_ps too small: pc > 3"

    # ---- Pack gate_up per bank ----
    gu_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(banks)]
    gu_bank_off = [0] * banks
    gu_meta = torch.zeros((E * banks, 16), dtype=torch.uint32)

    def _encode_gu_expert(idx_and_ed):
        e, ed = idx_and_ed
        codec = int(ed["codec"])
        per_bank = []
        if codec == CODEC_BFP4_R:
            if act_mode == "clamped_relu2":
                t_all = _bfp4_tiles_bytes(ed["w"].T.contiguous())
            else:
                wg = ed["w"][:I].T.contiguous()
                wu = ed["w"][I:].T.contiguous()
                tg = _bfp4_tiles_bytes(wg)
                tu = _bfp4_tiles_bytes(wu)
                t_all = torch.stack([tg, tu], dim=2).reshape(kt, 2 * pairs, BFP4_TB)
            for b in range(banks):
                rank = (b + banks - (e % banks)) % banks
                b_pairs = q_p + (1 if rank < r_p else 0)
                b_p0 = rank * q_p + min(rank, r_p)
                sub_q, sub_r = divmod(b_pairs, gu_ps)
                parts = []
                for ps in range(gu_ps):
                    pc = sub_q + (1 if ps < sub_r else 0)
                    lp0 = ps * sub_q + min(ps, sub_r)
                    if pc > 0:
                        c0, c1 = 2 * (b_p0 + lp0), 2 * (b_p0 + lp0 + pc)
                        parts.append(t_all[:, c0:c1].contiguous().reshape(-1))
                per_bank.append((codec, torch.cat(parts), None, None))
            return per_bank

        if act_mode == "clamped_relu2":
            q_inter = ed["q"].T.contiguous()
            s_inter = ed["scales"]
        else:
            qg = ed["q"][:I].T.contiguous()
            qu = ed["q"][I:].T.contiguous()
            q_inter = torch.stack(
                [qg.reshape(H, pairs, TILE), qu.reshape(H, pairs, TILE)], dim=2
            ).reshape(H, 2 * I)
            sg = ed["scales"][:I]
            su = ed["scales"][I:]
            s_inter = torch.stack(
                [sg.reshape(pairs, TILE, -1), su.reshape(pairs, TILE, -1)], dim=1
            ).reshape(2 * I, -1)

        t_s15 = pack_bfp2c_tiles(q_inter) if codec == CODEC_S15 else (pack_s15_5trit_tiles(q_inter) if codec == CODEC_S15_5TRIT else None)
        for b in range(banks):
            rank = (b + banks - (e % banks)) % banks
            b_pairs = q_p + (1 if rank < r_p else 0)
            b_p0 = rank * q_p + min(rank, r_p)
            c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
            sbytes = pack_scales_compact_bank(s_inter[c0 * TILE : c1 * TILE])
            if codec in (CODEC_S15, CODEC_S15_5TRIT):
                sub_q, sub_r = divmod(b_pairs, gu_ps)
                parts = []
                for ps in range(gu_ps):
                    pc = sub_q + (1 if ps < sub_r else 0)
                    lp0 = ps * sub_q + min(ps, sub_r)
                    if pc > 0:
                        sc0, sc1 = 2 * (b_p0 + lp0), 2 * (b_p0 + lp0 + pc)
                        parts.append(t_s15[:, sc0:sc1].contiguous().reshape(-1))
                per_bank.append((codec, torch.cat(parts), sbytes, None))
            else:
                wb, hb = pack_strata_bank_codes(q_inter[:, c0 * TILE : c1 * TILE], codec)
                per_bank.append((codec, wb, sbytes, hb))
        return per_bank

    n_workers = min(8, os.cpu_count() or 4)
    # Note: if replicate_to > E_src, make sure E_src is a multiple of banks so bank rotation matches when tiling!
    if replicate_to and replicate_to > E_src:
        assert E_src % banks == 0, f"E_src={E_src} must be divisible by banks={banks} for exact replication"

    for e0 in range(0, E_src, 32):
        e1 = min(E_src, e0 + 32)
        items = [(e, experts_gu[e]) for e in range(e0, e1)]
        if n_workers > 1 and len(items) >= 4:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                batch_res = list(pool.map(_encode_gu_expert, items))
        else:
            batch_res = [_encode_gu_expert(it_e) for it_e in items]
        for idx_b, per_bank in enumerate(batch_res):
            e = e0 + idx_b
            for b, (codec, wbytes, sbytes, hbytes) in enumerate(per_bank):
                woff = gu_bank_off[b]
                wpad = _align64(wbytes.numel())
                if wpad > wbytes.numel():
                    wbytes = torch.cat([wbytes, torch.zeros(wpad - wbytes.numel(), dtype=torch.uint8)])
                gu_bank_chunks[b].append(wbytes)
                gu_bank_off[b] += wpad

                soff = 0
                if sbytes is not None:
                    soff = gu_bank_off[b]
                    spad = _align64(sbytes.numel())
                    if spad > sbytes.numel():
                        sbytes = torch.cat([sbytes, torch.zeros(spad - sbytes.numel(), dtype=torch.uint8)])
                    gu_bank_chunks[b].append(sbytes)
                    gu_bank_off[b] += spad

                hoff = 0
                if hbytes is not None:
                    hoff = gu_bank_off[b]
                    hpad = _align64(hbytes.numel())
                    if hpad > hbytes.numel():
                        hbytes = torch.cat([hbytes, torch.zeros(hpad - hbytes.numel(), dtype=torch.uint8)])
                    gu_bank_chunks[b].append(hbytes)
                    gu_bank_off[b] += hpad

                row_idx = e * banks + b
                gu_meta[row_idx, 0] = codec
                gu_meta[row_idx, 1] = woff
                gu_meta[row_idx, 2] = soff
                gu_meta[row_idx, 3] = hoff

    # Physically replicate bank chunks to full E if requested
    if E > E_src:
        base_off = list(gu_bank_off)
        base_bufs = [torch.cat(gu_bank_chunks[b]) for b in range(banks)]
        for e in range(E_src, E):
            src_e = e % E_src
            rep_k = e // E_src
            for b in range(banks):
                delta = rep_k * base_off[b]
                srow = src_e * banks + b
                drow = e * banks + b
                gu_meta[drow, 0] = gu_meta[srow, 0]
                gu_meta[drow, 1] = int(gu_meta[srow, 1].item()) + delta
                gu_meta[drow, 2] = (int(gu_meta[srow, 2].item()) + delta) if int(gu_meta[srow, 2].item()) else 0
                gu_meta[drow, 3] = (int(gu_meta[srow, 3].item()) + delta) if int(gu_meta[srow, 3].item()) else 0
        reps = E // E_src
        rem = E % E_src
        gu_flats_raw = []
        for b in range(banks):
            parts = [base_bufs[b]] * reps
            if rem > 0:
                end_b = int(gu_meta[rem * banks + b, 1].item())
                parts.append(base_bufs[b][:end_b])
            cat = torch.cat(parts)
            gu_bank_off[b] = cat.numel()
            gu_flats_raw.append(cat)
    else:
        gu_flats_raw = [torch.cat(gu_bank_chunks[b]) for b in range(banks)]

    gu_max = max(gu_bank_off)
    gu_r = 256
    gu_wrow = _align64(-(-gu_max // gu_r))
    gu_bank_size = gu_r * gu_wrow
    gu_flats = []
    for b in range(banks):
        cat = gu_flats_raw[b]
        if cat.numel() < gu_bank_size:
            cat = torch.cat([cat, torch.zeros(gu_bank_size - cat.numel(), dtype=torch.uint8)])
        gu_flats.append(cat.reshape(gu_r, gu_wrow))
    gu_host = torch.stack(gu_flats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous()
    del gu_flats, gu_flats_raw, gu_bank_chunks
    gu_host, gu_mc = _bank_pages(gu_host, gu_r, gu_wrow, banks)
    gu_dev = ttnn.from_torch(gu_host, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc)
    del gu_host
    gu_meta_dev = ttnn.from_torch(
        gu_meta.view(torch.uint8).reshape(E * banks, 64).contiguous(),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # ---- Pack down_proj per bank ----
    bank_cols = _dn_bank_cols(H, banks)
    dn_cpb = int(os.environ.get("STRATA_DN_CPB", str(dn_cpb)))
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    dn_bank_chunks: List[List[torch.Tensor]] = [[] for _ in range(banks)]
    dn_bank_off = [0] * banks
    dn_meta = torch.zeros((E * banks, 16), dtype=torch.uint32)

    def _encode_dn_expert(ed):
        codec = int(ed["codec"])
        per_bank = []
        if codec == CODEC_BFP4_R:
            t_all = _bfp4_tiles_bytes(ed["w"].T.contiguous())
            for b, (gc0, bnc) in enumerate(bank_cols):
                parts = [
                    t_all[:, gcol0 : gcol0 + nc].contiguous().reshape(-1)
                    for sb, coff, nc, gcol0 in core_slices
                    if sb == b and nc > 0
                ]
                per_bank.append((codec, torch.cat(parts), None, None))
            return per_bank

        q_kn = ed["q"].T.contiguous()  # [I, H]
        sc = ed["scales"]  # [H, I // 64]
        t_s15 = pack_bfp2c_tiles(q_kn) if codec == CODEC_S15 else (pack_s15_5trit_tiles(q_kn) if codec == CODEC_S15_5TRIT else None)
        for b, (gc0, bnc) in enumerate(bank_cols):
            sbytes = pack_scales_compact_bank(sc[gc0 * TILE : (gc0 + bnc) * TILE])
            if codec in (CODEC_S15, CODEC_S15_5TRIT):
                parts = [
                    t_s15[:, gcol0 : gcol0 + nc].contiguous().reshape(-1)
                    for sb, coff, nc, gcol0 in core_slices
                    if sb == b and nc > 0
                ]
                per_bank.append((codec, torch.cat(parts), sbytes, None))
            else:
                wb, hb = pack_strata_bank_codes(q_kn[:, gc0 * TILE : (gc0 + bnc) * TILE], codec)
                per_bank.append((codec, wb, sbytes, hb))
        return per_bank

    for e0 in range(0, E_src, 32):
        e1 = min(E_src, e0 + 32)
        if n_workers > 1 and (e1 - e0) >= 4:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                batch_dn = list(pool.map(_encode_dn_expert, experts_dn[e0:e1]))
        else:
            batch_dn = [_encode_dn_expert(ed) for ed in experts_dn[e0:e1]]
        for idx_b, per_bank in enumerate(batch_dn):
            e = e0 + idx_b
            for b, (codec, wbytes, sbytes, hbytes) in enumerate(per_bank):
                woff = dn_bank_off[b]
                wpad = _align64(wbytes.numel())
                if wpad > wbytes.numel():
                    wbytes = torch.cat([wbytes, torch.zeros(wpad - wbytes.numel(), dtype=torch.uint8)])
                dn_bank_chunks[b].append(wbytes)
                dn_bank_off[b] += wpad

                soff = 0
                if sbytes is not None:
                    soff = dn_bank_off[b]
                    spad = _align64(sbytes.numel())
                    if spad > sbytes.numel():
                        sbytes = torch.cat([sbytes, torch.zeros(spad - sbytes.numel(), dtype=torch.uint8)])
                    dn_bank_chunks[b].append(sbytes)
                    dn_bank_off[b] += spad

                hoff = 0
                if hbytes is not None:
                    hoff = dn_bank_off[b]
                    hpad = _align64(hbytes.numel())
                    if hpad > hbytes.numel():
                        hbytes = torch.cat([hbytes, torch.zeros(hpad - hbytes.numel(), dtype=torch.uint8)])
                    dn_bank_chunks[b].append(hbytes)
                    dn_bank_off[b] += hpad

                row_idx = e * banks + b
                dn_meta[row_idx, 0] = codec
                dn_meta[row_idx, 1] = woff
                dn_meta[row_idx, 2] = soff
                dn_meta[row_idx, 3] = hoff

    if E > E_src:
        base_off = list(dn_bank_off)
        base_bufs = [torch.cat(dn_bank_chunks[b]) for b in range(banks)]
        for e in range(E_src, E):
            src_e = e % E_src
            rep_k = e // E_src
            for b in range(banks):
                delta = rep_k * base_off[b]
                srow = src_e * banks + b
                drow = e * banks + b
                dn_meta[drow, 0] = dn_meta[srow, 0]
                dn_meta[drow, 1] = int(dn_meta[srow, 1].item()) + delta
                dn_meta[drow, 2] = (int(dn_meta[srow, 2].item()) + delta) if int(dn_meta[srow, 2].item()) else 0
                dn_meta[drow, 3] = (int(dn_meta[srow, 3].item()) + delta) if int(dn_meta[srow, 3].item()) else 0
        reps = E // E_src
        rem = E % E_src
        dn_flats_raw = []
        for b in range(banks):
            parts = [base_bufs[b]] * reps
            if rem > 0:
                end_b = int(dn_meta[rem * banks + b, 1].item())
                parts.append(base_bufs[b][:end_b])
            cat = torch.cat(parts)
            dn_bank_off[b] = cat.numel()
            dn_flats_raw.append(cat)
    else:
        dn_flats_raw = [torch.cat(dn_bank_chunks[b]) for b in range(banks)]

    dn_max = max(dn_bank_off)
    dn_r = 256
    dn_wrow = _align64(-(-dn_max // dn_r))
    dn_bank_size = dn_r * dn_wrow
    dn_flats = []
    for b in range(banks):
        cat = dn_flats_raw[b]
        if cat.numel() < dn_bank_size:
            cat = torch.cat([cat, torch.zeros(dn_bank_size - cat.numel(), dtype=torch.uint8)])
        dn_flats.append(cat.reshape(dn_r, dn_wrow))
    dn_host = torch.stack(dn_flats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous()
    del dn_flats, dn_flats_raw, dn_bank_chunks
    dn_host, dn_mc = _bank_pages(dn_host, dn_r, dn_wrow, banks)
    dn_dev = ttnn.from_torch(dn_host, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc)
    del dn_host
    dn_meta_dev = ttnn.from_torch(
        dn_meta.view(torch.uint8).reshape(E * banks, 64).contiguous(),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    if E > E_src:
        reps = (E + E_src - 1) // E_src
        inv_sxd_full = inv_sxd.repeat(reps, 1)[:E].contiguous()
    else:
        inv_sxd_full = inv_sxd.contiguous()

    inv_sxd_dev = ttnn.from_torch(
        inv_sxd_full.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    return {
        "E": E,
        "H": H,
        "I": I,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "bank_cols": bank_cols,
        "core_slices": core_slices,
        "gu": gu_dev,
        "gu_meta": gu_meta_dev,
        "dn": dn_dev,
        "dn_meta": dn_meta_dev,
        "inv_sxd": inv_sxd_dev,
        "gu_bytes": banks * gu_bank_size,
        "dn_bytes": banks * dn_bank_size,
        "total_bytes": banks * (gu_bank_size + dn_bank_size) + E * I * 2,
        "act_mode": act_mode,
        "group_size": group_size,
        "gt": group_size // TILE,
    }


def _check_gu_width(P: dict, act_mode: str) -> None:
    # A 24-tile reduction has one shared eight-tile tail per column pair.
    # Only mixed S2_K/S3_K banks have that layout.
    if P["H"] % (16 * TILE) and not (
        (P["H"], P["I"], P["banks"], P["gu_ps"]) == (768, 1024, 8, 1)
        and act_mode == "clamped_relu2" and P.get("gu_pair_tail", False)
    ):
        raise ValueError(f"Unsupported gate/up tile layout for H={P['H']}, I={P['I']}")


def _uses_trits(pack, part):
    return part in pack.get("trit_parts", ())


def paired_gate_codes_eligible(pack):
    return (not _uses_trits(pack, "gu") and pack["H"] % (64 * TILE) == 0
            and int(pack.get("gt", 2)) in (2, 4)
            and bool({CODEC_S2K, CODEC_S3K}.intersection(pack.get("routed_codecs", ()))))


def gate_up(
    x_rot,
    P: dict,
    ids,
    w,
    k: int,
    *,
    exp_cpb: int = 5,
    ids32: bool = False,
    swiglu_limit: Optional[float] = None,
    clamp_after_silu: bool = False,
    act_mode: Optional[str] = None,
    memory_config=None,
    flash_decode: bool = False,
):
    if _uses_trits(P, "gu"):
        from tt_strata.kernels.v2 import trit

        return trit.gate_up(
            x_rot, P, ids, w, k, exp_cpb=exp_cpb, ids32=ids32, swiglu_limit=swiglu_limit,
            clamp_after_silu=clamp_after_silu, act_mode=act_mode, memory_config=memory_config,
        )
    dev = x_rot.device()
    H, I, banks, gu_ps = P["H"], P["I"], P["banks"], P["gu_ps"]
    mode = act_mode or P.get("act_mode", "swiglu")
    assert mode in ("swiglu", "clamped_relu2"), f"Unsupported act_mode={mode!r}"
    _check_gu_width(P, mode)
    act_mode_id = 1 if mode == "clamped_relu2" else 0
    kt, it = H // TILE, I // TILE
    pairs = (it // 2) if act_mode_id == 1 else it
    gt = int(P.get("gt", 2))
    kw = 8
    nc = 6
    np_cnt = ((kt // gt) + 31) // 32
    g_sz = dev.compute_with_storage_grid_size()
    workers = int(g_sz.x) * int(g_sz.y)
    max_exp_cpb = max(1, workers // (banks * gu_ps))
    from tt_strata.kernels.strata_moe_tp4i import (
        GU_ROW_SPLIT_MAX_WORKERS,
        gu_row_split_eligible,
        gu_row_split_enabled,
    )
    native = P.get("glimmer_gu_native", False)
    stream = P.get("glimmer_gu_stream", False)
    if stream and (not native or (H, I, banks, gt, P.get("chips")) != (6656, 1280, 8, 2, 4)
                   or k not in (4, 16) or act_mode_id != 0 or workers < 80 or gu_ps < 2):
        raise ValueError("STRATA_GLIM_GU_STREAM needs native Glimmer EP4 G64, >=80 workers and >=2 GU splits")
    row_split = (
        not native and gu_row_split_enabled()
        and "gu" not in P.get("trit_parts", ())
        and gu_row_split_eligible(
            H, I, k, banks, gu_ps, mode, grid_cores=workers, group_size=gt * TILE
        )
    )
    rs_work = None
    xy_table = None
    if row_split:
        n_workers = min(workers, GU_ROW_SPLIT_MAX_WORKERS)
        rs_work = _place_row_split_cores(dev, banks, n_workers)
        xy_table = _row_split_xy_table(dev, [c for c, _ in rs_work])
        if xy_table is None:
            row_split = False
            rs_work = None
    if row_split:
        path_in_use("STRATA_GU_ROW_SPLIT")
    # On Flash a rank often routes to at most three experts. Let a bank's
    # twelve workers cover four column pairs each for three local experts.
    # Skip under TP4_I where every chip executes all k experts uniformly.
    balance = (
        not row_split
        and os.environ.get("STRATA_BALANCE_MCKP_GU") == "1" and act_mode_id == 1
        and (H, I, banks, gu_ps) == (1536, 1792, 8, 2)
        and exp_cpb == 5 and max_exp_cpb >= 6
        and P.get("sharding", "ep") != "tp4_i"
    )
    exp_cpb = 6 if balance else min(exp_cpb, max_exp_cpb)
    lim_bits = 0 if (swiglu_limit is None or float(swiglu_limit) <= 0.0) else struct.unpack("<I", struct.pack("<f", float(swiglu_limit)))[0]
    two_inv_lim_bits = 0 if lim_bits == 0 else struct.unpack("<I", struct.pack("<f", 2.0 / float(swiglu_limit)))[0]
    total_cpb = gu_ps * exp_cpb
    # Share the column pairs of all local experts evenly between all workers. A unit holds at least one pair,
    # so at most 16 pairs per worker fit the kernel's 16 units. KT=24 always computes a bank's two pairs together.
    # A split layout always runs all k experts, so both schedules are known here. GLM's busiest worker has two pairs in
    # either one and would only get them in two units.
    stock_peak = -(-k // exp_cpb) * -(-(-(-pairs // banks)) // gu_ps)
    no_gain = P.get("sharding", "ep") == "tp4_i" and -(-pairs * k // workers) >= stock_peak
    spread = (
        (P.get("gu_spread", False) or os.environ.get("STRATA_GU_SPREAD", "1" if (H, I) in SPREAD_SHAPES else "0") == "1")
        and not row_split and not no_gain
        and workers > banks * total_cpb and pairs * k <= 16 * workers and kt != 24
    )
    # The ordinary paired reader needs an even number of S3K packets
    # per pass. GU_48 uses a separate one-pass, S2K-only reader.
    pair = (P.get("pair_gu", False) or P.get("i4_expert_pair", False)) and paired_gate_codes_eligible(P)
    from tt_strata.runners.decode_options import flash_option

    gu48 = (flash_decode and flash_option("STRATA_NEMO_GU_48", chips=P.get("chips", 1)) and not ids32
            and act_mode_id == 1 and nemo_gu48_eligible(P, k, workers))
    if row_split and (gu48 or pair):
        switch = ("STRATA_NEMO_GU_48" if gu48 else
                  "STRATA_I4_EXPERT_PAIR" if P.get("i4_expert_pair") else "STRATA_CARRY_EXPERT")
        raise ValueError(f"{switch} requires STRATA_GU_ROW_SPLIT=0 for this expert layout")
    if gu48:
        spread = True
        path_in_use("STRATA_NEMO_GU_48")
    if spread:
        path_in_use("STRATA_GU_SPREAD")
    schedule = 2 if spread else int(balance)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    h = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, k * I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    fidelity = _moe_fidelity()
    if row_split:
        assert rs_work is not None and xy_table is not None
        n_workers = len(rs_work)
        codec_mask = sum(1 << c for c in P.get("routed_codecs", range(5)) if c < 5)  # 255 marks an expert of another chip
        key = (
            "strata_gu_bh_rs",
            codec_mask,
            str(fidelity),
            id(dev),
            H,
            I,
            banks,
            gu_ps,
            k,
            n_workers,
            gt,
            bool(ids32),
            lim_bits,
            clamp_after_silu,
            act_mode_id,
            str(x_rot.memory_config()),
            str(ids.memory_config()),
            str(w.memory_config()),
            str(xy_table.memory_config()),
            str(mc),
        )

        def build_program_rs(fast_mode):
            cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
            prog = _PROGRAMS.get(cache_key)
            if prog is None:
                cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in rs_work])
                w4_pages = 2 * kw * nc  # 96
                w2_pages = 2 * kw * nc  # 96
                wu_pages = (64 if dn_c64 else 32) if fast_mode & mckp_dispatch.COALESCE else 16
                cbs = [
                    _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
                    _cb(cores, 1, ttnn.bfloat16, BF_TILE, kt),
                    _cb(cores, 2, ttnn.bfloat4_b, BFP4_TB, w4_pages),
                    _cb(cores, 3, ttnn.bfloat4_b, BFP2_TB, w2_pages),
                    _cb(cores, 4, ttnn.uint32, U32_TILE, 6),
                    (_cb(cores, 5, ttnn.bfloat4_b, BFP4_TB, wu_pages)
                     if os.environ.get("STRATA_WU_BFP4") == "1"
                     else _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages)),
                    _cb(cores, 6, ttnn.bfloat16, BF_TILE, np_cnt * nc),
                    _cb(cores, 7, ttnn.float32, FP32_TILE, 2 * nc),
                    _cb(cores, 8, ttnn.float32, FP32_TILE, 2 * nc),
                    _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
                    _cb(cores, 10, ttnn.bfloat16, BF_TILE, 1),
                    _cb(cores, 11, ttnn.bfloat16, BF_TILE, 14),
                    _cb(cores, 12, ttnn.bfloat16, BF_TILE, 15),
                    _cb(cores, 13, ttnn.bfloat4_b, BFP4_TB, w4_pages),
                    _cb(cores, 14, ttnn.bfloat4_b, BFP2_TB, w2_pages),
                    _cb(cores, 15, ttnn.float32, FP32_TILE, 3),
                    _cb(cores, 16, ttnn.bfloat16, BF_TILE, 12),
                    _cb(cores, 17, ttnn.float32, FP32_TILE, 2),
                    _cb(cores, 18, ttnn.float32, FP32_TILE, 6),
                ]
                semaphores = [
                    ttnn.SemaphoreDescriptor(
                        id=0,
                        core_type=ttnn.CoreType.WORKER,
                        core_ranges=cores,
                        initial_value=0,
                    )
                ]
                ct_r = [kt, kw, nc, k, n_workers, banks, pairs, int(ids32), w2_pages, gu_ps, gt, 0]
                for t in (x_rot, ids, w, P["gu_meta"]):
                    ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                ct_w = [kt, kw, nc, k, n_workers, banks, pairs, int(ids32), w2_pages, gu_ps, act_mode_id, 0]
                for t in (h, ids, P["gu_meta"], xy_table):
                    ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                ct_c = [kt, kw, lim_bits, act_mode_id, two_inv_lim_bits, gt, int(clamp_after_silu)]

                ccfg = ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                )
                utd = [ttnn.UnpackToDestMode.Default] * 64
                utd[17] = ttnn.UnpackToDestMode.UnpackToDestFp32
                ccfg.unpack_to_dest_mode = utd

                rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for wid, (c, home_bank) in enumerate(rs_work):
                    vc = home_bank & 3
                    rd[c.x][c.y] = [
                        x_rot.buffer_address(),
                        P["gu"].buffer_address(),
                        P["gu_meta"].buffer_address(),
                        ids.buffer_address(),
                        w.buffer_address(),
                        wid,
                        home_bank,
                        vc,
                    ]
                    wr[c.x][c.y] = [
                        h.buffer_address(),
                        P["gu"].buffer_address(),
                        P["gu_meta"].buffer_address(),
                        ids.buffer_address(),
                        xy_table.buffer_address(),
                        wid,
                        home_bank,
                        vc,
                    ]

                prog = ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(
                            kernel_source=_row_split_source(_source("strata_moe_gu.cpp", "STRATA_GU_READER"), codec_mask),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=cores,
                            compile_time_args=ct_r,
                            runtime_args=rd,
                            config=ttnn.ReaderConfigDescriptor(),
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=_row_split_source(_source("strata_moe_gu.cpp", "STRATA_GU_WRITER"), codec_mask),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=cores,
                            compile_time_args=ct_w,
                            runtime_args=wr,
                            config=ttnn.WriterConfigDescriptor(),
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=_prepend_defines(
                                mckp_dispatch.compute_source(
                                    _row_split_source(_source("strata_moe_gu.cpp", "STRATA_GU_COMPUTE"), codec_mask),
                                    fast_mode,
                                ),
                                tuple(
                                    f"{d} 1" for d in ("STRATA_DST_FUSE_Q", "STRATA_S3K_V3")
                                    if os.environ.get(d) == "1"
                                ),
                            ),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=cores,
                            compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode),
                            runtime_args=ttnn.RuntimeArgs(),
                            config=ccfg,
                        ),
                    ],
                    semaphores=semaphores,
                    cbs=cbs,
                )
                _PROGRAMS[cache_key] = prog
            else:
                rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
                for wid, (c, home_bank) in enumerate(rs_work):
                    vc = home_bank & 3
                    rd[c.x][c.y] = [
                        x_rot.buffer_address(),
                        P["gu"].buffer_address(),
                        P["gu_meta"].buffer_address(),
                        ids.buffer_address(),
                        w.buffer_address(),
                        wid,
                        home_bank,
                        vc,
                    ]
                    wr[c.x][c.y] = [
                        h.buffer_address(),
                        P["gu"].buffer_address(),
                        P["gu_meta"].buffer_address(),
                        ids.buffer_address(),
                        xy_table.buffer_address(),
                        wid,
                        home_bank,
                        vc,
                    ]
            return prog

        try:
            mckp_dispatch.launch(P, key, kt, [x_rot, P["gu"], P["gu_meta"], ids, w, xy_table, h], build_program_rs)
        except Exception:
            ttnn.deallocate(h)
            raise
        return h

    if spread:
        # Four local Glimmer experts have five pairs per bank each. Three
        # workers split each group 1/2/2. No worker reloads X for a second
        # expert or crosses a bank boundary, and the peak stays two pairs.
        if stream and k == 4 and ids is P.get("local_ids") and workers >= 96:
            workers = 96
        work = [(c, b, i, workers) for i, (c, b) in enumerate(_place_spread(dev, banks, workers))]
    else:
        work = [(c, b, *divmod(j, exp_cpb)) for c, b, j in _place_cores(dev, banks, total_cpb)]
    key = (
        "strata_gu_bh",
        str(fidelity),
        id(dev),
        H,
        I,
        banks,
        gu_ps,
        k,
        exp_cpb,
        balance,
        spread,
        gt,
        bool(ids32),
        lim_bits,
        clamp_after_silu,
        act_mode_id,
        str(x_rot.memory_config()),
        str(ids.memory_config()),
        str(w.memory_config()),
        str(mc),
    )

    if gu48:
        key += ("gu48",)
    if pair:
        key += ("pair_gu",)
        path_in_use("STRATA_I4_EXPERT_PAIR" if P.get("i4_expert_pair") else "STRATA_CARRY_EXPERT")

    defs = ()
    if native:
        reads = 2 if P.get("glimmer_gu_pair") else 1
        defs = ("STRATA_GLIM_NATIVE 1", f"STRATA_GLIM_GU_READS {reads}")
        gu_pair_noc = stream and os.environ.get("STRATA_GLIM_GU_PAIR_NOC") == "1"
        gu_dual_noc = gu_pair_noc or (stream and os.environ.get("STRATA_GLIM_GU_DUAL_NOC") == "1")
        if stream:
            defs += ("STRATA_GLIM_GU_STREAM 1",)
            key = (*key, "glimmer_native", reads, "stream", workers)
            if gu_pair_noc:
                defs += ("STRATA_GLIM_GU_DUAL_NOC 1", "STRATA_GLIM_GU_PAIR_NOC 1")
                key = (*key, "gu_pair_noc")
                path_in_use("STRATA_GLIM_GU_PAIR_NOC")
            elif gu_dual_noc:
                defs += ("STRATA_GLIM_GU_DUAL_NOC 1",)
                key = (*key, "gu_dual_noc")
                path_in_use("STRATA_GLIM_GU_DUAL_NOC")
        else:
            key = (*key, "glimmer_native", reads)
        if os.environ.get("STRATA_GLIM_TRID") == "1":
            defs += ("STRATA_GLIM_TRID 1",)
            key = (*key, "glim_trid")
            path_in_use("STRATA_GLIM_TRID")
    if os.environ.get("STRATA_DST_FUSE_Q") == "1":
        defs += ("STRATA_DST_FUSE_Q 1",)
        key = (*key, "dst_fuse_q")
        path_in_use("STRATA_DST_FUSE_Q")
    if os.environ.get("STRATA_S3K_V3") == "1":
        defs += ("STRATA_S3K_V3 1",)
        key = (*key, "s3k_v3")
        path_in_use("STRATA_S3K_V3")
    wu_bfp4 = (not native) and os.environ.get("STRATA_WU_BFP4") == "1"
    gu_c64 = wu_bfp4 and os.environ.get("STRATA_DST_FUSE_Q") == "1" and os.environ.get("STRATA_COALESCE_64") == "1"
    if wu_bfp4:
        key = (*key, "wu_bfp4")
        path_in_use("STRATA_WU_BFP4")
    if gu_c64:
        defs += ("STRATA_COALESCE_64 1",)
        key = (*key, "c64")
        path_in_use("STRATA_COALESCE_64")
    gu_code_dual_noc = (not native) and (kt != 24) and os.environ.get("STRATA_CODE_DUAL_NOC") == "1"
    gu_code_trid = (not native) and (kt != 24) and (gu_code_dual_noc or os.environ.get("STRATA_CODE_TRID") == "1")
    if gu_code_trid:
        key = (*key, "code_trid")
        path_in_use("STRATA_CODE_TRID")
    if gu_code_dual_noc:
        defs += ("STRATA_CODE_DUAL_NOC 1", f"STRATA_WRITER_GT {gt}")
        key = (*key, "code_dual_noc")
        path_in_use("STRATA_CODE_DUAL_NOC")

    def set_runtime_args(rd, wr):
        gu_addr = P["gu"].buffer_address()
        meta_addr = P["gu_meta"].buffer_address()
        ids_addr = ids.buffer_address()
        x_addr, w_addr, h_addr = x_rot.buffer_address(), w.buffer_address(), h.buffer_address()
        for c, b, split, j_exp in work:
            rd[c.x][c.y] = [x_addr, gu_addr, meta_addr, ids_addr, w_addr, b, split, j_exp, b & 3]
            wr[c.x][c.y] = [h_addr, gu_addr, meta_addr, ids_addr, b, split, j_exp, b & 3]

    def gu_source(role):
        source = _source("strata_moe_gu.cpp", role, experimental=bool(native or gu48 or pair))
        return _prepend_defines(source, defs + (("STRATA_NEMO_GU_48 1",) if gu48 else ()))

    def build_program(fast_mode):
        cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
        prog = _PROGRAMS.get(cache_key)
        if prog is None:
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _, _ in work])
            w4_pages = 2 * kw * nc  # 96
            w2_pages = 2 * kw * nc  # 96
            wu_pages = 48 if gu48 else ((64 if gu_c64 else 32) if fast_mode & mckp_dispatch.COALESCE else 16)
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, 1 if native else kt),
                _cb(cores, 1, ttnn.bfloat16, BF_TILE, 128 if stream else kt),
                _cb(cores, 2, ttnn.bfloat4_b, BFP4_TB, w4_pages),
                _cb(cores, 3, ttnn.bfloat4_b, BFP2_TB, w2_pages),
                _cb(cores, 4, ttnn.uint32, U32_TILE, (24 if pair else 12) if gu_code_trid else (12 if pair else 6)),
                _cb(cores, 5, ttnn.bfloat4_b, BFP4_TB, 128 if stream else 64) if native else
                (_cb(cores, 5, ttnn.bfloat4_b, BFP4_TB, wu_pages) if wu_bfp4 else
                 _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages)),
                _cb(cores, 6, ttnn.bfloat16, BF_TILE, np_cnt * nc),
                _cb(cores, 7, ttnn.float32, FP32_TILE, 2 * nc),
                _cb(cores, 8, ttnn.float32, FP32_TILE, 2 * nc),
                _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
                _cb(cores, 10, ttnn.bfloat16, BF_TILE, 1),
                _cb(cores, 11, ttnn.bfloat16, BF_TILE, 14),
                _cb(cores, 12, ttnn.bfloat16, BF_TILE, 14),
                _cb(cores, 13, ttnn.bfloat4_b, BFP4_TB, w4_pages),
                _cb(cores, 14, ttnn.bfloat4_b, BFP2_TB, w2_pages),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, 12),
                *([_cb(cores, 19, ttnn.bfloat4_b, BFP4_TB, 128)] if (native and gu_dual_noc) else []),
                *([_cb(cores, 20, ttnn.uint32, U32_TILE, 24 if pair else 12)] if gu_code_dual_noc else []),
            ]
            ct_r = [kt, kw, nc, k, exp_cpb, banks, pairs, int(ids32), w2_pages, gu_ps, gt, schedule]
            for t in (x_rot, ids, w, P["gu_meta"]):
                ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_w = [kt, kw, nc, k, exp_cpb, banks, pairs, int(ids32), w2_pages, gu_ps, act_mode_id, schedule]
            for t in (h, ids, P["gu_meta"]):
                ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_c = [kt, kw, lim_bits, act_mode_id, two_inv_lim_bits, gt, int(clamp_after_silu)]

            rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            set_runtime_args(rd, wr)

            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=("#define STRATA_PAIR_GU 1\n" if pair else "")
                                      + ("#define STRATA_CODE_TRID 1\n" if gu_code_trid else "")
                                      + gu_source("STRATA_GU_READER"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_r,
                        runtime_args=rd,
                        # Keep weight traffic on the original reader NoC.
                        config=ttnn.WriterConfigDescriptor() if stream else ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=(("#define STRATA_PAIR_GU 1\n" if pair else "")
                                       + ("#define STRATA_CODE_TRID 1\n" if gu_code_dual_noc else "")
                                       + gu_source("STRATA_GU_WRITER")),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_w,
                        runtime_args=wr,
                        config=ttnn.ReaderConfigDescriptor() if stream else ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=mckp_dispatch.compute_source(gu_source("STRATA_GU_COMPUTE"), fast_mode),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode),
                        runtime_args=ttnn.RuntimeArgs(),
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=fidelity,
                            math_approx_mode=False,
                            fp32_dest_acc_en=True,
                            dst_full_sync_en=True,
                        ),
                    ),
                ],
                semaphores=[],
                cbs=cbs,
            )
            _PROGRAMS[cache_key] = prog
        else:
            set_runtime_args(prog.kernels[0].runtime_args, prog.kernels[1].runtime_args)
        return prog

    try:
        tensors = [x_rot, P["gu"], P["gu_meta"], ids, w, h]
        if gu48:
            ttnn.generic_op(tensors, build_program(mckp_dispatch.FAST_UNPACK))
        else:
            mckp_dispatch.launch(P, key, kt, tensors, build_program)
    except Exception:
        ttnn.deallocate(h)
        raise
    if stream:
        path_in_use("STRATA_GLIM_GU_STREAM")
    return h


def _dn_cb_l1_bytes(
    it: int,
    kw: int,
    nc_max: int,
    nc_lcm: int,
    max_splits: int,
    wu_pages: int,
) -> int:
    nch = it // kw
    w_pages = (2 if nch >= 4 else 1) * nc_lcm * kw
    part_pages = (max_splits - 1) * nc_max if max_splits > 1 else 0
    return (
        2 * it * BF_TILE
        + 2 * w_pages * BFP4_TB
        + 2 * w_pages * BFP2_TB
        + 6 * U32_TILE
        + wu_pages * BFP8_TB
        + nc_lcm * BF_TILE
        + nc_lcm * FP32_TILE
        + 2 * nc_max * FP32_TILE
        + 2 * BF_TILE
        + (22 + 18) * BF_TILE
        + nc_max * BF_TILE
        + part_pages * FP32_TILE
    )


def _dn_reslice_5trit_cols(bank_cols_b: int, orig_cpb: int, coff: int, nc: int) -> int:
    q, r = divmod(bank_cols_b, orig_cpb)
    c_end = coff + nc
    orig_coff = 0
    span = 0
    for j in range(orig_cpb):
        orig_nc = q + (1 if j < r else 0)
        if orig_nc > 0:
            orig_end = orig_coff + orig_nc
            if max(orig_coff, coff) < min(orig_end, c_end):
                span += orig_nc
            orig_coff = orig_end
    return span


def _plan_dn_bank_split(
    bnc: int,
    k: int,
    max_wpb: int,
    orig_cpb: int,
    max_nc: int,
    *,
    it: int,
    kw: int,
    allow_reslice: bool,
    target_cap: Optional[int] = None,
) -> Optional[Tuple[List[Tuple[int, int, int]], int]]:
    if bnc <= 0 or k <= 1 or max_wpb <= 0:
        return None
    orig_q, orig_r = divmod(bnc, orig_cpb)
    orig_ncs = [orig_q + (1 if j < orig_r else 0) for j in range(orig_cpb)]
    orig_ncs = [nc for nc in orig_ncs if nc > 0]
    stock_max = max(orig_ncs) * k
    lower = max(1, (bnc * k + max_wpb - 1) // max_wpb)
    max_s_allowed = min(k, _DN_MAX_SPLITS)
    wu_check = 32 if it >= 32 else 16
    l1_cap = _BH_L1_BYTES - _DN_MIN_FREE_L1

    def _fits(slices_nc_s: Sequence[Tuple[int, int]]) -> Optional[Tuple[int, int, int, int]]:
        tot_w = sum(s for _, s in slices_nc_s)
        if tot_w > max_wpb:
            return None
        nc_max = max(nc for nc, _ in slices_nc_s)
        nc_lcm = math.lcm(*(nc for nc, _ in slices_nc_s))
        max_s = max(s for _, s in slices_nc_s)
        if max_s > _DN_MAX_SPLITS:
            return None
        if _dn_cb_l1_bytes(it, kw, nc_max, nc_lcm, max_s, wu_check) > l1_cap:
            return None
        off = 0
        max_span = nc_max
        for nc, _ in slices_nc_s:
            max_span = max(max_span, _dn_reslice_5trit_cols(bnc, orig_cpb, off, nc))
            off += nc
        stg = _align64(max(kw * nc_max * BFP2_DB, kw * max_span * S15_5TRIT_DB, 4096))
        if stg > _DN_MAX_STAGE_BYTES:
            return None
        same_orig = [nc for nc, _ in slices_nc_s] == orig_ncs
        return (max_s, nc_lcm, 0 if same_orig else 1, tot_w)

    upper = max(stock_max, target_cap or stock_max)
    for target in range(lower, upper):
        best_rank = None
        best_seq = None

        # Candidate 1: keep original column slices, split experts only.
        if all(nc <= max_nc for nc in orig_ncs):
            seq = []
            ok = True
            for nc in orig_ncs:
                s = 1
                while s <= max_s_allowed and nc * ((k + s - 1) // s) > target:
                    s += 1
                if s > max_s_allowed:
                    ok = False
                    break
                seq.append((nc, s))
            if ok:
                rk = _fits(seq)
                if rk is not None:
                    best_rank = rk
                    best_seq = seq

        # Candidate 2: re-slice columns across the bank (1..max_nc) to reduce max col-experts.
        if allow_reslice:
            opts = []
            for nc in range(1, min(max_nc, bnc) + 1):
                s = 1
                while s <= max_s_allowed and nc * ((k + s - 1) // s) > target:
                    s += 1
                if s <= min(max_s_allowed, max_wpb):
                    opts.append((nc, s))
            # DP over (cols_covered, lcm_val) -> (min_workers, max_splits, tuple_of_(nc, s)).
            # Non-increasing nc order places smaller tail slices at the end of the bank.
            dp: Dict[Tuple[int, int, int], Tuple[int, int, Tuple[Tuple[int, int], ...]]] = {
                (0, 1, max_nc): (0, 1, ())
            }
            for cols in range(bnc):
                for (c, lcm_v, last_nc), (w_used, ms, seq_t) in list(dp.items()):
                    if c != cols:
                        continue
                    for nc, s in opts:
                        if nc > last_nc or c + nc > bnc or w_used + s > max_wpb:
                            continue
                        nl = math.lcm(lcm_v, nc)
                        nw = w_used + s
                        nms = max(ms, s)
                        st = (c + nc, nl, nc)
                        cand = (nw, nms, seq_t + ((nc, s),))
                        prev = dp.get(st)
                        if prev is None or (cand[1], cand[0]) < (prev[1], prev[0]):
                            dp[st] = cand
            for (c, _lcm_v, _last_nc), (_w_used, _ms, seq_t) in dp.items():
                if c != bnc:
                    continue
                rk = _fits(seq_t)
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best_seq = list(seq_t)

        if best_seq is not None:
            out = []
            off = 0
            for nc, s in best_seq:
                out.append((off, nc, s))
                off += nc
            return out, target

    return None


def _plan_dn_expert_split(
    H: int,
    I: int,
    banks: int,
    orig_cpb: int,
    k: int,
    grid_cores: int,
    *,
    gt: int = 2,
    routed_codecs=None,
) -> Optional[dict]:
    it = I // TILE
    kw = default_dn_kw(I)
    r_act = it // gt
    if k <= 1 or r_act <= 0:
        return None
    max_nc = 6 if r_act == 32 else min(6, 6144 // (r_act * 64))
    if max_nc < 1:
        return None
    bank_cols = _dn_bank_cols(H, banks)
    orig_slices = _dn_core_slices(bank_cols, orig_cpb)
    stock_max_col_exp = max(nc for _, _, nc, _ in orig_slices) * k
    max_wpb = grid_cores // banks
    if max_wpb <= orig_cpb and max(bnc for _, bnc in bank_cols) <= orig_cpb:
        return None
    s23_only = bool(routed_codecs) and set(routed_codecs).issubset({CODEC_S2K, CODEC_S3K})
    allow_reslice = s23_only or (kw % 4 == 0)

    bank_plans = []
    split_max_col_exp = 0
    for gc0, bnc in bank_cols:
        res = _plan_dn_bank_split(
            bnc,
            k,
            max_wpb,
            orig_cpb,
            max_nc,
            it=it,
            kw=kw,
            allow_reslice=allow_reslice,
            target_cap=stock_max_col_exp,
        )
        if res is None:
            return None
        slices, target = res
        bank_plans.append([(coff, nc, s, gc0 + coff) for coff, nc, s in slices])
        split_max_col_exp = max(split_max_col_exp, target)

    if split_max_col_exp >= stock_max_col_exp:
        return None

    all_slices = [sl for bp in bank_plans for sl in bp]
    total_workers = sum(s for _, _, s, _ in all_slices)
    if total_workers > grid_cores:
        return None
    max_splits = max(s for _, _, s, _ in all_slices)
    if max_splits <= 1 or max_splits > _DN_MAX_SPLITS:
        return None
    nc_max = max(nc for _, nc, _, _ in all_slices)
    nc_lcm = math.lcm(*(nc for _, nc, _, _ in all_slices))
    max_5trit_span = nc_max
    for b, bp in enumerate(bank_plans):
        bnc = bank_cols[b][1]
        for coff, nc, _, _ in bp:
            max_5trit_span = max(max_5trit_span, _dn_reslice_5trit_cols(bnc, orig_cpb, coff, nc))
    stage_bytes = _align64(max(kw * nc_max * BFP2_DB, kw * max_5trit_span * S15_5TRIT_DB, 4096))
    if stage_bytes > _DN_MAX_STAGE_BYTES:
        return None

    l1_mode1 = _dn_cb_l1_bytes(it, kw, nc_max, nc_lcm, max_splits, 16)
    l1_mode3 = _dn_cb_l1_bytes(it, kw, nc_max, nc_lcm, max_splits, 32)
    l1_req = l1_mode3 if it >= 32 else l1_mode1
    if l1_req > _BH_L1_BYTES - _DN_MIN_FREE_L1:
        return None

    return {
        "bank_plans": bank_plans,
        "total_workers": total_workers,
        "max_wpb": max(sum(s for _, _, s, _ in bp) for bp in bank_plans),
        "nc_max": nc_max,
        "nc_lcm": nc_lcm,
        "max_splits": max_splits,
        "stage_bytes": stage_bytes,
        "stock_max_col_exp": stock_max_col_exp,
        "split_max_col_exp": split_max_col_exp,
        "l1_bytes_mode1": l1_mode1,
        "l1_bytes_mode3": l1_mode3,
        "sig": (orig_cpb, max_splits, tuple(tuple((coff, nc, s) for coff, nc, s, _ in bp) for bp in bank_plans)),
    }


def _place_dn_split_workers(device, banks: int, plan: dict):
    """Place split workers near their DRAM bank and group peers near their reducer."""
    bank_plans = plan["bank_plans"]
    max_wpb = plan["max_wpb"]
    g = device.compute_with_storage_grid_size()
    if banks * max_wpb <= g.x * g.y:
        raw = _place_cores(device, banks, max_wpb)
        per_bank: List[List[ttnn.CoreCoord]] = [[] for _ in range(banks)]
        for c, b, _j in raw:
            per_bank[b].append(c)
    else:
        try:
            best = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
        except (RuntimeError, AttributeError):
            best = None
        need = [sum(s for _, _, s, _ in bp) for bp in bank_plans]
        per_bank = [[] for _ in range(banks)]
        if best is None or len(best) < banks:
            all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
            idx = 0
            for b in range(banks):
                for _ in range(need[b]):
                    per_bank[b].append(all_cores[idx])
                    idx += 1
        else:
            free = {(cx, cy) for cx in range(g.x) for cy in range(g.y)}
            for j in range(max_wpb):
                for b in range(banks):
                    if j >= need[b]:
                        continue
                    o = best[b]
                    cx, cy = min(free, key=lambda f, o=o: (abs(f[0] - o.x) + abs(f[1] - o.y), f[1], f[0]))
                    free.discard((cx, cy))
                    per_bank[b].append(ttnn.CoreCoord(cx, cy))

    if (
        hasattr(device, "get_device_ids")
        and hasattr(device, "get_num_devices")
        and len(device.get_device_ids()) != device.get_num_devices()
    ):
        return None
    phys: Dict[Tuple[int, int], Tuple[int, int]] = {}
    try:
        for b in range(banks):
            need_b = sum(s for _, _, s, _ in bank_plans[b])
            for c in per_bank[b][:need_b]:
                p = device.worker_core_from_logical_core(c)
                phys[(c.x, c.y)] = (int(p.x), int(p.y))
    except AttributeError:
        return None
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None

    workers = []
    for b, bp in enumerate(bank_plans):
        need_b = sum(s for _, _, s, _ in bp)
        pool = list(per_bank[b][:need_b])
        ordered_slices = sorted(bp, key=lambda sl: (-sl[2], -sl[1], sl[0]))
        for coff, nc, split_cnt, gcol0 in ordered_slices:
            c0 = pool.pop(0)
            rx, ry = phys[(c0.x, c0.y)]
            recv_xy = (rx << 16) | ry
            group = [c0]
            if split_cnt > 1:
                pool.sort(
                    key=lambda c, rx=rx, ry=ry, c0=c0: (
                        abs(phys[(c.x, c.y)][0] - rx) + abs(phys[(c.x, c.y)][1] - ry),
                        abs(c.x - c0.x) + abs(c.y - c0.y),
                        c.y,
                        c.x,
                    )
                )
                for _ in range(split_cnt - 1):
                    group.append(pool.pop(0))
            for sid, c in enumerate(group):
                workers.append((c, b, coff, nc, gcol0, sid, split_cnt, recv_xy))
    return workers


def paired_down_codes_eligible(pack):
    return (not _uses_trits(pack, "dn") and pack["I"] % (64 * TILE) == 0
            and bool({CODEC_S2K, CODEC_S3K}.intersection(pack.get("routed_codecs", ()))))


def down(
    h_rot,
    P: dict,
    ids,
    k: int,
    *,
    ids32: bool = False,
    memory_config=None,
    flash_decode: bool = False,
):
    packed = P.get("glimmer_down_pack", False)
    if packed and (not P.get("glimmer_dn_native") or _uses_trits(P, "dn") or flash_decode
                   or int(P.get("gt", 2)) != 2 or k not in (4, 16)
                   or (P["H"], P["I"], P["banks"], P.get("chips")) != (6656, 1280, 8, 4)):
        raise ValueError("STRATA_GLIM_DOWN_PACK requires native Glimmer EP4 G64 down")
    if _uses_trits(P, "dn"):
        from tt_strata.kernels.v2 import trit

        return trit.down(h_rot, P, ids, k, ids32=ids32, memory_config=memory_config)
    dev = h_rot.device()
    H, I, banks, cpb = P["H"], P["I"], P["banks"], P["dn_cpb"]
    it = I // TILE
    gt = int(P.get("gt", 2))
    kw = default_dn_kw(I)
    nch = it // kw
    core_slices = P["core_slices"]
    bank_cols = P["bank_cols"]
    nc_max = max(s[2] for s in core_slices)
    assert nc_max <= 6, f"dn_cpb={cpb} gives nc_max={nc_max} > 6"
    if packed:
        # Same seven interleaved pages as bh_fast_aux.pack_decode_row.
        mc = ttnn.L1_MEMORY_CONFIG
        shape = [1, 1, TILE, math.ceil(H / (TILE * TILE)) * TILE]
    else:
        mc = memory_config or ttnn.L1_MEMORY_CONFIG
        shape = [1, 1, 1, H]
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    pair = flash_decode and os.environ.get("STRATA_NEMO_DN_PAIR") == "1"
    fast_unpack = flash_decode and os.environ.get("STRATA_NEMO_DN_UNPACK") == "1"
    prefetch = flash_decode and os.environ.get("STRATA_NEMO_DN_PREFETCH") == "1"
    if pair or fast_unpack or prefetch:
        from . import bh_nemo_down

        if bh_nemo_down.eligible(P, k, ids32):
            if pair:
                try:
                    return bh_nemo_down.down(h_rot, P, ids, y, fast_unpack=fast_unpack, prefetch=prefetch)
                except Exception:
                    ttnn.deallocate(y)
                    raise
        else:
            fast_unpack = prefetch = False

    native = P.get("glimmer_dn_native", False)
    prefetch = prefetch or P.get("glimmer_prefetch", False)
    split_plan = None
    split_workers = None
    if not native and _dn_expert_split_enabled() and "dn" not in P.get("trit_parts", ()):
        g = dev.compute_with_storage_grid_size()
        cand_plan = _plan_dn_expert_split(
            H, I, banks, cpb, k, int(g.x * g.y), gt=gt, routed_codecs=P.get("routed_codecs")
        )
        if cand_plan is not None:
            placed = _place_dn_split_workers(dev, banks, cand_plan)
            if placed is not None:
                split_plan = cand_plan
                split_workers = placed
    use_split = split_plan is not None
    if use_split:
        path_in_use("STRATA_DN_EXPERT_SPLIT")

    pair_codes = (P.get("i4_expert_pair", False) and not use_split and not prefetch
                  and paired_down_codes_eligible(P))
    if pair_codes:
        path_in_use("STRATA_I4_EXPERT_PAIR")

    work = None if use_split else _place_cores(dev, banks, cpb)
    fidelity = _moe_fidelity()
    key = (
        "strata_dn_bh",
        str(fidelity),
        id(dev),
        H,
        I,
        banks,
        k,
        cpb,
        kw,
        gt,
        bool(ids32),
        str(h_rot.memory_config()),
        str(ids.memory_config()),
        str(mc),
    )
    if use_split:
        codec_mask = sum(1 << c for c in P.get("routed_codecs", range(5)) if c < 5)  # 255 marks an expert of another chip
        key = (*key, ("dn_split", split_plan["sig"], codec_mask))
    if pair_codes:
        key = (*key, "pair_dn_codes")
    # Two columns per worker, each with 40 native tiles. The weight
    # producer publishes three 16-page groups per column in one transfer.
    dual = packed and k == 4 and cpb == 13 and prefetch
    if native:
        key = (*key, "glimmer_native", dual)
    if packed:
        key = (*key, "glimmer_down_pack")
    if prefetch:
        key = (*key, "nemo_prefetch")
    if fast_unpack:
        key = (*key, "nemo_unpack")
    dn_wu_bfp4 = (not native) and os.environ.get("STRATA_WU_BFP4") == "1"
    dn_s3k_v3 = os.environ.get("STRATA_S3K_V3") == "1"
    dn_code_dual_noc = (not native) and (not dual) and os.environ.get("STRATA_CODE_DUAL_NOC") == "1"
    dn_code_trid = (not native) and (dn_code_dual_noc or os.environ.get("STRATA_CODE_TRID") == "1")
    dn_dst_fuse_q = os.environ.get("STRATA_DST_FUSE_Q") == "1"
    dn_c64 = dn_wu_bfp4 and dn_dst_fuse_q and os.environ.get("STRATA_COALESCE_64") == "1"
    if dn_c64:
        key = (*key, "c64")
        path_in_use("STRATA_COALESCE_64")
    dn_glim_dual_noc = bool(native and dual and os.environ.get("STRATA_GLIM_DN_DUAL_NOC") == "1")
    if dn_glim_dual_noc:
        key = (*key, "glim_dn_dual_noc")
        path_in_use("STRATA_GLIM_DN_DUAL_NOC")
    if dn_wu_bfp4:
        key = (*key, "wu_bfp4")
        path_in_use("STRATA_WU_BFP4")
    if dn_s3k_v3:
        key = (*key, "s3k_v3")
        path_in_use("STRATA_S3K_V3")
    if dn_code_trid:
        key = (*key, "code_trid")
        path_in_use("STRATA_CODE_TRID")
    if dn_code_dual_noc:
        key = (*key, "code_dual_noc")
        path_in_use("STRATA_CODE_DUAL_NOC")
    if dn_dst_fuse_q:
        key = (*key, "dst_fuse_q")
        path_in_use("STRATA_DST_FUSE_Q")

    def build_program(fast_mode):
        cache_key = (*key, ("fast_mckp", fast_mode)) if fast_mode else key
        prog = _PROGRAMS.get(cache_key)
        if prog is None:
            if use_split:
                cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in split_workers])
                plan_nc_max = split_plan["nc_max"]
                nc_lcm = split_plan["nc_lcm"]
                stage_bytes = split_plan["stage_bytes"]
                max_splits = split_plan["max_splits"]
            else:
                cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
                plan_nc_max = nc_max
                nc_lcm = math.lcm(*(nc for _, _, nc, _ in core_slices if nc))
                stage_bytes = _align64(max(kw * plan_nc_max * BFP2_DB, 4096))
                max_splits = 1
            w_pages = (2 if nch >= 4 else 1) * nc_lcm * kw
            wu_pages = 32 if fast_mode & mckp_dispatch.COALESCE else 16
            depth = 2 if prefetch else 1
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, it),
                _cb(cores, 1, ttnn.bfloat16, BF_TILE, it * depth),
                _cb(cores, 2, ttnn.bfloat4_b, BFP4_TB, w_pages),
                _cb(cores, 3, ttnn.bfloat4_b, BFP2_TB, w_pages),
                _cb(cores, 4, ttnn.uint32, U32_TILE, (24 if pair_codes else 12) if dn_code_trid else (12 if pair_codes else 6 * depth)),
                _cb(cores, 5, ttnn.bfloat4_b, BFP4_TB, 4 * 48 if dual else 64) if native else
                (_cb(cores, 5, ttnn.bfloat4_b, BFP4_TB, wu_pages) if dn_wu_bfp4 else
                 _cb(cores, 5, ttnn.bfloat8_b, BFP8_TB, wu_pages)),
                _cb(cores, 6, ttnn.bfloat16, BF_TILE, nc_lcm * depth),
                _cb(cores, 7, ttnn.float32, FP32_TILE, nc_lcm),
                _cb(cores, 8, ttnn.float32, FP32_TILE, plan_nc_max),
                _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
                _cb(cores, 10, ttnn.bfloat16, BF_TILE, 1),
                _cb(cores, 11, ttnn.bfloat16, BF_TILE, 22),
                _cb(cores, 12, ttnn.float32, FP32_TILE, plan_nc_max),
                _cb(cores, 13, ttnn.bfloat4_b, BFP4_TB, w_pages),
                _cb(cores, 14, ttnn.bfloat4_b, BFP2_TB, w_pages),
                _cb(cores, 15, ttnn.bfloat16, BF_TILE, 18),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, plan_nc_max),
            ]
            if use_split:
                cbs.append(_cb(cores, 18, ttnn.float32, FP32_TILE, (max_splits - 1) * plan_nc_max))
            if dn_glim_dual_noc:
                cbs.append(_cb(cores, 19, ttnn.bfloat4_b, BFP4_TB, 4 * 48))
            if dn_code_dual_noc:
                cbs.append(_cb(cores, 20, ttnn.uint32, U32_TILE, 24 if pair_codes else 12))
            ct_r = [k, it, kw, plan_nc_max, banks, int(ids32), w_pages, nc_lcm * depth, stage_bytes, gt]
            for t in (h_rot, ids, P["dn_meta"]):
                ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_w = [k, it, kw, banks, int(ids32), w_pages, stage_bytes]
            for t in (y, ids, P["dn_meta"]):
                ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            if use_split:
                ct_r.append(cpb)
                ct_w.append(cpb)
            ct_c = [k, it, kw]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            if use_split:
                for c, b, coff, ncols, gcol0, sid, scnt, recv_xy in split_workers:
                    vc = b & 3
                    rd[c.x][c.y] = [
                        h_rot.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        ncols,
                        bank_cols[b][1],
                        vc,
                        sid,
                        scnt,
                    ]
                    wr[c.x][c.y] = [
                        y.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        gcol0,
                        ncols,
                        vc,
                        bank_cols[b][1],
                        sid,
                        scnt,
                        recv_xy,
                    ]
                    cp[c.x][c.y] = [coff, sid, scnt]
            else:
                for (c, b, j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
                    assert sb == b
                    vc = b & 3
                    rd[c.x][c.y] = [
                        h_rot.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        ncols,
                        bank_cols[b][1],
                        vc,
                    ]
                    wr[c.x][c.y] = [
                        y.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        gcol0,
                        ncols,
                        vc,
                        *([bank_cols[b][1]] if dn_code_dual_noc else []),
                    ]
                    cp[c.x][c.y] = [coff]

            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=fidelity,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=True,
            )
            if use_split:
                utd = [ttnn.UnpackToDestMode.Default] * 64
                utd[12] = ttnn.UnpackToDestMode.UnpackToDestFp32
                utd[18] = ttnn.UnpackToDestMode.UnpackToDestFp32
                ccfg.unpack_to_dest_mode = utd
            sems = (
                [ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)]
                if use_split
                else []
            )
            # The split kernels always read their circular-buffer writes back before the push.
            split_defs = (f"STRATA_DN_SPLIT {codec_mask}u", *_DN_READ_BACKS) if use_split else ()
            if native:
                split_defs += ("STRATA_GLIM_NATIVE 1",)
            if prefetch:
                split_defs += ("STRATA_DN_PREFETCH 1",)

            if dn_code_dual_noc:
                split_defs += ("STRATA_CODE_DUAL_NOC 1",)
            if dn_dst_fuse_q:
                split_defs += ("STRATA_DST_FUSE_Q 1",)
            if dn_c64:
                split_defs += ("STRATA_COALESCE_64 1",)
            if dn_glim_dual_noc:
                split_defs += ("STRATA_GLIM_DN_DUAL_NOC 1",)
            reader_defs = (*split_defs, "STRATA_PAIR_DN_CODES 1") if pair_codes else split_defs
            if dn_code_trid:
                reader_defs += ("STRATA_CODE_TRID 1",)
            writer_defs = (*split_defs, "STRATA_PAIR_DN_CODES 1") if (dn_code_dual_noc and pair_codes) else split_defs
            if dn_code_dual_noc:
                writer_defs += ("STRATA_CODE_TRID 1",)
            if packed:
                reader_defs += _DN_READ_BACKS
                writer_defs += (*_DN_READ_BACKS, "STRATA_GLIM_DOWN_PACK 1")

            if dual:
                reader_defs += ("STRATA_GLIM_DUAL_NOC 1",)
                writer_defs += ("STRATA_GLIM_DUAL_NOC 1",)

            def dn_source(role, defines):
                source = _source("strata_moe_dn.cpp", role, experimental=bool(native or pair_codes))
                return _prepend_defines(source, defines)

            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=dn_source("STRATA_DN_READER", reader_defs),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_r,
                        runtime_args=rd,
                        config=ttnn.WriterConfigDescriptor() if dual else ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=dn_source("STRATA_DN_WRITER", writer_defs),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_w,
                        runtime_args=wr,
                        config=ttnn.ReaderConfigDescriptor() if dual else ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=mckp_dispatch.compute_source(
                            dn_source("STRATA_DN_COMPUTE", split_defs + (("STRATA_S3K_V3 1",) if dn_s3k_v3 else ())),
                            fast_mode,
                        ),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=mckp_dispatch.compute_args(ct_c, fast_mode),
                        runtime_args=cp,
                        config=ccfg,
                    ),
                ],
                semaphores=sems,
                cbs=cbs,
            )
            _PROGRAMS[cache_key] = prog
        else:
            rd, wr, cp = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args, prog.kernels[2].runtime_args
            if use_split:
                for c, b, coff, ncols, gcol0, sid, scnt, recv_xy in split_workers:
                    vc = b & 3
                    rd[c.x][c.y] = [
                        h_rot.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        ncols,
                        bank_cols[b][1],
                        vc,
                        sid,
                        scnt,
                    ]
                    wr[c.x][c.y] = [
                        y.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        gcol0,
                        ncols,
                        vc,
                        bank_cols[b][1],
                        sid,
                        scnt,
                        recv_xy,
                    ]
                    cp[c.x][c.y] = [coff, sid, scnt]
            else:
                for (c, b, j), (sb, coff, ncols, gcol0) in zip(work, core_slices):
                    vc = b & 3
                    rd[c.x][c.y] = [
                        h_rot.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        ncols,
                        bank_cols[b][1],
                        vc,
                    ]
                    wr[c.x][c.y] = [
                        y.buffer_address(),
                        P["dn"].buffer_address(),
                        P["dn_meta"].buffer_address(),
                        ids.buffer_address(),
                        b,
                        coff,
                        gcol0,
                        ncols,
                        vc,
                        *([bank_cols[b][1]] if dn_code_dual_noc else []),
                    ]
                    cp[c.x][c.y] = [coff]
        return prog

    tensors = [h_rot, P["dn"], P["dn_meta"], ids, y]
    try:
        if fast_unpack:
            # Keep the original worker count and 16-tile unpack chunks.
            ttnn.generic_op(tensors, build_program(mckp_dispatch.FAST_UNPACK))
            path_in_use(bh_nemo_down.UNPACK)
        else:
            mckp_dispatch.launch(P, key, it, tensors, build_program)
    except Exception:
        ttnn.deallocate(y)
        raise
    if prefetch:
        path_in_use("STRATA_GLIM_PREFETCH" if P.get("glimmer_prefetch") else bh_nemo_down.PREFETCH)
    if packed:
        path_in_use("STRATA_GLIM_DOWN_PACK")
    return y


def moe_layer(
    x,
    P: dict,
    ids,
    w,
    k: int,
    h128=None,
    *,
    gu_exp_cpb: int = 5,
    ids32: bool = False,
    swiglu_limit: Optional[float] = None,
    clamp_after_silu: bool = False,
    act_mode: Optional[str] = None,
    x_rot=None,
    memory_config=None,
    flash_decode: bool = False,
):
    dev = (x_rot if x_rot is not None else x).device()
    if h128 is None:
        h128 = fwht128_matrix(dev)
    own_xrot = x_rot is None
    if own_xrot:
        x_rot = fwht128(x, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
    try:
        h = gate_up(
            x_rot, P, ids, w, k,
            exp_cpb=gu_exp_cpb, ids32=ids32, swiglu_limit=swiglu_limit, act_mode=act_mode,
            clamp_after_silu=clamp_after_silu,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            flash_decode=flash_decode,
        )
    finally:
        if own_xrot:
            ttnn.deallocate(x_rot)
    try:
        if P.get("is_bfp4_only") or P.get("inv_sxd_unit"):
            h_rot = fwht128(h, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
        else:
            h_rot = fwht128_sxd(h, P["inv_sxd"], ids, k, P["I"], h128, ids32=ids32, memory_config=ttnn.L1_MEMORY_CONFIG)
    finally:
        ttnn.deallocate(h)
    try:
        return down(h_rot, P, ids, k, ids32=ids32, memory_config=memory_config or ttnn.L1_MEMORY_CONFIG,
                    flash_decode=flash_decode)
    finally:
        ttnn.deallocate(h_rot)


def _append_extra_bfp4_experts(
    gu_np,
    gu_meta_np,
    dn_np,
    dn_meta_np,
    gu_r: int,
    gu_wrow: int,
    dn_r: int,
    dn_wrow: int,
    extra_bfp4_experts,
    *,
    H: int,
    I: int,
    E: int,
    chips: int,
    banks: int,
    gu_ps: int,
    core_slices,
):
    """Append M extra FWHT-128 BFP4_R experts (e.g., fused shared experts) at global IDs E..E+M-1.

    Each item in extra_bfp4_experts is (w_gate [I, H], w_up [I, H], w_down [H, I], target_chip).
    Appends extra rows to gu/dn (keeping gu_wrow/dn_wrow unchanged so existing offsets stay exact!)
    and marks CODEC_BFP4_R on target_chip and CODEC_SKIP=255 on all other chips.
    """
    import numpy as np
    from tt_strata.format.tensix_format import fwht128 as _fwht128_cpu

    if not extra_bfp4_experts:
        return gu_np, gu_meta_np, dn_np, dn_meta_np, gu_r, dn_r, E

    CODEC_SKIP = 255
    C = max(int(chips), 1)
    unsq = (gu_np.ndim == 2)
    if unsq:
        gu_np = gu_np[None, :, :]
        gu_meta_np = gu_meta_np[None, :, :]
        dn_np = dn_np[None, :, :]
        dn_meta_np = dn_meta_np[None, :, :]
    assert gu_np.shape == (C, gu_r, banks * gu_wrow), (gu_np.shape, C, gu_r, banks, gu_wrow)
    assert dn_np.shape == (C, dn_r, banks * dn_wrow), (dn_np.shape, C, dn_r, banks, dn_wrow)

    M = len(extra_bfp4_experts)
    kt, it, pairs = H // TILE, I // TILE, I // TILE
    q_p, r_p = divmod(pairs, banks)
    dn_slices_per_b = [
        [(gcol0, nc) for sb, coff, nc, gcol0 in core_slices if sb == b and nc > 0]
        for b in range(banks)
    ]

    encoded = []  # (idx, c, e_glob, gu_blobs[banks], dn_blobs[banks])
    gu_need = [[0] * banks for _ in range(C)]
    dn_need = [[0] * banks for _ in range(C)]

    for idx, (w_gate, w_up, w_down, target_chip) in enumerate(extra_bfp4_experts):
        c = int(target_chip) % C
        e_glob = E + idx
        assert tuple(w_gate.shape) == (I, H), (w_gate.shape, (I, H))
        assert tuple(w_up.shape) == (I, H), (w_up.shape, (I, H))
        assert tuple(w_down.shape) == (H, I), (w_down.shape, (H, I))

        wg_rot = _fwht128_cpu(w_gate.float())
        wu_rot = _fwht128_cpu(w_up.float())
        wd_rot = _fwht128_cpu(w_down.float())

        tg = _bfp4_tiles_bytes(wg_rot.T.contiguous()).numpy()
        tu = _bfp4_tiles_bytes(wu_rot.T.contiguous()).numpy()
        g_e = np.stack([tg, tu], axis=2).reshape(kt, 2 * pairs, BFP4_TB)
        d_e = _bfp4_tiles_bytes(wd_rot.T.contiguous()).numpy()

        gu_blobs = []
        dn_blobs = []
        for b in range(banks):
            rk = (b + banks - (e_glob % banks)) % banks
            bp = q_p + (1 if rk < r_p else 0)
            bp0 = rk * q_p + min(rk, r_p)
            if gu_ps == 1:
                c0, c1 = 2 * bp0, 2 * (bp0 + bp)
                gb = np.ascontiguousarray(g_e[:, c0:c1, :]).reshape(-1)
            else:
                sub_q, sub_r = divmod(bp, gu_ps)
                parts = []
                for ps_i in range(gu_ps):
                    pc_i = sub_q + (1 if ps_i < sub_r else 0)
                    lp0 = ps_i * sub_q + min(ps_i, sub_r)
                    if pc_i > 0:
                        sc0, sc1 = 2 * (bp0 + lp0), 2 * (bp0 + lp0 + pc_i)
                        parts.append(np.ascontiguousarray(g_e[:, sc0:sc1, :]).reshape(-1))
                gb = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.uint8)
            gu_blobs.append(gb)
            gu_need[c][b] += _align64(gb.size)

            dparts = [
                np.ascontiguousarray(d_e[:, gcol0 : gcol0 + nc, :]).reshape(-1)
                for gcol0, nc in dn_slices_per_b[b]
            ]
            db = np.concatenate(dparts) if dparts else np.zeros((0,), dtype=np.uint8)
            dn_blobs.append(db)
            dn_need[c][b] += _align64(db.size)

        encoded.append((idx, c, e_glob, gu_blobs, dn_blobs))

    max_gu_ext = max(max(row) for row in gu_need)
    max_dn_ext = max(max(row) for row in dn_need)
    extra_gu_r = max(1, (max_gu_ext + gu_wrow - 1) // gu_wrow)
    extra_dn_r = max(1, (max_dn_ext + dn_wrow - 1) // dn_wrow)

    gu_ext_banks = np.zeros((C, banks, extra_gu_r * gu_wrow), dtype=np.uint8)
    dn_ext_banks = np.zeros((C, banks, extra_dn_r * dn_wrow), dtype=np.uint8)
    gu_meta_ext = np.zeros((C, M * banks, 16), dtype=np.uint32)
    gu_meta_ext[:, :, 0] = CODEC_SKIP
    dn_meta_ext = np.zeros((C, M * banks, 16), dtype=np.uint32)
    dn_meta_ext[:, :, 0] = CODEC_SKIP

    gu_base = gu_r * gu_wrow
    dn_base = dn_r * dn_wrow
    gu_off = [[0] * banks for _ in range(C)]
    dn_off = [[0] * banks for _ in range(C)]

    for idx, c, e_glob, gu_blobs, dn_blobs in encoded:
        for b in range(banks):
            gb = gu_blobs[b]
            off = gu_off[c][b]
            if gb.size:
                gu_ext_banks[c, b, off : off + gb.size] = gb
            gu_meta_ext[c, idx * banks + b, 0] = CODEC_BFP4_R
            gu_meta_ext[c, idx * banks + b, 1] = gu_base + off
            gu_off[c][b] += _align64(gb.size)

            db = dn_blobs[b]
            doff = dn_off[c][b]
            if db.size:
                dn_ext_banks[c, b, doff : doff + db.size] = db
            dn_meta_ext[c, idx * banks + b, 0] = CODEC_BFP4_R
            dn_meta_ext[c, idx * banks + b, 1] = dn_base + doff
            dn_off[c][b] += _align64(db.size)

    gu_ext = np.ascontiguousarray(
        gu_ext_banks.reshape(C, banks, extra_gu_r, gu_wrow)
        .transpose(0, 2, 1, 3)
        .reshape(C, extra_gu_r, banks * gu_wrow)
    )
    dn_ext = np.ascontiguousarray(
        dn_ext_banks.reshape(C, banks, extra_dn_r, dn_wrow)
        .transpose(0, 2, 1, 3)
        .reshape(C, extra_dn_r, banks * dn_wrow)
    )
    gu_new = weight_sums.joined(gu_np, gu_ext, C)
    dn_new = weight_sums.joined(dn_np, dn_ext, C)
    gu_meta_new = weight_sums.joined(gu_meta_np, gu_meta_ext.view(np.uint8).reshape(C, M * banks, 64), C)
    dn_meta_new = weight_sums.joined(dn_meta_np, dn_meta_ext.view(np.uint8).reshape(C, M * banks, 64), C)
    if unsq:
        gu_new, gu_meta_new = gu_new[0], gu_meta_new[0]
        dn_new, dn_meta_new = dn_new[0], dn_meta_new[0]
    return gu_new, gu_meta_new, dn_new, dn_meta_new, gu_r + extra_gu_r, dn_r + extra_dn_r, E + M


def pack_layer_from_bfp4_store(
    device,
    bfp4_bin_path,
    *,
    H: int = 2560,
    I: int = 640,
    E: int = 512,
    chips: int = 1,
    gu_ps: Optional[int] = None,
    dn_cpb: int = 10,
    max_banks: Optional[int] = None,
    extra_bfp4_experts=None,
    expected_pack_id: str | None = None,
) -> dict:
    """Fast (fast host DMA) zero-FWHT loader from pre-packed experts/layer_XX.bfp4.bin into 1 chip (PP4) or 2-chip Mesh (EP2).

    In EP2 (chips=2), each chip holds ONLY its E//2 local experts in DRAM (708 MB/layer/chip), while its
    tiny 256 KB meta table is indexed by global expert ID (0..E-1) with CODEC_SKIP=255 for remote experts.
    That allows 100% on-NPU routing (identical replicated ids_u16 on both chips, zero host routing/remapping!).
    """
    import numpy as np

    CODEC_SKIP = 255
    banks = _dram_banks(device, max_banks)
    if gu_ps is None:
        env_ps = os.environ.get("STRATA_GU_PS", "").strip()
        gu_ps = int(env_ps) if env_ps else default_gu_ps(I, banks)
    assert gu_ps >= 1, f"invalid gu_ps={gu_ps}"
    kt, it, pairs = H // TILE, I // TILE, I // TILE
    q_p, r_p = divmod(pairs, banks)
    gu_exp_b = kt * (2 * pairs) * BFP4_TB
    dn_exp_b = it * kt * BFP4_TB
    exp_b = gu_exp_b + dn_exp_b

    ps_sfx = "" if gu_ps == 1 else f"_ps{gu_ps}"
    bfp4_ep_json = Path(str(bfp4_bin_path) + f".bh_ep{chips}{ps_sfx}.json")
    bfp4_ep_bin = Path(str(bfp4_bin_path) + f".bh_ep{chips}{ps_sfx}.bin")
    bank_cols = _dn_bank_cols(H, banks)
    default_cpb = dn_cpb
    dn_cpb = int(os.environ.get("STRATA_DN_CPB", str(default_cpb)))
    requested_width = _dn_layout_width(dn_cpb, bank_cols)
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    if chips in (2, 4) and bfp4_ep_json.exists() and bfp4_ep_bin.exists():
        import json as _json
        epm = _json.loads(bfp4_ep_json.read_text())
        stored_cpb = int(epm.get("dn_cpb", default_cpb))
        if (
            (expected_pack_id is None or epm.get("pack_id") == expected_pack_id)
            and int(epm["banks"]) == banks and int(epm["H"]) == H
            and int(epm["I"]) == I and int(epm["E"]) == E
            and int(epm.get("chips", chips)) == chips and int(epm.get("gu_ps", 1)) == gu_ps
            and _dn_layout_width(stored_cpb, bank_cols) == requested_width
        ):
            gu_r, dn_r = int(epm["gu_r"]), int(epm["dn_r"])
            gu_wrow, dn_wrow = int(epm["gu_wrow"]), int(epm["dn_wrow"])
            # Stock uploads can pin the untouched mappings. Optional native images
            # read the code planes here. Copy the metadata in either case.
            gu_arr, gum_arr, dn_arr, dnm_arr = (
                weight_sums.part(bfp4_ep_bin, epm["tensors"][name], name, copy=name.endswith("_meta")) for name in weight_sums.PARTS)
            from tt_strata.format.mckp_metadata import validate_banked_codecs

            routed_codecs, local_experts = validate_banked_codecs(
                gum_arr, dnm_arr, label=str(bfp4_ep_bin), experts=E, banks=banks, chips=chips,
            )
            if routed_codecs != {CODEC_BFP4_R}:
                raise ValueError(f"{bfp4_ep_bin}: expected a BFP4_R-only image")
            E_tot = E
            if extra_bfp4_experts:
                gu_arr, gum_arr, dn_arr, dnm_arr, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                    gu_arr, gum_arr, dn_arr, dnm_arr, gu_r, gu_wrow, dn_r, dn_wrow,
                    extra_bfp4_experts, H=H, I=I, E=E, chips=chips, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
                )
            smap = ttnn.ShardTensorToMesh(device, dim=0)
            rmap = ttnn.ReplicateTensorToMesh(device)
            gu_t, gu_mc = _bank_pages(gu_arr, gu_r, gu_wrow, banks)
            gu_dev = ttnn.from_torch(gu_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc, mesh_mapper=smap)
            ttnn.synchronize_device(device)
            del gu_t, gu_arr
            gu_meta_dev = ttnn.from_torch(torch.from_numpy(gum_arr), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
            dn_t, dn_mc = _bank_pages(dn_arr, dn_r, dn_wrow, banks)
            dn_dev = ttnn.from_torch(dn_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc, mesh_mapper=smap)
            ttnn.synchronize_device(device)
            del dn_t, dn_arr
            dn_meta_dev = ttnn.from_torch(torch.from_numpy(dnm_arr), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
            inv_sxd_dev = ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rmap)
            ttnn.synchronize_device(device)
            del gum_arr, dnm_arr
            per_chip_bytes = banks * (gu_r * gu_wrow + dn_r * dn_wrow) + E_tot * I * 2
            if local_experts > E // chips:
                # Preserve the bucket bound if a decode-only image is later used in prefill.
                local_experts += E_tot - E
            return {
                "E": E_tot, "E_loc": local_experts, "chips": chips, "H": H, "I": I, "banks": banks,
                "gu_ps": gu_ps, "dn_cpb": dn_cpb, "bank_cols": bank_cols, "core_slices": core_slices,
                "gu": gu_dev, "gu_meta": gu_meta_dev, "dn": dn_dev, "dn_meta": dn_meta_dev,
                "inv_sxd": inv_sxd_dev, "is_bfp4_only": True, "inv_sxd_unit": True, "routed_codecs": routed_codecs,
                "per_chip_bytes": per_chip_bytes, "total_bytes": per_chip_bytes * chips,
            }
    weight_sums.unlisted()
    mm = np.memmap(str(bfp4_bin_path), dtype=np.uint8, mode="r", shape=(E, exp_b))
    assert E % chips == 0
    E_loc = E // chips
    gu_r = 256
    dn_r = 256

    def _build_one_rank(rank_id: int):
        local_e = [e for e in range(E) if (e % chips) == rank_id]
        raw = mm[rank_id::chips]
        gu_raw = raw[:, :gu_exp_b].reshape(E_loc, kt, 2 * pairs, BFP4_TB)
        dn_raw = raw[:, gu_exp_b:].reshape(E_loc, it, kt, BFP4_TB)

        # IMPORTANT: bank rotation in strata_moe_gu.cpp uses global e (rank_of<BANKS>(bank, e))!
        gu_meta = np.zeros((E * banks, 16), dtype=np.uint32)
        gu_meta[:, 0] = CODEC_SKIP
        gu_bank_sizes = [0] * banks
        for e_glob in local_e:
            for b in range(banks):
                rk = (b + banks - (e_glob % banks)) % banks
                bp = q_p + (1 if rk < r_p else 0)
                gu_bank_sizes[b] += _align64(kt * (2 * bp) * BFP4_TB)
        gu_wrow = _align64(-(-max(gu_bank_sizes) // gu_r))
        gu_bsize = gu_r * gu_wrow
        gu_banks = np.zeros((banks, gu_bsize), dtype=np.uint8)
        gu_off = [0] * banks
        for li, e_glob in enumerate(local_e):
            g_e = gu_raw[li]
            for b in range(banks):
                rk = (b + banks - (e_glob % banks)) % banks
                bp = q_p + (1 if rk < r_p else 0)
                bp0 = rk * q_p + min(rk, r_p)
                off = gu_off[b]
                if gu_ps == 1:
                    c0, c1 = 2 * bp0, 2 * (bp0 + bp)
                    blob = np.ascontiguousarray(g_e[:, c0:c1, :]).reshape(-1)
                    gu_banks[b, off : off + blob.size] = blob
                    sz = blob.size
                else:
                    sub_q, sub_r = divmod(bp, gu_ps)
                    cur = off
                    for ps_i in range(gu_ps):
                        pc_i = sub_q + (1 if ps_i < sub_r else 0)
                        lp0 = ps_i * sub_q + min(ps_i, sub_r)
                        if pc_i > 0:
                            sc0, sc1 = 2 * (bp0 + lp0), 2 * (bp0 + lp0 + pc_i)
                            blob = np.ascontiguousarray(g_e[:, sc0:sc1, :]).reshape(-1)
                            gu_banks[b, cur : cur + blob.size] = blob
                            cur += blob.size
                    sz = cur - off
                gu_meta[e_glob * banks + b, 0] = CODEC_BFP4_R
                gu_meta[e_glob * banks + b, 1] = off
                gu_off[b] += _align64(sz)
        gu_host = np.ascontiguousarray(gu_banks.reshape(banks, gu_r, gu_wrow).transpose(1, 0, 2).reshape(gu_r, banks * gu_wrow))

        dn_meta = np.zeros((E * banks, 16), dtype=np.uint32)
        dn_meta[:, 0] = CODEC_SKIP
        dn_slices_per_b = [[(gcol0, nc) for sb, _coff, nc, gcol0 in core_slices if sb == b and nc > 0] for b in range(banks)]
        dn_bank_sizes = [E_loc * _align64(it * bank_cols[b][1] * BFP4_TB) for b in range(banks)]
        dn_wrow = _align64(-(-max(dn_bank_sizes) // dn_r))
        dn_bsize = dn_r * dn_wrow
        dn_banks = np.zeros((banks, dn_bsize), dtype=np.uint8)
        dn_off = [0] * banks
        for li, e_glob in enumerate(local_e):
            d_e = dn_raw[li]
            for b in range(banks):
                off = dn_off[b]
                cur = off
                for gcol0, nc in dn_slices_per_b[b]:
                    blob = np.ascontiguousarray(d_e[:, gcol0 : gcol0 + nc, :]).reshape(-1)
                    dn_banks[b, cur : cur + blob.size] = blob
                    cur += blob.size
                dn_meta[e_glob * banks + b, 0] = CODEC_BFP4_R
                dn_meta[e_glob * banks + b, 1] = off
                dn_off[b] += _align64(cur - off)
        dn_host = np.ascontiguousarray(dn_banks.reshape(banks, dn_r, dn_wrow).transpose(1, 0, 2).reshape(dn_r, banks * dn_wrow))
        return gu_host, gu_meta.view(np.uint8).reshape(E * banks, 64), dn_host, dn_meta.view(np.uint8).reshape(E * banks, 64), gu_wrow, dn_wrow

    E_tot = E
    if chips == 1:
        gu_h, gum_h, dn_h, dnm_h, gu_wrow, dn_wrow = _build_one_rank(0)
        if extra_bfp4_experts:
            gu_h, gum_h, dn_h, dnm_h, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                gu_h, gum_h, dn_h, dnm_h, gu_r, gu_wrow, dn_r, dn_wrow,
                extra_bfp4_experts, H=H, I=I, E=E, chips=1, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
            )
        gu_t, gu_mc = _bank_pages(gu_h, gu_r, gu_wrow, banks)
        del gu_h
        dn_t, dn_mc = _bank_pages(dn_h, dn_r, dn_wrow, banks)
        del dn_h
        gu_dev = ttnn.from_torch(gu_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc)
        gu_meta_dev = ttnn.from_torch(torch.from_numpy(gum_h), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dn_dev = ttnn.from_torch(dn_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc)
        dn_meta_dev = ttnn.from_torch(torch.from_numpy(dnm_h), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        inv_sxd_dev = ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        assert chips in (2, 4), f"Expected chips in (1, 2, 4), got {chips}"
        ranks = [_build_one_rank(r) for r in range(chips)]
        gu_wrow = max(x[4] for x in ranks)
        dn_wrow = max(x[5] for x in ranks)
        def _pad_w(arr, w):
            if arr.shape[1] == banks * w:
                return arr
            r_rows = arr.shape[0]
            old_w = arr.shape[1] // banks
            src_b = arr.reshape(r_rows, banks, old_w).transpose(1, 0, 2).reshape(banks, r_rows * old_w)
            dst_b = np.zeros((banks, r_rows * w), dtype=np.uint8)
            dst_b[:, : r_rows * old_w] = src_b
            return np.ascontiguousarray(
                dst_b.reshape(banks, r_rows, w).transpose(1, 0, 2).reshape(r_rows, banks * w)
            )
        gu_stack = np.stack([_pad_w(x[0], gu_wrow) for x in ranks], axis=0)
        gum_stack = np.stack([x[1] for x in ranks], axis=0)
        dn_stack = np.stack([_pad_w(x[2], dn_wrow) for x in ranks], axis=0)
        dnm_stack = np.stack([x[3] for x in ranks], axis=0)
        del ranks
        if extra_bfp4_experts:
            gu_stack, gum_stack, dn_stack, dnm_stack, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                gu_stack, gum_stack, dn_stack, dnm_stack, gu_r, gu_wrow, dn_r, dn_wrow,
                extra_bfp4_experts, H=H, I=I, E=E, chips=chips, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
            )
        gu_t, gu_mc = _bank_pages(gu_stack, gu_r, gu_wrow, banks)
        del gu_stack
        dn_t, dn_mc = _bank_pages(dn_stack, dn_r, dn_wrow, banks)
        del dn_stack
        smap = ttnn.ShardTensorToMesh(device, dim=0)
        rmap = ttnn.ReplicateTensorToMesh(device)
        gu_dev = ttnn.from_torch(gu_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc, mesh_mapper=smap)
        gu_meta_dev = ttnn.from_torch(torch.from_numpy(gum_stack), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
        dn_dev = ttnn.from_torch(dn_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc, mesh_mapper=smap)
        dn_meta_dev = ttnn.from_torch(torch.from_numpy(dnm_stack), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
        inv_sxd_dev = ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rmap)

    per_chip_bytes = banks * (gu_r * gu_wrow + dn_r * dn_wrow) + E_tot * I * 2
    return {
        "E": E_tot,
        "E_loc": E_loc,
        "chips": chips,
        "H": H,
        "I": I,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "bank_cols": bank_cols,
        "core_slices": core_slices,
        "gu": gu_dev,
        "gu_meta": gu_meta_dev,
        "dn": dn_dev,
        "dn_meta": dn_meta_dev,
        "inv_sxd": inv_sxd_dev,
        "is_bfp4_only": True,
        "routed_codecs": frozenset({CODEC_BFP4_R}),
        "inv_sxd_unit": True,
        "per_chip_bytes": per_chip_bytes,
        "total_bytes": per_chip_bytes * chips,
    }


def ccl_mem_cfg():
    import os
    return ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_CCL_L1", "0") == "1" else ttnn.DRAM_MEMORY_CONFIG


def _ccl_kw(default_mc, *, num_links: int | None = None):
    import os
    env_links = os.environ.get("STRATA_CCL_LINKS", "").strip()
    n_links = int(env_links) if env_links else (int(num_links) if num_links is not None else 1)
    topo_s = os.environ.get("STRATA_CCL_TOPO", "").strip().lower()
    kw = {"memory_config": default_mc}
    if n_links > 1:
        kw["num_links"] = n_links
    if topo_s == "ring":
        kw["topology"] = ttnn.Topology.Ring
    elif topo_s == "linear":
        kw["topology"] = ttnn.Topology.Linear
    return kw


def _packable_row(y, *, force_pack: bool = False):
    return (
        (force_pack or os.environ.get("STRATA_PACK_DECODE_CCL") == "1")
        and tuple(y.shape)[:-1] == (1, 1, 1)
        and 0 < int(y.shape[-1]) <= 16384
        and int(y.shape[-1]) % TILE == 0
        and y.layout == ttnn.TILE_LAYOUT
        and y.dtype == ttnn.bfloat16
        and not y.is_sharded()
    )


def _gather_partials(y, mc, *, can_pack=True, force_pack: bool = False, num_links: int | None = None):
    """Gather rank-local partials for a reduction, consuming the input."""
    packed_width = None
    if can_pack and mc == ttnn.L1_MEMORY_CONFIG and _packable_row(y, force_pack=force_pack):
        from tt_strata.kernels import bh_fast_aux as fa

        if not force_pack:
            path_in_use("STRATA_PACK_DECODE_CCL")
        packed_width = int(y.shape[-1])
        packed = fa.pack_decode_row(y)
        ttnn.deallocate(y)
        y = packed
    if os.environ.get("STRATA_FABRIC_AG") == "1":
        from tt_strata.kernels import bh_fabric_reduce4 as fab
        dev_y = y.device() if hasattr(y, "device") else None
        n_dev = dev_y.get_num_devices() if (dev_y is not None and hasattr(dev_y, "get_num_devices")) else 1
        if fab.can_fabric_allgather(y, n_dev):
            gathered = fab.fabric_allgather4_packed(y, memory_config=mc)
            ttnn.deallocate(y)
            return gathered, packed_width
    gathered = ccl.all_gather(y, dim=3, **_ccl_kw(mc, num_links=num_links))
    ttnn.deallocate(y)
    return gathered, packed_width


def reduce_sum_mesh(y_part, chips: int, *, memory_config=None, pack_row: bool = False, num_links: int | None = None):
    """Exact sum-reduce across a 1 x chips mesh (chips in (1, 2, 4)) for [1, 1, R, H] TILE tensor."""
    import os
    ccl_mode = os.environ.get("STRATA_CCL_MODE", "").strip().lower()
    ccl_l1_env = os.environ.get("STRATA_CCL_L1", "").strip()
    ccl_l1 = (ccl_l1_env == "1")
    R = int(y_part.shape[2])
    if pack_row and chips == 4 and R == 1:
        if not ccl_mode:
            ccl_mode = "ag_r4"
        if not ccl_l1_env:
            ccl_l1 = True
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if (ccl_l1 and R == 1) else ttnn.DRAM_MEMORY_CONFIG)
    if chips <= 1:
        return y_part if y_part.memory_config() == mc else ttnn.to_memory_config(y_part, mc)
    if ccl_mode == "ag_r4" and chips == 4 and R == 1:
        if os.environ.get("STRATA_FABRIC_REDUCE4") == "1":
            from tt_strata.kernels import bh_fabric_reduce4 as fab
            if fab.can_fabric_allreduce_row(y_part, chips):
                y_sum = fab.fabric_allreduce_row(y_part, memory_config=mc)
                ttnn.deallocate(y_part)
                return y_sum
        from tt_strata.kernels import bh_fast_aux as fa
        ag_mc = ttnn.L1_MEMORY_CONFIG if ccl_l1 else ttnn.DRAM_MEMORY_CONFIG
        H = int(y_part.shape[-1])
        y_all, packed_width = _gather_partials(y_part, ag_mc, force_pack=pack_row, num_links=num_links)
        nc = 24 if H >= 3840 else 16
        y_sum = fa.reduce4(y_all, cores=nc, memory_config=mc, packed_width=packed_width)
        ttnn.deallocate(y_all)
        return y_sum
    if ccl_mode in ("native", "native_ring") or os.environ.get("STRATA_NATIVE_ALL_REDUCE", "0") == "1":
        ar_kw = _ccl_kw(mc, num_links=num_links)
        if ar_kw.get("topology") == ttnn.Topology.Ring:
            ar_kw["topology"] = ttnn.Topology.Linear
        y_sum = ttnn.all_reduce(y_part, **ar_kw)
        ttnn.deallocate(y_part)
        return y_sum
    R, H = int(y_part.shape[2]), int(y_part.shape[3])
    y_all = ccl.all_gather(y_part, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(y_part)
    if chips == 2:
        y0 = ttnn.slice(y_all, [0, 0, 0, 0], [1, 1, R, H])
        y1 = ttnn.slice(y_all, [0, 0, 0, H], [1, 1, R, 2 * H])
        ttnn.deallocate(y_all)
        y_sum = ttnn.add(y0, y1, memory_config=mc)
        ttnn.deallocate(y0); ttnn.deallocate(y1)
        return y_sum
    assert chips == 4
    y0 = ttnn.slice(y_all, [0, 0, 0, 0], [1, 1, R, H])
    y1 = ttnn.slice(y_all, [0, 0, 0, H], [1, 1, R, 2 * H])
    y2 = ttnn.slice(y_all, [0, 0, 0, 2 * H], [1, 1, R, 3 * H])
    y3 = ttnn.slice(y_all, [0, 0, 0, 3 * H], [1, 1, R, 4 * H])
    ttnn.deallocate(y_all)
    s01 = ttnn.add(y0, y1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(y0); ttnn.deallocate(y1)
    s23 = ttnn.add(y2, y3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(y2); ttnn.deallocate(y3)
    y_sum = ttnn.add(s01, s23, memory_config=mc)
    ttnn.deallocate(s01); ttnn.deallocate(s23)
    return y_sum




def reduce_add_mesh(y_part, x_res, chips: int, *, memory_config=None):
    """Fused all-reduce + residual add: returns x_res + sum_chips(y_part) in L1/DRAM.
    In STRATA_CCL_MODE=ag_r4 on 4 chips (R==1), fuses 4-chip sum + x_res into one bh_fast_aux.reduce4 kernel."""
    import os
    ccl_mode = os.environ.get("STRATA_CCL_MODE", "").strip().lower()
    ccl_l1 = (os.environ.get("STRATA_CCL_L1", "0") == "1")
    R = int(y_part.shape[2])
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if (ccl_l1 and R == 1) else ttnn.DRAM_MEMORY_CONFIG)
    if chips <= 1:
        out = ttnn.add(x_res, y_part, memory_config=mc)
        ttnn.deallocate(y_part)
        return out
    if ccl_mode == "ag_r4" and chips == 4 and R == 1:
        if os.environ.get("STRATA_FABRIC_REDUCE4") == "1":
            from tt_strata.kernels import bh_fabric_reduce4 as fab
            if fab.can_fabric_allreduce_row(y_part, chips, x_res=x_res):
                out = fab.fabric_allreduce_row(y_part, x_res=x_res, memory_config=mc)
                ttnn.deallocate(y_part)
                return out
        from tt_strata.kernels import bh_fast_aux as fa
        ag_mc = ttnn.L1_MEMORY_CONFIG if ccl_l1 else ttnn.DRAM_MEMORY_CONFIG
        H = int(y_part.shape[-1])
        y_all, packed_width = _gather_partials(y_part, ag_mc)
        nc = 24 if H >= 3840 else 16
        out = fa.reduce4(y_all, x_res=x_res, cores=nc, memory_config=mc, packed_width=packed_width)
        ttnn.deallocate(y_all)
        return out
    y_sum = reduce_sum_mesh(y_part, chips, memory_config=mc)
    out = ttnn.add(x_res, y_sum, memory_config=mc)
    ttnn.deallocate(y_sum)
    return out


def all_gather_mesh(y_part, chips: int, *, memory_config=None):
    """All-gather local per-chip partial [1,1,1,H] -> [1,1,1,chips*H] along dim=3 (deallocates y_part)."""
    import os
    ccl_l1 = (os.environ.get("STRATA_CCL_L1", "0") == "1")
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if ccl_l1 else ttnn.DRAM_MEMORY_CONFIG)
    if chips <= 1:
        return y_part
    if chips == 4 and os.environ.get("STRATA_FABRIC_AG") == "1":
        from tt_strata.kernels import bh_fabric_reduce4 as fab
        if fab.can_fabric_allgather(y_part, chips):
            y_all = fab.fabric_allgather4_packed(y_part, memory_config=mc)
            ttnn.deallocate(y_part)
            return y_all
    y_all = ccl.all_gather(y_part, dim=3, **_ccl_kw(mc))
    ttnn.deallocate(y_part)
    return y_all


def gather_packed_for_mhc(y_part, chips: int, *, already_packed: bool = False):
    """Gather packed decode partials [1,1,32,chips*np*32] in L1 for mhc_mega_op(branch_ranks=chips)."""
    if not already_packed:
        from tt_strata.kernels import bh_fast_aux as fa

        packed = fa.pack_decode_row(y_part)
        ttnn.deallocate(y_part)
        y_part = packed
    if chips <= 1:
        return y_part
    if chips == 4 and os.environ.get("STRATA_FABRIC_AG") == "1":
        from tt_strata.kernels import bh_fabric_reduce4 as fab
        if fab.can_fabric_allgather(y_part, chips):
            y_all = fab.fabric_allgather4_packed(y_part, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(y_part)
            return y_all
    y_all = ccl.all_gather(y_part, dim=3, **_ccl_kw(ttnn.L1_MEMORY_CONFIG))
    ttnn.deallocate(y_part)
    return y_all


def reduce_add_rmsnorm_mesh(y_part, x_res, w_norm, eps: float, chips: int, *, cores: int | None = None, memory_config=None):
    """Fused all-gather + reduce4 + residual add + RMSNorm -> (x_new, h_norm) in L1/DRAM (deallocates y_part)."""
    import os
    ccl_l1 = (os.environ.get("STRATA_CCL_L1", "0") == "1")
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if ccl_l1 else ttnn.DRAM_MEMORY_CONFIG)
    from tt_strata.kernels import bh_fast_aux as fa
    if (
        chips == 4
        and os.environ.get("STRATA_FABRIC_RAR") == "1"
        and mc == ttnn.L1_MEMORY_CONFIG
        and x_res.memory_config() == ttnn.L1_MEMORY_CONFIG
        and _packable_row(y_part, force_pack=True)
    ):
        from tt_strata.kernels import bh_fabric_reduce4 as fab
        packed = fa.pack_decode_row(y_part)
        ttnn.deallocate(y_part)
        nc_env = os.environ.get("STRATA_RAR_CORES", "").strip()
        nc_arg = int(cores) if cores is not None else (int(nc_env) if nc_env else None)
        x_new, h_norm = fab.fabric_reduce_add_rmsnorm_v2(packed, x_res, w_norm, eps, cores=nc_arg, memory_config=mc)
        ttnn.deallocate(packed)
        return x_new, h_norm
    if chips == 4 and os.environ.get("STRATA_RAR_V2", "0") == "1":
        y_all, packed_width = _gather_partials(y_part, mc, can_pack=x_res.memory_config() == ttnn.L1_MEMORY_CONFIG)
        nc_env = os.environ.get("STRATA_RAR_CORES", "").strip()
        nc_arg = int(cores) if cores is not None else (int(nc_env) if nc_env else None)
        x_new, h_norm = fa.reduce_add_rmsnorm_v2(
            y_all, x_res, w_norm, eps, cores=nc_arg, memory_config=mc, packed=packed_width is not None
        )
    else:
        y_all = all_gather_mesh(y_part, chips, memory_config=mc)
        nc = int(cores if cores is not None else os.environ.get("STRATA_RAR_CORES", "32"))
        x_new, h_norm = fa.reduce_add_rmsnorm(y_all, x_res, w_norm, eps, n_chips=chips, cores=nc, memory_config=mc)
    ttnn.deallocate(y_all)
    return x_new, h_norm


def moe_layer_ep(
    x,
    P: dict,
    ids_u16,
    w_bf16,
    k: int,
    h128=None,
    *,
    gu_exp_cpb: int = 10,
    swiglu_limit: Optional[float] = None,
    clamp_after_silu: bool = False,
    act_mode: Optional[str] = None,
    x_rot=None,
    reduce: bool = True,
    memory_config=None,
    flash_decode: bool = False,
):
    """100% on-NPU EP1/EP2/EP4 or TP4_I Strata MoE: takes replicated ids/w directly from on-NPU router!
    Set reduce=False to return local chip partial sum (so caller can add local shared MLP before 1 single CCL).
    """
    chips = int(P.get("chips", 1))
    out_mc = (memory_config or ttnn.DRAM_MEMORY_CONFIG) if (not reduce or chips == 1) else ttnn.DRAM_MEMORY_CONFIG
    y_part = moe_layer(
        x, P, ids_u16, w_bf16, k, h128,
        gu_exp_cpb=gu_exp_cpb, ids32=False, swiglu_limit=swiglu_limit, act_mode=act_mode, x_rot=x_rot,
        clamp_after_silu=clamp_after_silu,
        memory_config=out_mc, flash_decode=flash_decode,
    )
    if not reduce or chips == 1:
        return y_part
    return reduce_sum_mesh(y_part, chips, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG)


def moe_layer_ep2(x, P: dict, ids_u16, w_bf16, k: int, h128=None, *, gu_exp_cpb: int = 10, swiglu_limit: Optional[float] = None, memory_config=None):
    """Backwards-compatible EP2/EP4 Strata MoE wrapper."""
    return moe_layer_ep(x, P, ids_u16, w_bf16, k, h128, gu_exp_cpb=gu_exp_cpb, swiglu_limit=swiglu_limit, reduce=True, memory_config=memory_config)


def pack_layer_from_mixed_store(
    device,
    mckp_prefix,
    *,
    H: int = 4096,
    I: int = 2048,
    E: int = 288,
    chips: int = 1,
    gu_ps: Optional[int] = None,
    dn_cpb: int = 10,
    max_banks: Optional[int] = None,
    extra_bfp4_experts=None,
    act_mode: Optional[str] = None,
    alloc_inv_sxd: bool = True,
    use_ep_sidecar: bool = True,
    glimmer_native: tuple[str, ...] = (),
    glimmer_local: bool = False,
    glimmer_local_strict: bool = True,
    prefill: tuple[int, tuple[int, ...]] | None = None,
) -> dict:
    """Zero-FWHT loader from pre-quantized .mckp.bin/.json (mixed S2_K + S3_K) into 1 chip (EP1) or 2/4-chip Mesh.

    Uses CODEC_SKIP=255 for remote experts on each EP rank so routing runs 100% on-NPU with identical
    replicated top-k IDs and weights across chips. Supports both `act_mode="swiglu"` and `"clamped_relu2"`.
    """
    import json as _json
    import numpy as np

    from tt_strata.format.mckp_metadata import check_prefill_placement, record_codec_declaration, validate_banked_codecs
    from tt_strata.format.tensix_format import CODEC_NAME

    CODEC_SKIP = 255
    pref = str(mckp_prefix)
    bin_path = Path(pref if pref.endswith(".bin") else f"{pref}.bin")
    meta_path = Path(pref[:-4] + ".json" if pref.endswith(".bin") else f"{pref}.json")
    manifest = _json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if manifest:
        assert int(manifest["H"]) == H and int(manifest["I"]) == I and int(manifest["E"]) == E
    records = manifest.get("records", ())
    mode = act_mode or str(manifest.get("act_mode", "swiglu"))
    assert mode in ("swiglu", "clamped_relu2"), f"Unsupported act_mode={mode!r}"
    it = I // TILE
    pairs = (it // 2) if mode == "clamped_relu2" else it
    bh_ep_json = Path(str(meta_path)[:-5] + f".bh_ep{chips}.json")
    bh_ep_bin = Path(str(meta_path)[:-5] + f".bh_ep{chips}.bin")
    banks = _dram_banks(device, max_banks)
    bank_cols = _dn_bank_cols(H, banks)
    native = {}
    if glimmer_local and (chips != 4 or (banks, H, I, E, mode) != (8, 6656, 1280, 16, "swiglu")
                          or extra_bfp4_experts):
        if glimmer_local_strict:
            if chips != 4:
                raise ValueError("STRATA_GLIM_LOCAL_EXPERTS requires Glimmer EP4")
            raise ValueError("native Glimmer images require the EP1 or EP4 SwiGLU layout")
        glimmer_local = False
    if glimmer_native:
        if (chips not in (1, 4) or (banks, H, I, E, mode) != (8, 6656, 1280, 16, "swiglu")
                or extra_bfp4_experts):
            raise ValueError("native Glimmer images require the EP1 or EP4 SwiGLU layout")
    if glimmer_native or glimmer_local:
        from . import glimmer_codes
    trit_stock = {}
    from tt_strata.kernels.v2 import trit

    want_trits = trit.requested()
    if want_trits:
        try:
            dn_cpb = trit.requested_dn_cpb(dn_cpb)
        except ValueError as exc:
            trit_stock = trit.stock_notice(pref, str(exc))
            want_trits = False
    else:
        dn_cpb = int(os.environ.get("STRATA_DN_CPB", str(dn_cpb)))

    def down_layout_matches(meta):
        stored_cpb = int(meta.get("dn_cpb", dn_cpb))
        if _dn_layout_width(stored_cpb, bank_cols) == _dn_layout_width(dn_cpb, bank_cols):
            return True
        # S2_K and S3_K store whole banks. Other codecs can depend on the worker split.
        part = meta["tensors"]["dn_meta"]
        if part["shape"] != [chips, E * banks, 64]:
            return False
        dnm = np.memmap(bh_ep_bin, dtype=np.uint8, mode="r", offset=part["off"], shape=tuple(part["shape"]))
        return np.isin(dnm.view(np.uint32)[..., 0], (CODEC_S2K, CODEC_S3K, CODEC_SKIP)).all()

    epm = None
    if use_ep_sidecar and chips in (1, 2, 4) and bh_ep_json.is_file() and bh_ep_bin.is_file():
        from tt_strata.kernels.strata_moe_tp4i import check_sidecar_size
        from tt_strata.packers.prepack_glm53_bh_ep4 import sidecar_matches_mckp

        try:
            meta = _json.loads(bh_ep_json.read_text())
            if not sidecar_matches_mckp(meta_path.with_suffix(""), meta):
                raise ValueError("packed image is from different or unverified MCKP codes")
            check_sidecar_size(bh_ep_bin, meta)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            if not bin_path.is_file():
                raise ValueError(f"{bh_ep_json}: {exc}") from exc
            print(f"[strata] {bh_ep_json.name}: {exc}; packing MCKP codes on the host", flush=True)
        else:
            epm = meta
    if epm is not None:
        if (
            int(epm["banks"]) == banks
            and int(epm["H"]) == H
            and int(epm["I"]) == I
            and int(epm["E"]) == E
            and int(epm.get("chips", chips)) == chips
            and str(epm.get("act_mode", "swiglu")) == mode
            and (gu_ps is None or int(epm.get("gu_ps", gu_ps)) == gu_ps)
            and down_layout_matches(epm)
        ):
            if gu_ps is None:
                gu_ps = int(epm.get("gu_ps", default_gu_ps(pairs * TILE, banks)))
            core_slices = _dn_core_slices(bank_cols, dn_cpb)
            gu_r, dn_r = int(epm["gu_r"]), int(epm["dn_r"])
            gu_wrow, dn_wrow = int(epm["gu_wrow"]), int(epm["dn_wrow"])
            # The host never reads these mappings, so their pages stay small and can be pinned. The metadata is read, so it is copied.
            gu_arr, gum_arr, dn_arr, dnm_arr = (
                weight_sums.part(bh_ep_bin, epm["tensors"][name], name, copy=name.endswith("_meta")) for name in weight_sums.PARTS)
            gu_declared = epm.get("codecs")
            if gu_declared is None:
                gu_declared = record_codec_declaration(records, E, label=str(meta_path))
            routed_codecs, local_experts = validate_banked_codecs(
                gum_arr, dnm_arr, label=str(bh_ep_bin), experts=E, banks=banks, chips=chips,
                gu_declared=gu_declared, dn_declared=epm.get("codecs_dn", gu_declared),
                prefill=prefill,
            )
            if want_trits and (CODEC_S15_5TRIT in routed_codecs or trit.explicit()):
                if chips == 4 and not extra_bfp4_experts and mode == "swiglu":
                    sidecar = dict(epm, gu_ps=gu_ps, dn_cpb=int(epm.get("dn_cpb", dn_cpb)))
                    image = trit.LayerImage(meta_path.with_suffix(""), manifest, sidecar,
                                            (gu_arr, gum_arr, dn_arr, dnm_arr))
                    converted, trit_stock = trit.try_upload_image(
                        device, image, alloc_inv_sxd=alloc_inv_sxd, max_banks=max_banks, dn_cpb=dn_cpb,
                    )
                    if converted is not None:
                        converted.update(routed_codecs=routed_codecs, E_loc=local_experts,
                                         mckp_decode_only=0, is_bfp4_only=False)
                        return converted
                else:
                    trit_stock = trit.stock_notice(pref, "requires unaugmented SwiGLU EP4")
            E_tot = E
            if extra_bfp4_experts:
                gu_arr, gum_arr, dn_arr, dnm_arr, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                    gu_arr, gum_arr, dn_arr, dnm_arr, gu_r, gu_wrow, dn_r, dn_wrow,
                    extra_bfp4_experts, H=H, I=I, E=E, chips=chips, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
                )
            pair_tail = H == 768 and np.isin(
                gum_arr.view(np.uint32)[..., 0], (CODEC_S2K, CODEC_S3K, CODEC_SKIP)
            ).all()
            # The file always has a rank axis. A single device needs the
            # same 2-D bank and metadata tensors as the unpacked EP1 path.
            shard = {"mesh_mapper": ttnn.ShardTensorToMesh(device, dim=0)} if chips > 1 else {}
            replicate = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if chips > 1 else {}

            def _upload(tensor, memory_config):
                return ttnn.from_torch(
                    tensor[0] if chips == 1 else tensor, dtype=ttnn.uint8,
                    layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config, **shard,
                )

            if glimmer_native:
                if int(epm.get("group_size", 64)) != 64:
                    raise ValueError("native Glimmer images require G64")
                native = glimmer_codes.upload(device, glimmer_native, gu_arr, gum_arr, dn_arr, dnm_arr)
            if glimmer_local:
                try:
                    native.update(glimmer_codes.local_plan(device, gum_arr, dnm_arr))
                except ValueError:
                    if glimmer_local_strict:
                        raise
            gu_t, gu_mc = _bank_pages(gu_arr, gu_r, gu_wrow, banks)
            gu_dev = _upload(gu_t, gu_mc)
            ttnn.synchronize_device(device)
            del gu_t, gu_arr
            gu_meta_dev = _upload(torch.from_numpy(gum_arr), ttnn.DRAM_MEMORY_CONFIG)
            dn_t, dn_mc = _bank_pages(dn_arr, dn_r, dn_wrow, banks)
            dn_dev = _upload(dn_t, dn_mc)
            ttnn.synchronize_device(device)
            del dn_t, dn_arr
            dn_meta_dev = _upload(torch.from_numpy(dnm_arr), ttnn.DRAM_MEMORY_CONFIG)
            inv_sxd_dev = (
                ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **replicate)
                if alloc_inv_sxd else None
            )
            ttnn.synchronize_device(device)
            del gum_arr, dnm_arr
            per_chip_bytes = banks * (gu_r * gu_wrow + dn_r * dn_wrow) + (E_tot * I * 2 if alloc_inv_sxd else 0) + native.get("native_bytes", 0)
            return {
                "E": E_tot, "E_loc": local_experts, "chips": chips, "H": H, "I": I, "banks": banks,
                "gu_ps": gu_ps, "dn_cpb": dn_cpb, "bank_cols": bank_cols, "core_slices": core_slices,
                "gu": gu_dev, "gu_meta": gu_meta_dev, "dn": dn_dev, "dn_meta": dn_meta_dev,
                "inv_sxd": inv_sxd_dev, "inv_sxd_unit": True, "act_mode": mode,
                "is_bfp4_only": routed_codecs == {CODEC_BFP4_R}, "routed_codecs": routed_codecs,
                "mckp_decode_only": E_tot - E,
                "gu_pair_tail": bool(pair_tail),
                **trit_stock, **native,
                "group_size": int(epm.get("group_size", 64)), "gt": int(epm.get("group_size", 64)) // TILE,
                "per_chip_bytes": per_chip_bytes, "total_bytes": per_chip_bytes * chips,
            }
        if not bin_path.is_file():
            raise FileNotFoundError(f"{bin_path}: EP image layout differs from the requested layout and MCKP codes are missing")
        print(f"[strata] {bh_ep_json.name}: EP image layout differs; packing MCKP codes on the host", flush=True)
    if want_trits and trit.explicit():
        trit_stock = trit.stock_notice(pref, "requires a matching EP4 sidecar")

    if gu_ps is None:
        gu_ps = default_gu_ps(pairs * TILE, banks)
    kt = H // TILE
    q_p, r_p = divmod(pairs, banks)
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    assert E % chips == 0
    E_loc = E // chips
    if prefill is not None:
        check_prefill_placement(str(meta_path), 0, E_loc, *prefill)
    gu_r = 256
    dn_r = 256

    if not manifest:
        raise FileNotFoundError(f"{meta_path}: required when no matching EP{chips} image is available")
    if "bytes" in manifest and bin_path.stat().st_size < int(manifest["bytes"]):
        raise ValueError(f"{bin_path}: binary ends before the size declared in the manifest")
    recs_by_e = {int(r["e"]): r for r in records}
    if recs_by_e.keys() != set(range(E)):
        raise ValueError(f"{meta_path}: expected one record for each of the {E} experts")
    routed_codecs = set()
    for eid, entry in recs_by_e.items():
        try:
            codec = int(entry["codec"])
        except (KeyError, OverflowError, TypeError, ValueError):
            codec = None
        if codec not in CODEC_NAME:
            raise ValueError(f"{meta_path}: expert {eid} has unknown codec {entry.get('codec')!r}")
        if codec not in (CODEC_S2K, CODEC_S3K):
            raise ValueError(f"{meta_path}: expert {eid} uses codec {entry['codec']!r} without a compatible EP image. "
                             "The raw MCKP loader supports S2_K and S3_K.")
        routed_codecs.add(codec)

    def _unbitpack(buf: memoryview, n_elems: int, codec: int) -> torch.Tensor:
        if codec == CODEC_S2K:
            p = np.frombuffer(buf, dtype=np.uint8)
            out = np.empty((p.size, 4), dtype=np.uint8)
            for j in range(4):
                out[:, j] = (p >> (2 * j)) & 3
            return torch.from_numpy(out.reshape(n_elems).copy())
        n_lo = n_elems // 4
        lo = np.frombuffer(buf[:n_lo], dtype=np.uint8)
        hi = np.frombuffer(buf[n_lo:], dtype=np.uint8)
        out = np.empty(n_elems, dtype=np.uint8)
        for j in range(4):
            out[j::4] = (lo >> (2 * j)) & 3
        for b in range(8):
            out[b::8] |= (((hi >> b) & 1) << 2).astype(np.uint8)
        return torch.from_numpy(out.copy())

    weight_sums.unlisted()
    mv = memoryview(np.memmap(bin_path, dtype=np.uint8, mode="r"))
    gu_rows = I if mode == "clamped_relu2" else 2 * I

    def _encode_one_expert(e: int):
        r = recs_by_e[e]
        codec = int(r["codec"])
        off = int(r["off"])
        l_qgu, l_sgu, l_qdn, l_sdn = [int(x) for x in r["lens"]]
        p0 = off
        p1 = p0 + l_qgu
        p2 = p1 + l_sgu
        p3 = p2 + l_qdn
        p4 = p3 + l_sdn

        q_gu = _unbitpack(mv[p0:p1], gu_rows * H, codec).reshape(gu_rows, H)
        sc_gu = torch.from_numpy(np.frombuffer(mv[p1:p2], dtype=np.uint16).copy()).view(torch.bfloat16).reshape(gu_rows, H // 64)
        q_dn = _unbitpack(mv[p2:p3], H * I, codec).reshape(H, I)
        sc_dn = torch.from_numpy(np.frombuffer(mv[p3:p4], dtype=np.uint16).copy()).view(torch.bfloat16).reshape(H, I // 64)

        if mode == "clamped_relu2":
            q_inter = q_gu.T.contiguous()
            s_inter = sc_gu
        else:
            qg = q_gu[:I].T.contiguous()
            qu = q_gu[I:].T.contiguous()
            q_inter = torch.stack([qg.reshape(H, pairs, TILE), qu.reshape(H, pairs, TILE)], dim=2).reshape(H, 2 * I)
            sg = sc_gu[:I]
            su = sc_gu[I:]
            s_inter = torch.stack([sg.reshape(pairs, TILE, -1), su.reshape(pairs, TILE, -1)], dim=1).reshape(2 * I, -1)

        gu_per_b = []
        for b in range(banks):
            rank = (b + banks - (e % banks)) % banks
            b_pairs = q_p + (1 if rank < r_p else 0)
            b_p0 = rank * q_p + min(rank, r_p)
            c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
            sbytes = pack_scales_compact_bank(s_inter[c0 * TILE : c1 * TILE])
            wb, hb = pack_strata_bank_codes(q_inter[:, c0 * TILE : c1 * TILE], codec)
            gu_per_b.append((codec, wb, sbytes, hb))

        q_dn_kn = q_dn.T.contiguous()
        dn_per_b = []
        for b, (gc0, bnc) in enumerate(bank_cols):
            sbytes = pack_scales_compact_bank(sc_dn[gc0 * TILE : (gc0 + bnc) * TILE])
            wb, hb = pack_strata_bank_codes(q_dn_kn[:, gc0 * TILE : (gc0 + bnc) * TILE], codec)
            dn_per_b.append((codec, wb, sbytes, hb))
        return e, gu_per_b, dn_per_b

    n_workers = min(8, os.cpu_count() or 4)

    def _build_one_rank(rank_id: int):
        local_e = [e for e in range(E) if (e % chips) == rank_id]
        gu_chunks: List[List[torch.Tensor]] = [[] for _ in range(banks)]
        dn_chunks: List[List[torch.Tensor]] = [[] for _ in range(banks)]
        gu_off = [0] * banks
        dn_off = [0] * banks
        gu_meta = np.zeros((E * banks, 16), dtype=np.uint32)
        dn_meta = np.zeros((E * banks, 16), dtype=np.uint32)
        gu_meta[:, 0] = CODEC_SKIP
        dn_meta[:, 0] = CODEC_SKIP

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for e, gu_pb, dn_pb in pool.map(_encode_one_expert, local_e):
                for b, (codec, wb, sb, hb) in enumerate(gu_pb):
                    woff = gu_off[b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    gu_chunks[b].append(wb)
                    gu_off[b] += wpad

                    soff = gu_off[b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    gu_chunks[b].append(sb)
                    gu_off[b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = gu_off[b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        gu_chunks[b].append(hb)
                        gu_off[b] += hpad

                    row = e * banks + b
                    gu_meta[row, 0] = codec
                    gu_meta[row, 1] = woff
                    gu_meta[row, 2] = soff
                    gu_meta[row, 3] = hoff

                for b, (codec, wb, sb, hb) in enumerate(dn_pb):
                    woff = dn_off[b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    dn_chunks[b].append(wb)
                    dn_off[b] += wpad

                    soff = dn_off[b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    dn_chunks[b].append(sb)
                    dn_off[b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = dn_off[b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        dn_chunks[b].append(hb)
                        dn_off[b] += hpad

                    row = e * banks + b
                    dn_meta[row, 0] = codec
                    dn_meta[row, 1] = woff
                    dn_meta[row, 2] = soff
                    dn_meta[row, 3] = hoff

        gu_wrow = _align64(-(-max(gu_off) // gu_r))
        dn_wrow = _align64(-(-max(dn_off) // dn_r))
        gu_bsize = gu_r * gu_wrow
        dn_bsize = dn_r * dn_wrow
        gu_flats = []
        dn_flats = []
        for b in range(banks):
            gc = torch.cat(gu_chunks[b])
            if gc.numel() < gu_bsize:
                gc = torch.cat([gc, torch.zeros(gu_bsize - gc.numel(), dtype=torch.uint8)])
            gu_flats.append(gc.reshape(gu_r, gu_wrow))
            dc = torch.cat(dn_chunks[b])
            if dc.numel() < dn_bsize:
                dc = torch.cat([dc, torch.zeros(dn_bsize - dc.numel(), dtype=torch.uint8)])
            dn_flats.append(dc.reshape(dn_r, dn_wrow))
        gu_host = torch.stack(gu_flats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous().numpy()
        dn_host = torch.stack(dn_flats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous().numpy()
        return (
            gu_host,
            gu_meta.view(np.uint8).reshape(E * banks, 64),
            dn_host,
            dn_meta.view(np.uint8).reshape(E * banks, 64),
            gu_wrow,
            dn_wrow,
        )

    E_tot = E
    if chips == 1:
        gu_h, gum_h, dn_h, dnm_h, gu_wrow, dn_wrow = _build_one_rank(0)
        if glimmer_native:
            native = glimmer_codes.upload(device, glimmer_native, gu_h[None], gum_h[None], dn_h[None], dnm_h[None])
        if extra_bfp4_experts:
            gu_h, gum_h, dn_h, dnm_h, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                gu_h, gum_h, dn_h, dnm_h, gu_r, gu_wrow, dn_r, dn_wrow,
                extra_bfp4_experts, H=H, I=I, E=E, chips=1, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
            )
        gu_t, gu_mc = _bank_pages(gu_h, gu_r, gu_wrow, banks)
        del gu_h
        dn_t, dn_mc = _bank_pages(dn_h, dn_r, dn_wrow, banks)
        del dn_h
        gu_dev = ttnn.from_torch(gu_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc)
        gu_meta_dev = ttnn.from_torch(torch.from_numpy(gum_h), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dn_dev = ttnn.from_torch(dn_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc)
        dn_meta_dev = ttnn.from_torch(torch.from_numpy(dnm_h), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        inv_sxd_dev = (
            ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if alloc_inv_sxd else None
        )
    else:
        assert chips in (2, 4), f"Expected chips in (1, 2, 4), got {chips}"
        ranks = [_build_one_rank(r) for r in range(chips)]
        gu_wrow = max(x[4] for x in ranks)
        dn_wrow = max(x[5] for x in ranks)
        def _pad_w(arr, w):
            if arr.shape[1] == banks * w:
                return arr
            r_rows = arr.shape[0]
            old_w = arr.shape[1] // banks
            src_b = arr.reshape(r_rows, banks, old_w).transpose(1, 0, 2).reshape(banks, r_rows * old_w)
            dst_b = np.zeros((banks, r_rows * w), dtype=np.uint8)
            dst_b[:, : r_rows * old_w] = src_b
            return np.ascontiguousarray(
                dst_b.reshape(banks, r_rows, w).transpose(1, 0, 2).reshape(r_rows, banks * w)
            )
        gu_stack = np.stack([_pad_w(x[0], gu_wrow) for x in ranks], axis=0)
        gum_stack = np.stack([x[1] for x in ranks], axis=0)
        dn_stack = np.stack([_pad_w(x[2], dn_wrow) for x in ranks], axis=0)
        dnm_stack = np.stack([x[3] for x in ranks], axis=0)
        del ranks
        if extra_bfp4_experts:
            gu_stack, gum_stack, dn_stack, dnm_stack, gu_r, dn_r, E_tot = _append_extra_bfp4_experts(
                gu_stack, gum_stack, dn_stack, dnm_stack, gu_r, gu_wrow, dn_r, dn_wrow,
                extra_bfp4_experts, H=H, I=I, E=E, chips=chips, banks=banks, gu_ps=gu_ps, core_slices=core_slices,
            )
        if glimmer_native:
            native = glimmer_codes.upload(device, glimmer_native, gu_stack, gum_stack, dn_stack, dnm_stack)
        if glimmer_local:
            try:
                native.update(glimmer_codes.local_plan(device, gum_stack, dnm_stack))
            except ValueError:
                if glimmer_local_strict:
                    raise
        gu_t, gu_mc = _bank_pages(gu_stack, gu_r, gu_wrow, banks)
        del gu_stack
        dn_t, dn_mc = _bank_pages(dn_stack, dn_r, dn_wrow, banks)
        del dn_stack
        smap = ttnn.ShardTensorToMesh(device, dim=0)
        rmap = ttnn.ReplicateTensorToMesh(device)
        gu_dev = ttnn.from_torch(gu_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=gu_mc, mesh_mapper=smap)
        gu_meta_dev = ttnn.from_torch(torch.from_numpy(gum_stack), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
        dn_dev = ttnn.from_torch(dn_t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dn_mc, mesh_mapper=smap)
        dn_meta_dev = ttnn.from_torch(torch.from_numpy(dnm_stack), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=smap)
        inv_sxd_dev = (
            ttnn.from_torch(torch.ones((E_tot, I), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rmap)
            if alloc_inv_sxd else None
        )

    per_chip_bytes = banks * (gu_r * gu_wrow + dn_r * dn_wrow) + (E_tot * I * 2 if alloc_inv_sxd else 0) + native.get("native_bytes", 0)
    return {
        "E": E_tot,
        "E_loc": E_loc,
        "chips": chips,
        "H": H,
        "I": I,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "bank_cols": bank_cols,
        "core_slices": core_slices,
        "gu": gu_dev,
        "gu_meta": gu_meta_dev,
        "dn": dn_dev,
        "dn_meta": dn_meta_dev,
        "inv_sxd": inv_sxd_dev,
        "inv_sxd_unit": True,
        "is_bfp4_only": False,
        "routed_codecs": frozenset(routed_codecs),
        "mckp_decode_only": E_tot - E,
        "gu_pair_tail": H == 768 and not extra_bfp4_experts and all(
            int(r["codec"]) in (CODEC_S2K, CODEC_S3K) for r in recs_by_e.values()
        ),
        "act_mode": mode,
        "per_chip_bytes": per_chip_bytes,
        "total_bytes": per_chip_bytes * chips,
        **trit_stock, **native,
    }


def pack_layer_tp4i_from_mixed_store(
    device,
    tp4i_prefix=None,
    *,
    ep4_slice_prefixes=None,
    mckp_prefix=None,
    H: int = 1536,
    I_full: int = 7168,
    E: int = 512,
    chips: int = 4,
    gu_ps: Optional[int] = None,
    dn_cpb: int = 6,
    max_banks: Optional[int] = None,
    act_mode: str = "clamped_relu2",
    alloc_inv_sxd: bool = False,
) -> dict:
    """Delegate TP4_I width-sharded layer loading to `tt_strata.kernels.strata_moe_tp4i`."""
    from tt_strata.kernels.strata_moe_tp4i import pack_layer_tp4i_from_mixed_store as _pack_tp4i

    return _pack_tp4i(
        device,
        tp4i_prefix,
        ep4_slice_prefixes=ep4_slice_prefixes,
        mckp_prefix=mckp_prefix,
        H=H,
        I_full=I_full,
        E=E,
        chips=chips,
        gu_ps=gu_ps,
        dn_cpb=dn_cpb,
        max_banks=max_banks,
        act_mode=act_mode,
        alloc_inv_sxd=alloc_inv_sxd,
    )


def nemo_gu48_eligible(pack, k, workers):
    """Match every layer against the TP4_I one-pass code-page geometry."""
    return (k == 10 and workers == 110 and pack.get("gt", 2) == 2
            and (pack.get("H"), pack.get("I"), pack.get("banks"), pack.get("gu_ps")) == (1536, 1792, 8, 2)
            and (pack.get("chips"), pack.get("sharding"), pack.get("E")) == (4, "tp4_i", 512)
            and not _uses_trits(pack, "gu") and set(pack.get("routed_codecs", ())) == {CODEC_S2K})
