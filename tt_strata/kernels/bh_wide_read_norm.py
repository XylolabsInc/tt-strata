# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Single-program Blackhole decode wide-stream readout and RMSNorm (1 or 2 branches)."""

from __future__ import annotations

from ._source import CPP_DIR
from .bh_fast_aux import BF_TILE, FP32_TILE, TILE, _bits, _cb, _dev_key
from .bh_wide import _bf16

NUM_STREAMS = 3
SPAN = 8
CONTROL_BYTES = 1024
STAGING_PAGES = 2
L1_CAPACITY = 1536 * 1024
MIN_FREE_L1 = 256 * 1024

_SOURCES: dict[str, str] = {}
_PROGRAMS: dict = {}


def worker_cb_bytes(n_out: int) -> int:
    """Total circular-buffer L1 bytes allocated on each worker core."""
    if n_out not in (1, 2):
        raise ValueError(f"expected 1 or 2 output branches, got {n_out}")
    # CB 30 (1024) + BF16 CBs: s_in(3), scr(1), fac(3*n), mul(3), add(1),
    # gamma(n), mix(n), mix_send(n), norm_out(n), wscr(2) + FP32 cb_inv(n).
    bf_pages = 3 + 1 + 3 * n_out + 3 + 1 + 4 * n_out + STAGING_PAGES
    return CONTROL_BYTES + bf_pages * BF_TILE + n_out * FP32_TILE


def rms_cb_bytes(np_tiles: int) -> int:
    """Total circular-buffer L1 bytes allocated on each RMS reducer core."""
    # CB 30 (1024) + cb_mail(np) + cb_one(1) + FP32 cb_sq(np), cb_rows(1), cb_inv(1).
    return CONTROL_BYTES + (np_tiles + 1) * BF_TILE + (np_tiles + 2) * FP32_TILE


def _l1_free(device) -> int | None:
    import ttnn

    try:
        return int(ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
    except (AttributeError, RuntimeError):
        return None


def _input_device(streams, norm_weights, mc):
    import ttnn

    if len(streams) != NUM_STREAMS or len(norm_weights) not in (1, 2):
        return None
    if mc not in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
        return None
    first = streams[0]
    if not isinstance(first, ttnn.Tensor):
        return None
    shape = tuple(first.shape)
    if len(shape) != 4 or shape[:3] != (1, 1, 1) or shape[3] <= 0 or shape[3] % TILE:
        return None
    kt = shape[3] // TILE
    padded_stream = (1, 1, TILE, shape[3])
    weight_shape = (1, 1, kt, TILE)
    device = None
    for s in streams:
        if (
            not isinstance(s, ttnn.Tensor)
            or s.storage_type() != ttnn.StorageType.DEVICE
            or not s.is_allocated()
            or tuple(s.shape) != shape
            or tuple(s.padded_shape) != padded_stream
            or s.dtype != ttnn.bfloat16
            or s.layout != ttnn.TILE_LAYOUT
            or s.buffer_page_size() != BF_TILE
            or s.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            return None
        if device is None:
            device = s.device()
        elif s.device() is not device:
            return None
    for w in norm_weights:
        if (
            not isinstance(w, ttnn.Tensor)
            or w.storage_type() != ttnn.StorageType.DEVICE
            or not w.is_allocated()
            or tuple(w.shape) != weight_shape
            or tuple(w.padded_shape) != weight_shape
            or w.dtype != ttnn.bfloat16
            or w.layout != ttnn.ROW_MAJOR_LAYOUT
            or w.buffer_page_size() != 64
            or w.device() is not device
        ):
            return None
        mem = w.memory_config()
        if (
            mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or mem.buffer_type not in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
        ):
            return None
    return device


def _grid(device, kt: int, n_out: int, *, l1_out: bool = True):
    import ttnn

    if device is None or device.arch() != ttnn.Arch.BLACKHOLE:
        return None
    if hasattr(device, "get_device_ids") and hasattr(device, "get_num_devices"):
        if len(device.get_device_ids()) != device.get_num_devices():
            return None
    grid = device.compute_with_storage_grid_size()
    parts = (kt + SPAN - 1) // SPAN
    if grid.x * grid.y < parts + n_out:
        return None
    np_tiles = (kt + TILE - 1) // TILE
    # When workers and reducers share a grid row, CoreRangeSet merging can stack
    # worker and reducer CBs inside the same CircularBufferAllocator.
    shared_row = (parts % grid.x) != 0
    need = (
        worker_cb_bytes(n_out) + rms_cb_bytes(np_tiles) - CONTROL_BYTES
        if shared_row
        else max(worker_cb_bytes(n_out), rms_cb_bytes(np_tiles))
    )
    if l1_out:
        banks = grid.x * grid.y
        need += n_out * ((kt + banks - 1) // banks) * BF_TILE
    if need + MIN_FREE_L1 > L1_CAPACITY:
        return None
    free = _l1_free(device)
    if free is not None and need + MIN_FREE_L1 > free:
        return None
    return grid


def _resolve_cores(device, kt: int, n_out: int, *, l1_out: bool):
    import ttnn

    grid = _grid(device, kt, n_out, l1_out=l1_out)
    if grid is None:
        return None
    parts = (kt + SPAN - 1) // SPAN
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(parts + n_out)]
    try:
        translated = [device.worker_core_from_logical_core(core) for core in coords]
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None
    xy = [(int(core.x) << 16) | int(core.y) for core in translated]
    return coords, xy


def eligible(streams, norm_weights, *, memory_config=None) -> bool:
    import ttnn

    mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    weights = (norm_weights,) if isinstance(norm_weights, ttnn.Tensor) else tuple(norm_weights)
    device = _input_device(streams, weights, mc)
    if device is None:
        return False
    kt = int(streams[0].shape[-1]) // TILE
    return _resolve_cores(device, kt, len(weights), l1_out=(mc == ttnn.L1_MEMORY_CONFIG)) is not None


def _source(role: str) -> str:
    if role not in _SOURCES:
        filename = "compute" if role.endswith("_COMPUTE") else "data"
        text = (CPP_DIR / f"bh_wide_read_norm_{filename}.cpp").read_text()
        for name in ("bh_wide_read_norm.h", "dense_ops.h", "strata_store_done.h"):
            include = f'#include "{name}"'
            if include in text:
                text = text.replace(include, (CPP_DIR / name).read_text(), 1).replace(include, "")
        text = f"#define {role} 1\n" + text
        _SOURCES[role] = "".join(line for line in text.splitlines(keepends=True) if line.strip() != "#pragma once")
    return _SOURCES[role]


def _build(coords, xy, streams, norm_weights, outs, kt: int, eps_bits: int, inv_width_bits: int, factors: list[int]):
    import ttnn

    n_out = len(outs)
    parts = (kt + SPAN - 1) // SPAN
    np_tiles = (kt + TILE - 1) // TILE

    def corerange(cores):
        return ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])

    workers = coords[:parts]
    reducers = coords[parts : parts + n_out]
    all_cores = corerange(coords)
    worker_cores = corerange(workers)
    rms_cores = corerange(reducers)
    xy_workers = xy[:parts]
    xy_rms = xy[parts : parts + n_out]
    xy_rms0 = xy_rms[0]
    xy_rms1 = xy_rms[1] if n_out == 2 else 0

    bf16, fp32 = ttnn.bfloat16, ttnn.float32
    # Allocate the lockstep control CB first on all cores, then cb_mail on the
    # RMS cores so cb_mail starts at ctrl_base + CONTROL_BYTES on every reducer.
    cbs = [
        _cb(all_cores, 30, bf16, CONTROL_BYTES, 1),
        _cb(rms_cores, 31, bf16, BF_TILE, np_tiles),
        _cb(worker_cores, 0, bf16, BF_TILE, NUM_STREAMS),
        _cb(worker_cores, 1, bf16, BF_TILE, 1),
        _cb(worker_cores, 2, bf16, BF_TILE, NUM_STREAMS * n_out),
        _cb(worker_cores, 3, bf16, BF_TILE, NUM_STREAMS),
        _cb(worker_cores, 4, bf16, BF_TILE, 1),
        _cb(worker_cores, 5, bf16, BF_TILE, n_out),
        _cb(worker_cores, 6, fp32, FP32_TILE, n_out),
        _cb(worker_cores, 7, bf16, BF_TILE, n_out),
        _cb(worker_cores, 8, bf16, BF_TILE, n_out),
        _cb(worker_cores, 16, bf16, BF_TILE, n_out),
        _cb(worker_cores, 17, bf16, BF_TILE, STAGING_PAGES),
        _cb(rms_cores, 19, bf16, BF_TILE, 1),
        _cb(rms_cores, 20, fp32, FP32_TILE, np_tiles),
        _cb(rms_cores, 21, fp32, FP32_TILE, 1),
        _cb(rms_cores, 22, fp32, FP32_TILE, 1),
    ]
    semaphores = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=all_cores, initial_value=0)
        for i in range(2 * n_out)
    ]

    def accessor(*tensors):
        return [arg for t in tensors for arg in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def kernel(role, cores, cfg, ct, rt=None):
        return ttnn.KernelDescriptor(
            kernel_source=_source(role),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=ttnn.RuntimeArgs() if rt is None else rt,
            config=cfg,
        )

    def compute_cfg(unpack_cb=None):
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        if unpack_cb is not None:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[unpack_cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
            config.unpack_to_dest_mode = modes
        return config

    s_addrs = [s.buffer_address() for s in streams]
    w0_addr = norm_weights[0].buffer_address()
    w1_addr = norm_weights[1].buffer_address() if n_out == 2 else 0
    o0_addr = outs[0].buffer_address()
    o1_addr = outs[1].buffer_address() if n_out == 2 else 0

    w_rd, w_wr, r_rd, r_wr, r_cp = (ttnn.RuntimeArgs() for _ in range(5))
    for i, core in enumerate(workers):
        t0 = i * SPAN
        n_own = min(SPAN, kt - t0)
        w_rd[core.x][core.y] = [*s_addrs, w0_addr, w1_addr, t0, n_own, *factors]
        w_wr[core.x][core.y] = [o0_addr, o1_addr, t0, n_own, xy_rms0, xy_rms1]
    for b, core in enumerate(reducers):
        r_rd[core.x][core.y] = [b]
        r_wr[core.x][core.y] = [b, *xy_workers]
        r_cp[core.x][core.y] = [eps_bits, inv_width_bits]

    w1_t = norm_weights[1] if n_out == 2 else norm_weights[0]
    o1_t = outs[1] if n_out == 2 else outs[0]
    kernels = [
        kernel(
            "WIDE_RN_WORKER_READ", worker_cores, ttnn.ReaderConfigDescriptor(),
            [kt, n_out] + accessor(streams[0], norm_weights[0], w1_t), w_rd,
        ),
        kernel(
            "WIDE_RN_WORKER_WRITE", worker_cores, ttnn.WriterConfigDescriptor(),
            [kt, n_out] + accessor(outs[0], o1_t), w_wr,
        ),
        kernel("WIDE_RN_WORKER_COMPUTE", worker_cores, compute_cfg(6), [n_out]),
        kernel("WIDE_RN_RMS_READ", rms_cores, ttnn.ReaderConfigDescriptor(), [kt, np_tiles, parts], r_rd),
        kernel("WIDE_RN_RMS_WRITE", rms_cores, ttnn.WriterConfigDescriptor(), [parts], r_wr),
        kernel("WIDE_RN_RMS_COMPUTE", rms_cores, compute_cfg(), [np_tiles], r_cp),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores), workers, reducers


def wide_read_norm(streams, branches, eps: float, *, memory_config=None):
    """Read three DRAM streams, form 1 or 2 weighted sums, and RMS-norm each.

    `branches` is a sequence of 1 or 2 `(read_weights, norm_weight)` pairs.
    Returns a tuple of output tensors (length 1 or 2), or None if ineligible.
    """
    import ttnn

    branches = tuple(branches)
    if len(branches) not in (1, 2):
        raise ValueError(f"expected 1 or 2 branches, got {len(branches)}")
    read_weights = [b[0] for b in branches]
    norm_weights = [b[1] for b in branches]
    if any(len(rw) != len(streams) for rw in read_weights):
        raise ValueError("expected one scalar weight per stream in each branch")
    if len(streams) != NUM_STREAMS:
        return None

    mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    device = _input_device(streams, norm_weights, mc)
    if device is None:
        return None
    dim = int(streams[0].shape[-1])
    kt = dim // TILE
    n_out = len(branches)
    resolved = _resolve_cores(device, kt, n_out, l1_out=(mc == ttnn.L1_MEMORY_CONFIG))
    if resolved is None:
        return None
    coords, xy = resolved

    outs = tuple(
        ttnn.allocate_tensor_on_device(streams[0].shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
        for _ in range(n_out)
    )
    factors = [_bf16(w) for rw in read_weights for w in rw]
    eps_bits = _bits(eps)
    inv_width_bits = _bits(1.0 / float(dim))

    key = (
        "bh_wide_read_norm",
        _dev_key(device),
        kt,
        n_out,
        tuple(str(w.memory_config()) for w in norm_weights),
        str(mc),
        tuple(xy),
    )
    entry = _PROGRAMS.get(key)
    if entry is None:
        entry = _build(coords, xy, streams, norm_weights, outs, kt, eps_bits, inv_width_bits, factors)
        _PROGRAMS[key] = entry
    else:
        prog, workers, reducers = entry
        s_addrs = [s.buffer_address() for s in streams]
        w0_addr = norm_weights[0].buffer_address()
        w1_addr = norm_weights[1].buffer_address() if n_out == 2 else 0
        o0_addr = outs[0].buffer_address()
        o1_addr = outs[1].buffer_address() if n_out == 2 else 0

        w_rd = prog.kernels[0].runtime_args
        w_wr = prog.kernels[1].runtime_args
        r_cp = prog.kernels[5].runtime_args
        for core in workers:
            rd_row = w_rd[core.x][core.y]
            rd_row[0] = s_addrs[0]
            rd_row[1] = s_addrs[1]
            rd_row[2] = s_addrs[2]
            rd_row[3] = w0_addr
            rd_row[4] = w1_addr
            for j, fac in enumerate(factors):
                rd_row[7 + j] = fac
            wr_row = w_wr[core.x][core.y]
            wr_row[0] = o0_addr
            wr_row[1] = o1_addr
        for core in reducers:
            cp_row = r_cp[core.x][core.y]
            cp_row[0] = eps_bits
            cp_row[1] = inv_width_bits

    prog = entry[0]
    ttnn.generic_op([*streams, *norm_weights, *outs], prog)
    return outs
