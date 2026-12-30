# SPDX-License-Identifier: Apache-2.0
"""Single-program stream preparation for GLM-5.3-Flash, hydra-1-flash and INTELLECT-4."""

import os

from .bh_fast_aux import BF_TILE, FP32_TILE, _bits, _cb
from ._source import CPP_DIR, _cb_overrides, cpp_path, path_in_use


PARTS = 16
GROUPS = 6
SPAN = 8
WORKER_COUNT = PARTS + GROUPS + 1
SPLIT_COUNT = WORKER_COUNT + PARTS
BF8_TILE = 1088
CONTROL_BYTES = 1024
COLLAPSE_PAGES = 2
_SOURCES = {}


def configured(hc, *, bf16_fn=False):
    return (
        getattr(hc, "use_fast_aux", False)
        and hc.hc == 4
        and hc.iters == 20
        and os.environ.get("STRATA_MHC_PROJ_CORES", "16") == "16"
        and os.environ.get("STRATA_FAST_RMSNORM", "1" if bf16_fn else "0") == "1"
    )


def _input_device(hyper, fn, params, weight, *, bf16_fn=False):
    import ttnn

    bf16, tile, row = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    # Both layouts accept both projection tile sizes.
    specs = (
        (hyper, (1, 1, 4, 4096), (1, 1, 32, 4096), bf16, tile, BF_TILE),
        (fn, (1, 1, 16384, 32), (1, 1, 16384, 32), bf16 if bf16_fn else ttnn.bfloat8_b, tile, BF_TILE if bf16_fn else BF8_TILE),
        (params, (1, 1, 1, 32), (1, 1, 1, 32), ttnn.float32, row, 128),
        (weight, (1, 1, 128, 32), (1, 1, 128, 32), bf16, row, 64),
    )
    device = None
    for tensor, shape, padded, dtype, layout, page_bytes in specs:
        if (
            not isinstance(tensor, ttnn.Tensor)
            or tensor.storage_type() != ttnn.StorageType.DEVICE
            or not tensor.is_allocated()
            or tuple(tensor.shape) != shape
            or tuple(tensor.padded_shape) != padded
            or tensor.dtype != dtype
            or tensor.layout != layout
            or tensor.buffer_page_size() != page_bytes
        ):
            return None
        memory = tensor.memory_config()
        if (
            memory.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or memory.buffer_type not in (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
        ):
            return None
        if device is None:
            device = tensor.device()
        elif tensor.device() is not device:
            return None
    return device


def _grid(device):
    import ttnn

    # worker_core_from_logical_core validates agreement on local devices.
    # This program needs that check to cover every chip in the workload.
    if (
        device is None
        or device.arch() != ttnn.Arch.BLACKHOLE
        or len(device.get_device_ids()) != device.get_num_devices()
    ):
        return None
    grid = device.compute_with_storage_grid_size()
    return grid if grid.x * grid.y >= WORKER_COUNT else None


def enabled(hc, hyper, weight):
    return configured(hc) and _grid(_input_device(hyper, hc.fn_t, hc.params_rm, weight)) is not None


def _source(role, *, split=False):
    """One translation unit per role. A shared header is written out once, where it is first included."""
    key = (role, split)
    if key not in _SOURCES:
        filename = "compute" if role.endswith("_COMPUTE") else "data"
        text = cpp_path(f"bh_glm53_stream_prepare_{filename}.cpp", experimental=split).read_text()
        for name in ("bh_mhc_proj_partial_reader.cpp", "bh_mhc_proj_partial_compute.cpp",
                     "bh_glm53_stream_prepare.h", "bh_mhc_fixed.h", "strata_compat.h", "dense_ops.h",
                     "strata_store_done.h", "strata_cb_order.h"):
            include = f'#include "{name}"'
            if include in text:
                text = text.replace(include, (CPP_DIR / name).read_text(), 1).replace(include, "")
        text = f"#define {role} 1\n" + _cb_overrides(text) + text
        _SOURCES[key] = "".join(line for line in text.splitlines(keepends=True) if line.strip() != "#pragma once")
    return _SOURCES[key]


def prepare(hyper, fn, params, weight, *, stream_eps, norm_eps, bf16_fn=False, stream_split=None):
    import ttnn

    device = _input_device(hyper, fn, params, weight, bf16_fn=bf16_fn)
    grid = _grid(device)
    if grid is None:
        return None
    split = os.environ.get("STRATA_STREAM_SPLIT") == "1" if stream_split is None else stream_split
    if split and grid.x * grid.y < SPLIT_COUNT:
        return None
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(SPLIT_COUNT if split else WORKER_COUNT)]
    translated = []
    try:
        for core in coords:
            translated.append(device.worker_core_from_logical_core(core))
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None
    xy = [(int(core.x) << 16) | int(core.y) for core in translated]
    mc = ttnn.L1_MEMORY_CONFIG
    post, comb, out = (
        ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
        for shape in ((1, 1, 4, 1), (1, 1, 4, 4), (1, 1, 1, 4096))
    )
    tensors = (hyper, fn, params, weight, post, comb, out)
    program = _build(coords, xy, tensors, stream_eps, norm_eps)
    ttnn.generic_op(list(tensors), program)
    if len(coords) == SPLIT_COUNT:
        path_in_use("STRATA_STREAM_SPLIT")
    return post, comb, out


def _build(coords, xy, tensors, stream_eps, norm_eps):
    import ttnn

    def corerange(cores):
        return ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])

    split = len(coords) == SPLIT_COUNT
    rms = PARTS + GROUPS
    workers, gates, reducer = coords[:PARTS], coords[PARTS:rms], coords[rms]
    consumers = coords[WORKER_COUNT:] if split else workers
    all_cores = corerange(coords)
    worker_cores, gate_cores, rms_core = corerange(workers), corerange(gates), corerange([reducer])
    collapse_cores = corerange(consumers) if split else worker_cores
    xy_consumers = xy[WORKER_COUNT:] if split else xy[:PARTS]
    xy_gates, xy_rms = xy[PARTS:rms], xy[rms]
    bs, fs = ttnn.bfloat16, ttnn.float32
    fn_bytes = tensors[1].buffer_page_size()
    # Allocate a lockstep control page before the RMS-only mailbox.
    # This fixes the mailbox offset even with different persistent L1
    # high-water marks on individual cores.
    cbs = [_cb(all_cores, 30, bs, CONTROL_BYTES, 1), _cb(rms_core, 31, bs, BF_TILE, 4)]
    cbs.extend([
        _cb(corerange(workers + consumers) if split else worker_cores, 0, bs, BF_TILE, SPAN),
        _cb(worker_cores, 1, tensors[1].dtype, fn_bytes, 4 * SPAN if split else SPAN),
        _cb(worker_cores, 2, bs, BF_TILE, 1),
        _cb(worker_cores, 3, bs, BF_TILE, 1),
        _cb(worker_cores, 4, bs, BF_TILE, 1),
        _cb(worker_cores, 5, fs, FP32_TILE, 1),
        _cb(worker_cores, 6, fs, FP32_TILE, 1),
        _cb(worker_cores, 16, fs, FP32_TILE, 1),
        _cb(worker_cores, 17, fs, FP32_TILE, 1),
        _cb(collapse_cores, 9, bs, BF_TILE, 1),
        _cb(collapse_cores, 10, bs, BF_TILE, 1),
        _cb(collapse_cores, 11, bs, BF_TILE, SPAN if split else COLLAPSE_PAGES),
        _cb(collapse_cores, 12, bs, BF_TILE, 1),
        _cb(collapse_cores, 13, fs, FP32_TILE, 1),
        _cb(collapse_cores, 14, bs, BF_TILE, 1),
        _cb(gate_cores, 15, bs, BF_TILE, 1),
        _cb(rms_core, 3, bs, BF_TILE, 1),
        _cb(rms_core, 19, fs, FP32_TILE, 4),
        _cb(rms_core, 20, fs, FP32_TILE, 1),
        _cb(rms_core, 21, fs, FP32_TILE, 1),
    ])
    semaphores = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=all_cores, initial_value=0)
        for i in range(4)
    ]
    hyper, fn, params, weight, post, comb, out = tensors

    def accessor(*tensors):
        return [arg for t in tensors for arg in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def kernel(role, cores, cfg, ct, rt=None):
        return ttnn.KernelDescriptor(
            kernel_source=_source(role, split=split), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs() if rt is None else rt, config=cfg,
        )

    def compute_cfg(unpack_cb=None):
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False,
        )
        if unpack_cb is not None:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[unpack_cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
            config.unpack_to_dest_mode = modes
        return config

    hyper_addr, fn_addr, params_addr, weight_addr, post_addr, comb_addr, out_addr = (
        tensor.buffer_address() for tensor in tensors
    )
    read_args, write_args, gate_args, rms_args = (ttnn.RuntimeArgs() for _ in range(4))
    if split:
        collapse_read, collapse_write = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, (core, consumer) in enumerate(zip(workers, consumers, strict=True)):
            read_args[core.x][core.y] = [hyper_addr, i * SPAN]
            write_args[core.x][core.y] = [fn_addr, i, *xy_gates]
            collapse_read[consumer.x][consumer.y] = [hyper_addr, weight_addr, i * SPAN]
            collapse_write[consumer.x][consumer.y] = [out_addr, i, xy_rms]
        kernels = [
            kernel("STREAM_PROJECT_READ", worker_cores, ttnn.ReaderConfigDescriptor(), accessor(hyper), read_args),
            kernel("STREAM_PROJECT_WRITE", worker_cores, ttnn.WriterConfigDescriptor(),
                   [fn_bytes] + accessor(fn), write_args),
            kernel("STREAM_PROJECT_COMPUTE", worker_cores, compute_cfg(), [4 * SPAN]),
            kernel("STREAM_COLLAPSE_READ", collapse_cores, ttnn.ReaderConfigDescriptor(),
                   accessor(hyper, weight), collapse_read),
            kernel("STREAM_COLLAPSE_WRITE", collapse_cores, ttnn.WriterConfigDescriptor(), accessor(out), collapse_write),
            kernel("STREAM_COLLAPSE_COMPUTE", collapse_cores, compute_cfg(13), []),
        ]
    else:
        for i, core in enumerate(workers):
            read_args[core.x][core.y] = [hyper_addr, fn_addr, i * SPAN, weight_addr]
            write_args[core.x][core.y] = [out_addr, i, xy_rms, *xy_gates]
        kernels = [
            kernel("STREAM_WORKER_READ", worker_cores, ttnn.ReaderConfigDescriptor(),
                   [128, 4, SPAN, fn_bytes] + accessor(hyper, fn, weight), read_args),
            kernel("STREAM_WORKER_WRITE", worker_cores, ttnn.WriterConfigDescriptor(), accessor(out), write_args),
            kernel("STREAM_WORKER_COMPUTE", worker_cores, compute_cfg(13), [4 * SPAN]),
        ]
    for i, core in enumerate(gates):
        gate_args[core.x][core.y] = [params_addr, post_addr, comb_addr, i, xy_gates[2], *xy_consumers]
    rms_args[reducer.x][reducer.y] = xy_consumers
    kernels.extend([
        kernel("STREAM_GATE", gate_cores, ttnn.ReaderConfigDescriptor(),
               [_bits(stream_eps)] + accessor(params, post, comb), gate_args),
        kernel("STREAM_RMS_READ", rms_core, ttnn.ReaderConfigDescriptor(), []),
        kernel("STREAM_RMS_WRITE", rms_core, ttnn.WriterConfigDescriptor(), [], rms_args),
        kernel("STREAM_RMS_COMPUTE", rms_core, compute_cfg(), [_bits(norm_eps)]),
    ])
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores)
