# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Weighted FP32 RMSNorm for full-size Glimmer prompt pieces."""

import os

from ._source import load_cpp, path_in_use

_PROGRAMS = {}


def enabled(dev, chips):
    """Only upload extra scale tiles when the native weighted norm cannot fit."""
    from tensix_runner import ops

    if (chips != 4 or os.environ.get("STRATA_GLIM_PREFILL", "1") != "1"
            or os.environ.get("STRATA_GLIM_PREFILL_NORM", "1") != "1"):
        return False
    if not all(hasattr(ops, key) for key in ("program_l1", "_norm_bytes", "_block_columns")):
        return False
    grid = dev.compute_with_storage_grid_size()
    l1 = ops.program_l1(dev)
    return (grid.x >= 8 and grid.y >= 4 and l1.arch == "blackhole"
            and l1.ordinary >= 584 * 1024 and l1.physical < ops._norm_bytes(6656, True))


def can_use(x, chips):
    """Match the runner's whole-row FP32 fallback, including its L1 decision."""
    import ttnn
    from tensix_runner import ops

    return (tuple(x.shape) == (1, 1, 512, 6656) and x.dtype == ttnn.bfloat16
            and x.layout == ttnn.TILE_LAYOUT and not x.is_sharded()
            and tuple(x.padded_shape) == tuple(x.shape) and enabled(x.device(), chips)
            and ops._block_columns(x, True, ops.program_l1(x.device())) >= 128)


def rms_norm(x, w, eps):
    import ttnn
    from .bh_fast_aux import _bits
    from .strata_moe_prefill import _accessor_args, _cb

    path_in_use("STRATA_GLIM_PREFILL_NORM")
    dev = x.device()
    bf, fp = ttnn.bfloat16, ttnn.float32
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 512, 6656]), bf, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
    )
    ra, wa = _accessor_args(x, w), _accessor_args(y)
    key = id(dev), ra, wa, _bits(eps)
    if key not in _PROGRAMS:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])

        def kernel(role, args, config):
            return ttnn.KernelDescriptor(
                kernel_source=load_cpp("glimmer_norm.cpp", "GLIMMER_" + role),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores, compile_time_args=list(args), runtime_args=ttnn.RuntimeArgs(), config=config,
            )

        # X stays live for both the sum and the scale pass. Only the
        # inverse RMS tile needs a full-width FP32 unpack back into DST.
        specs = ((0, bf, 208), (1, bf, 64), (2, fp, 1), (3, fp, 1), (16, bf, 16))
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[3] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
        _PROGRAMS[key] = ttnn.ProgramDescriptor(
            kernels=[
                kernel("READER", ra, ttnn.ReaderConfigDescriptor()),
                kernel("WRITER", wa, ttnn.WriterConfigDescriptor()),
                kernel("COMPUTE", [_bits(6656.0), _bits(eps)], config),
            ],
            semaphores=[], cbs=[_cb(cores, i, f, 2048 if f == bf else 4096, n) for i, f, n in specs],
        )
    prog = _PROGRAMS[key]
    rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
    src, scale, dst = (t.buffer_address() for t in (x, w, y))
    for i in range(32):
        first, offset = (i // 2) * 208, (i % 2) * 1024
        rd[i % 8][i // 8] = [src, scale, first, offset]
        wr[i % 8][i // 8] = [dst, first, offset]
    ttnn.generic_op([x, w, y], prog)
    return y
