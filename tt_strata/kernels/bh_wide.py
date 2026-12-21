# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Three-stream BF16 wide residual read and write for single-token decode."""

from ._source import load_cpp
from .bh_fast_aux import BF_TILE, TILE, _bits, _cb, _dev_key, _grid_coords

_PROGRAMS = {}


def _bf16(v):
    """Round a finite float32 multiplier to the scalar used by ttnn.multiply."""
    bits = _bits(v)
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def eligible(streams, update=None):
    import ttnn

    if len(streams) != 3:
        return False
    shape = tuple(streams[0].shape)
    if shape[:3] != (1, 1, 1) or len(shape) != 4 or shape[3] % TILE or not shape[3]:
        return False

    def row(t):
        return tuple(t.shape) == shape and t.layout == ttnn.TILE_LAYOUT and t.dtype == ttnn.bfloat16

    if update is not None and (
        not row(update) or update.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
    ):
        return False
    return all(row(t) and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in streams)


def wide_mix(streams, weights, *, update=None, write_weights=None, memory_config=None):
    """Sum three weighted streams or apply retention and add a weighted update."""
    import ttnn

    write = update is not None
    if len(weights) != 3 or (write and (write_weights is None or len(write_weights) != 3)):
        raise ValueError("expected one scalar per stream")
    dev = streams[0].device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    ins = [*streams, update] if write else streams
    outs = [
        ttnn.allocate_tensor_on_device(streams[0].shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
        for _ in range(3 if write else 1)
    ]
    tiles = int(streams[0].shape[-1]) // TILE
    grid = dev.compute_with_storage_grid_size()
    cores = min(tiles, grid.x * grid.y)
    key = (_dev_key(dev), tiles, cores, write, str(ins[-1].memory_config()), str(mc))
    factors = [_bf16(w) for w in ([*weights, *write_weights] if write else weights)]
    if key not in _PROGRAMS:
        coords = _grid_coords(dev, cores)
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            first = i * tiles // cores
            count = (i + 1) * tiles // cores - first
            rd[c.x][c.y] = [first, count] + [0] * len(ins) + factors
            wr[c.x][c.y] = [first, count] + [0] * len(outs)
            cp[c.x][c.y] = [count]

        def kernel(source, config, ct, rt):
            return ttnn.KernelDescriptor(
                kernel_source=source, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cr, compile_time_args=ct, runtime_args=rt, config=config,
            )

        read_args = [len(ins), *ttnn.TensorAccessorArgs(ins[0]).get_compile_time_args()]
        # Both reader specializations instantiate the second accessor. On a
        # read, describe the last stream again and compile out the update load.
        read_args.extend(ttnn.TensorAccessorArgs(ins[-1]).get_compile_time_args())
        kernels = [
            kernel(load_cpp("bh_wide_io.cpp", "WIDE_READER"), ttnn.ReaderConfigDescriptor(),
                   read_args, rd),
            kernel(load_cpp("bh_wide_io.cpp"), ttnn.WriterConfigDescriptor(),
                   [len(outs), *ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()], wr),
            kernel(load_cpp("bh_wide_compute.cpp"), ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, dst_full_sync_en=True,
            ), [int(write)], cp),
        ]
        cbs = [_cb(cr, idx, ttnn.bfloat16, BF_TILE, n * 2) for idx, n in ((0, len(ins)), (16, len(outs)))]
        for idx in (1, 2):
            cbs.append(_cb(cr, idx, ttnn.bfloat16, BF_TILE, len(factors)))
        if not write:
            cbs.append(_cb(cr, 3, ttnn.bfloat16, BF_TILE, 1))
        _PROGRAMS[key] = (ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), coords)

    prog, coords = _PROGRAMS[key]
    inputs = [v.buffer_address() for v in ins] + factors
    outputs = [v.buffer_address() for v in outs]
    for kernel, values in zip(prog.kernels[:2], (inputs, outputs)):
        args = kernel.runtime_args
        for c in coords:
            row = args[c.x][c.y]
            for j, v in enumerate(values, 2):
                row[j] = v
    ttnn.generic_op([*ins, *outs], prog)
    return outs if write else outs[0]
