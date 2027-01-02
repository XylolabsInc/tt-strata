# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Glimmer prompt projections over the resident native bank images."""

from ._source import load_cpp, path_in_use

_PROGRAMS = {}


def project(x, pack, *, down):
    import ttnn
    from . import strata_moe as sm
    from .strata_moe_prefill import _accessor_args, _cb

    path_in_use("STRATA_GLIM_PREFILL_DN" if down else "STRATA_GLIM_PREFILL_GU")
    dev = x.device()
    weights = pack["native_dn" if down else "native_gu"]
    rows = int(x.shape[-2]) // 4 if down else int(x.shape[-2])
    if rows not in (32, 64, 128, 256, 512):
        raise ValueError("native Glimmer projection needs a power-of-two prompt bucket from 32 to 512 rows")
    shape = [1, 1, rows, 6656] if down else [1, 1, 4 * rows, 1280]
    ids = pack["local_ids"]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
    )
    # One interleaved L1 copy feeds the workers. Each GU worker uses an input
    # tile for the two columns of a pair in each of two local experts and two banks.
    tiles = x if x.memory_config() == ttnn.L1_MEMORY_CONFIG else ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
    ra, wa = _accessor_args(tiles), _accessor_args(out, ids, tiles)
    fidelity = sm._moe_fidelity()
    key = (id(dev), down, rows, ra, wa, str(fidelity))
    if key not in _PROGRAMS:
        work = sm._place_cores(dev, 8, 13 if down else 10)
        if rows <= 128:
            work = [item for item in work if item[1] % 2 == 0]
        cols = 4 if down else 8
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, 2048, 2 * 4 * 16),
            _cb(cores, 7, ttnn.bfloat16, 2048, 2 * 4 * 16),
            _cb(cores, 1, ttnn.bfloat4_b, 576, cols * 16),
            _cb(cores, 2, ttnn.bfloat16, 2048, 4 if down else 32),
            _cb(cores, 3, ttnn.bfloat16, 2048, cols * 16),
            _cb(cores, 4, ttnn.float32, 4096, cols * 8),
            _cb(cores, 5, ttnn.uint32, 4096, 1),
            _cb(cores, 16, ttnn.bfloat16, 2048, 8),
        ]

        if down:
            cbs.append(_cb(cores, 6, ttnn.bfloat16, 2048, 4 * 32))
        define = f"#define GLIMMER_TILE_ROWS {rows // 32}\n"
        if down:
            define += "#define GLIMMER_DOWN 1\n"

        def kernel(role, args, config):
            return ttnn.KernelDescriptor(
                kernel_source=define + load_cpp("glimmer_projection.cpp", "GLIMMER_" + role),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores, compile_time_args=list(args), runtime_args=ttnn.RuntimeArgs(), config=config,
            )

        prog = ttnn.ProgramDescriptor(
            kernels=[
                kernel("READER", ra, ttnn.ReaderConfigDescriptor()),
                kernel("WRITER", wa, ttnn.WriterConfigDescriptor()),
                kernel("COMPUTE", [], ttnn.ComputeConfigDescriptor(
                    math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True,
                )),
            ],
            semaphores=[], cbs=cbs,
        )
        _PROGRAMS[key] = prog, work
    prog, work = _PROGRAMS[key]
    rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
    src, w, dst, local = (a.buffer_address() for a in (tiles, weights, out, ids))
    for c, bank, j in work:
        rd[c.x][c.y] = [src, w, bank, j]
        wr[c.x][c.y] = [dst, local, bank, j, src]
    ttnn.generic_op([tiles, weights, ids, out], prog)
    if tiles is not x:
        ttnn.deallocate(tiles)
    return out
