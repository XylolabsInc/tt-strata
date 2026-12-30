# SPDX-License-Identifier: Apache-2.0
"""Flash TP4 decode. Project 64 query columns and eight columns each of K and V."""
from ._source import path_in_use
from .bh_nemo_proj import _access, _kernel, _schedule, _tiled
from .bh_fast_aux import _cb


def project(x, w, pos, k, v, fid):
    import ttnn

    dev = x.device()
    grid = dev.compute_with_storage_grid_size()
    bf, dram = ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG
    if (dev.arch() != ttnn.Arch.BLACKHOLE or grid.x < 10 or grid.y < 8
            or not _tiled(x, (1, 1, 1, 5632), bf, 2048)
            or not _tiled(w, (5632, 2560), ttnn.bfloat8_b, 1088) or w.memory_config() != dram
            or pos.dtype != ttnn.int32 or pos.layout != ttnn.ROW_MAJOR_LAYOUT
            or tuple(pos.shape) != (1,) or pos.is_sharded()
            or any(not _tiled(t, (1, 1, int(k.shape[2]), 256), bf, 2048) or t.memory_config() != dram
                   for t in (k, v))):
        return None
    plan = _schedule(x, w, fid, dram)
    if plan is None:
        return None
    cfg, ct, fp = plan
    q = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8, 256]), bf, ttnn.TILE_LAYOUT, dev, dram)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))])
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for col in range(80):
        i, j = col % 10, col // 10
        rd[i][j] = [w.buffer_address(), col]
        dst = q if col < 64 else k if col < 72 else v
        wr[i][j] = [x.buffer_address(), pos.buffer_address(), dst.buffer_address(), col]

    cbs = [_cb(cores, 0, bf, 2048, 32), _cb(cores, 1, w.dtype, 1088, 32),
           _cb(cores, 2, ttnn.float32 if fp else bf, 4096 if fp else 2048, 1),
           _cb(cores, 3, ttnn.uint32, 64, 1), _cb(cores, 16, bf, 2048, 1),
           _cb(cores, 17, bf, 2048, 1)]
    # All destinations have the same interleaved DRAM tile accessor.
    kernels = [
        _kernel(cores, "bh_nemo_proj_reader.cpp", rd, [80, 1088, 1, *_access(w)], ttnn.ReaderConfigDescriptor()),
        _kernel(cores, "bh_nemo_dsa_writer.cpp", wr, _access(x, pos, q), ttnn.WriterConfigDescriptor()),
        _kernel(cores, "bh_nemo_proj_compute.cpp", ttnn.RuntimeArgs(), [*ct, 1], cfg),
    ]
    ttnn.generic_op([x, w, pos, k, v, q], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    path_in_use("STRATA_NEMO_SHORT_DSA")
    return q
