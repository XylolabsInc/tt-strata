# SPDX-License-Identifier: Apache-2.0
"""Striped row packing and a joint Flash TP4 shared/up gather."""
import os

from ._source import path_in_use
from .bh_fast_aux import _cb, _grid_coords
from .bh_nemo_proj import _access, _kernel, _tiled

SWITCH = "STRATA_NEMO_ROW_CCL"


def enabled(flash, chips):
    from tt_strata.runners.decode_options import flash_option

    return (flash and chips == 4 and flash_option(SWITCH, chips=chips)
            and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4"
            and os.environ.get("STRATA_CCL_L1", "").strip() == "1"
            and os.environ.get("STRATA_PACK_DECODE_CCL") == "1")


def _group(coords):
    import ttnn
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])


def _pack(part, up, pages):
    import ttnn

    dev = part.device()
    packed = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, pages*32]),
        ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    coords = _grid_coords(dev, pages*8)
    kernels, cbs = [], []
    # Four source tiles per worker, including zeroes for the final short page.
    for src, first, end in ((part, 0, pages if up is None else 6), (up, 6, pages)):
        if src is None:
            continue
        subset = coords[first*8:end*8]
        cores = _group(subset)
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(subset):
            rt[c.x][c.y] = [src.buffer_address(), packed.buffer_address(), 4*i, first + i//8]
        kernels.append(_kernel(cores, "bh_nemo_row_pack.cpp", rt,
            [src.shape[-1]//32, *_access(src, packed)], ttnn.ReaderConfigDescriptor()))
        cbs.append(_cb(cores, 0, ttnn.bfloat16, 2048, 1))
    inputs = [part] if up is None else [part, up]
    ttnn.generic_op([*inputs, packed], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    return packed


def _finish(gathered, width, mc, joint):
    import ttnn

    dev = gathered.device()
    def output(config):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, width]),
            ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, config)

    reduced = output(mc)
    n = width // 128
    coords = _grid_coords(dev, n * (2 if joint else 1))
    cores = _group(coords[:n])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, c in enumerate(coords[:n]):
        rd[c.x][c.y] = [gathered.buffer_address(), 4*i]
        wr[c.x][c.y] = [reduced.buffer_address(), reduced.buffer_address(), 4*i, 4]
        cp[c.x][c.y] = [4, 0, 0]
    # Same four pages, FPU pair order, round_full and zero-padded writer as reduce4.
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False)
    kernels = [
        _kernel(cores, "bh_nemo_row_reader.cpp", rd, [gathered.shape[-1]//128, *_access(gathered)],
                ttnn.ReaderConfigDescriptor()),
        _kernel(cores, "bh_reduce_add_rmsnorm_writer.cpp", wr, [0, *_access(reduced, reduced)],
                ttnn.WriterConfigDescriptor()),
        _kernel(cores, "bh_reduce_add_rmsnorm_compute.cpp", cp, [1, 4, 0, 0], cfg),
    ]
    cbs = [_cb(cores, i, ttnn.bfloat16, 2048, k) for i, k in ((3, 4), (16, 1), (18, 4))]
    outputs = [reduced]
    if joint:
        # Copy the 44 tiles from each rank to its own 1408 columns. Never add
        # them to the shared sum in Dst. The following ttnn.add sees two BF16s.
        up = output(ttnn.DRAM_MEMORY_CONFIG)
        copy = _group(coords[n:])
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(coords[n:]):
            rt[c.x][c.y] = [gathered.buffer_address(), up.buffer_address(), 4*i]
        kernels.append(_kernel(copy, "bh_nemo_row_up.cpp", rt, _access(gathered, up),
                               ttnn.ReaderConfigDescriptor()))
        cbs.append(_cb(copy, 0, ttnn.bfloat16, 2048, 4))
        outputs.append(up)
    ttnn.generic_op([gathered, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    return tuple(outputs) if joint else reduced


def reduce(part, chips, mc=None, *, flash, up=None):
    """Consume the partial and optional column shard, including on fallback."""
    import ttnn
    from . import strata_moe as sm

    width = int(part.shape[-1])
    def row(x, size):
        return (_tiled(x, (1, 1, 1, size), ttnn.bfloat16, 2048)
                and x.memory_config() in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG))

    if (not enabled(flash, chips) or width not in (1536, 5632) or not row(part, width)
            or (up is not None and (width != 5632 or not row(up, 1408)))):
        if up is None:
            return sm.reduce_sum_mesh(part, chips, memory_config=mc)
        routed = sm.all_gather_mesh(up, chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return sm.reduce_sum_mesh(part, chips, memory_config=mc), routed

    pages = (width+1023)//1024 + (2 if up is not None else 0)
    packed = _pack(part, up, pages)
    ttnn.deallocate(part)
    if up is not None:
        ttnn.deallocate(up)
    gathered = sm.all_gather_mesh(packed, chips, memory_config=ttnn.L1_MEMORY_CONFIG)
    try:
        result = _finish(gathered, width, mc or ttnn.L1_MEMORY_CONFIG, up is not None)
    finally:
        ttnn.deallocate(gathered)
    path_in_use(SWITCH)
    return result
