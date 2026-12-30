# SPDX-License-Identifier: Apache-2.0
"""Pack each wide mix once in L1. Parallel branches use the same two launches."""
from ._source import load_cpp, path_in_use


def read_normed(streams, branches, eps, memory_config):
    import ttnn
    from .bh_fast_aux import _bits, _cb, _grid_coords
    from .bh_wide import _bf16, eligible

    if (not eligible(streams) or int(streams[0].shape[-1]) != 5632 or
            memory_config not in (None, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)):
        return None
    weights = [w for _, w in branches]
    if any(tuple(w.shape) != (1, 1, 176, 32) or w.dtype != ttnn.bfloat16 or w.is_sharded()
           or w.layout != ttnn.ROW_MAJOR_LAYOUT or w.buffer_page_size() != 64
           or w.memory_config() != weights[0].memory_config() for w in weights):
        return None

    dev = streams[0].device()
    count = len(branches)
    def alloc(shape, mc):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    packed = [alloc([6, 32, 32], ttnn.L1_MEMORY_CONFIG) for _ in branches]
    out = [alloc([1, 1, 1, 5632], memory_config or ttnn.L1_MEMORY_CONFIG) for _ in branches]

    def access(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    def launch(mix):
        workers = 88 // count if mix else 22
        coords = _grid_coords(dev, workers * count)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            branch, rank = divmod(i, workers)
            n = 176 // workers
            first = n * rank
            addr = packed[branch].buffer_address()
            if mix:
                rd[c.x][c.y] = [first, n, *(s.buffer_address() for s in streams),
                                *(_bf16(f) for f in branches[branch][0])]
                wr[c.x][c.y] = [addr, first, n]
                cp[c.x][c.y] = [n]
            else:
                rd[c.x][c.y] = [addr, weights[branch].buffer_address(), first]
                wr[c.x][c.y] = [out[branch].buffer_address(), first, n]
                cp[c.x][c.y] = [n, _bits(eps), _bits(1/5632), 0]

        if mix:
            reader = load_cpp("bh_wide_io.cpp", "WIDE_READER")
            writer = load_cpp("bh_nemo_wide_writer.cpp")
            compute = load_cpp("bh_wide_compute.cpp")
            ct_r = [3, *access(streams[0]), *access(streams[2])]
            ct_w, ct_c = access(packed[0]), [0]
            bf, fp = {0: 6, 1: 3, 2: 3, 3: 1, 16: 2}, {}
            tensors = [*streams, *packed]
        else:
            reader = load_cpp("bh_nemo_rms_reader.cpp")
            writer = load_cpp("fast_rmsnorm_writer.cpp")
            compute = load_cpp("fast_rmsnorm_compute.cpp")
            ct_r = [*access(packed[0]), *access(weights[0])]
            ct_w, ct_c = [0, *access(out[0])], [6, 1, 0, 0, 0]
            bf, fp = {0: 6, 1: 1, 2: 1, 3: 1, 4: 1, 16: 1, 17: 8}, {5: 6, 6: 1, 7: 1}
            tensors = [*packed, *weights, *out]
        cbs = [_cb(cores, i, ttnn.bfloat16, 2048, n) for i, n in bf.items()]
        cbs += [_cb(cores, i, ttnn.float32, 4096, n) for i, n in fp.items()]
        def kernel(src, rt, ct, cfg):
            return ttnn.KernelDescriptor(kernel_source=src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, config=cfg)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=mix)
        kernels = [kernel(reader, rd, ct_r, ttnn.ReaderConfigDescriptor()),
                   kernel(writer, wr, ct_w, ttnn.WriterConfigDescriptor()),
                   kernel(compute, cp, ct_c, cfg)]
        ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))

    try:
        launch(True)
        launch(False)
    finally:
        for tensor in packed:
            ttnn.deallocate(tensor)
    path_in_use("STRATA_NEMO_WIDE_PACK")
    return tuple(out)
