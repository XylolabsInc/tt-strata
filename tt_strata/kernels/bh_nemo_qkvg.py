# SPDX-License-Identifier: Apache-2.0
"""Flash rank-local 5632 x 7680 BFP4 projection, three output tiles per core."""
from ._source import load_cpp, path_in_use

AUTO_K_BLOCK = 2


def k_block(program):
    # TT-NN's wide interleaved 1D auto-config uses two tiles for even K.
    width = AUTO_K_BLOCK if program is None else getattr(program, "in0_block_w", None)
    return width if isinstance(width, int) and width > 0 and 16 % width == 0 else None


def eligible(x, w):
    import ttnn
    dev = x.device()
    grid = dev.compute_with_storage_grid_size()
    banks = dev.dram_grid_size()
    return not (dev.arch() != ttnn.Arch.BLACKHOLE or grid.x < 10 or grid.y < 8 or banks.x * banks.y != 8
            or x.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat4_b or x.is_sharded() or w.is_sharded()
            or x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT
            or tuple(x.shape) != (1, 1, 1, 5632) or tuple(w.shape)[-2:] != (5632, 7680)
            or w.memory_config() != ttnn.DRAM_MEMORY_CONFIG or w.buffer_page_size() != 576)


def project(x, w, out_mc, ck, width=AUTO_K_BLOCK):
    import ttnn
    from .bh_fast_aux import _cb

    if not eligible(x, w) or width is None or width < 1 or 16 % width:
        raise ValueError("QKVG needs the interleaved TP4 Flash projection")
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 7680]), ttnn.bfloat16,
                                       ttnn.TILE_LAYOUT, x.device(), out_mc)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))])
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i in range(80):
        # Each core owns three consecutive pages in one of eight banks.
        col = 24*(i//8) + i%8
        rd[i%10][i//10] = [w.buffer_address(), col]
        wr[i%10][i//10] = [x.buffer_address(), y.buffer_address(), col]
    fp32 = bool(ck.fp32_dest_acc_en)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ck.math_fidelity, math_approx_mode=ck.math_approx_mode,
                                       fp32_dest_acc_en=fp32, dst_full_sync_en=bool(getattr(ck, "dst_full_sync_en", False)))
    cbs = [_cb(grid, 0, ttnn.bfloat16, 2048, 32), _cb(grid, 1, ttnn.bfloat4_b, 576, 96),
           _cb(grid, 16, ttnn.bfloat16, 2048, 3)]
    cbs.append(_cb(grid, 2, ttnn.float32 if fp32 else ttnn.bfloat16, 4096 if fp32 else 2048, 3))
    if fp32:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    def access(*tensors):
        return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def kernel(role, args, ct, config):
        return ttnn.KernelDescriptor(kernel_source=load_cpp(f"nemo_qkvg_{role}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=grid,
            runtime_args=args, compile_time_args=ct, config=config)
    kernels = [kernel("reader", rd, access(w), ttnn.ReaderConfigDescriptor()),
               kernel("writer", wr, access(x, y), ttnn.WriterConfigDescriptor()),
               kernel("compute", ttnn.RuntimeArgs(), [width, int(ck.packer_l1_acc)], cfg)]
    try:
        ttnn.generic_op([x, w, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    except Exception:
        ttnn.deallocate(y)
        raise
    path_in_use("STRATA_NEMO_QKVG")
    return y
