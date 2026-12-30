# SPDX-License-Identifier: Apache-2.0
"""Flash TP4 decode. Each program owns disjoint pages of persistent state."""
from ._source import load_cpp, path_in_use


def _launch(name, workers, read, write, pages, *, fp32=(), constants=(), width=None):
    import ttnn
    from .bh_fast_aux import _cb

    width = width or (10 if workers == 20 else 11)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0),
                             ttnn.CoreCoord(width - 1, workers // width - 1))])
    dtype, size = (ttnn.float32, 4096) if fp32 else (ttnn.bfloat16, 2048)
    cbs = [_cb(grid, i, dtype, size, n) for i, n in pages.items()]
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
    if fp32:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode = modes

    def kernel(role, config, tensors):
        rt = ttnn.RuntimeArgs()
        addresses = [int(t.buffer_address()) for t in tensors]
        if tensors:
            for i in range(workers):
                rt[i % width][i // width] = [*addresses, i]
        ct = [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        return ttnn.KernelDescriptor(kernel_source=load_cpp(f"{name}_{role}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=grid,
            compile_time_args=ct if tensors else list(constants), runtime_args=rt, config=config)

    kernels = [kernel("reader", ttnn.ReaderConfigDescriptor(), read),
               kernel("writer", ttnn.WriterConfigDescriptor(), write),
               kernel("compute", compute, ())]
    ttnn.generic_op([*read, *write], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))


def recurrence(qk, v, decay, beta, state, scale):
    import ttnn
    from .bh_fast_aux import _bits

    inputs = (qk, v, decay, beta)
    shapes = ((1, 40, 1, 128), (10, 3, 1, 64), (1, 1, 1, 32), (1, 1, 1, 32), (1, 10, 128, 64))
    for tensor, shape in zip((*inputs, state), shapes, strict=True):
        if (tuple(tensor.shape) != shape or tensor.is_sharded() or
                tensor.layout != ttnn.TILE_LAYOUT or tensor.dtype != ttnn.float32):
            raise ValueError(f"unexpected GDP operand {tensor.shape}, {tensor.dtype}, {tensor.layout}")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 10, 1, 64]), ttnn.float32,
        ttnn.TILE_LAYOUT, state.device(), ttnn.L1_MEMORY_CONFIG)
    # 0 initial state, 1 decay, 2 beta, 3 Q, 4 K, 5 K^T, 6 V, 7 scalar scratch.
    # 8/9 state ping-pong, 10 state for FPU, 11 prediction, 12 delta, 13 scaled Q, 14 update.
    _launch("bh_gdp_l1", 20, inputs, (state, out),
            {0: 4, 1: 1, 2: 3, 3: 4, 4: 12, 5: 12, 6: 3, 7: 1,
             8: 4, 9: 4, 10: 4, 11: 1, 12: 1, 13: 4, 14: 4, 16: 1, 17: 4},
            fp32=(0, 1, 2, 3, 6, 8, 9, 11, 14), constants=(_bits(scale),))
    path_in_use("STRATA_NEMO_GDP_L1")
    return out


def convolution(projected, db, ring, taps):
    """Split both projections, shift the three ring rows and apply four taps."""
    import ttnn

    def row(n, dtype):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, n]), dtype,
            ttnn.TILE_LAYOUT, projected.device(), ttnn.L1_MEMORY_CONFIG)
    outputs = (row(7040, ttnn.bfloat16), row(640, ttnn.bfloat16),
               row(32, ttnn.float32), row(32, ttnn.float32))
    # CB 5 carries the gate. CB 6 is byte scratch for two FP32 pages.
    _launch("bh_gdp_conv", 110, (projected, *ring, taps[3], *taps[:3], db), outputs,
            {0: 8, 1: 8, 2: 8, 3: 2, 4: 2, 5: 1, 6: 4, 16: 2})
    path_in_use("STRATA_NEMO_GDP_CONV")
    return outputs


def normalize_qk(x, sums):
    """Finish stock FP32 width reduction for the 40 live GDP Q/K rows."""
    import ttnn
    from .bh_fast_aux import _bits

    if any(t.is_sharded() or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
           or t.buffer_page_size() != 4096 or tuple(t.shape) != shape
           for t, shape in ((x, (1, 40, 1, 128)), (sums, (1, 40, 1, 1)))):
        return None
    grid = x.device().compute_with_storage_grid_size()
    if grid.x < 10 or grid.y < 4:
        return None
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 40, 1, 128]), ttnn.float32,
        ttnn.TILE_LAYOUT, x.device(), ttnn.L1_MEMORY_CONFIG)
    _launch("bh_nemo_qk_l2", 40, (x, sums), (out,), {0: 4, 1: 1, 16: 4},
            fp32=(0, 1), constants=(_bits(1e-6),), width=10)
    path_in_use("STRATA_NEMO_QK_L2")
    return out
