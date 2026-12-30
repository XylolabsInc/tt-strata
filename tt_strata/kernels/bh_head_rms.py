# SPDX-License-Identifier: Apache-2.0
"""One live row, one tile of scratch per operand per head. Return None for other layouts."""
from ._source import load_cpp, path_in_use


def head_rms(x, eps, *, gate=None, weight=None):
    import ttnn
    from .bh_fast_aux import _bits, _cb

    gated = gate is not None
    bf, fp = ttnn.bfloat16, ttnn.float32
    flat = (1, 1, 1, 640 if gated else 8192)
    heads = (1, 10, 1, 64) if gated else (1, 16, 1, 512)
    operands = [(x, heads, fp), (gate, flat, bf), (weight, heads, fp)] if gated else [(x, flat, bf)]
    for t, shape, dtype in operands:
        if (t is None or tuple(t.shape) != shape or t.dtype != dtype or t.is_sharded()
                or t.layout != ttnn.TILE_LAYOUT or tuple(t.padded_shape) != (*shape[:2], 32, shape[3])
                or t.buffer_page_size() != (4096 if dtype == fp else 2048)):
            return None

    width, height = (5, 2) if gated else (8, 2)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width - 1, height - 1))])
    tiles = heads[-1] // 32
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(flat if gated else heads), bf,
                                       ttnn.TILE_LAYOUT, x.device(), ttnn.L1_MEMORY_CONFIG)
    # 0 x, 1 gate, 2 gamma, 3 ones, 4 squares, 5 row sums, 6 inverse,
    # 7 gated x, 16 result, 17 writer staging. FPU inputs 4/5 use the default unpack.
    formats = {0: x.dtype, 3: bf, 4: fp, 5: fp, 6: fp, 16: bf, 17: bf}
    if gated:
        formats.update({1: bf, 2: fp, 7: fp})
    cbs = [_cb(grid, i, fmt, 4096 if fmt == fp else 2048, tiles if i == 17 else 1)
           for i, fmt in formats.items()]
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in ((0, 2, 6, 7) if gated else (6,)):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode = modes

    def kernel(role, config, tensors=()):
        rt = ttnn.RuntimeArgs()
        ct = [tiles]
        if tensors:
            addresses = [int(t.buffer_address()) for t in tensors]
            for h in range(heads[1]):
                rt[h % width][h // width] = [*addresses, h]
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        else:
            ct.extend((_bits(1.0 / heads[-1]), _bits(eps)))
        define = "HEAD_RMS_GATE" if gated and role == "reader" else None
        return ttnn.KernelDescriptor(kernel_source=load_cpp(f"bh_head_rms_{role}.cpp", define),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=grid,
            compile_time_args=ct, runtime_args=rt, config=config)

    inputs = [t for t, _, _ in operands]
    kernels = [kernel("reader", ttnn.ReaderConfigDescriptor(), inputs),
               kernel("writer", ttnn.WriterConfigDescriptor(), [y]),
               kernel("compute", compute)]
    ttnn.generic_op([*inputs, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    path_in_use("STRATA_HEAD_RMS")
    return y
