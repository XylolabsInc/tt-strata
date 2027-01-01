# SPDX-License-Identifier: Apache-2.0
"""One-program RMS paths for Muse-Glimmer Blackhole TP4 decode."""

from ._source import load_cpp, path_in_use
from .bh_fast_aux import _bits, _cb


def _grid(n):
    import ttnn

    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n - 1, 0))])


def _kernel(name, grid, config, constants=(), tensor=None, rows=()):
    import ttnn

    ct = list(constants)
    if tensor is not None:
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    rt = ttnn.RuntimeArgs()
    for core, args in enumerate(rows):
        rt[core][0] = args
    return ttnn.KernelDescriptor(
        kernel_source=load_cpp(f"bh_glimmer_{name}.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=grid, compile_time_args=ct, runtime_args=rt, config=config,
    )


def _compute():
    import ttnn

    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False,
    )


def _row_error(x, width, memory):
    import ttnn
    from tensix_runner import ops

    if (tuple(x.padded_shape) != (1, 1, 32, width) or x.shape[-1] != width
            or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT
            or x.memory_config() != memory or x.buffer_page_size() != 2048):
        return f"expected one interleaved BF16 tile row of width {width}"
    # In particular, an external single-row fast RMS kernel would change K.
    if ops.kernels.enabled() and ops.kernels.fast_rmsnorm_mod() is not None:
        return "Glimmer RMS paths require the stock tensix_runner RMS path"
    return None


def _check_row(x, width, memory):
    err = _row_error(x, width, memory)
    if err is not None:
        raise ValueError(err)


def can_prep_one(raw) -> bool:
    import ttnn

    return _row_error(raw, 2304, ttnn.L1_MEMORY_CONFIG) is None


def prep_one(raw, eps, heads_mc):
    """Read Q[0:32], K[32:36], V[36:40] in parallel. Leave raw[40:72] for gated_join."""
    import ttnn

    _check_row(raw, 2304, ttnn.L1_MEMORY_CONFIG)
    bf, fp = ttnn.bfloat16, ttnn.float32
    outputs = tuple(ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, heads, 128]), bf, ttnn.TILE_LAYOUT, raw.device(), heads_mc,
    ) for heads in (8, 1, 1))
    all_cores, qk = _grid(3), _grid(2)
    cbs = [
        _cb(all_cores, 0, bf, 2048, 4),  # gathered input, or V for the writer
        _cb(qk, 1, bf, 2048, 1),         # reduce scaler
        _cb(qk, 2, bf, 2048, 1),         # epsilon column
        _cb(qk, 3, fp, 4096, 4),         # squares
        _cb(qk, 4, fp, 4096, 1),         # mean
        _cb(qk, 5, fp, 4096, 1),         # inverse
        _cb(qk, 16, bf, 2048, 4),
    ]
    # Each output has the same physical shard, four pages on the head grid.
    kernels = [
        _kernel("prep_reader", all_cores, ttnn.ReaderConfigDescriptor(), [_bits(eps)], raw,
                [[raw.buffer_address(), i] for i in range(3)]),
        _kernel("prep_writer", all_cores, ttnn.WriterConfigDescriptor(), (), outputs[0],
                [[t.buffer_address(), i] for i, t in enumerate(outputs)]),
        _kernel("prep_compute", qk, _compute(), [_bits(1.0 / 128)]),
    ]
    ttnn.generic_op([raw, *outputs], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    path_in_use("STRATA_GLIM_PREP_ONE")
    return outputs


def embedding_rms(x, eps, *, strict: bool = True):
    """Fuse the whole-width FP32 reduction in tensix_runner.ops._fp32_norm_chunk."""
    import ttnn
    from tensix_runner import ops

    err = _row_error(x, 6656, ttnn.DRAM_MEMORY_CONFIG)
    if err is None and tuple(x.shape) != (1, 1, 1, 6656):
        err = "STRATA_GLIM_EMB_RMS expects one live row"
    if err is not None:
        if strict:
            raise ValueError(err)
        return ops.rms_norm(x, None, eps)
    # ops.rms_norm chooses its algorithm from the decode L1 reservation.
    # A native call is already one program. A sliced reduction would have
    # a different tree of partial sums and must never use this kernel.
    l1 = ops.program_l1(x.device())
    required = ops._norm_bytes(6656, False)
    if required <= l1.physical and required < l1.streaming_limit:
        return ops.rms_norm(x, None, eps)
    if (l1.arch != "blackhole" or not hasattr(ops, "_fp32_norm_chunk")
            or ops._block_columns(x, False, l1) < 128):
        if strict:
            raise ValueError("STRATA_GLIM_EMB_RMS requires the whole-width FP32 Blackhole reduction")
        return ops.rms_norm(x, None, eps)

    bf, fp = ttnn.bfloat16, ttnn.float32
    grid = _grid(1)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 6656]), bf, ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG,
    )
    cbs = [
        _cb(grid, 0, bf, 2048, 8),   # two groups of four tiles for the ordered sum
        _cb(grid, 1, bf, 2048, 2),   # 16 live rows per tile for scaling
        _cb(grid, 2, fp, 4096, 1),   # inverse from compute to writer
        _cb(grid, 3, fp, 4096, 1),   # broadcast inverse back to compute
        _cb(grid, 16, bf, 2048, 2),
    ]
    config = _compute()
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[3] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    kernels = [
        _kernel("emb_reader", grid, ttnn.ReaderConfigDescriptor(), (), x, [[x.buffer_address()]]),
        _kernel("emb_writer", grid, ttnn.WriterConfigDescriptor(), (), y, [[y.buffer_address()]]),
        _kernel("emb_compute", grid, config, [_bits(6656.0), _bits(eps)]),
    ]
    ttnn.generic_op([x, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    path_in_use("STRATA_GLIM_EMB_RMS")
    return y
