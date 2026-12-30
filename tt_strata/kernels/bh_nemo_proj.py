# SPDX-License-Identifier: Apache-2.0
"""Shared descriptors for Flash 176-tile decode projections."""
from ._source import load_cpp


def _tiled(t, shape, dtype, page):
    import ttnn

    return (isinstance(t, ttnn.Tensor) and not t.is_sharded() and t.dtype == dtype
            and t.layout == ttnn.TILE_LAYOUT and tuple(t.shape) == shape
            and t.buffer_page_size() == page)


def _access(*tensors):
    import ttnn

    return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _kernel(cores, source, rt, ct, config, *, role=None, defines=""):
    import ttnn

    return ttnn.KernelDescriptor(kernel_source=defines + load_cpp(source, role),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=cores,
        runtime_args=rt, compile_time_args=ct, config=config)


def _schedule(x, w, fid, mc):
    import ttnn
    from tensix_runner import ops

    # Same K boundaries as local_linear. The interleaved 1D auto path
    # in the pinned TT-NN uses two tiles for even K.
    p = ops.decode_program(x, w, mc)
    width = 2 if p is None else getattr(p, "in0_block_w", None)
    if not isinstance(width, int) or width < 1 or 16 % width:
        return None
    ck = ops.compute_config(fid, matmul=True, device=x.device())
    if not hasattr(ck, "packer_l1_acc"):
        return None
    fp = bool(ck.fp32_dest_acc_en)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ck.math_fidelity, math_approx_mode=ck.math_approx_mode,
        fp32_dest_acc_en=fp, dst_full_sync_en=bool(getattr(ck, "dst_full_sync_en", False)))
    if fp:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return cfg, [width, int(ck.packer_l1_acc)], fp
