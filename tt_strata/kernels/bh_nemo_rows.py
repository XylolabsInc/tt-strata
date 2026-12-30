# SPDX-License-Identifier: Apache-2.0
"""Independent FP32 gate and row conversion workers for Flash."""
from ._source import path_in_use
from .bh_fast_aux import _bits, _cb, _grid_coords
from .bh_nemo_proj import _access, _kernel, _tiled

PREP = "STRATA_NEMO_GDP_PREP"


def _workers(coords, src, dst, jobs, mode, *, bias=None, neg=None, lower=None):
    import ttnn

    # One contiguous range per worker. Only the decay worker has extra operands.
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    fp_in = mode in ("DECAY", "BETA")
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    bias, neg = (src, src) if bias is None else (bias, neg)
    for c, (start, out, n) in zip(coords, jobs, strict=True):
        rd[c.x][c.y] = [src.buffer_address(), start, n, bias.buffer_address(), neg.buffer_address()]
        wr[c.x][c.y] = [dst.buffer_address(), out, n]
        cp[c.x][c.y] = [n]
    nmax = max(j[-1] for j in jobs)
    cbs = [_cb(cores, i, t.dtype, t.buffer_page_size(), count)
           for i, t, count in ((0, src, 3 if mode == "DECAY" else nmax), (16, dst, nmax))]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
    if fp_in:
        cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] + [ttnn.UnpackToDestMode.Default]*63
    kernels = [
        _kernel(cores, "bh_nemo_rows_reader.cpp", rd,
                [src.buffer_page_size(), int(mode == "DECAY"), *_access(src, bias, neg)],
                ttnn.ReaderConfigDescriptor()),
        _kernel(cores, "bh_nemo_rows_writer.cpp", wr, [dst.buffer_page_size(), *_access(dst)],
                ttnn.WriterConfigDescriptor()),
        _kernel(cores, "bh_nemo_rows_compute.cpp", cp, [int(lower is not None), _bits(lower or 0.)],
                cfg, role="NEMO_" + mode),
    ]
    return kernels, cbs


def prepare(qkv, decay, beta, bias, neg, lower):
    """Cast the 160 Q/K and 60 V tiles while computing the two GDP gates."""
    import ttnn
    dev = qkv.device()
    if (not _tiled(qkv, (1, 1, 1, 7040), ttnn.bfloat16, 2048)
            or not all(_tiled(x, (1, 1, 1, 32), ttnn.float32, 4096) for x in (decay, beta, bias, neg))):
        return None

    def alloc(shape):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32,
                                             ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    qk, v = alloc([1, 40, 1, 128]), alloc([10, 3, 1, 64])
    g, b = alloc([1, 1, 1, 32]), alloc([1, 1, 1, 32])
    coords = _grid_coords(dev, 57)
    groups = [
        _workers(coords[:40], qkv, qk, [(4*i, 4*i, 4) for i in range(40)], "CAST"),
        _workers(coords[40:55], qkv, v, [(160+4*i, 4*i, 4) for i in range(15)], "CAST"),
        _workers(coords[55:56], decay, g, [(0, 0, 1)], "DECAY", bias=bias, neg=neg, lower=lower),
        _workers(coords[56:], beta, b, [(0, 0, 1)], "BETA"),
    ]
    prog = ttnn.ProgramDescriptor(kernels=[k for ks, _ in groups for k in ks],
        cbs=[c for _, cs in groups for c in cs], semaphores=[])
    ttnn.generic_op([qkv, decay, beta, bias, neg, qk, v, g, b], prog)
    path_in_use(PREP)
    return qk, v, g, b
