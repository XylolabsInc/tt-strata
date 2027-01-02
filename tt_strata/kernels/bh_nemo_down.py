# SPDX-License-Identifier: Apache-2.0
"""Two workers per TP4_I column, with the original ten packer accumulations."""
from ._source import load_cpp, path_in_use

SWITCH = "STRATA_NEMO_DN_PAIR"
UNPACK = "STRATA_NEMO_DN_UNPACK"
PREFETCH = "STRATA_NEMO_DN_PREFETCH"


def eligible(p, k, ids32):
    # Writer expects five valid slots. EP can contain skipped experts.
    return (not ids32 and k == 10 and p.get("sharding") == "tp4_i"
            and p.get("act_mode") == "clamped_relu2"
            and tuple(p.get(key) for key in ("chips", "H", "I", "E", "gt", "banks", "dn_cpb"))
            == (4, 1536, 1792, 512, 2, 8, 6)
            and bool(p.get("routed_codecs")) and set(p["routed_codecs"]) <= {2, 3}
            and list(p["bank_cols"]) == [(i*6, 6) for i in range(8)])


def assignment(bank, worker):
    col, half = divmod(worker, 2)
    return col, bank*6 + col, half


def _reduce(d, scales, y, program):
    import ttnn
    ttnn.generic_op([d, scales, y], program)


def down(h, p, ids, y, *, fast_unpack, prefetch):
    import os
    import ttnn
    from . import mckp_dispatch, strata_moe as sm
    wu_bfp4 = os.environ.get("STRATA_WU_BFP4") == "1"
    s3k_v3 = os.environ.get("STRATA_S3K_V3") == "1"
    dst_fuse_q = os.environ.get("STRATA_DST_FUSE_Q") == "1"
    code_trid = os.environ.get("STRATA_CODE_TRID") == "1"
    c64 = wu_bfp4 and dst_fuse_q and os.environ.get("STRATA_COALESCE_64") == "1"

    dev = h.device()
    def stage(dtype):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([480, 32, 32]), dtype,
            ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

    def access(*tensors):
        return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def program(reduce):
        work = sm._place_cores(dev, 8, 6 if reduce else 12)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        def kernel(src, rt, ct, cfg):
            return ttnn.KernelDescriptor(kernel_source=src,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=cores,
                compile_time_args=ct, runtime_args=rt, config=cfg)

        bf, fp = ttnn.bfloat16, ttnn.float32
        # Match strata_moe_dn.cpp. Both kernels use the same startup formats.
        n = 10 if reduce else 1
        specs = {0: (bf, 2048, 1), 2: (ttnn.bfloat4_b, 576, 8),
                 6: (bf, 2048, n), 7: (fp, 4096, n), 8: (fp, 4096, 1),
                 9: (bf, 2048, 1), 12: (fp, 4096, 1), 16: (bf, 2048, 1)}
        addrs = [d.buffer_address(), scales.buffer_address()]
        if reduce:
            defines = ("STRATA_DN_REDUCE 1",)
            reader, writer = load_cpp("bh_dn_reduce_reader.cpp"), load_cpp("bh_dn_reduce_writer.cpp")
            ct_r, ct_w = access(d, scales), access(y)
            for c, bank, col in work:
                index = bank*6 + col
                rd[c.x][c.y] = [*addrs, index]
                wr[c.x][c.y] = [y.buffer_address(), index]
                cp[c.x][c.y] = [col]
        else:
            depth = 2 if prefetch else 1
            use_coalesce = fast_unpack and (wu_bfp4 or dst_fuse_q)
            wu_pages = (64 if c64 else 32) if use_coalesce else 16
            wu_spec = (ttnn.bfloat4_b, sm.BFP4_TB, wu_pages) if wu_bfp4 else (ttnn.bfloat8_b, sm.BFP8_TB, wu_pages)
            code_pages = 12 if code_trid else 6 * depth
            specs.update({1: (bf, 2048, 56*depth), 3: (ttnn.bfloat4_b, 320, 8),
                          4: (ttnn.uint32, 4096, code_pages), 5: wu_spec,
                          6: (bf, 2048, depth),
                          10: (bf, 2048, 1), 11: (bf, 2048, 22)})
            defines = ("STRATA_DN_STAGE 1", *sm._DN_READ_BACKS)
            if prefetch:
                defines += ("STRATA_DN_PREFETCH 1",)
            if dst_fuse_q:
                defines += ("STRATA_DST_FUSE_Q 1",)
            if c64:
                defines += ("STRATA_COALESCE_64 1",)
            r_defs = defines + (("STRATA_CODE_TRID 1",) if code_trid else ())
            c_defs = defines + (("STRATA_S3K_V3 1",) if s3k_v3 else ())
            reader = sm._prepend_defines(sm._source("strata_moe_dn.cpp", "STRATA_DN_READER"), r_defs)
            writer = load_cpp("bh_dn_stage_writer.cpp")
            ct_r = [10, 56, 4, 1, 8, 0, 8, depth, 4096, 2, *access(h, ids, p["dn_meta"])]
            ct_w = access(d, scales)
            src = [x.buffer_address() for x in (h, p["dn"], p["dn_meta"], ids)]
            for c, bank, j in work:
                col, index, half = assignment(bank, j)
                rd[c.x][c.y] = [*src, bank, col, 1, 6, bank & 3, half]
                wr[c.x][c.y] = [*addrs, index + half*240]
                cp[c.x][c.y] = [col]
        compute = sm._prepend_defines(sm._source("strata_moe_dn.cpp", "STRATA_DN_COMPUTE"), defines if reduce else c_defs)
        mode = (mckp_dispatch.FAST_PAIRED if (wu_bfp4 or dst_fuse_q) else mckp_dispatch.FAST_UNPACK) if fast_unpack and not reduce else mckp_dispatch.STOCK
        compute = mckp_dispatch.compute_source(compute, mode)
        ct_c = mckp_dispatch.compute_args([10, 56, 4], mode)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=sm._moe_fidelity(),
            math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
        return ttnn.ProgramDescriptor(kernels=[
            kernel(reader, rd, ct_r, ttnn.ReaderConfigDescriptor()),
            kernel(writer, wr, ct_w, ttnn.WriterConfigDescriptor()),
            kernel(compute, cp, ct_c, cfg),
        ], semaphores=[], cbs=[sm._cb(cores, i, *spec) for i, spec in specs.items()])

    d, scales = stage(ttnn.float32), stage(ttnn.bfloat16)
    try:
        ttnn.generic_op([h, p["dn"], p["dn_meta"], ids, d, scales], program(False))
        _reduce(d, scales, y, program(True))
    finally:
        ttnn.deallocate(d)
        ttnn.deallocate(scales)
    path_in_use(SWITCH)
    if fast_unpack:
        path_in_use(UNPACK)
    if prefetch:
        path_in_use(PREFETCH)
    return y
