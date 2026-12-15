# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Batched mixed-codec prefill with 1280/1536/2048-wide expert down projections.

The down launcher and kernel extend tt-strata's batched down path. Gate/up,
bucketing, FWHT and scatter use the original implementations and bank images.
"""

from pathlib import Path

PROGRAMS = {}
SOURCES = {}


def source(role):
    from tt_strata.kernels import strata_moe as sm

    if role not in SOURCES:
        raw = (Path(__file__).parent / "kernels/mixed_down.cpp").read_text()
        raw = raw.replace(
            '#include "mixed_layout.h"',
            (Path(__file__).parent / "kernels/mixed_layout.h").read_text(),
        )
        raw = raw.replace(
            '#include "strata_compat.h"', (sm.KERNELS / "strata_compat.h").read_text()
        )
        SOURCES[role] = f"#define {role} 1\n" + raw
    return SOURCES[role]


def down_batch(h_rot_bkt, p, hdr, desc, *, max_buckets):
    import ttnn
    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels import strata_moe_prefill as sp

    dev = h_rot_bkt.device()
    h, i, banks, cpb = (int(p[key]) for key in ("H", "I", "banks", "dn_cpb"))
    it, ht = i // 32, h // 32
    if it not in (40, 48, 64):
        raise ValueError(f"Batched mixed down supports IT=40/48/64, got {it}")
    slices, bank_cols = p["core_slices"], p["bank_cols"]
    max_nc = max(s[2] for s in slices)
    if max_nc > 4:
        raise ValueError("Batched mixed down needs at most four output tiles per core")
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, max_buckets * 32, h]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        dev,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    work = sm._place_cores(dev, banks, cpb)
    key = (id(dev), h, i, banks, cpb, max_buckets)
    program = PROGRAMS.get(key)
    if program is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        specs = [
            (0, ttnn.bfloat16, 2048, it),
            (4, ttnn.uint32, 4096, 6),
            (5, ttnn.bfloat8_b, 1088, 16),
            (6, ttnn.bfloat16, 2048, max_nc),
            (7, ttnn.bfloat16, 2048, 16),
            (8, ttnn.float32, 4096, max_nc),
            (10, ttnn.bfloat16, 2048, 4),
            (11, ttnn.uint32, 4096, 1),
            (12, ttnn.uint32, 4096, 1),
            (16, ttnn.bfloat16, 2048, max(2 * max_nc, 4)),
        ]
        cbs = [sp._cb(cores, *spec) for spec in specs]
        ct_r, ct_w = [it, max_nc, banks], [ht]
        for t in (h_rot_bkt, p["dn_meta"], hdr, desc):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        for t in (y, hdr):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=sm._moe_fidelity(),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        kernels = []
        for role, ct, rt, conf in (
            ("STRATA_BMDN_READER", ct_r, rd, ttnn.ReaderConfigDescriptor()),
            ("STRATA_BMDN_WRITER", ct_w, wr, ttnn.WriterConfigDescriptor()),
            ("STRATA_BMDN_COMPUTE", [it, max_nc], ttnn.RuntimeArgs(), cfg),
        ):
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=source(role),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=rt,
                    config=conf,
                )
            )
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        PROGRAMS[key] = program
    rd, wr = program.kernels[0].runtime_args, program.kernels[1].runtime_args
    for (core, bank, _), (sb, col, count, global_col) in zip(work, slices):
        if sb != bank:
            raise ValueError("DRAM worker/core ordering mismatch")
        rd[core.x][core.y] = [
            h_rot_bkt.buffer_address(),
            p["dn"].buffer_address(),
            p["dn_meta"].buffer_address(),
            hdr.buffer_address(),
            desc.buffer_address(),
            bank,
            col,
            count,
            bank_cols[bank][1],
            bank & 3,
        ]
        wr[core.x][core.y] = [
            y.buffer_address(),
            hdr.buffer_address(),
            global_col,
            count,
        ]
    ttnn.generic_op([h_rot_bkt, p["dn"], p["dn_meta"], hdr, desc, y], program)
    return y


def moe_prefill_mixed(
    x, p, ids, weights, *, T, k, h128, gu_exp_cpb=3, swiglu_limit=None, reduce=False
):
    import ttnn
    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels import strata_moe_prefill as sp

    max_buckets = min(768, -(-(int(p["E_loc"]) + T * k // 32 + 8) // 16) * 16)
    padded = int(x.shape[-2])
    hdr, desc, bucket_weights = sp.bucket_local_experts(
        ids, weights, p, T=T, k=k, max_buckets=max_buckets
    )
    rot = sp._fwht128_batched_tile(x, h128, rows_pad=padded, dim=int(p["H"]))
    hidden = sp._gate_up_mckp_batch(
        rot,
        p,
        hdr,
        desc,
        max_buckets=max_buckets,
        exp_cpb=gu_exp_cpb,
        swiglu_limit=swiglu_limit,
    )
    ttnn.deallocate(rot)
    hidden_rot = sp._fwht128_batched_tile(
        hidden, h128, rows_pad=max_buckets * 32, dim=int(p["I"])
    )
    ttnn.deallocate(hidden)
    hidden_tile = ttnn.to_layout(hidden_rot, ttnn.TILE_LAYOUT)
    ttnn.deallocate(hidden_rot)
    bucket_y = down_batch(hidden_tile, p, hdr, desc, max_buckets=max_buckets)
    ttnn.deallocate(hidden_tile)
    out = sp._scatter_add_buckets(
        bucket_y,
        hdr,
        desc,
        bucket_weights,
        T=T,
        t_pad=padded,
        H=int(p["H"]),
        max_buckets=max_buckets,
    )
    for tensor in (bucket_y, hdr, desc, bucket_weights):
        ttnn.deallocate(tensor)
    return sm.reduce_sum_mesh(out, 4) if reduce else out
