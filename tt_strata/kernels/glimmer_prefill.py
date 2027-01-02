# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""All-expert, unit-weight Glimmer pieces. No routing inference from device tensors."""

import os

from tt_strata.format.tensix_format import CODEC_S3K
from ._source import path_in_use


def eligible(pack, rows, grid):
    # local_ids is only uploaded after glimmer_codes._local_ids validates the
    # ownership of every bank of both projections on all four ranks.
    return (
        (rows in (32, 128, 512) or (pack.get("calibrated_glimmer") and 0 < rows <= 512 and rows % 32 == 0))
        and grid.x * grid.y >= 104
        and pack.get("local_ids") is not None
        and pack.get("local_experts") is not None
        and pack.get("sharding", "ep") == "ep"
        and not pack.get("mckp_decode_only")
        and not pack.get("is_bfp4_only")
        and pack.get("inv_sxd_unit")
        and pack.get("act_mode") == "swiglu"
        and (pack.get("calibrated_glimmer") or pack.get("routed_codecs") == {CODEC_S3K})
        and pack.get("gt", 2) == 2
        and pack.get("group_size", 64) == 64
        and (pack["H"], pack["I"], pack["E"], pack["E_loc"], pack["chips"]) == (6656, 1280, 16, 4, 4)
        and (pack["banks"], pack["gu_ps"], pack["dn_cpb"]) == (8, 2, 10)
        and pack["bank_cols"] == [(26 * i, 26) for i in range(8)]
        and os.environ.get("STRATA_MATMUL_SCATTER") != "1"
        and os.environ.get("STRATA_GLIM_PREFILL", "1") == "1"
        and (not pack.get("calibrated_glimmer") or all(
            os.environ.get("STRATA_GLIM_PREFILL_" + part, "1") == "1" for part in ("GU", "DN")))
    )


def ordered_sum(y, rows):
    """Reduce contiguous local expert blocks in bh_moe_bucket emission order."""
    import ttnn

    acc = None
    for start in range(0, 4 * rows, rows):
        block = ttnn.slice(y, [0, 0, start, 0], [1, 1, start + rows, 6656])
        term = ttnn.typecast(block, ttnn.float32)
        ttnn.deallocate(block)
        if acc is None:
            # Include scatter's initial positive zero (all four inputs may be -0).
            acc = ttnn.add(term, 0.0)
        else:
            result = ttnn.add(acc, term)
            ttnn.deallocate(acc)
            acc = result
        ttnn.deallocate(term)
    out = ttnn.typecast(acc, ttnn.bfloat16)
    ttnn.deallocate(acc)
    return out


def _descriptors(experts, rows):
    """Specialize bh_moe_bucket's two counting passes for full unit routes."""
    import torch

    count = 4 * (rows // 32)
    header = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
    header[..., :3] = torch.tensor([count, rows, count])
    desc = torch.zeros(4, 4, rows // 32, 64, dtype=torch.int32)
    desc[..., 0] = torch.tensor(experts).unsqueeze(-1)
    desc[..., 1] = 32
    desc[..., 32:] = torch.arange(rows).view(-1, 32)
    return header.to(torch.uint32), desc.view(4, 1, count, 64).to(torch.uint16)


def _buckets(device, experts, rows):
    import ttnn

    header, desc = _descriptors(experts, rows)
    config = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return (
        ttnn.from_torch(header, dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(device), **config),
        ttnn.from_torch(desc, dtype=ttnn.uint16, mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0), **config),
    )


def forward(x, pack, buckets, h128):
    import ttnn
    from . import strata_moe as sm, strata_moe_prefill as batch

    path_in_use("STRATA_GLIM_PREFILL")
    actual = int(x.shape[-2])
    calibrated = pack.get("calibrated_glimmer", False)
    rows = next(n for n in (32, 64, 128, 256, 512) if n >= actual) if calibrated else actual
    src = ttnn.pad(x, [(0, 0), (0, 0), (0, rows - actual), (0, 0)], 0.0) if rows != actual else x
    count = 4 * (rows // 32)
    reuse = calibrated or (rows == 512 and pack.get("native_gu") is not None
             and os.environ.get("STRATA_GLIM_PREFILL_GU", "1") == "1")
    fuse = calibrated or (rows == 512 and pack.get("native_dn") is not None
            and os.environ.get("STRATA_GLIM_PREFILL_DN", "1") == "1")
    if not (reuse and fuse):
        if rows not in buckets:
            buckets[rows] = _buckets(x.device(), pack["local_experts"], rows)
        hdr, desc = buckets[rows]
    from .glimmer_projection import project

    tune_fwht = os.environ.get("STRATA_GLIM_PREFILL_FWHT", "1") == "1"
    xrot = batch._fwht128_batched_tile(
        src, h128, rows_pad=rows, dim=6656, tile_view=True, tiled_output=reuse,
        tile_groups=1 if reuse and tune_fwht else None, l1_output=reuse and tune_fwht,
    )
    if src is not x:
        ttnn.deallocate(src)
    if reuse:
        h = project(xrot, pack, down=False)
    else:
        h = batch._gate_up_mckp_batch(xrot, pack, hdr, desc, max_buckets=count, exp_cpb=6)
    ttnn.deallocate(xrot)
    hrot = batch._fwht128_batched_tile(
        h, h128, rows_pad=4 * rows, dim=1280, tile_view=True, tiled_output=True, deallocate_input=True,
        tile_groups=20 if fuse and tune_fwht else None,
    )
    if fuse:
        local = project(hrot, pack, down=True)
    else:
        prompt = dict(pack, dn_cpb=13, core_slices=sm._dn_core_slices(pack["bank_cols"], 13))
        y = batch._down_mckp_batch(hrot, prompt, hdr, desc, max_buckets=count)
        local = ordered_sum(y, rows)
        ttnn.deallocate(y)
    ttnn.deallocate(hrot)
    result = reduce_prompt(local, 4)
    if rows != actual:
        short = ttnn.slice(result, [0, 0, 0, 0], [1, 1, actual, 6656])
        ttnn.deallocate(result)
        return short
    return result


_REDUCTIONS = {}


def _reduce_gathered(x):
    """Add the four gathered BF16 rank slices without materializing DRAM partials."""
    import ttnn
    from . import strata_moe as sm
    from ._source import load_cpp
    from .strata_moe_prefill import _accessor_args, _cb

    dev = x.device()
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 512, 6656]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
    )
    ra, wa = _accessor_args(x), _accessor_args(y)
    key = id(dev), ra, wa
    if key not in _REDUCTIONS:
        workers = [c for c, _, _ in sm._place_cores(dev, 8, 13)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])

        def kernel(role, args, config):
            return ttnn.KernelDescriptor(
                kernel_source=load_cpp("glimmer_reduce.cpp", "GLIMMER_" + role),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores, compile_time_args=list(args), runtime_args=ttnn.RuntimeArgs(), config=config,
            )

        program = ttnn.ProgramDescriptor(
            kernels=[
                kernel("READER", ra, ttnn.ReaderConfigDescriptor()),
                kernel("WRITER", wa, ttnn.WriterConfigDescriptor()),
                kernel("COMPUTE", [], ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                )),
            ],
            semaphores=[], cbs=[_cb(cores, cb, ttnn.bfloat16, 2048, n) for cb, n in ((0, 64), (1, 16), (16, 16))],
        )
        _REDUCTIONS[key] = program, workers
    program, workers = _REDUCTIONS[key]
    rd, wr = program.kernels[0].runtime_args, program.kernels[1].runtime_args
    src, dst = x.buffer_address(), y.buffer_address()
    for i, c in enumerate(workers):
        rd[c.x][c.y] = [src, i * 32]
        wr[c.x][c.y] = [dst, i * 32]
    ttnn.generic_op([x, y], program)
    return y


def reduce_prompt(x, chips):
    import ttnn
    from . import strata_moe as sm

    if (chips != 4 or tuple(x.shape) != (1, 1, 512, 6656)
            or os.environ.get("STRATA_GLIM_PREFILL", "1") != "1"
            or os.environ.get("STRATA_GLIM_PREFILL_REDUCE", "1") != "1"
            or os.environ.get("STRATA_NATIVE_ALL_REDUCE") == "1"
            or os.environ.get("STRATA_CCL_MODE", "").strip().lower() in ("native", "native_ring")
            or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT):
        return sm.reduce_sum_mesh(x, chips)
    grid = x.device().compute_with_storage_grid_size()
    if grid.x * grid.y < 104:
        return sm.reduce_sum_mesh(x, chips)
    from . import ccl

    path_in_use("STRATA_GLIM_PREFILL_REDUCE")
    all_ranks = ccl.all_gather(x, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(x)
    out = _reduce_gathered(all_ranks)
    ttnn.deallocate(all_ranks)
    return out
