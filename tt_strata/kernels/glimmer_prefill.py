# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""All-expert, unit-weight Glimmer pieces. No routing inference from device tensors."""

import os

from tt_strata.format.tensix_format import CODEC_S3K
from ._source import path_in_use


def eligible(pack, rows, grid):
    # local_ids is only uploaded after glimmer_codes._local_ids validates the
    # ownership of every bank of both projections on all four ranks.
    return (
        rows in (32, 128, 512)
        and grid.x * grid.y >= 104
        and pack.get("local_ids") is not None
        and pack.get("sharding", "ep") == "ep"
        and not pack.get("mckp_decode_only")
        and not pack.get("is_bfp4_only")
        and pack.get("inv_sxd_unit")
        and pack.get("act_mode") == "swiglu"
        and pack.get("routed_codecs") == {CODEC_S3K}
        and pack.get("gt", 2) == 2
        and pack.get("group_size", 64) == 64
        and (pack["H"], pack["I"], pack["E"], pack["E_loc"], pack["chips"]) == (6656, 1280, 16, 4, 4)
        and (pack["banks"], pack["gu_ps"], pack["dn_cpb"]) == (8, 2, 10)
        and pack["bank_cols"] == [(26 * i, 26) for i in range(8)]
        and os.environ.get("STRATA_MATMUL_SCATTER") != "1"
        and os.environ.get("STRATA_GLIM_PREFILL", "1") == "1"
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


def forward(x, pack, ids, weights, h128):
    from . import strata_moe as sm, strata_moe_prefill as batch

    path_in_use("STRATA_GLIM_PREFILL")
    # S3_K has whole banks. Reslice a prefill-only view, leaving decode alone.
    prompt = dict(pack, dn_cpb=13, core_slices=sm._dn_core_slices(pack["bank_cols"], 13))
    return batch.moe_prefill_mckp_ep(
        x, prompt, ids, weights, T=int(x.shape[-2]), k=16, h128=h128, gu_exp_cpb=6, local_sum=ordered_sum,
    )
