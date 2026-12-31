# SPDX-License-Identifier: Apache-2.0
"""Shared Blackhole projections, sink attention and learned MoE for V4 decode."""
from __future__ import annotations

import os
from types import SimpleNamespace

from .compressed_decode import write_row


def apply_trailing_rope(x, cos_d, sin_d, j64, *, inverse: bool = False):
    """Interleaved RoPE on the last 64 columns of a KV, query or indexer tensor."""
    import ttnn

    sh = list(x.shape)
    d = sh[-1]
    r = int(cos_d.shape[-1])
    x_pass = ttnn.slice(x, [0, 0, 0, 0], [sh[0], sh[1], sh[2], d - r])
    x_rot = ttnn.slice(x, [0, 0, 0, d - r], [sh[0], sh[1], sh[2], d])
    xr_j = ttnn.matmul(x_rot, j64)
    p1 = ttnn.multiply(x_rot, cos_d)
    ttnn.deallocate(x_rot)
    p2 = ttnn.multiply(xr_j, sin_d)
    ttnn.deallocate(xr_j)
    xr_out = ttnn.subtract(p1, p2) if inverse else ttnn.add(p1, p2)
    ttnn.deallocate(p1)
    ttnn.deallocate(p2)
    out = ttnn.concat([x_pass, xr_out], dim=3)
    ttnn.deallocate(x_pass)
    ttnn.deallocate(xr_out)
    return out


def load_attention_weights(attn, store, lid, *, fast_dense, decode_only=False):
    """The caller owns KV pages and RoPE. Only the dense layouts vary."""
    from tensix_runner import ops
    from . import bh_tp4_ops as tp4

    dev, chips, attn_fmt = attn.dev, attn.chips, attn.fmt
    w = SimpleNamespace() if decode_only else attn
    w.w_qa = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.wq_a.weight"), attn_fmt, chips, force_fl=fast_dense)
    if not decode_only:
        w.q_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.q_norm.weight"), offset=0.0)
    w.w_qb = tp4.sharded_col_matrix(dev, store.get_layer(lid, "attn.wq_b.weight"), attn_fmt, chips, force_fl=fast_dense)
    w.w_kv = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.wkv.weight"), attn_fmt, chips, force_fl=fast_dense)
    if not decode_only:
        w.kv_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.kv_norm.weight"), offset=0.0)

    woa = store.get_layer(lid, "attn.wo_a.weight").reshape(attn.o_groups, attn.o_rank, -1)
    w.w_oa_groups = []
    for gl in range(attn.o_groups_loc):
        ranks = [woa[r * attn.o_groups_loc + gl].contiguous() for r in range(chips)]
        w.w_oa_groups.append(tp4.sharded_col_ranks(dev, ranks, attn_fmt, chips, force_fl=fast_dense))
    w.w_ob = tp4.sharded_row_matrix(dev, store.get_layer(lid, "attn.wo_b.weight"), attn_fmt, chips, force_fl=fast_dense)
    return w


def output_groups(attn, ao_1htd, cos_q, sin_q, t_pad):
    import ttnn
    from tensix_runner import ops
    from . import bh_tp4_ops as tp4

    fid = ops.fidelity_for(attn.fmt)
    ao_unrot = apply_trailing_rope(ao_1htd, cos_q, sin_q, attn.j64, inverse=True)
    ttnn.deallocate(ao_1htd)
    # [1, 16, t_pad, 512] -> permute [1, t_pad, 16, 512] -> split into 2 groups of [1, 1, t_pad, 8*512=4096]
    ao_rm = ttnn.to_layout(ao_unrot, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(ao_unrot)
    ao_p = ttnn.permute(ao_rm, (0, 2, 1, 3))
    ttnn.deallocate(ao_rm)
    ao_flat = ttnn.reshape(ao_p, (1, 1, t_pad, attn.H_loc * attn.D))
    grp_w = (attn.H_loc // attn.o_groups_loc) * attn.D  # 4096
    oa_outs = []
    for gl in range(attn.o_groups_loc):
        g_rm = ttnn.slice(ao_flat, [0, 0, 0, gl * grp_w], [1, 1, t_pad, (gl + 1) * grp_w])
        g_tile = ttnn.to_layout(g_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(g_rm)
        oa_outs.append(tp4.local_linear(g_tile, attn.w_oa_groups[gl], fid))
        ttnn.deallocate(g_tile)
    del ao_flat
    ttnn.deallocate(ao_p)
    return oa_outs, fid


def _partial_memory(reduce, packed):
    import ttnn
    from tt_strata.kernels import strata_moe as sm

    if not reduce:
        return sm.ccl_mem_cfg()
    if packed and (os.environ.get("STRATA_CCL_L1", "").strip() or "1") == "1":
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def _reduce(y, chips, packed, retile_weight):
    """Retain DeepSeek's layout repair for fast_linear without reduce4."""
    import ttnn
    from . import bh_tp4_ops as tp4

    if packed:
        y = tp4.reduce_sum_mesh(y, chips, pack_row=True, num_links=2)
    elif chips > 1:
        y = tp4.reduce_sum_mesh(y, chips)
    mode = os.environ.get("STRATA_CCL_MODE", "").strip().lower()
    reduce4 = chips == 4 and (mode == "ag_r4" or (packed and not mode))
    if not reduce4 and retile_weight is not None and isinstance(retile_weight, tp4._FLWeight):
        mc = y.memory_config()
        row = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(y)
        y = ttnn.to_layout(row, ttnn.TILE_LAYOUT, memory_config=mc)
        ttnn.deallocate(row)
    return y


def project_output(w, chips, oa_outs, fid, t_pad, *, reduce, packed, retile=True, pack_output=False):
    import ttnn
    from tensix_runner import ops
    from . import bh_tp4_ops as tp4

    oa_cat = ttnn.concat(oa_outs, dim=3)
    for t in oa_outs:
        ttnn.deallocate(t)
    if pack_output and not reduce:
        y = tp4.local_linear_packed(oa_cat, w.w_ob, fid)
        ttnn.deallocate(oa_cat)
        return y
    if reduce and not packed:
        y = tp4.local_linear(oa_cat, w.w_ob, fid)
    else:
        y = tp4.local_linear(oa_cat, w.w_ob, fid, mc=_partial_memory(reduce, packed))
    ttnn.deallocate(oa_cat)
    if reduce:
        y = _reduce(y, chips, packed, w.w_ob if retile and t_pad == 1 else None)
    return ops.rows(y, t_pad)


def fused_attention(attn, w, qb_flat, kv, decode, fid, comp_pages, comp_mask, c_pad, *, reduce, packed,
                    live_rate=0, single_head_io=False, split_rate=None, pack_output=False):
    """Consume Q and KV after the model-specific norms. The reader substitutes this token before the cache write."""
    import ttnn
    from tt_strata.kernels.bh_ds_fused_attn import ds_fused_decode_attn
    from . import bh_tp4_ops as tp4

    out_groups, kv_rot = ds_fused_decode_attn(
        qb_flat,
        kv,
        attn.cos_rm,
        attn.sin_rm,
        decode.pos,
        decode.first,
        decode.kv_row,
        attn.kv_pages,
        decode.window_mask,
        attn.sinks_dev,
        comp_pages=comp_pages,
        comp_mask=comp_mask,
        h_loc=attn.H_loc,
        o_groups_loc=attn.o_groups_loc,
        window_span=decode.span,
        c_pad=c_pad,
        scale=attn.scale,
        live_rate=live_rate,
        **({"single_head_io": True} if single_head_io else {}),
        **({"split_rate": split_rate} if split_rate is not None else {}),
    )
    ttnn.deallocate(qb_flat)
    ttnn.deallocate(kv)
    if kv_rot is not None:  # Split PV already committed the substituted page.
        write_row(attn.kv_pages, attn.kv_table, attn.cache_shard, kv_rot, decode.kv_row)
        ttnn.deallocate(kv_rot)

    oa_outs = []
    for gl in range(attn.o_groups_loc):
        oa_outs.append(tp4.local_linear(out_groups[gl], w.w_oa_groups[gl], fid))
        ttnn.deallocate(out_groups[gl])
    return project_output(w, attn.chips, oa_outs, fid, 1, reduce=reduce, packed=packed, pack_output=pack_output)


def router_weights(dev, store, lid, chips, bias):
    from tt_strata.kernels.bh_group_router import pack_dense_bias_f32
    from . import bh_tp4_ops as tp4

    weight = tp4.replicated_fl_router_matrix(dev, store.get_layer(lid, "ffn.gate.weight"), chips, fmt="bf16")
    return weight, pack_dense_bias_f32(dev, bias.reshape(-1).float(), chips)


def learned_route(moe, x_dev, weight, bias):
    import ttnn
    from . import bh_tp4_ops as tp4
    from tt_strata.kernels.bh_group_router import sigmoid_group_router_from_logits

    logits = tp4.local_linear(x_dev, weight, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
    ids_rm, w_rm = sigmoid_group_router_from_logits(
        logits,
        bias,
        E=moe.E,
        top_k=moe.k,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=moe.scale,
        score_mode="sqrt_softplus",
    )
    ttnn.deallocate(logits)
    return ids_rm, w_rm


def shared_expert(dev, store, lid, chips, limit, *, fast_dense):
    from .bh_kda_mla import BlackholeSwiGLUClamped

    return BlackholeSwiGLUClamped(
        dev,
        store.get_layer(lid, "ffn.shared_experts.w1.weight"),
        store.get_layer(lid, "ffn.shared_experts.w3.weight"),
        store.get_layer(lid, "ffn.shared_experts.w2.weight"),
        fmt="bfp8",
        swiglu_limit=limit,
        chips=chips,
        force_fl=fast_dense,
    )


def experts(moe, x_row, ids_d, w_d, shared_mlp, *, reduce, packed, spread=False, gu_exp_cpb=10, retile=True,
            expert_pair=False, expert_pack=None):
    import ttnn
    from tt_strata.kernels import strata_moe as sm

    pack = moe.P if expert_pack is None else expert_pack
    if spread:
        pack = dict(pack, gu_spread=True)
    if expert_pair:
        pack = dict(pack, i4_expert_pair=True)
    try:
        yr_loc = sm.moe_layer_ep(
            x_row, pack, ids_d, w_d, moe.k, moe.h128,
            gu_exp_cpb=gu_exp_cpb, swiglu_limit=moe.limit, act_mode="swiglu", reduce=False, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    finally:
        ttnn.deallocate(ids_d)
        ttnn.deallocate(w_d)
    ys_loc = shared_mlp.forward_partial(x_row, rows=1, out_mc=ttnn.L1_MEMORY_CONFIG)
    y = ttnn.add(yr_loc, ys_loc, memory_config=_partial_memory(reduce, packed))
    ttnn.deallocate(yr_loc)
    ttnn.deallocate(ys_loc)
    if not reduce:
        return y
    down = shared_mlp.impl.w_down if retile and shared_mlp.megatron else None
    return _reduce(y, moe.chips, packed, down)
