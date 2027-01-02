#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""shared Blackhole TT-NN + exact PyTorch reference building blocks for
100B-320B Strata MoE models:
  - Target #2: inclusionAI/Ling-3.2-air (bailing_moe_v3_vl: KDA + Absorbed MLA + Group Sigmoid Router)
  - Target #3: zai-org/GLM-5.3-Flash    (glm5_next:         KDA + Absorbed NoPE MLA + Sinkhorn mHC + Sigmoid Router)

Every Blackhole module is designed for BOTH:
  - 2-chip MeshShape(1, 2) (TP2+EP2 across a P300c board), AND
  - 1-chip p150 (PP4 fallback),
with 100% in-place state updates (conv rings, KDA recurrent state, compressed MLA KV cache)
so TT-NN trace capture works cleanly on decode!
"""

from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

from ..kernels._source import path_in_use

TILE = 32


# ================================================================================================
# 1. Exact FP32 PyTorch Reference Primitives (used for Mac CPU unit tests & full-model parity!)
# ================================================================================================

def rms_norm_ref(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return y * w.float() if w is not None else y


def l2_norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def swiglu_clamped_ref(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    swiglu_limit: float | None = None,
    *,
    clamp_after_silu: bool = False,
) -> torch.Tensor:
    g = F.linear(x.float(), w_gate.float())
    u = F.linear(x.float(), w_up.float())
    if swiglu_limit is not None and swiglu_limit > 0:
        if not clamp_after_silu:
            g = g.clamp(max=swiglu_limit)
        u = u.clamp(-swiglu_limit, swiglu_limit)
    g = F.silu(g)
    if clamp_after_silu and swiglu_limit is not None and swiglu_limit > 0:
        g = g.clamp(max=swiglu_limit)
    return F.linear(g * u, w_down.float())


def sigmoid_group_router_ref(
    x_sxh: torch.Tensor,
    w_gate: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int = 8,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 2.5,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for BailingMoeV3Gate and Glm5NextTextTopkRouter."""
    S = x_sxh.shape[0]
    E = w_gate.shape[0]
    logits = F.linear(x_sxh.float(), w_gate.float())  # [S, E]
    scores = torch.sigmoid(logits)
    choice = scores + bias.float().unsqueeze(0)
    if n_group > 1 and topk_group < n_group:
        g_sz = E // n_group
        g_scores = choice.reshape(S, n_group, g_sz).topk(2, dim=-1).values.sum(dim=-1)  # [S, G]
        g_idx = torch.topk(g_scores, k=topk_group, dim=-1, sorted=False).indices
        g_mask = torch.zeros_like(g_scores)
        g_mask.scatter_(1, g_idx, 1.0)
        mask = g_mask.unsqueeze(-1).expand(S, n_group, g_sz).reshape(S, E).bool()
        choice = choice.masked_fill(~mask, float("-inf"))
    top_ids = torch.topk(choice, k=top_k, dim=-1, sorted=True).indices  # [S, k]
    top_w = scores.gather(1, top_ids)
    if norm_topk_prob and top_k > 1:
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
    top_w = top_w * routed_scaling_factor
    return top_ids, top_w


def sinkhorn_mhc_ref(
    streams: torch.Tensor,  # [S, hc, H]
    fn: torch.Tensor,       # [(2+hc)*hc, hc*H]
    base: torch.Tensor,     # [(2+hc)*hc]
    scale: torch.Tensor,    # [3]
    *,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    hc_eps: float = 1e-6,
    rms_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for Glm5NextTextHyperConnection (post [S,hc], comb [S,hc,hc], collapsed [S,H])."""
    S, hc, H = streams.shape
    assert hc == hc_mult
    flat = rms_norm_ref(streams.reshape(S, hc * H).float(), None, rms_eps)
    proj = F.linear(flat, fn.float())
    pre_w, post_w, comb_w = proj.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = base.float().split([hc, hc, hc * hc], dim=-1)
    pre_s, post_s, comb_s = scale.float().unbind(0)

    pre = torch.sigmoid(pre_w * pre_s + pre_b) + hc_eps
    post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
    comb = F.softmax(comb_w.reshape(S, hc, hc) * comb_s + comb_b.reshape(1, hc, hc), dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)

    collapsed = (pre.unsqueeze(-1) * streams.float()).sum(dim=1)  # [S, H]
    return post, comb, collapsed


def sinkhorn_mhc_inject_ref(
    streams: torch.Tensor,  # [S, hc, H]
    branch_out: torch.Tensor,  # [S, H]
    post: torch.Tensor,     # [S, hc]
    comb: torch.Tensor,     # [S, hc, hc]
) -> torch.Tensor:
    return post.unsqueeze(-1) * branch_out.float().unsqueeze(1) + torch.matmul(
        comb.transpose(-1, -2), streams.float()
    )


def kda_forward_ref(
    x_sxh: torch.Tensor,
    *,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    q_conv_w: torch.Tensor,  # [D, 1, K] or [D, K]
    k_conv_w: torch.Tensor,
    v_conv_w: torch.Tensor,
    w_b: torch.Tensor,
    a_log: torch.Tensor,     # [num_heads]
    dt_bias: torch.Tensor,   # [num_heads * head_dim]
    o_norm_w: torch.Tensor,  # [head_dim]
    w_o: torch.Tensor,
    w_f: torch.Tensor | None = None,
    w_fa: torch.Tensor | None = None,
    w_fb: torch.Tensor | None = None,
    w_g: torch.Tensor | None = None,
    w_ga: torch.Tensor | None = None,
    w_gb: torch.Tensor | None = None,
    num_heads: int = 32,
    head_dim: int = 128,
    conv_k: int = 4,
    lower_bound: float | None = -5.0,
    eps: float = 1e-6,
    state: torch.Tensor | None = None,       # [num_heads, head_dim, head_dim]
    conv_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,  # each [conv_k-1, D]
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact FP32 reference for Kimi Delta Attention (shared by Ling-3.2-air and GLM-5.3-Flash)."""
    S = x_sxh.shape[0]
    D = num_heads * head_dim
    xf = x_sxh.float()
    q_all = F.linear(xf, w_q.float())
    k_all = F.linear(xf, w_k.float())
    v_all = F.linear(xf, w_v.float())
    f_all = F.linear(xf, w_f.float()) if w_f is not None else F.linear(F.linear(xf, w_fa.float()), w_fb.float())
    g_all = F.linear(xf, w_g.float()) if w_g is not None else F.linear(F.linear(xf, w_ga.float()), w_gb.float())
    b_all = torch.sigmoid(F.linear(xf, w_b.float()))  # [S, num_heads]

    qcw = q_conv_w.float().reshape(D, conv_k)
    kcw = k_conv_w.float().reshape(D, conv_k)
    vcw = v_conv_w.float().reshape(D, conv_k)
    if conv_states is None:
        cq = xf.new_zeros((conv_k - 1, D))
        ck = xf.new_zeros((conv_k - 1, D))
        cv = xf.new_zeros((conv_k - 1, D))
    else:
        cq, ck, cv = [c.float().clone() for c in conv_states]
    st = xf.new_zeros((num_heads, head_dim, head_dim)) if state is None else state.float().clone()

    decay_scale = torch.exp(a_log.float()).reshape(num_heads, 1)
    dt_b = dt_bias.float().reshape(num_heads, head_dim)
    scale = head_dim ** -0.5

    outs = []
    for t in range(S):
        wq = torch.cat([cq, q_all[t : t + 1]], dim=0)  # [K, D]
        wk = torch.cat([ck, k_all[t : t + 1]], dim=0)
        wv = torch.cat([cv, v_all[t : t + 1]], dim=0)
        cq, ck, cv = wq[1:], wk[1:], wv[1:]

        qt = F.silu((wq * qcw.T).sum(dim=0)).reshape(num_heads, head_dim)
        kt = F.silu((wk * kcw.T).sum(dim=0)).reshape(num_heads, head_dim)
        vt = F.silu((wv * vcw.T).sum(dim=0)).reshape(num_heads, head_dim)

        qt = l2_norm_ref(qt, 1e-6) * scale
        kt = l2_norm_ref(kt, 1e-6)

        ft = f_all[t].reshape(num_heads, head_dim) + dt_b
        if lower_bound is not None:
            gt = float(lower_bound) * torch.sigmoid(decay_scale * ft)
        else:
            gt = -decay_scale * F.softplus(ft)
        g_exp = torch.exp(gt).unsqueeze(-1)  # [H, D_k, 1]
        bt = b_all[t].unsqueeze(-1)          # [H, 1]

        st = st * g_exp
        kv_mem = (st * kt.unsqueeze(-1)).sum(dim=-2)  # [H, D_v]
        delta = (vt - kv_mem) * bt                    # [H, D_v]
        st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        ot = (st * qt.unsqueeze(-1)).sum(dim=-2)      # [H, D_v]

        on = rms_norm_ref(ot, o_norm_w.float(), eps) * torch.sigmoid(g_all[t].reshape(num_heads, head_dim))
        outs.append(on.reshape(D))

    return F.linear(torch.stack(outs), w_o.float()), st, (cq, ck, cv)


def apply_rope_neox_or_interleave(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleave: bool = False
) -> torch.Tensor:
    """Apply RoPE to x [..., R] given cos, sin [..., R//2] (half-dim angles)."""
    r = x.shape[-1]
    if interleave:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.stack([o1, o2], dim=-1).reshape(*x.shape[:-1], r)
    x1, x2 = x[..., : r // 2], x[..., r // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def absorbed_mla_forward_ref(
    x_sxh: torch.Tensor,
    pos_start: int,
    *,
    w_kv_a: torch.Tensor,       # [kv_lora + qk_rope, H]
    kv_a_norm_w: torch.Tensor,  # [kv_lora]
    w_kv_b: torch.Tensor,       # [n_heads * (qk_nope + v_dim), kv_lora]
    w_o: torch.Tensor,          # [H, n_heads * v_dim]
    w_q: torch.Tensor | None = None,
    w_qa: torch.Tensor | None = None,
    qa_norm_w: torch.Tensor | None = None,
    w_qb: torch.Tensor | None = None,
    w_g_head: torch.Tensor | None = None,  # Ling-3.2-air head-wise gate [n_heads, H]
    n_heads: int = 32,
    kv_lora_rank: int = 512,
    qk_nope_dim: int = 128,
    qk_rope_dim: int = 64,
    v_dim: int = 128,
    rope_theta: float = 6000000.0,
    rope_interleave: bool = False,
    eps: float = 1e-6,
    c_kv_cache: list[torch.Tensor] | None = None,
    k_pe_cache: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact FP32 Absorbed-KV MLA reference (supports BOTH Ling-3.2-air RoPE+gate AND GLM-5.3 NoPE!)."""
    S = x_sxh.shape[0]
    xf = x_sxh.float()
    qk_head_dim = qk_nope_dim + qk_rope_dim
    scaling = qk_head_dim ** -0.5

    if w_q is not None:
        q_raw = F.linear(xf, w_q.float())
    else:
        q_raw = F.linear(rms_norm_ref(F.linear(xf, w_qa.float()), qa_norm_w, eps), w_qb.float())
    q_all = q_raw.reshape(S, n_heads, qk_head_dim)
    q_nope = q_all[:, :, :qk_nope_dim]
    q_rope = q_all[:, :, qk_nope_dim:] if qk_rope_dim > 0 else None

    kv_a = F.linear(xf, w_kv_a.float())
    c_kv = rms_norm_ref(kv_a[:, :kv_lora_rank], kv_a_norm_w, eps)  # [S, kv_lora]
    k_pe = kv_a[:, kv_lora_rank:] if qk_rope_dim > 0 else None     # [S, qk_rope]

    if qk_rope_dim > 0:
        rot = torch.arange(0, qk_rope_dim, 2, dtype=torch.float32, device=xf.device)
        inv_freq = 1.0 / (rope_theta ** (rot / qk_rope_dim))
        pos = torch.arange(pos_start, pos_start + S, dtype=torch.float32, device=xf.device)[:, None]
        ang = pos * inv_freq[None, :]
        cos_r, sin_r = torch.cos(ang), torch.sin(ang)
        q_rope = apply_rope_neox_or_interleave(q_rope, cos_r[:, None, :], sin_r[:, None, :], interleave=rope_interleave)
        k_pe = apply_rope_neox_or_interleave(k_pe, cos_r, sin_r, interleave=rope_interleave)

    # Split kv_b_proj into W_uk [n_heads, qk_nope, kv_lora] and W_uv [n_heads, v_dim, kv_lora]
    kv_b = w_kv_b.float().reshape(n_heads, qk_nope_dim + v_dim, kv_lora_rank)
    w_uk = kv_b[:, :qk_nope_dim, :]
    w_uv = kv_b[:, qk_nope_dim:, :]

    # Absorb W_uk into q_nope: [S, n_heads, kv_lora]
    q_abs = torch.einsum("shd,hdl->shl", q_nope, w_uk)

    # Update compressed latent cache
    if c_kv_cache is not None:
        c_kv_cache.append(c_kv)
        C_all = torch.cat(c_kv_cache, dim=0)  # [T_tot, kv_lora]
    else:
        C_all = c_kv
    if qk_rope_dim > 0:
        if k_pe_cache is not None:
            k_pe_cache.append(k_pe)
            Kpe_all = torch.cat(k_pe_cache, dim=0)  # [T_tot, qk_rope]
        else:
            Kpe_all = k_pe

    T_tot = C_all.shape[0]
    scores = torch.einsum("shl,tl->hst", q_abs, C_all)
    if qk_rope_dim > 0:
        scores = scores + torch.einsum("shr,tr->hst", q_rope, Kpe_all)
    scores = scores * scaling

    # Causal mask for [pos_start .. pos_start + S - 1] over [0 .. T_tot - 1]
    q_pos = torch.arange(pos_start, pos_start + S, device=xf.device)[:, None]
    k_pos = torch.arange(0, T_tot, device=xf.device)[None, :]
    scores = scores.masked_fill((k_pos > q_pos)[None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)  # [n_heads, S, T_tot]

    ctx_lat = torch.einsum("hst,tl->shl", probs, C_all)  # [S, n_heads, kv_lora]
    ctx_v = torch.einsum("shl,hvl->shv", ctx_lat, w_uv)  # [S, n_heads, v_dim]

    if w_g_head is not None:
        gate = torch.sigmoid(F.linear(xf, w_g_head.float()))  # [S, n_heads]
        ctx_v = ctx_v * gate.unsqueeze(-1)

    return F.linear(ctx_v.reshape(S, n_heads * v_dim), w_o.float())


# ================================================================================================
# 2. Blackhole TT-NN Modules (TP2 MeshShape(1,2) & 1-Chip PP4, Trace-Compatible!)
# ================================================================================================

def _rep_kw(dev, chips: int) -> dict:
    import ttnn
    return {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}


def _concat_chunked(tensors: list, dim: int = 2, chunk: int = 16):
    import ttnn
    if len(tensors) == 1:
        return tensors[0]
    cur = list(tensors)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), chunk):
            grp = cur[i : i + chunk]
            if len(grp) == 1:
                nxt.append(grp[0])
            else:
                m = ttnn.concat(grp, dim=dim)
                for g in grp:
                    ttnn.deallocate(g)
                nxt.append(m)
        cur = nxt
    return cur[0]


def _make_causal_mask_tile(dev, chips: int, max_seq: int):
    """Build a decode mask only for the legacy MLA path.

    Flash MLA passes the current position to SDPA. Prefill builds its own
    prompt-sized mask, so neither needs a full max_seq by max_seq table.
    """
    if os.environ.get("STRATA_FLASH_MLA", "1") == "1":
        return None
    import ttnn

    idx = torch.arange(max_seq)
    m = torch.where(idx[None, :] > idx[:, None], -1e4, 0.0).to(torch.bfloat16)  # [max_seq, max_seq]
    return ttnn.from_torch(
        m, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw(dev, chips),
    )


class BlackholeSwiGLUClamped:
    """BFP8 SwiGLU MLP with optional exact swiglu_limit clamp (Ling-3.2-air & GLM-5.3-Flash).

    Uses Megatron fused [gate|up] column-parallel + row-parallel down_proj on multi-chip meshes
    (1 CCL total, or 0 CCLs via forward_partial() when fused with local EP4 MoE output!).
    """

    def __init__(self, dev, w_gate, w_up, w_down, *, fmt: str = "bfp8", swiglu_limit: float | None = None,
                 chips: int | None = None, clamp_after_silu: bool = False, force_fl: bool = False):
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        if chips is None:
            chips = int(dev.get_num_devices()) if hasattr(dev, "get_num_devices") else 1
        self.chips = int(chips)
        self.fmt = fmt
        self.limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None
        self.clamp_after_silu = clamp_after_silu
        self.megatron = (
            (self.chips > 1 or force_fl)
            and int(w_gate.shape[0]) % (TILE * max(self.chips, 1)) == 0
            and int(w_down.shape[1]) % (TILE * max(self.chips, 1)) == 0
        )
        if self.megatron:
            self.impl = tp4.MegatronSwiGLU(
                dev, w_gate, w_up, w_down, fmt=fmt, chips=self.chips, swiglu_limit=swiglu_limit,
                clamp_after_silu=clamp_after_silu, force_fl=force_fl,
            )
        else:
            self.impl = None
            self.w_gate = ops.matrix(dev, w_gate, fmt, kernel=False)
            self.w_up = ops.matrix(dev, w_up, fmt, kernel=False)
            self.w_down = ops.matrix(dev, w_down, fmt, kernel=False)

    def forward_partial(self, x, rows: int | None = None, *, out_mc=None, residual=None):
        if self.megatron:
            return self.impl.forward_partial(x, rows=rows, out_mc=out_mc, residual=residual)
        out = self._fallback_call(x, rows=rows)
        if residual is not None:
            import ttnn
            out2 = ttnn.add(out, residual); ttnn.deallocate(out); out = out2
        return out

    def _fallback_call(self, x, rows: int | None = None):
        import ttnn
        from tensix_runner import ops
        fid = ops.fidelity_for(self.fmt)
        g = ops.linear(x, self.w_gate, fid)
        u = ops.linear(x, self.w_up, fid)
        if self.limit is not None:
            if not self.clamp_after_silu:
                g2 = ttnn.clamp(g, max=self.limit); ttnn.deallocate(g); g = g2
            u2 = ttnn.clamp(u, min=-self.limit, max=self.limit); ttnn.deallocate(u); u = u2
        gs = ttnn.silu(g); ttnn.deallocate(g)
        if self.clamp_after_silu and self.limit is not None:
            clipped = ttnn.clamp(gs, max=self.limit); ttnn.deallocate(gs); gs = clipped
        h = ttnn.multiply(gs, u); ttnn.deallocate(gs); ttnn.deallocate(u)
        if rows is not None:
            h = ops.rows(h, rows)
        out = ops.linear(h, self.w_down, fid)
        ttnn.deallocate(h)
        return ops.rows(out, rows) if rows is not None else out

    def __call__(self, x, rows: int | None = None, *, reduce: bool = True):
        if self.megatron:
            return self.impl(x, rows=rows, reduce=reduce)
        return self._fallback_call(x, rows=rows)


class BlackholeSigmoidGroupRouter:
    """100% on-NPU sigmoid + bias + optional group-limited top-k router -> (ids_l1 [1,1,1,32] u16, w_l1 [1,1,1,32] bf16)."""

    def __init__(
        self,
        dev,
        chips: int,
        w_gate: torch.Tensor,   # [E, H]
        bias: torch.Tensor,     # [E]
        *,
        top_k: int = 8,
        n_group: int = 1,
        topk_group: int = 1,
        routed_scaling_factor: float = 2.5,
        extra_cnt: int = 0,
        extra_id0: int = 0,
    ):
        import ttnn
        self.dev = dev
        self.chips = chips
        self.E = int(w_gate.shape[0])
        self.top_k = int(top_k)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.scale = float(routed_scaling_factor)
        self.extra_cnt = int(extra_cnt)
        self.extra_id0 = int(extra_id0)
        from . import bh_tp4_ops as tp4
        kw = _rep_kw(dev, chips)
        import os as _os
        self.w_gate = tp4.replicated_matrix(dev, w_gate.float(), "bf16", chips)
        self.w_gate_fl = None
        self.bias_dense = None
        if _os.environ.get("STRATA_FAST_ROUTER", "0") == "1" and self.E <= 512 and self.E % 32 == 0 and self.top_k <= 32:
            from tt_strata.kernels.bh_group_router import pack_dense_bias_f32
            path_in_use("STRATA_FAST_ROUTER")
            self.w_gate_fl = tp4.replicated_fl_router_matrix(dev, w_gate, chips, fmt="bf16")
            self.bias_dense = pack_dense_bias_f32(dev, bias, chips)
        self.bias = ttnn.as_tensor(
            bias.float().reshape(1, 1, 1, self.E).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )
        self.bias_rm = ttnn.as_tensor(
            bias.float().reshape(1, 1, 1, self.E).contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )

    def route_batch(self, x_tile, T: int):
        """Route T tokens [1, 1, t_pad, H] completely on Blackhole NPU -> (ids_rm [1,1,T,32] u16, w_rm [1,1,T,32] bf16)."""
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels.bh_group_router import sigmoid_group_router_batched

        from . import bh_tp4_ops as tp4
        logits = tp4.local_linear(x_tile, self.w_gate, "hifi4", out32=True)
        scores = ttnn.sigmoid(logits); ttnn.deallocate(logits)
        choice = ttnn.add(scores, self.bias)
        ids_rm, w_rm = sigmoid_group_router_batched(
            scores, choice, T=T, E=self.E, top_k=self.top_k,
            n_group=self.n_group, topk_group=self.topk_group,
            routed_scaling_factor=self.scale, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(scores); ttnn.deallocate(choice)
        return ids_rm, w_rm

    def route_row(self, x_row, *, include_extra: bool = True, split_gate: bool = False):
        """Route one [1, 1, 1, H] token completely on Blackhole NPU."""
        import ttnn
        from tensix_runner import ops

        from . import bh_tp4_ops as tp4
        if split_gate and (self.w_gate_fl is None or self.bias_dense is None):
            raise ValueError("STRATA_CARRY_ROUTER requires STRATA_FAST_ROUTER=1 and a supported sigmoid router")
        if split_gate and os.environ.get("STRATA_ROUTER_FULL_BITS", "1") != "1":
            raise ValueError("STRATA_CARRY_ROUTER requires STRATA_ROUTER_FULL_BITS=1")
        if self.w_gate_fl is not None and self.bias_dense is not None:
            from tt_strata.kernels.bh_group_router import sigmoid_group_router_from_logits
            logits = None
            if split_gate and self.chips == 4:
                from tt_strata.kernels.bh_group_router import split_gate_logits
                logits = split_gate_logits(x_row, self.w_gate, self.E)
            partials = logits is not None
            if not partials:
                logits = tp4.local_linear(x_row, self.w_gate_fl, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
            ids_l1, w_l1 = sigmoid_group_router_from_logits(
                logits, self.bias_dense, E=self.E, top_k=self.top_k,
                n_group=self.n_group, topk_group=self.topk_group, routed_scaling_factor=self.scale,
                extra_cnt=self.extra_cnt if include_extra else 0,
                extra_id0=self.extra_id0 if include_extra else 0, split_gate=partials,
            )
            ttnn.deallocate(logits)
            return ids_l1, w_l1
        logits = tp4.local_linear(x_row, self.w_gate, "hifi4", out32=True)
        scores = ttnn.sigmoid(logits); ttnn.deallocate(logits)
        choice = ttnn.add(scores, self.bias)
        if self.E <= 512 and self.E % 32 == 0 and self.top_k <= 32:
            from tt_strata.kernels.bh_group_router import sigmoid_group_router_fused
            ids_l1, w_l1 = sigmoid_group_router_fused(
                scores, choice, E=self.E, top_k=self.top_k,
                n_group=self.n_group, topk_group=self.topk_group, routed_scaling_factor=self.scale,
            )
            ttnn.deallocate(scores); ttnn.deallocate(choice)
            return ids_l1, w_l1

        if self.n_group > 1 and self.topk_group < self.n_group:
            g_sz = self.E // self.n_group
            # Reshape [1, 1, 1, E] -> [1, 1, n_group, g_sz] in ROW_MAJOR -> TILE for topk(2) per group
            c_rm = ttnn.to_layout(choice, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(choice)
            c_g_rm = ttnn.reshape(c_rm, (1, 1, self.n_group, g_sz))
            c_g = ttnn.to_layout(c_g_rm, ttnn.TILE_LAYOUT)
            top2_v, _ = ttnn.topk(c_g, k=2, dim=-1, largest=True, sorted=True, stable=True)
            ttnn.deallocate(c_g)
            top2_v = ttnn.fill_implicit_tile_padding(top2_v, 0.0)
            g_sum = ttnn.sum(top2_v, dim=-1, keepdim=False, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
            ttnn.deallocate(top2_v)
            # Threshold at the topk_group-th largest group score: mask groups < threshold!
            g_row = ttnn.reshape(g_sum, (1, 1, 1, self.n_group))
            g_topv, _ = ttnn.topk(g_row, k=self.topk_group, dim=-1, largest=True, sorted=True, stable=True)
            g_topv_rm = ttnn.to_layout(g_topv, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(g_topv)
            thr_rm = ttnn.slice(g_topv_rm, [0, 0, 0, self.topk_group - 1], [1, 1, 1, self.topk_group])
            ttnn.deallocate(g_topv_rm)
            thr = ttnn.to_layout(thr_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(thr_rm)
            g_col = ttnn.reshape(g_row, (1, 1, self.n_group, 1))
            keep_g = ttnn.ge(g_col, thr); ttnn.deallocate(thr)
            # g_row and g_col may be views of g_sum: free the buffer only after their last use.
            ttnn.deallocate(g_col); ttnn.deallocate(g_sum)
            # Broadcast [1, 1, n_group, 1] -> [1, 1, n_group, g_sz], mask rejected groups to -1e9
            c_g2 = ttnn.to_layout(c_g_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(c_g_rm)
            neg_inf = ttnn.full_like(c_g2, -1e9)
            masked_g = ttnn.where(keep_g, c_g2, neg_inf)
            ttnn.deallocate(keep_g); ttnn.deallocate(c_g2); ttnn.deallocate(neg_inf)
            mg_rm = ttnn.to_layout(masked_g, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(masked_g)
            choice = ttnn.to_layout(ttnn.reshape(mg_rm, (1, 1, 1, self.E)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(mg_rm)

        _, top_ids = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True, stable=True)
        ttnn.deallocate(choice)

        # Gather unbiased FP32 scores at top_ids directly in TILE layout (100% trace-safe!)
        ids_u32 = ttnn.typecast(top_ids, ttnn.uint32)
        gath_t = ttnn.gather(scores, dim=3, index=ids_u32)
        ttnn.deallocate(scores); ttnn.deallocate(ids_u32)
        gath_t = ttnn.fill_implicit_tile_padding(gath_t, 0.0)
        denom = ttnn.add(
            ttnn.sum(gath_t, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False),
            1e-20,
        )
        norm_p = ttnn.multiply(ttnn.div(gath_t, denom), self.scale)
        ttnn.deallocate(gath_t); ttnn.deallocate(denom)
        w_bf16 = ttnn.typecast(norm_p, ttnn.bfloat16); ttnn.deallocate(norm_p)
        ids_u16 = ttnn.typecast(top_ids, ttnn.uint16); ttnn.deallocate(top_ids)

        ids_rm = ttnn.to_layout(ids_u16, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ids_u16)
        w_rm = ttnn.to_layout(w_bf16, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(w_bf16)
        if ids_rm.shape[-1] < 32:
            pad_w = 32 - ids_rm.shape[-1]
            ids_p = ttnn.pad(ids_rm, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0)
            w_p = ttnn.pad(w_rm, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0.0)
            ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
        else:
            ids_p, w_p = ids_rm, w_rm
        ids_l1 = ttnn.to_memory_config(ids_p, ttnn.L1_MEMORY_CONFIG)
        w_l1 = ttnn.to_memory_config(w_p, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(ids_p); ttnn.deallocate(w_p)
        return ids_l1, w_l1


class BlackholeKDA:
    """Blackhole TT-NN Kimi Delta Attention (trace-safe in-place state & conv ring).

    Supports both Ling-3.2-air (32H x 128, direct f/g) and GLM-5.3-Flash (64H x 128, low-rank f_a/f_b, g_a/g_b).
    On multi-chip meshes (chips=2 or 4), runs Megatron Head-Parallel KDA (H // chips heads/chip, fused
    projections, sharded conv taps & state, 1 single reduce_sum_mesh at o_proj!) and chunked R=28 prefill!
    """

    def __init__(
        self,
        dev,
        chips: int,
        *,
        num_heads: int,
        head_dim: int,
        conv_k: int,
        lower_bound: float | None,
        eps: float,
        w_q, w_k, w_v, q_conv_w, k_conv_w, v_conv_w, w_b, a_log, dt_bias, o_norm_w, w_o,
        w_f=None, w_fa=None, w_fb=None, w_g=None, w_ga=None, w_gb=None,
        fmt: str = "bfp8",
    ):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        self.dev = dev
        self.chips = int(chips)
        self.H = int(num_heads)
        self.D = int(head_dim)
        self.qkv_dim = self.H * self.D
        self.conv_k = int(conv_k)
        self.lower_bound = float(lower_bound) if lower_bound is not None else None
        self.eps = float(eps)
        self.fmt = fmt
        kw = _rep_kw(dev, self.chips)

        self.use_fused_kda = (conv_k == 4 and self.lower_bound is not None and abs(self.lower_bound - (-5.0)) < 1e-4)
        self.head_parallel = (
            self.chips > 1
            and self.use_fused_kda
            and (self.H % self.chips == 0)
            and ((self.H // self.chips) * self.D % TILE == 0)
        )
        self.H_loc = self.H // self.chips if self.head_parallel else self.H
        self.qkv_loc = self.H_loc * self.D

        self.w_qkvfgb = None
        self.w_qkvfg = None
        self.w_faga = None
        self.f_rank = self.g_rank = 0
        self.wqkv = self.w_f = self.w_fa = self.w_fb = self.w_g = self.w_ga = self.w_gb = None
        self.dt_bias_loc = self.exp_a_loc = None
        self.conv_taps = []
        self.conv_ring = []
        self.conv_state_3d = None
        self.conv_taps_3d = None
        self.o_norm_w_3d = None

        qc = q_conv_w.float().reshape(self.qkv_dim, conv_k)
        kc = k_conv_w.float().reshape(self.qkv_dim, conv_k)
        vc = v_conv_w.float().reshape(self.qkv_dim, conv_k)

        if self.head_parallel:
            import os as _os
            # Megatron Head-Parallel TP2/TP4: 0 CCLs before o_proj, 1 single reduce_sum_mesh at o_proj!
            if _os.environ.get("STRATA_KDA_FUSE_ALL", "0") == "1":
                wf_full = w_f if (w_f is not None) else (w_fb.float() @ w_fa.float()).to(torch.bfloat16)
                wg_full = w_g if (w_g is not None) else (w_gb.float() @ w_ga.float()).to(torch.bfloat16)
                wb_full = w_b.float()
                h_loc = self.H_loc
                ql = self.qkv_loc
                in_dim = int(w_q.shape[1])
                ranks = []
                for r in range(self.chips):
                    a0, a1 = r * ql, (r + 1) * ql
                    b0, b1 = r * h_loc, (r + 1) * h_loc
                    wb_pad = torch.zeros((TILE, in_dim), dtype=torch.bfloat16)
                    wb_pad[:h_loc] = wb_full[b0:b1].to(torch.bfloat16)
                    ranks.append(torch.cat([
                        w_q[a0:a1].to(torch.bfloat16), w_k[a0:a1].to(torch.bfloat16), w_v[a0:a1].to(torch.bfloat16),
                        wf_full[a0:a1].to(torch.bfloat16), wg_full[a0:a1].to(torch.bfloat16), wb_pad,
                    ], dim=0).contiguous())
                kda_fmt = os.environ.get("STRATA_KDA_FMT", "").strip().lower() or fmt
                self.kda_qkv_fmt = kda_fmt
                use_fl_qkv = (kda_fmt == "bfp4" and in_dim >= 4096) or (os.environ.get("STRATA_FL_MODE", "opt") == "all")
                self.w_qkvfgb = tp4.sharded_col_ranks(dev, ranks, kda_fmt, self.chips, force_stock=(not use_fl_qkv))
                self.w_b = None
            else:
                if w_f is not None and w_g is not None:
                    self.w_qkvfg, _ = tp4.sharded_col_fused_matrix(dev, [w_q, w_k, w_v, w_f, w_g], fmt, self.chips)
                else:
                    self.wqkv, _ = tp4.sharded_col_fused_matrix(dev, [w_q, w_k, w_v], fmt, self.chips)
                    self.f_rank = int(w_fa.shape[0])
                    self.g_rank = int(w_ga.shape[0])
                    self.w_faga = tp4.replicated_matrix(dev, torch.cat([w_fa, w_ga], dim=0).contiguous(), fmt, self.chips)
                    self.w_fb = tp4.sharded_col_matrix(dev, w_fb, fmt, self.chips)
                    self.w_gb = tp4.sharded_col_matrix(dev, w_gb, fmt, self.chips)
                self.w_b = tp4.sharded_col_padded_matrix(dev, w_b, "bf16", self.chips)
            self.kda_o_fmt = os.environ.get("STRATA_KDA_O_FMT", "").strip().lower() or os.environ.get("STRATA_KDA_FMT", "").strip().lower() or fmt
            self.w_o = tp4.sharded_row_matrix(dev, w_o, self.kda_o_fmt, self.chips)

            # Per-rank conv taps [3 * qkv_loc, 4] + registered sharded gdn_conv._PACKED entry!
            cw_ranks = []
            for r in range(self.chips):
                a0, a1 = r * self.qkv_loc, (r + 1) * self.qkv_loc
                cw_ranks.append(torch.cat([qc[a0:a1], kc[a0:a1], vc[a0:a1]], dim=0).contiguous())
            self.conv_state_3d = ttnn.from_torch(
                torch.zeros((1, 3, 3 * self.qkv_loc), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.conv_taps_3d = [
                ttnn.as_tensor(
                    torch.cat([cwr[:, j] for cwr in cw_ranks], dim=0).to(torch.bfloat16).reshape(1, 1, self.chips * 3 * self.qkv_loc).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
                )
                for j in range(conv_k)
            ]
            tp4.register_sharded_gdn_conv_taps(dev, self.conv_taps_3d, cw_ranks, 3 * self.qkv_loc)

            self.o_norm_w_3d = ttnn.as_tensor(
                o_norm_w.float().to(torch.bfloat16).reshape(1, 1, self.D).expand(1, TILE, self.D).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            # Pre-scale f locally on each chip: f_eff = (f + dt_bias_loc) * exp(a_log_loc), then pass a=1, dt_bias=0 to gdn_verify!
            self.dt_bias_loc = ttnn.as_tensor(
                dt_bias.float().reshape(1, 1, 1, self.qkv_dim).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
            exp_a_vec = torch.exp(a_log.float()).reshape(self.H, 1).expand(self.H, self.D).reshape(1, 1, 1, self.qkv_dim).contiguous()
            self.exp_a_loc = ttnn.as_tensor(
                exp_a_vec, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
            qt_tot = self.qkv_dim // TILE
            self.dt_bias_rm = ttnn.as_tensor(
                dt_bias.float().reshape(1, 1, qt_tot, TILE).contiguous(),
                dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=2),
            )
            self.exp_a_rm = ttnn.as_tensor(
                exp_a_vec.reshape(1, 1, qt_tot, TILE).contiguous(),
                dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=2),
            )
            self.dt_bias_cpu_f32 = torch.zeros(self.H_loc * self.D, dtype=torch.float32)
            self.exp_a_list = [1.0] * self.H_loc
            self.kda_taps_tile = self.kda_dt_tile = self.kda_ea_tile = None
            if _os.environ.get("STRATA_KDA_FAST_STEP", "0") == "1" and self.w_qkvfgb is not None and self.lower_bound is not None:
                from tt_strata.kernels import bh_kda_fast as kf
                self.kda_taps_tile = kf.pack_conv_taps_tiles(dev, cw_ranks, self.chips)
                self.kda_dt_tile, self.kda_ea_tile = kf.pack_dt_ea_tiles(dev, dt_bias, torch.exp(a_log.float()).reshape(self.H), self.chips)
            self.state = ttnn.from_torch(
                torch.zeros((1, self.H_loc, self.D, self.D), dtype=torch.float32),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            return

        # Single-chip / non-fused fallback path
        self.wqkv = ops.matrix(dev, torch.cat([w_q, w_k, w_v], dim=0).contiguous(), fmt, kernel=False)
        self.w_f = ops.matrix(dev, w_f, fmt, kernel=False) if w_f is not None else None
        self.w_fa = ops.matrix(dev, w_fa, fmt, kernel=False) if w_fa is not None else None
        self.w_fb = ops.matrix(dev, w_fb, fmt, kernel=False) if w_fb is not None else None
        self.w_g = ops.matrix(dev, w_g, fmt, kernel=False) if w_g is not None else None
        self.w_ga = ops.matrix(dev, w_ga, fmt, kernel=False) if w_ga is not None else None
        self.w_gb = ops.matrix(dev, w_gb, fmt, kernel=False) if w_gb is not None else None
        self.w_b = ops.matrix(dev, w_b, "bf16", kernel=False)
        self.w_o = ops.matrix(dev, w_o, fmt, kernel=False)

        cw = torch.cat([qc, kc, vc], dim=0)
        self.conv_taps = [
            ttnn.as_tensor(
                cw[:, j].to(torch.bfloat16).reshape(1, 1, 1, 3 * self.qkv_dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            for j in range(conv_k)
        ]
        self.conv_ring = [
            ttnn.from_torch(
                torch.zeros((1, 1, 1, 3 * self.qkv_dim), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            for _ in range(conv_k - 1)
        ]

        self.dt_bias_cpu_f32 = dt_bias.float().reshape(self.H * self.D).contiguous()
        self.exp_a_list = torch.exp(a_log.float()).reshape(self.H).tolist()
        if self.use_fused_kda:
            self.conv_state_3d = ttnn.from_torch(
                torch.zeros((1, 3, 3 * self.qkv_dim), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.conv_taps_3d = [
                ttnn.as_tensor(
                    cw[:, j].to(torch.bfloat16).reshape(1, 1, 3 * self.qkv_dim).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
                )
                for j in range(conv_k)
            ]
            self.o_norm_w_3d = ttnn.as_tensor(
                o_norm_w.float().to(torch.bfloat16).reshape(1, 1, self.D).expand(1, TILE, self.D).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )

        self.decay_scale = ttnn.as_tensor(
            torch.exp(a_log.float()).reshape(1, self.H, 1, 1).expand(1, self.H, 1, self.D).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )
        self.dt_bias = ttnn.as_tensor(
            dt_bias.float().reshape(1, self.H, 1, self.D).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )
        self.o_norm_w = ttnn.as_tensor(
            o_norm_w.float().to(torch.bfloat16).reshape(1, 1, 1, self.D).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )
        self.state = ttnn.from_torch(
            torch.zeros((1, self.H, self.D, self.D), dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
        )

    def _l2(self, x_1_h_1_d):
        import ttnn
        from tensix_runner import ops
        sq = ttnn.multiply(x_1_h_1_d, x_1_h_1_d)
        ss = ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
        ttnn.deallocate(sq)
        inv = ttnn.rsqrt(ttnn.add(ss, 1e-6), fast_and_approximate_mode=False); ttnn.deallocate(ss)
        out = ttnn.multiply(x_1_h_1_d, inv); ttnn.deallocate(inv)
        return out

    def _proj_all_local(self, x):
        """Project (qkv, f_eff, g, b) locally on each chip (0 CCLs when head_parallel!)."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        R = int(x.shape[-2])
        if self.head_parallel:
            ql = self.qkv_loc
            if self.w_qkvfgb is not None:
                all6 = tp4.local_linear(x, self.w_qkvfgb, fid)
                qkv = ttnn.slice(all6, [0, 0, 0, 0], [1, 1, R, 3 * ql])
                f_raw = ttnn.slice(all6, [0, 0, 0, 3 * ql], [1, 1, R, 4 * ql])
                g = ttnn.slice(all6, [0, 0, 0, 4 * ql], [1, 1, R, 5 * ql])
                b = ttnn.slice(all6, [0, 0, 0, 5 * ql], [1, 1, R, 5 * ql + TILE])
                ttnn.deallocate(all6)
                import os as _os
                if R == 1 and _os.environ.get("STRATA_FAST_AUX", "0") == "1":
                    return qkv, f_raw, g, b
                f_f32 = ttnn.typecast(f_raw, ttnn.float32); ttnn.deallocate(f_raw)
                f_add = ttnn.add(f_f32, self.dt_bias_loc); ttnn.deallocate(f_f32)
                f_sc = ttnn.multiply(f_add, self.exp_a_loc); ttnn.deallocate(f_add)
                f = ttnn.typecast(f_sc, ttnn.bfloat16); ttnn.deallocate(f_sc)
                return qkv, f, g, b
            if self.w_qkvfg is not None:
                all5 = tp4.local_linear(x, self.w_qkvfg, fid)
                qkv = ttnn.slice(all5, [0, 0, 0, 0], [1, 1, R, 3 * ql])
                f_raw = ttnn.slice(all5, [0, 0, 0, 3 * ql], [1, 1, R, 4 * ql])
                g = ttnn.slice(all5, [0, 0, 0, 4 * ql], [1, 1, R, 5 * ql])
                ttnn.deallocate(all5)
            else:
                qkv = tp4.local_linear(x, self.wqkv, fid)
                faga = tp4.local_linear(x, self.w_faga, fid)
                fa = ttnn.slice(faga, [0, 0, 0, 0], [1, 1, R, self.f_rank])
                ga = ttnn.slice(faga, [0, 0, 0, self.f_rank], [1, 1, R, self.f_rank + self.g_rank])
                ttnn.deallocate(faga)
                f_raw = tp4.local_linear(fa, self.w_fb, fid); ttnn.deallocate(fa)
                g = tp4.local_linear(ga, self.w_gb, fid); ttnn.deallocate(ga)
            import os as _os
            if R == 1 and _os.environ.get("STRATA_FAST_AUX", "0") == "1":
                b = tp4.local_linear(x, self.w_b, "hifi4")
                return qkv, f_raw, g, b
            # Pre-scale f_raw in FP32 -> BF16 so gdn_verify uses uniform a=1.0, dt_bias=0 across all chips!
            f_f32 = ttnn.typecast(f_raw, ttnn.float32); ttnn.deallocate(f_raw)
            f_add = ttnn.add(f_f32, self.dt_bias_loc); ttnn.deallocate(f_f32)
            f_sc = ttnn.multiply(f_add, self.exp_a_loc); ttnn.deallocate(f_add)
            f = ttnn.typecast(f_sc, ttnn.bfloat16); ttnn.deallocate(f_sc)
            b = tp4.local_linear(x, self.w_b, "hifi4")
            return qkv, f, g, b

        qkv = ops.linear(x, self.wqkv, fid)
        f, g, b = self._proj_fg_b(x)
        return qkv, f, g, b

    def _run_fused_kda_chunk(self, qkv_c, f_c, g_c, b_c, R: int, *, is_prefill: bool = False):
        """Run native multicore gdn_conv + gdn_verify(kda) on R in [1..28] rows -> [1, R, qkv_loc] BF16."""
        import sys
        import ttnn

        import os as _os
        from . import paths as _paths
        _paths.ensure_kernels_on_path("gated_delta")
        import gdn_conv
        import gdn_verify

        ql = self.qkv_loc
        hl = self.H_loc
        b_w = int(b_c.shape[-1])
        qkv_3d = ttnn.reshape(qkv_c, (1, R, 3 * ql))
        conv_3d = gdn_conv.gated_conv_step(
            qkv_3d, self.conv_state_3d, self.conv_taps_3d, None, channels=3 * ql,
        )
        if self.head_parallel and R == 1 and not is_prefill and _os.environ.get("STRATA_FAST_AUX", "0") == "1":
            from tt_strata.kernels import bh_fast_aux
            x_kda = bh_fast_aux.kda_fscale_concat(conv_3d, f_c, self.dt_bias_rm, self.exp_a_rm, ql=ql)
            ttnn.deallocate(conv_3d)
        else:
            f_3d = ttnn.reshape(f_c, (1, R, ql))
            x_kda = ttnn.concat([conv_3d, f_3d], dim=2)
            ttnn.deallocate(conv_3d)
        b_3d = ttnn.reshape(b_c, (1, R, b_w))
        g_3d = ttnn.reshape(g_c, (1, R, ql))
        o_3d = gdn_verify.gated_delta_verify(
            x_kda, b_3d, b_3d, self.state, None if is_prefill else [],
            num_heads=hl, num_v_heads=hl,
            head_k_dim=self.D, head_v_dim=self.D,
            cols=(0, ql // TILE, 2 * ql // TILE),
            a_col=0, b_col=0,
            raw_gates=([0.0] * hl, [0.0] * hl),
            gate=g_3d, gate_col=0,
            norm_weight=self.o_norm_w_3d, norm_eps=self.eps,
            out_dtype=ttnn.bfloat16,
            kda={"f_col": 3 * ql, "dt_bias": self.dt_bias_cpu_f32, "a": self.exp_a_list},
        )
        ttnn.deallocate(x_kda)
        return o_3d

    def _finish_o_proj(self, o_4d, rows: int):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        if self.head_parallel:
            y_part = tp4.local_linear(o_4d, self.w_o, fid)
            out = tp4.reduce_sum_mesh(y_part, self.chips)
            return ops.rows(out, rows)
        out = ops.linear(o_4d, self.w_o, fid)
        return ops.rows(out, rows)

    def _step_from_qkv_fg_b(self, qkv_row, f_row, g_row, b_row):
        """In-place 1-token KDA decode step (native multicore tensix-kernels KDA when available, 100% trace-safe!)."""
        import ttnn
        from tensix_runner import ops

        if self.use_fused_kda:
            o_3d = self._run_fused_kda_chunk(qkv_row, f_row, g_row, b_row, 1, is_prefill=False)
            y_flat = ttnn.reshape(o_3d, (1, 1, 1, self.qkv_loc))
            out = self._finish_o_proj(y_flat, 1)
            ttnn.deallocate(o_3d)
            return out

        # 1) Causal depthwise conv1d (k=4) + SiLU + in-place ring shift
        acc = ttnn.multiply(qkv_row, self.conv_taps[self.conv_k - 1])
        for j in range(self.conv_k - 1):
            term = ttnn.multiply(self.conv_ring[j], self.conv_taps[j])
            nxt = ttnn.add(acc, term); ttnn.deallocate(acc); ttnn.deallocate(term); acc = nxt
        for j in range(self.conv_k - 2):
            ttnn.copy(self.conv_ring[j + 1], self.conv_ring[j])
        ttnn.copy(qkv_row, self.conv_ring[self.conv_k - 2])
        conv_act = ttnn.silu(acc); ttnn.deallocate(acc)

        qkv_rm = ttnn.to_layout(conv_act, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(conv_act)
        q_rm = ttnn.slice(qkv_rm, [0, 0, 0, 0], [1, 1, 1, self.qkv_dim])
        k_rm = ttnn.slice(qkv_rm, [0, 0, 0, self.qkv_dim], [1, 1, 1, 2 * self.qkv_dim])
        v_rm = ttnn.slice(qkv_rm, [0, 0, 0, 2 * self.qkv_dim], [1, 1, 1, 3 * self.qkv_dim])
        ttnn.deallocate(qkv_rm)

        q_f = ttnn.typecast(ttnn.to_layout(ttnn.reshape(q_rm, (1, self.H, 1, self.D)), ttnn.TILE_LAYOUT), ttnn.float32)
        k_f = ttnn.typecast(ttnn.to_layout(ttnn.reshape(k_rm, (1, self.H, 1, self.D)), ttnn.TILE_LAYOUT), ttnn.float32)
        v_f = ttnn.typecast(ttnn.to_layout(ttnn.reshape(v_rm, (1, self.H, 1, self.D)), ttnn.TILE_LAYOUT), ttnn.float32)
        ttnn.deallocate(q_rm); ttnn.deallocate(k_rm); ttnn.deallocate(v_rm)

        q_n = ttnn.multiply(self._l2(q_f), self.D ** -0.5); ttnn.deallocate(q_f)
        k_n = self._l2(k_f); ttnn.deallocate(k_f)

        # 2) Channel-wise decay gate g = lb * sigmoid(exp(A_log) * (f + dt_bias)) -> exp(g) [1, H, D, 1]
        f_rm = ttnn.to_layout(f_row, ttnn.ROW_MAJOR_LAYOUT)
        f_4d = ttnn.typecast(ttnn.to_layout(ttnn.reshape(f_rm, (1, self.H, 1, self.D)), ttnn.TILE_LAYOUT), ttnn.float32)
        ttnn.deallocate(f_rm)
        ft = ttnn.add(f_4d, self.dt_bias); ttnn.deallocate(f_4d)
        if self.lower_bound is not None:
            sig = ttnn.sigmoid(ttnn.multiply(self.decay_scale, ft))
            gt = ttnn.multiply(sig, self.lower_bound); ttnn.deallocate(sig)
        else:
            sp = ttnn.softplus(ft)
            gt = ttnn.multiply(ttnn.multiply(self.decay_scale, sp), -1.0); ttnn.deallocate(sp)
        ttnn.deallocate(ft)
        g_exp_col = ttnn.transpose(ttnn.exp(gt), 2, 3); ttnn.deallocate(gt)  # [1, H, D, 1]

        b_rm = ttnn.to_layout(ttnn.sigmoid(b_row), ttnn.ROW_MAJOR_LAYOUT)
        b_h = ttnn.typecast(ttnn.to_layout(ttnn.reshape(b_rm, (1, self.H, 1, 1)), ttnn.TILE_LAYOUT), ttnn.float32)
        ttnn.deallocate(b_rm)

        # 3) KDA delta recurrence on [1, H, D, D] (pure batched tile matmul + elementwise!)
        ck = ops.compute_config("hifi4", matmul=True, device=self.dev)
        s_dec = ttnn.multiply(self.state, g_exp_col); ttnn.deallocate(g_exp_col)
        kv_mem = ttnn.matmul(k_n, s_dec, compute_kernel_config=ck)  # [1, H, 1, D]
        delta = ttnn.multiply(ttnn.subtract(v_f, kv_mem), b_h)      # [1, H, 1, D]
        ttnn.deallocate(v_f); ttnn.deallocate(kv_mem); ttnn.deallocate(b_h)
        k_col = ttnn.transpose(k_n, 2, 3); ttnn.deallocate(k_n)     # [1, H, D, 1]
        upd = ttnn.matmul(k_col, delta, compute_kernel_config=ck)   # [1, H, D, D]
        ttnn.deallocate(k_col); ttnn.deallocate(delta)
        s_new = ttnn.add(s_dec, upd); ttnn.deallocate(s_dec); ttnn.deallocate(upd)
        ttnn.copy(s_new, self.state)
        o_f = ttnn.matmul(q_n, s_new, compute_kernel_config=ck)     # [1, H, 1, D]
        ttnn.deallocate(q_n); ttnn.deallocate(s_new)

        # 4) RMSNormGated(o, g_out, act=sigmoid) -> o_proj
        o_bf = ttnn.typecast(o_f, ttnn.bfloat16); ttnn.deallocate(o_f)
        o_n = ttnn.multiply(ops.rms_norm(o_bf, None, self.eps), self.o_norm_w); ttnn.deallocate(o_bf)
        g_rm = ttnn.to_layout(g_row, ttnn.ROW_MAJOR_LAYOUT)
        g_4d = ttnn.to_layout(ttnn.reshape(g_rm, (1, self.H, 1, self.D)), ttnn.TILE_LAYOUT); ttnn.deallocate(g_rm)
        y_4d = ttnn.multiply(o_n, ttnn.sigmoid(g_4d)); ttnn.deallocate(o_n); ttnn.deallocate(g_4d)
        y_rm = ttnn.to_layout(y_4d, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(y_4d)
        y_flat = ttnn.to_layout(ttnn.reshape(y_rm, (1, 1, 1, self.qkv_dim)), ttnn.TILE_LAYOUT); ttnn.deallocate(y_rm)
        out = ops.linear(y_flat, self.w_o, ops.fidelity_for(self.fmt))
        ttnn.deallocate(y_flat)
        return ops.rows(out, 1)

    def _proj_fg_b(self, x):
        import ttnn
        from tensix_runner import ops
        fid = ops.fidelity_for(self.fmt)
        if self.w_f is not None:
            f = ops.linear(x, self.w_f, fid)
        else:
            fa = ops.linear(x, self.w_fa, fid); f = ops.linear(fa, self.w_fb, fid); ttnn.deallocate(fa)
        if self.w_g is not None:
            g = ops.linear(x, self.w_g, fid)
        else:
            ga = ops.linear(x, self.w_ga, fid); g = ops.linear(ga, self.w_gb, fid); ttnn.deallocate(ga)
        b = ops.linear(x, self.w_b, "hifi4")
        return f, g, b

    def decode(self, x_row, *, reduce: bool = True):
        import os as _os, sys as _sys
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        x1 = ops.rows(x_row, 1)
        if self.head_parallel and self.w_qkvfgb is not None and self.use_fused_kda and _os.environ.get("STRATA_FAST_AUX", "0") == "1":
            # ZERO-SLICE 1-linear KDA decode path!
            path_in_use("STRATA_FAST_AUX")
            fid = ops.fidelity_for(self.fmt)
            fid_qkv = ops.fidelity_for(getattr(self, "kda_qkv_fmt", self.fmt))
            fid_o = ops.fidelity_for(getattr(self, "kda_o_fmt", self.fmt))
            ql = self.qkv_loc
            hl = self.H_loc
            all6 = tp4.local_linear(x1, self.w_qkvfgb, fid_qkv, mc=ttnn.L1_MEMORY_CONFIG)
            if getattr(self, "kda_taps_tile", None) is not None and _os.environ.get("STRATA_KDA_FAST_STEP", "0") == "1":
                from tt_strata.kernels import bh_kda_fast as kf
                from tt_strata.kernels import strata_moe as _sm
                path_in_use("STRATA_KDA_FAST_STEP")
                y_flat = kf.kda_step_fused(
                    all6, self.conv_state_3d, self.kda_taps_tile, self.kda_dt_tile, self.kda_ea_tile,
                    self.state, self.o_norm_w_3d, h_loc=hl, eps=self.eps, lower_bound=self.lower_bound,
                    out_mc=ttnn.L1_MEMORY_CONFIG,
                )
                ttnn.deallocate(all6)
                y_part = tp4.local_linear(y_flat, self.w_o, fid_o, mc=_sm.ccl_mem_cfg())
                ttnn.deallocate(y_flat)
                if not reduce:
                    return ops.rows(y_part, 1)
                return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), 1)
            all6_3d = ttnn.reshape(all6, (1, 1, 5 * ql + TILE))
            from . import paths as _paths
            _paths.ensure_kernels_on_path("gated_delta")
            import gdn_conv, gdn_verify
            from tt_strata.kernels import bh_fast_aux
            conv_3d = gdn_conv.gated_conv_step(all6_3d, self.conv_state_3d, self.conv_taps_3d, None, channels=3 * ql)
            x_kda = bh_fast_aux.kda_fscale_concat(conv_3d, all6, self.dt_bias_rm, self.exp_a_rm, ql=ql, f_tile_off=(3 * ql) // TILE)
            ttnn.deallocate(conv_3d)
            o_3d = gdn_verify.gated_delta_verify(
                x_kda, all6_3d, all6_3d, self.state, [],
                num_heads=hl, num_v_heads=hl,
                head_k_dim=self.D, head_v_dim=self.D,
                cols=(0, ql // TILE, (2 * ql) // TILE),
                a_col=(5 * ql) // TILE, b_col=(5 * ql) // TILE,
                raw_gates=([0.0] * hl, [0.0] * hl),
                gate=all6_3d, gate_col=(4 * ql) // TILE,
                norm_weight=self.o_norm_w_3d, norm_eps=self.eps,
                out_dtype=ttnn.bfloat16,
                kda={"f_col": 3 * ql, "dt_bias": self.dt_bias_cpu_f32, "a": self.exp_a_list},
            )
            ttnn.deallocate(x_kda); ttnn.deallocate(all6)
            from tt_strata.kernels import strata_moe as _sm
            y_part = tp4.local_linear(ttnn.reshape(o_3d, (1, 1, 1, ql)), self.w_o, fid, mc=_sm.ccl_mem_cfg())
            ttnn.deallocate(o_3d)
            if not reduce:
                return ops.rows(y_part, 1)
            return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), 1)
        qkv, f, g, b = self._proj_all_local(x1)
        if not reduce and self.head_parallel and self.use_fused_kda:
            o_3d = self._run_fused_kda_chunk(ops.rows(qkv, 1), ops.rows(f, 1), ops.rows(g, 1), ops.rows(b, 1), 1, is_prefill=False)
            ttnn.deallocate(qkv); ttnn.deallocate(f); ttnn.deallocate(g); ttnn.deallocate(b)
            from tt_strata.kernels import strata_moe as _sm
            y_part = tp4.local_linear(ttnn.reshape(o_3d, (1, 1, 1, self.qkv_loc)), self.w_o, ops.fidelity_for(self.fmt), mc=_sm.ccl_mem_cfg())
            ttnn.deallocate(o_3d)
            return ops.rows(y_part, 1)
        out = self._step_from_qkv_fg_b(ops.rows(qkv, 1), ops.rows(f, 1), ops.rows(g, 1), ops.rows(b, 1))
        ttnn.deallocate(qkv); ttnn.deallocate(f); ttnn.deallocate(g); ttnn.deallocate(b)
        return out

    def prefill(self, x, real_n: int, *, pos_start: int = 0):
        """Exact chunked (R=28) causal KDA prefill over x [1, 1, t_pad, H].

        The first piece of a prompt (pos_start 0) starts from an empty state, later ones go on from it. All t_pad rows
        run, because the kernels are compiled for the number of rows in a chunk; padded rows leave the state alone.
        """
        import ttnn
        from tensix_runner import ops
        from .prompt_pieces import set_padded_rows

        if pos_start == 0:
            z_st = ttnn.zeros_like(self.state); ttnn.copy(z_st, self.state); ttnn.deallocate(z_st)
            for slot in self.conv_ring:
                zs = ttnn.zeros_like(slot); ttnn.copy(zs, slot); ttnn.deallocate(zs)
            if self.conv_state_3d is not None:
                zc = ttnn.zeros_like(self.conv_state_3d); ttnn.copy(zc, self.conv_state_3d); ttnn.deallocate(zc)

        t = int(x.shape[-2])
        x_in = x if self.use_fused_kda else ops.rows(x, real_n)
        qkv_all, f_all, g_all, b_all = self._proj_all_local(x_in)

        if self.use_fused_kda:
            # Chunked R=28 native multicore KDA prefill (19 launches for pp512 instead of 512!)
            ql = self.qkv_loc
            b_w = int(b_all.shape[-1])
            # sigmoid(-1e4) is 0 in both gates: no decay and no update from a padded row.
            f_all, b_all = set_padded_rows([f_all, b_all], real_n, -1e4, self.dev, self.chips)
            qkv_rm = ttnn.to_layout(qkv_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qkv_all)
            conv_after = None
            if real_n < t:
                # The convolution's memory: the last three real rows, which may reach back into the piece before.
                before = ttnn.to_layout(ttnn.reshape(self.conv_state_3d, (1, 1, 3, 3 * ql)), ttnn.ROW_MAJOR_LAYOUT)
                rows_rm = ttnn.concat([before, qkv_rm], dim=2); ttnn.deallocate(before)
                last_rm = ttnn.slice(rows_rm, [0, 0, real_n, 0], [1, 1, real_n + 3, 3 * ql]); ttnn.deallocate(rows_rm)
                conv_after = ttnn.reshape(ttnn.to_layout(last_rm, ttnn.TILE_LAYOUT), (1, 3, 3 * ql)); ttnn.deallocate(last_rm)
            f_rm = ttnn.to_layout(f_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(f_all)
            g_rm = ttnn.to_layout(g_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(g_all)
            b_rm = ttnn.to_layout(b_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(b_all)
            o_rm_chunks = []
            CHUNK = 28
            for s0 in range(0, t, CHUNK):
                s1 = min(t, s0 + CHUNK)
                R = s1 - s0
                qc = ttnn.to_layout(ttnn.slice(qkv_rm, [0, 0, s0, 0], [1, 1, s1, 3 * ql]), ttnn.TILE_LAYOUT)
                fc = ttnn.to_layout(ttnn.slice(f_rm, [0, 0, s0, 0], [1, 1, s1, ql]), ttnn.TILE_LAYOUT)
                gc = ttnn.to_layout(ttnn.slice(g_rm, [0, 0, s0, 0], [1, 1, s1, ql]), ttnn.TILE_LAYOUT)
                bc = ttnn.to_layout(ttnn.slice(b_rm, [0, 0, s0, 0], [1, 1, s1, b_w]), ttnn.TILE_LAYOUT)
                o_3d = self._run_fused_kda_chunk(qc, fc, gc, bc, R, is_prefill=True)
                ttnn.deallocate(qc); ttnn.deallocate(fc); ttnn.deallocate(gc); ttnn.deallocate(bc)
                o_rm = ttnn.to_layout(ttnn.reshape(o_3d, (1, 1, R, ql)), ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(o_3d)
                o_rm_chunks.append(o_rm)
            ttnn.deallocate(qkv_rm); ttnn.deallocate(f_rm); ttnn.deallocate(g_rm); ttnn.deallocate(b_rm)
            if conv_after is not None:
                ttnn.copy(conv_after, self.conv_state_3d); ttnn.deallocate(conv_after)
            o_rm_all = _concat_chunked(o_rm_chunks, dim=2, chunk=16)
            o_tile = ttnn.to_layout(o_rm_all, ttnn.TILE_LAYOUT); ttnn.deallocate(o_rm_all)
            out = self._finish_o_proj(o_tile, t)
            ttnn.deallocate(o_tile)
            return out

        outs = []
        for r in range(real_n):
            qr = ttnn.slice(qkv_all, [0, 0, r, 0], [1, 1, r + 1, 3 * self.qkv_dim])
            fr = ttnn.slice(f_all, [0, 0, r, 0], [1, 1, r + 1, self.qkv_dim])
            gr = ttnn.slice(g_all, [0, 0, r, 0], [1, 1, r + 1, self.qkv_dim])
            br = ttnn.slice(b_all, [0, 0, r, 0], [1, 1, r + 1, self.H])
            outs.append(self._step_from_qkv_fg_b(qr, fr, gr, br))
            ttnn.deallocate(qr); ttnn.deallocate(fr); ttnn.deallocate(gr); ttnn.deallocate(br)
        ttnn.deallocate(qkv_all); ttnn.deallocate(f_all); ttnn.deallocate(g_all); ttnn.deallocate(b_all)

        out = _concat_chunked(outs, dim=2, chunk=16)
        if real_n < t:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, t - real_n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT); ttnn.deallocate(rm)
        return ops.rows(out, t)


class BlackholeAbsorbedMLA:
    """Absorbed-KV Multi-Head Latent Attention (17.8x smaller KV cache!).

    Supports BOTH:
      - Ling-3.2-air: direct q_proj, kv_lora=512, qk_nope=128, qk_rope=64, v=128, head-wise sigmoid g_proj
      - GLM-5.3-Flash: q_a/q_b LoRA, kv_lora=512, qk_nope=256, qk_rope=0 (pure NoPE!), v=256
    """

    def __init__(
        self,
        dev,
        chips: int,
        *,
        n_heads: int,
        kv_lora_rank: int,
        qk_nope_dim: int,
        qk_rope_dim: int,
        v_dim: int,
        max_seq: int,
        eps: float,
        w_kv_a, kv_a_norm_w, w_kv_b, w_o,
        w_q=None, w_qa=None, qa_norm_w=None, w_qb=None,
        w_g_head=None,
        rope_theta: float = 6000000.0,
        rope_interleave: bool = False,
        fmt: str = "bfp8",
    ):
        import ttnn
        from tensix_runner import ops

        self.dev = dev
        self.chips = int(chips)
        self.n_heads = int(n_heads)
        self.kv_lora = int(kv_lora_rank)
        self.qk_nope = int(qk_nope_dim)
        self.qk_rope = int(qk_rope_dim)
        self.qk_dim = self.qk_nope + self.qk_rope
        self.v_dim = int(v_dim)
        self.max_seq = int(max_seq)
        self.eps = float(eps)
        self.fmt = fmt
        self.scaling = float(self.qk_dim ** -0.5)
        kw = _rep_kw(dev, self.chips)
        from . import bh_tp4_ops as tp4

        self.head_parallel = (
            self.chips > 1
            and (self.n_heads % self.chips == 0)
            and ((self.n_heads // self.chips) * self.qk_dim % TILE == 0)
            and ((self.n_heads // self.chips) * self.v_dim % TILE == 0)
        )
        self.h_loc = self.n_heads // self.chips if self.head_parallel else self.n_heads

        # Fold interleaved RoPE channel permutation [0,2,...,r-2, 1,3,...,r-1] once at load time
        # so runtime uses fast NeoX split-half rotation with mathematically identical q_rot . k_rot!
        if self.qk_rope > 0 and rope_interleave:
            perm = torch.cat([torch.arange(0, self.qk_rope, 2), torch.arange(1, self.qk_rope, 2)])
            if w_q is not None:
                wq_v = w_q.reshape(self.n_heads, self.qk_dim, -1).clone()
                wq_v[:, self.qk_nope :, :] = wq_v[:, self.qk_nope :, :][:, perm, :]
                w_q = wq_v.reshape(-1, w_q.shape[-1]).contiguous()
            if w_qb is not None:
                wqb_v = w_qb.reshape(self.n_heads, self.qk_dim, -1).clone()
                wqb_v[:, self.qk_nope :, :] = wqb_v[:, self.qk_nope :, :][:, perm, :]
                w_qb = wqb_v.reshape(-1, w_qb.shape[-1]).contiguous()
            wkva_v = w_kv_a.clone()
            wkva_v[self.kv_lora :, :] = wkva_v[self.kv_lora :, :][perm, :]
            w_kv_a = wkva_v.contiguous()

        if self.head_parallel:
            self.w_q = tp4.sharded_col_matrix(dev, w_q, fmt, self.chips) if w_q is not None else None
            self.w_qa = tp4.replicated_matrix(dev, w_qa, fmt, self.chips) if w_qa is not None else None
            self.qa_norm_w = ops.norm_weight(dev, qa_norm_w, offset=0.0) if qa_norm_w is not None else None
            self.w_qb = tp4.sharded_col_matrix(dev, w_qb, fmt, self.chips) if w_qb is not None else None
            self.w_kv_a = tp4.replicated_matrix(dev, w_kv_a, fmt, self.chips)
            self.kv_a_norm_w = ops.norm_weight(dev, kv_a_norm_w, offset=0.0)
            self.w_g_head = tp4.sharded_col_padded_matrix(dev, w_g_head, "bf16", self.chips) if w_g_head is not None else None
            self.w_o = tp4.sharded_row_matrix(dev, w_o, fmt, self.chips)
        else:
            self.w_q = ops.matrix(dev, w_q, fmt, kernel=False) if w_q is not None else None
            self.w_qa = ops.matrix(dev, w_qa, fmt, kernel=False) if w_qa is not None else None
            self.qa_norm_w = ops.norm_weight(dev, qa_norm_w, offset=0.0) if qa_norm_w is not None else None
            self.w_qb = ops.matrix(dev, w_qb, fmt, kernel=False) if w_qb is not None else None
            self.w_kv_a = ops.matrix(dev, w_kv_a, fmt, kernel=False)
            self.kv_a_norm_w = ops.norm_weight(dev, kv_a_norm_w, offset=0.0)
            self.w_g_head = ops.matrix(dev, w_g_head, "bf16", kernel=False) if w_g_head is not None else None
            self.w_o = ops.matrix(dev, w_o, fmt, kernel=False)

        # Pre-split kv_b_proj into W_uk [1, h_loc, qk_nope, kv_lora] and W_uv_T [1, h_loc, kv_lora, v_dim]
        kv_b = w_kv_b.float().reshape(self.n_heads, self.qk_nope + self.v_dim, self.kv_lora)
        w_uk = kv_b[:, : self.qk_nope, :].to(torch.bfloat16).unsqueeze(0).contiguous()  # [1, H, qk_nope, L]
        w_uv_t = kv_b[:, self.qk_nope :, :].transpose(-1, -2).to(torch.bfloat16).unsqueeze(0).contiguous()  # [1, H, L, V]
        h_kw = {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=1)} if self.head_parallel else kw
        self.w_uk = ttnn.as_tensor(w_uk, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **h_kw)
        self.w_uv_t = ttnn.as_tensor(w_uv_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **h_kw)
        self._causal_masks: dict[int, object] = {}

        import os as _os
        self.use_flash_mla = (_os.environ.get("STRATA_FLASH_MLA", "1") == "1")
        self.mla_alg_mode = None
        self.w_mla_in = self.w_ov = self.w_qakva = self.w_q_abs = None
        if (
            self.use_flash_mla
            and self.head_parallel
            and _os.environ.get("STRATA_MLA_ALGEBRAIC_FUSE", "0") == "1"
            and self.kv_lora == 512
            and self.h_loc <= 16
        ):
            H_in = int(w_kv_a.shape[1])
            H_out = int(w_o.shape[0])
            w_o_h = w_o.float().reshape(H_out, self.n_heads, self.v_dim)
            w_uv_h = kv_b[:, self.qk_nope :, :].transpose(-1, -2)  # [H, L, V]
            w_uk_h = kv_b[:, : self.qk_nope, :]                     # [H, D_nope, L]
            ov_ranks = []
            for r in range(self.chips):
                h0, h1 = r * self.h_loc, (r + 1) * self.h_loc
                ov_r = torch.einsum("ohv,hlv->ohl", w_o_h[:, h0:h1, :], w_uv_h[h0:h1]).reshape(H_out, self.h_loc * self.kv_lora).to(torch.bfloat16).contiguous()
                ov_ranks.append(ov_r)
            if w_q is not None and self.qk_rope == 64:
                # Ling-3.2 6-op Algebraic Fused MLA!
                wq_h = w_q.float().reshape(self.n_heads, self.qk_dim, H_in)
                wq_nope = wq_h[:, : self.qk_nope, :]
                wq_rope = wq_h[:, self.qk_nope :, :]
                wq_abs = torch.einsum("hdl,hdH->hlH", w_uk_h, wq_nope)  # [H, L, H_in]
                wq_cat = torch.cat([wq_abs, wq_rope], dim=1)            # [H, L+R, H_in]
                in_ranks = []
                wkva_bf = w_kv_a.to(torch.bfloat16)
                for r in range(self.chips):
                    h0, h1 = r * self.h_loc, (r + 1) * self.h_loc
                    parts = [wq_cat[h0:h1].reshape(self.h_loc * (self.kv_lora + self.qk_rope), H_in).to(torch.bfloat16), wkva_bf]
                    if w_g_head is not None:
                        wg_pad = torch.zeros((TILE, H_in), dtype=torch.bfloat16)
                        wg_pad[: self.h_loc] = w_g_head[h0:h1].to(torch.bfloat16)
                        parts.append(wg_pad)
                    in_ranks.append(torch.cat(parts, dim=0).contiguous())
                self.w_mla_in = tp4.sharded_col_ranks(dev, in_ranks, fmt, self.chips, force_stock=True)
                self.w_ov = tp4.sharded_row_ranks(dev, ov_ranks, fmt, self.chips, force_stock=True)
                self.mla_alg_mode = "ling32"
            elif w_qa is not None and w_qb is not None and self.qk_rope == 0:
                # GLM-5.3 pure-NoPE 7-op Algebraic Fused MLA!
                q_lora = int(w_qa.shape[0])
                self.q_lora = q_lora
                wqb_h = w_qb.float().reshape(self.n_heads, self.qk_nope, q_lora)
                wq_abs = torch.einsum("hdl,hdQ->hlQ", w_uk_h, wqb_h)  # [H, L, q_lora]
                qabs_ranks = []
                for r in range(self.chips):
                    h0, h1 = r * self.h_loc, (r + 1) * self.h_loc
                    qabs_ranks.append(wq_abs[h0:h1].reshape(self.h_loc * self.kv_lora, q_lora).to(torch.bfloat16).contiguous())
                self.w_qakva = tp4.replicated_matrix(dev, torch.cat([w_qa.to(torch.bfloat16), w_kv_a.to(torch.bfloat16)], dim=0).contiguous(), fmt, self.chips)
                self.w_q_abs = tp4.sharded_col_ranks(dev, qabs_ranks, fmt, self.chips, force_stock=False)
                self.w_ov = tp4.sharded_row_ranks(dev, ov_ranks, fmt, self.chips, force_stock=False)
                self.mla_alg_mode = "glm53" 
        self.k_cache_dim = self.kv_lora + self.qk_rope
        if self.use_flash_mla:
            self.kv_cache = ttnn.zeros(
                [1, 1, self.max_seq, self.k_cache_dim], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.kv_shard = ttnn.create_sharded_memory_config(
                shape=(TILE, self.k_cache_dim),
                core_grid=ops.user_grid(dev, 1),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self._flash_sdpa_cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                q_chunk_size=0,
                k_chunk_size=128,
                exp_approx_mode=False,
            )
            self.c_kv = self.kv_cache if self.qk_rope == 0 else None
            self.c_kv_shard = self.kv_shard if self.qk_rope == 0 else None
            self.k_pe = None
            self.k_pe_shard = None
        else:
            self.kv_cache = None
            self.kv_shard = None
            self._flash_sdpa_cfg = None
            # Compressed KV cache: ONLY [1, 1, max_seq, kv_lora] (+ [1, 1, max_seq, qk_rope] if qk_rope > 0)!
            self.c_kv = ttnn.zeros([1, 1, self.max_seq, self.kv_lora], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.c_kv_shard = ttnn.create_sharded_memory_config(
                shape=(TILE, self.kv_lora),
                core_grid=ops.user_grid(dev, 1),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self.k_pe = (
                ttnn.zeros([1, 1, self.max_seq, self.qk_rope], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if self.qk_rope > 0 else None
            )
            self.k_pe_shard = (
                ttnn.create_sharded_memory_config(
                    shape=(TILE, self.qk_rope),
                    core_grid=ops.user_grid(dev, 1),
                    strategy=ttnn.ShardStrategy.HEIGHT,
                    orientation=ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                )
                if self.qk_rope > 0 else None
            )
        # Precomputed NeoX split-half RoPE tables [max_seq, qk_rope] (interleave already folded into weights above!)
        self.cos_tab = self.sin_tab = None
        if self.qk_rope > 0:
            inv = 1.0 / (rope_theta ** (torch.arange(0, self.qk_rope, 2, dtype=torch.float32) / self.qk_rope))
            ang = torch.arange(self.max_seq, dtype=torch.float32)[:, None] * inv[None, :]
            cos_f = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)
            sin_f = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)
            self.rope_interleave = False
            self.cos_tab = ttnn.as_tensor(cos_f.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
            self.sin_tab = ttnn.as_tensor(sin_f.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)

    def _rotate(self, x_1_h_s_r, cos_1_1_s_r, sin_1_1_s_r):
        import ttnn
        r = self.qk_rope
        half = r // 2
        if not self.rope_interleave and (half % TILE == 0):
            h_dim, s_dim = int(x_1_h_s_r.shape[1]), int(x_1_h_s_r.shape[2])
            x1 = ttnn.slice(x_1_h_s_r, [0, 0, 0, 0], [1, h_dim, s_dim, half])
            x2 = ttnn.slice(x_1_h_s_r, [0, 0, 0, half], [1, h_dim, s_dim, r])
            neg_x2 = ttnn.neg(x2); ttnn.deallocate(x2)
            rot = ttnn.concat([neg_x2, x1], dim=3)
            ttnn.deallocate(x1); ttnn.deallocate(neg_x2)
        elif not self.rope_interleave:
            x_rm = ttnn.to_layout(x_1_h_s_r, ttnn.ROW_MAJOR_LAYOUT)
            x1 = ttnn.slice(x_rm, [0, 0, 0, 0], [1, x_rm.shape[1], x_rm.shape[2], half])
            x2 = ttnn.slice(x_rm, [0, 0, 0, half], [1, x_rm.shape[1], x_rm.shape[2], r])
            neg_x2 = ttnn.neg(ttnn.to_layout(x2, ttnn.TILE_LAYOUT))
            rot_rm = ttnn.concat([ttnn.to_layout(neg_x2, ttnn.ROW_MAJOR_LAYOUT), x1], dim=3)
            ttnn.deallocate(x1); ttnn.deallocate(x2); ttnn.deallocate(neg_x2); ttnn.deallocate(x_rm)
            rot = ttnn.to_layout(rot_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(rot_rm)
        else:
            # Interleaved pairs: reshape (..., half, 2) -> [-x2, x1]
            # Even simpler: fold pair-swap permutation once at weight load time!
            raise NotImplementedError("Fold rope_interleave permutation into q_proj/kv_a_proj at load time!")
        t1 = ttnn.multiply(x_1_h_s_r, cos_1_1_s_r)
        t2 = ttnn.multiply(rot, sin_1_1_s_r); ttnn.deallocate(rot)
        out = ttnn.add(t1, t2); ttnn.deallocate(t1); ttnn.deallocate(t2)
        return out

    def _q_proj(self, x):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        fid = ops.fidelity_for(self.fmt)
        lin = tp4.local_linear if self.head_parallel else ops.linear
        if self.w_q is not None:
            return lin(x, self.w_q, fid)
        qa = lin(x, self.w_qa, fid)
        qn = tp4.fast_rms_norm(qa, self.qa_norm_w, self.eps); ttnn.deallocate(qa)
        qb = lin(qn, self.w_qb, fid); ttnn.deallocate(qn)
        return qb

    def decode(self, x_row, cur_pos, idx_pos, mask_row_tile, *, cos_row=None, sin_row=None, reduce: bool = True):
        """1-token trace-safe Absorbed MLA decode using in-place kv_cache update (1 CCL when head_parallel!)."""
        import os as _os, sys as _sys
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        hl = self.h_loc
        lin = tp4.local_linear if self.head_parallel else ops.linear
        x1 = ops.rows(x_row, 1)

        if self.mla_alg_mode == "ling32":
            from tt_strata.kernels import bh_fast_aux as fa
            from . import paths as _paths
            _paths.ensure_kernels_on_path()
            from attention import prep as att_prep
            fid = ops.fidelity_for(self.fmt)
            all_in = tp4.local_linear(x1, self.w_mla_in, fid, mc=ttnn.L1_MEMORY_CONFIG)
            own_cs = (cos_row is None or sin_row is None)
            if own_cs:
                cos_r = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.cos_tab, layout=ttnn.TILE_LAYOUT))
                sin_r = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.sin_tab, layout=ttnn.TILE_LAYOUT))
            else:
                cos_r, sin_r = cos_row, sin_row
            q_in, kv_sh = fa.mla_prep_pack(
                all_in, cos_r, sin_r, self.kv_a_norm_w, self.eps, self.kv_shard,
                h_loc=hl, kv_lora=self.kv_lora, qk_rope=self.qk_rope,
            )
            if own_cs:
                ttnn.deallocate(cos_r); ttnn.deallocate(sin_r)
            ttnn.experimental.paged_update_cache(self.kv_cache, kv_sh, update_idxs_tensor=cur_pos)
            ttnn.deallocate(kv_sh)
            ck = ops.compute_config(_os.environ.get("STRATA_MLA_FID", "hifi2"), matmul=True, device=self.dev)
            ctx = ttnn.transformer.flash_multi_latent_attention_decode(
                q_in, self.kv_cache, head_dim_v=self.kv_lora, cur_pos_tensor=cur_pos,
                is_causal=True, scale=self.scaling,
                program_config=self._flash_sdpa_cfg, compute_kernel_config=ck,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(q_in)
            if self.w_g_head is not None:
                flat = att_prep.gated_join(
                    ctx, all_in, heads=hl, head_dim=self.kv_lora,
                    gate_mode="scalar", gate_offset=(hl * self.k_cache_dim + self.k_cache_dim) // TILE,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            else:
                flat = att_prep.gated_join(ctx, None, heads=hl, head_dim=self.kv_lora, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(ctx); ttnn.deallocate(all_in)
            from tt_strata.kernels import strata_moe as _sm
            y_part = tp4.local_linear(flat, self.w_ov, fid, mc=_sm.ccl_mem_cfg())
            ttnn.deallocate(flat)
            if not reduce:
                return ops.rows(y_part, 1)
            return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), 1)

        if self.mla_alg_mode == "glm53":
            from tt_strata.kernels import bh_fast_aux as fa
            from . import paths as _paths
            _paths.ensure_kernels_on_path()
            from attention import prep as att_prep
            fid = ops.fidelity_for(self.fmt)
            qa_kva = tp4.local_linear(x1, self.w_qakva, fid, mc=ttnn.L1_MEMORY_CONFIG)
            qa_n, kv_sh = fa.glm53_mla_norms(qa_kva, self.qa_norm_w, self.kv_a_norm_w, self.eps, self.kv_shard, qa_dim=self.q_lora, kv_lora=self.kv_lora)
            ttnn.deallocate(qa_kva)
            ttnn.experimental.paged_update_cache(self.kv_cache, kv_sh, update_idxs_tensor=cur_pos)
            ttnn.deallocate(kv_sh)
            q_abs_flat = tp4.local_linear(qa_n, self.w_q_abs, fid, mc=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(qa_n)
            q_in = fa.pack_rows_mla(q_abs_flat, h_loc=hl, head_dim=self.kv_lora)
            ttnn.deallocate(q_abs_flat)
            ck = ops.compute_config(_os.environ.get("STRATA_MLA_FID", "hifi2"), matmul=True, device=self.dev)
            ctx = ttnn.transformer.flash_multi_latent_attention_decode(
                q_in, self.kv_cache, head_dim_v=self.kv_lora, cur_pos_tensor=cur_pos,
                is_causal=True, scale=self.scaling,
                program_config=self._flash_sdpa_cfg, compute_kernel_config=ck,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(q_in)
            flat = att_prep.gated_join(ctx, None, heads=hl, head_dim=self.kv_lora, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(ctx)
            from tt_strata.kernels import strata_moe as _sm
            y_part = tp4.local_linear(flat, self.w_ov, fid, mc=_sm.ccl_mem_cfg())
            ttnn.deallocate(flat)
            if not reduce:
                return ops.rows(y_part, 1)
            return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), 1)
        q_flat = ops.rows(self._q_proj(x1), 1)
        q_rm = ttnn.to_layout(q_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_flat)
        q_h_rm = ttnn.reshape(q_rm, (1, hl, 1, self.qk_dim))
        q_nope_rm = ttnn.slice(q_h_rm, [0, 0, 0, 0], [1, hl, 1, self.qk_nope])
        q_nope = ttnn.to_layout(q_nope_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(q_nope_rm)
        q_rope = None
        if self.qk_rope > 0:
            q_rope_rm = ttnn.slice(q_h_rm, [0, 0, 0, self.qk_nope], [1, hl, 1, self.qk_dim])
            q_rope = ttnn.to_layout(q_rope_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(q_rope_rm)
        ttnn.deallocate(q_rm)

        kv_a = ops.rows(lin(x1, self.w_kv_a, ops.fidelity_for(self.fmt)), 1)
        if self.use_flash_mla:
            if self.qk_rope == 0:
                c_new = tp4.fast_rms_norm(kv_a, self.kv_a_norm_w, self.eps); ttnn.deallocate(kv_a)
                kv_sh = ttnn.interleaved_to_sharded(c_new, self.kv_shard); ttnn.deallocate(c_new)
                ttnn.experimental.paged_update_cache(self.kv_cache, kv_sh, update_idxs_tensor=cur_pos)
                ttnn.deallocate(kv_sh)
            else:
                c_raw = ttnn.slice(kv_a, [0, 0, 0, 0], [1, 1, 1, self.kv_lora])
                k_pe_raw = ttnn.slice(kv_a, [0, 0, 0, self.kv_lora], [1, 1, 1, self.kv_lora + self.qk_rope])
                ttnn.deallocate(kv_a)
                c_new = tp4.fast_rms_norm(c_raw, self.kv_a_norm_w, self.eps, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(c_raw)
                cos = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.cos_tab, layout=ttnn.TILE_LAYOUT))
                sin = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.sin_tab, layout=ttnn.TILE_LAYOUT))
                q_rope_rot = self._rotate(q_rope, cos, sin); ttnn.deallocate(q_rope); q_rope = q_rope_rot
                k_pe_rot = self._rotate(k_pe_raw, cos, sin); ttnn.deallocate(k_pe_raw); ttnn.deallocate(cos); ttnn.deallocate(sin)
                kv_new = ttnn.concat([c_new, k_pe_rot], dim=-1); ttnn.deallocate(c_new); ttnn.deallocate(k_pe_rot)
                kv_sh = ttnn.interleaved_to_sharded(kv_new, self.kv_shard); ttnn.deallocate(kv_new)
                ttnn.experimental.paged_update_cache(self.kv_cache, kv_sh, update_idxs_tensor=cur_pos)
                ttnn.deallocate(kv_sh)

            import os as _os
            ck = ops.compute_config(_os.environ.get("STRATA_MLA_FID", "hifi2"), matmul=True, device=self.dev)
            q_abs = ttnn.matmul(q_nope, self.w_uk, compute_kernel_config=ck); ttnn.deallocate(q_nope)
            if self.qk_rope > 0:
                q_cat = ttnn.concat([q_abs, q_rope], dim=-1); ttnn.deallocate(q_abs); ttnn.deallocate(q_rope)
            else:
                q_cat = q_abs
            q_cat_rm = ttnn.to_layout(q_cat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_cat)
            q_in = ttnn.to_layout(ttnn.reshape(q_cat_rm, (1, 1, hl, self.k_cache_dim)), ttnn.TILE_LAYOUT); ttnn.deallocate(q_cat_rm)
            ctx_11hl = ttnn.transformer.flash_multi_latent_attention_decode(
                q_in, self.kv_cache, head_dim_v=self.kv_lora, cur_pos_tensor=cur_pos,
                is_causal=True, scale=self.scaling,
                program_config=self._flash_sdpa_cfg, compute_kernel_config=ck,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(q_in)
            ctx_rm = ttnn.to_layout(ctx_11hl, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ctx_11hl)
            ctx_lat = ttnn.to_layout(ttnn.reshape(ctx_rm, (1, hl, 1, self.kv_lora)), ttnn.TILE_LAYOUT); ttnn.deallocate(ctx_rm)
        else:
            kv_rm = ttnn.to_layout(kv_a, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(kv_a)
            c_raw = ttnn.to_layout(ttnn.slice(kv_rm, [0, 0, 0, 0], [1, 1, 1, self.kv_lora]), ttnn.TILE_LAYOUT)
            c_new = tp4.fast_rms_norm(c_raw, self.kv_a_norm_w, self.eps, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(c_raw)
            c_sh = ttnn.interleaved_to_sharded(c_new, self.c_kv_shard); ttnn.deallocate(c_new)
            ttnn.experimental.paged_update_cache(self.c_kv, c_sh, update_idxs_tensor=cur_pos)
            ttnn.deallocate(c_sh)

            if self.qk_rope > 0:
                k_pe_raw = ttnn.to_layout(ttnn.slice(kv_rm, [0, 0, 0, self.kv_lora], [1, 1, 1, self.kv_lora + self.qk_rope]), ttnn.TILE_LAYOUT)
                cos = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.cos_tab, layout=ttnn.TILE_LAYOUT))
                sin = ttnn.unsqueeze_to_4D(ttnn.embedding(idx_pos, self.sin_tab, layout=ttnn.TILE_LAYOUT))
                q_rope_rot = self._rotate(q_rope, cos, sin); ttnn.deallocate(q_rope); q_rope = q_rope_rot
                k_pe_rot = self._rotate(k_pe_raw, cos, sin); ttnn.deallocate(k_pe_raw); ttnn.deallocate(cos); ttnn.deallocate(sin)
                k_sh = ttnn.interleaved_to_sharded(k_pe_rot, self.k_pe_shard); ttnn.deallocate(k_pe_rot)
                ttnn.experimental.paged_update_cache(self.k_pe, k_sh, update_idxs_tensor=cur_pos)
                ttnn.deallocate(k_sh)
            ttnn.deallocate(kv_rm)

            import os as _os
            ck = ops.compute_config(_os.environ.get("STRATA_MLA_FID", "hifi4"), matmul=True, device=self.dev)
            q_abs = ttnn.matmul(q_nope, self.w_uk, compute_kernel_config=ck); ttnn.deallocate(q_nope)
            scores = ttnn.matmul(q_abs, self.c_kv, transpose_b=True, compute_kernel_config=ck); ttnn.deallocate(q_abs)
            if self.qk_rope > 0:
                sc_pe = ttnn.matmul(q_rope, self.k_pe, transpose_b=True, compute_kernel_config=ck); ttnn.deallocate(q_rope)
                sc2 = ttnn.add(scores, sc_pe); ttnn.deallocate(scores); ttnn.deallocate(sc_pe); scores = sc2
            scores = ttnn.multiply(scores, self.scaling)
            masked = ttnn.add(scores, mask_row_tile); ttnn.deallocate(scores)
            probs = ttnn.softmax(masked, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4")); ttnn.deallocate(masked)

            ctx_lat = ttnn.matmul(probs, self.c_kv, compute_kernel_config=ck); ttnn.deallocate(probs)
        ctx_v = ttnn.matmul(ctx_lat, self.w_uv_t, compute_kernel_config=ck); ttnn.deallocate(ctx_lat)
        if self.w_g_head is not None:
            g = ttnn.sigmoid(ops.rows(lin(x1, self.w_g_head, "hifi4"), 1))
            g_rm = ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(g)
            if int(g_rm.shape[-1]) != hl:
                g_rm2 = ttnn.slice(g_rm, [0, 0, 0, 0], [1, 1, 1, hl]); ttnn.deallocate(g_rm); g_rm = g_rm2
            g_h = ttnn.to_layout(ttnn.reshape(g_rm, (1, hl, 1, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(g_rm)
            cv2 = ttnn.multiply(ctx_v, g_h); ttnn.deallocate(ctx_v); ttnn.deallocate(g_h); ctx_v = cv2

        cv_rm = ttnn.to_layout(ctx_v, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ctx_v)
        flat = ttnn.to_layout(ttnn.reshape(cv_rm, (1, 1, 1, hl * self.v_dim)), ttnn.TILE_LAYOUT); ttnn.deallocate(cv_rm)
        if self.head_parallel and not reduce:
            from tt_strata.kernels import strata_moe as _sm
            out = tp4.local_linear(flat, self.w_o, ops.fidelity_for(self.fmt), mc=_sm.ccl_mem_cfg())
            ttnn.deallocate(flat)
            return ops.rows(out, 1)
        out = lin(flat, self.w_o, ops.fidelity_for(self.fmt))
        ttnn.deallocate(flat)
        if self.head_parallel:
            out = tp4.reduce_sum_mesh(out, self.chips)
        return ops.rows(out, 1)

    def _make_causal_mask(self, t_pad: int):
        import ttnn
        m = torch.full((1, 1, t_pad, t_pad), -1e4, dtype=torch.bfloat16)
        m.triu_(diagonal=1)
        # Zero out lower triangle + diagonal (triu_(1) kept upper>0 as -1e4 and lower<=0 as 0!)
        return ttnn.from_torch(
            m.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw(self.dev, self.chips),
        )

    def _get_causal_mask(self, t_pad: int):
        if t_pad not in self._causal_masks:
            self._causal_masks[t_pad] = self._make_causal_mask(t_pad)
        return self._causal_masks[t_pad]

    def prefill(self, x, real_n: int, mask_tab, *, pos_start: int = 0, mask=None):
        """Batched causal absorbed-MLA prefill populating c_kv (and k_pe) in-place in ONE pass!

        From the second piece of a prompt on, `mask` ([1, 1, rows, max_seq], see `later_piece_mask`) hides what follows
        and the attention reads the cache.
        """
        assert (mask is not None) == (pos_start > 0), (pos_start, mask is not None)
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        hl = self.h_loc
        t_pad = int(x.shape[-2])
        lin = tp4.local_linear if self.head_parallel else ops.linear
        fid = ops.fidelity_for(self.fmt)
        ck = ops.compute_config("hifi4", matmul=True, device=self.dev)

        # 1) Batched Q & KV_a projections over all t_pad rows at once!
        q_flat = self._q_proj(x)  # [1, 1, t_pad, hl * qk_dim]
        q_rm = ttnn.to_layout(q_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_flat)
        q_t_rm = ttnn.transpose(ttnn.reshape(q_rm, (1, t_pad, hl, self.qk_dim)), 1, 2)  # [1, hl, t_pad, qk_dim]
        ttnn.deallocate(q_rm)
        q_nope = ttnn.to_layout(ttnn.slice(q_t_rm, [0, 0, 0, 0], [1, hl, t_pad, self.qk_nope]), ttnn.TILE_LAYOUT)
        q_rope = None
        if self.qk_rope > 0:
            q_rope = ttnn.to_layout(ttnn.slice(q_t_rm, [0, 0, 0, self.qk_nope], [1, hl, t_pad, self.qk_dim]), ttnn.TILE_LAYOUT)
        ttnn.deallocate(q_t_rm)

        kv_a = lin(x, self.w_kv_a, fid)
        kv_rm = ttnn.to_layout(kv_a, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(kv_a)
        c_raw = ttnn.to_layout(ttnn.slice(kv_rm, [0, 0, 0, 0], [1, 1, t_pad, self.kv_lora]), ttnn.TILE_LAYOUT)
        c_new = ops.rms_norm(c_raw, self.kv_a_norm_w, self.eps); ttnn.deallocate(c_raw)  # [1, 1, t_pad, kv_lora]
        if not self.use_flash_mla:
            ttnn.fill_cache(self.c_kv, c_new, 0, update_idx=pos_start)
        elif self.qk_rope == 0:
            ttnn.fill_cache(self.kv_cache, c_new, 0, update_idx=pos_start)

        k_pe_rot = None
        if self.qk_rope > 0:
            k_pe_raw = ttnn.to_layout(ttnn.slice(kv_rm, [0, 0, 0, self.kv_lora], [1, 1, t_pad, self.kv_lora + self.qk_rope]), ttnn.TILE_LAYOUT)
            pos_t = ttnn.from_torch(
                torch.arange(pos_start, pos_start + t_pad, dtype=torch.int32).reshape(1, t_pad),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw(self.dev, self.chips),
            )
            cos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_t, self.cos_tab, layout=ttnn.TILE_LAYOUT))
            sin = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_t, self.sin_tab, layout=ttnn.TILE_LAYOUT))
            ttnn.deallocate(pos_t)
            q_rope_rot = self._rotate(q_rope, cos, sin); ttnn.deallocate(q_rope); q_rope = q_rope_rot
            k_pe_rot = self._rotate(k_pe_raw, cos, sin); ttnn.deallocate(k_pe_raw); ttnn.deallocate(cos); ttnn.deallocate(sin)
            if self.use_flash_mla:
                kv_cat = ttnn.concat([c_new, k_pe_rot], dim=-1)
                ttnn.fill_cache(self.kv_cache, kv_cat, 0, update_idx=pos_start)
                ttnn.deallocate(kv_cat)
            else:
                ttnn.fill_cache(self.k_pe, k_pe_rot, 0, update_idx=pos_start)
        ttnn.deallocate(kv_rm)
        if mask is not None:
            ttnn.deallocate(c_new)
            if not self.use_flash_mla:
                c_new, k_all = ttnn.clone(self.c_kv), (ttnn.clone(self.k_pe) if self.qk_rope > 0 else None)
            elif self.qk_rope > 0:
                c_new = ttnn.slice(self.kv_cache, [0, 0, 0, 0], [1, 1, self.max_seq, self.kv_lora])
                k_all = ttnn.slice(self.kv_cache, [0, 0, 0, self.kv_lora], [1, 1, self.max_seq, self.kv_lora + self.qk_rope])
            else:
                c_new, k_all = ttnn.clone(self.kv_cache), None
            if k_pe_rot is not None:
                ttnn.deallocate(k_pe_rot)
            k_pe_rot = k_all

        # 2) Batched Absorbed MLA causal attention across [1, hl, t_pad, t_pad], or the whole cache for a later piece
        q_abs = ttnn.matmul(q_nope, self.w_uk, compute_kernel_config=ck); ttnn.deallocate(q_nope)
        scores = ttnn.matmul(q_abs, c_new, transpose_b=True, compute_kernel_config=ck); ttnn.deallocate(q_abs)
        if self.qk_rope > 0:
            sc_pe = ttnn.matmul(q_rope, k_pe_rot, transpose_b=True, compute_kernel_config=ck)
            ttnn.deallocate(q_rope); ttnn.deallocate(k_pe_rot)
            sc2 = ttnn.add(scores, sc_pe); ttnn.deallocate(scores); ttnn.deallocate(sc_pe); scores = sc2
        scores_s = ttnn.multiply(scores, self.scaling); ttnn.deallocate(scores); scores = scores_s
        if mask is None:
            # Do not permanently cache large (1024/2048) causal masks on every MLA layer.
            own_causal = t_pad > 512
            causal_mask = self._make_causal_mask(t_pad) if own_causal else self._get_causal_mask(t_pad)
            masked = ttnn.add(scores, causal_mask); ttnn.deallocate(scores)
            if own_causal:
                ttnn.deallocate(causal_mask)
        else:
            masked = ttnn.add(scores, mask); ttnn.deallocate(scores)
        probs = ttnn.softmax(masked, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4")); ttnn.deallocate(masked)

        ctx_lat = ttnn.matmul(probs, c_new, compute_kernel_config=ck); ttnn.deallocate(probs); ttnn.deallocate(c_new)
        ctx_v = ttnn.matmul(ctx_lat, self.w_uv_t, compute_kernel_config=ck); ttnn.deallocate(ctx_lat)  # [1, hl, t_pad, v_dim]

        if self.w_g_head is not None:
            g = ttnn.sigmoid(lin(x, self.w_g_head, "hifi4"))  # [1, 1, t_pad, hl or 32]
            g_rm = ttnn.to_layout(g, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(g)
            if int(g_rm.shape[-1]) != hl:
                g_rm2 = ttnn.slice(g_rm, [0, 0, 0, 0], [1, 1, t_pad, hl]); ttnn.deallocate(g_rm); g_rm = g_rm2
            g_ht = ttnn.transpose(g_rm, 1, 3)  # [1, hl, t_pad, 1]
            ttnn.deallocate(g_rm)
            g_tile = ttnn.to_layout(g_ht, ttnn.TILE_LAYOUT); ttnn.deallocate(g_ht)
            cv2 = ttnn.multiply(ctx_v, g_tile); ttnn.deallocate(ctx_v); ttnn.deallocate(g_tile); ctx_v = cv2

        cv_rm = ttnn.to_layout(ctx_v, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ctx_v)
        cv_tr = ttnn.transpose(cv_rm, 1, 2); ttnn.deallocate(cv_rm)  # [1, t_pad, hl, v_dim]
        flat = ttnn.to_layout(ttnn.reshape(cv_tr, (1, 1, t_pad, hl * self.v_dim)), ttnn.TILE_LAYOUT); ttnn.deallocate(cv_tr)
        out = lin(flat, self.w_o, fid); ttnn.deallocate(flat)
        if self.head_parallel:
            out = tp4.reduce_sum_mesh(out, self.chips)
        return ops.rows(out, t_pad)


class BlackholeSinkhornMHC:
    """Blackhole TT-NN Glm5NextTextHyperConnection (hc_mult=4, 20-iter Sinkhorn-Knopp)."""

    def __init__(self, dev, chips: int, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor, *, hc_mult: int = 4, iters: int = 20, hc_eps: float = 1e-6, rms_eps: float = 1e-5, use_fast_aux: bool | None = None):
        import ttnn
        self.dev = dev
        self.chips = chips
        self.hc = int(hc_mult)
        self.iters = int(iters)
        self.hc_eps = float(hc_eps)
        self.rms_eps = float(rms_eps)
        kw = _rep_kw(dev, chips)

        # Pad output width (2+hc)*hc = 24 -> 32 for clean TILE matmul!
        w_out = fn.shape[0]
        pad_c = TILE - w_out
        fn_pad_2d = torch.cat([fn.float(), torch.zeros(pad_c, fn.shape[1])], dim=0).T.contiguous()  # [4*H, 32]
        h_dim = int(fn.shape[1]) // self.hc
        kt_h = h_dim // TILE if (h_dim % TILE == 0) else 0
        fast_aux_supported = (
            self.hc == 4
            and int(fn.shape[1]) % self.hc == 0
            and kt_h > 0
            and ((kt_h % 8 == 0 and kt_h // 8 <= 32) or (kt_h % 4 == 0 and kt_h // 4 <= 32))
        )
        import os as _os
        self.use_fused_mhc = (_os.environ.get("STRATA_FUSED_MHC", "0") == "1" and self.hc == 4 and h_dim == 4096)
        self.fn_sh = None
        if self.use_fused_mhc:
            self.use_fast_aux = False
            fn_perm = fn_pad_2d.reshape(4, 16, 8, 32, 32).permute(1, 0, 2, 3, 4).reshape(1, 1, 16384, 32).contiguous()
            self.fn_sh = ttnn.as_tensor(fn_perm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
            self.fn_t = None
        else:
            if use_fast_aux is None:
                self.use_fast_aux = (_os.environ.get("STRATA_FAST_AUX", "0") == "1" and self.hc == 4 and h_dim == 4096)
            else:
                self.use_fast_aux = bool(use_fast_aux) and fast_aux_supported
            self.fn_fl = None
            # GLM-5.3 qualified BFP8 for its own weights. A caller that asks for the fast path keeps the prompt's BF16.
            fn_dt = ttnn.bfloat8_b if self.use_fast_aux and use_fast_aux is None else ttnn.bfloat16
            self.fn_t = ttnn.as_tensor(fn_pad_2d.reshape(1, 1, fn.shape[1], TILE).contiguous(), dtype=fn_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.fn_t_splits = [
            ttnn.as_tensor(
                fn_pad_2d[s * h_dim : (s + 1) * h_dim].reshape(1, 1, h_dim, TILE).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            for s in range(self.hc)
        ]

        pre_b, post_b, comb_b = base.float().split([self.hc, self.hc, self.hc * self.hc])
        self.pre_s, self.post_s, self.comb_s = [float(v) for v in scale.float().tolist()]
        self.params_rm = None
        if self.hc == 4:
            par = torch.zeros((1, 1, 1, 32), dtype=torch.float32)
            par[0, 0, 0, :24] = base.float()[:24]
            par[0, 0, 0, 24] = self.pre_s
            par[0, 0, 0, 25] = self.post_s
            par[0, 0, 0, 26] = self.comb_s
            par[0, 0, 0, 27] = self.hc_eps
            self.params_rm = ttnn.as_tensor(par.contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.pre_b = ttnn.as_tensor(pre_b.reshape(1, 1, self.hc, 1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.post_b = ttnn.as_tensor(post_b.reshape(1, 1, self.hc, 1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.comb_b = ttnn.as_tensor(comb_b.reshape(1, 1, self.hc, self.hc).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)

    def collapse(self, hyper_4xh):
        """hyper_4xh: [1, 1, hc, H] TILE -> (post [1,1,hc,1], comb_T [1,1,hc,hc], collapsed [1,1,1,H])."""
        import ttnn
        from tensix_runner import ops

        if self.use_fused_mhc and self.fn_sh is not None and self.params_rm is not None:
            from tt_strata.kernels.bh_sinkhorn_mhc import glm53_mhc_collapse_fused
            mhc_pack, collapsed = glm53_mhc_collapse_fused(hyper_4xh, self.fn_sh, self.params_rm, iters=self.iters, rms_eps=self.rms_eps)
            return mhc_pack, None, ops.rows(collapsed, 1)
        if getattr(self, "use_fast_aux", False) and self.fn_t is not None and self.params_rm is not None:
            from tt_strata.kernels import bh_fast_aux
            pre_row, post_bf, comb_t = bh_fast_aux.mhc_proj_sinkhorn(
                hyper_4xh, self.fn_t, self.params_rm, iters=self.iters, rms_eps=self.rms_eps, hc_eps=self.hc_eps, hc=self.hc,
                use_fpu=getattr(self, "use_fpu", None),
            )
            collapsed = bh_fast_aux.mhc_collapse(pre_row, hyper_4xh, memory_config=ttnn.L1_MEMORY_CONFIG); ttnn.deallocate(pre_row)
            return post_bf, comb_t, ops.rows(collapsed, 1)

        H = hyper_4xh.shape[-1]
        hifi = ops.compute_config("hifi4")
        # Exact FP32 RMS across all (hc, H) without hitting ops.rms_norm L1 row-width cap on 16384!
        h_f32 = ttnn.typecast(hyper_4xh, ttnn.float32)
        sq = ttnn.multiply(h_f32, h_f32)
        s1 = ttnn.sum(sq, dim=3, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(sq)
        s2 = ttnn.sum(s1, dim=2, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(s1)
        ms = ttnn.multiply(s2, 1.0 / (self.hc * H)); ttnn.deallocate(s2)
        ms_e = ttnn.add(ms, self.rms_eps); ttnn.deallocate(ms)
        inv_rms = ttnn.rsqrt(ms_e, fast_and_approximate_mode=False); ttnn.deallocate(ms_e)
        h_norm = ttnn.typecast(ttnn.multiply(h_f32, inv_rms), ttnn.bfloat16); ttnn.deallocate(h_f32); ttnn.deallocate(inv_rms)
        h_rm = ttnn.to_layout(h_norm, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(h_norm)
        flat_rm = ttnn.reshape(h_rm, (1, 1, 1, self.hc * H))
        flat_n = ttnn.to_layout(flat_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(h_rm)
        proj = ttnn.matmul(flat_n, self.fn_t, dtype=ttnn.float32, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev))
        ttnn.deallocate(flat_n)

        if self.params_rm is not None:
            from tt_strata.kernels.bh_sinkhorn_mhc import sinkhorn_mhc_4x4
            pre_row, post_bf, comb_t = sinkhorn_mhc_4x4(proj, self.params_rm, iters=self.iters)
            ttnn.deallocate(proj)
            collapsed = ttnn.matmul(pre_row, hyper_4xh, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev))
            ttnn.deallocate(pre_row)
            return post_bf, comb_t, ops.rows(collapsed, 1)

        p_rm = ttnn.to_layout(proj, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(proj)

        s_pre = ttnn.slice(p_rm, [0, 0, 0, 0], [1, 1, 1, self.hc])
        pre_w = ttnn.to_layout(ttnn.reshape(s_pre, (1, 1, self.hc, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(s_pre)
        s_post = ttnn.slice(p_rm, [0, 0, 0, self.hc], [1, 1, 1, 2 * self.hc])
        post_w = ttnn.to_layout(ttnn.reshape(s_post, (1, 1, self.hc, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(s_post)
        s_comb = ttnn.slice(p_rm, [0, 0, 0, 2 * self.hc], [1, 1, 1, 2 * self.hc + self.hc * self.hc])
        comb_w = ttnn.to_layout(ttnn.reshape(s_comb, (1, 1, self.hc, self.hc)), ttnn.TILE_LAYOUT); ttnn.deallocate(s_comb)
        ttnn.deallocate(p_rm)

        pre_s = ttnn.add(ttnn.multiply(pre_w, self.pre_s), self.pre_b); ttnn.deallocate(pre_w)
        pre_sig = ttnn.sigmoid(pre_s); ttnn.deallocate(pre_s)
        pre = ttnn.add(pre_sig, self.hc_eps); ttnn.deallocate(pre_sig)

        post_s = ttnn.add(ttnn.multiply(post_w, self.post_s), self.post_b); ttnn.deallocate(post_w)
        post_sig = ttnn.sigmoid(post_s); ttnn.deallocate(post_s)
        post = ttnn.multiply(post_sig, 2.0); ttnn.deallocate(post_sig)

        c0 = ttnn.add(ttnn.multiply(comb_w, self.comb_s), self.comb_b); ttnn.deallocate(comb_w)
        c_sm = ttnn.softmax(c0, dim=-1, numeric_stable=True, compute_kernel_config=hifi); ttnn.deallocate(c0)
        comb = ttnn.add(c_sm, self.hc_eps); ttnn.deallocate(c_sm)

        d0 = ttnn.add(ttnn.sum(comb, dim=-2, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False), self.hc_eps)
        comb2 = ttnn.div(comb, d0); ttnn.deallocate(comb); ttnn.deallocate(d0); comb = comb2
        for _ in range(self.iters - 1):
            dr = ttnn.add(ttnn.sum(comb, dim=-1, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False), self.hc_eps)
            comb2 = ttnn.div(comb, dr); ttnn.deallocate(comb); ttnn.deallocate(dr); comb = comb2
            dc = ttnn.add(ttnn.sum(comb, dim=-2, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False), self.hc_eps)
            comb2 = ttnn.div(comb, dc); ttnn.deallocate(comb); ttnn.deallocate(dc); comb = comb2

        # Collapse: sum_i pre[i] * hyper[i] = pre^T @ hyper [1,1,1,hc] @ [1,1,hc,H] -> [1,1,1,H]
        pre_row = ttnn.typecast(ttnn.transpose(pre, 2, 3), ttnn.bfloat16); ttnn.deallocate(pre)
        collapsed = ttnn.matmul(pre_row, hyper_4xh, compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev))
        ttnn.deallocate(pre_row)
        comb_t = ttnn.typecast(ttnn.transpose(comb, 2, 3), ttnn.bfloat16); ttnn.deallocate(comb)
        post_bf = ttnn.typecast(post, ttnn.bfloat16); ttnn.deallocate(post)
        return post_bf, comb_t, ops.rows(collapsed, 1)

    def prepare_decode(self, hyper_4xh, weight, norm_eps, *, fuse=False, bf16_fn=False, stream_split_default=False):
        import ttnn
        from .bh_tp4_ops import fast_rms_norm

        requested = os.environ.get("STRATA_STREAM_SPLIT")
        if fuse:
            from tt_strata.kernels import bh_glm53_stream_prepare as fused

            if fused.configured(self, bf16_fn=bf16_fn):
                modes = (True, False) if requested is None and stream_split_default else (requested == "1",)
                for split in modes:
                    prepared = fused.prepare(
                        hyper_4xh, self.fn_t, self.params_rm, weight,
                        stream_eps=self.rms_eps, norm_eps=norm_eps, bf16_fn=bf16_fn, stream_split=split,
                    )
                    if prepared is not None:
                        path_in_use("STRATA_FUSED_MHC_PREPARE")
                        return prepared
        if requested == "1":
            raise ValueError("STRATA_STREAM_SPLIT requires the fused 16-way mHC prepare path and 39 eligible workers")
        post, comb, collapsed = self.collapse(hyper_4xh)
        normalized = fast_rms_norm(collapsed, weight, norm_eps)
        ttnn.deallocate(collapsed)
        return post, comb, normalized

    def inject(self, hyper_4xh, branch_1xh, post_4x1, comb_t_4x4):
        import ttnn
        from tensix_runner import ops
        if comb_t_4x4 is None:
            from tt_strata.kernels.bh_sinkhorn_mhc import glm53_mhc_inject_fused
            out = glm53_mhc_inject_fused(hyper_4xh, ops.rows(branch_1xh, 1), post_4x1)
            ttnn.deallocate(hyper_4xh); ttnn.deallocate(branch_1xh); ttnn.deallocate(post_4x1)
            return out
        if getattr(self, "use_fast_aux", False):
            import os as _os
            from tt_strata.kernels import bh_fast_aux
            imc = ttnn.L1_MEMORY_CONFIG if _os.environ.get("STRATA_MHC_L1", "0") == "1" else None
            out = bh_fast_aux.mhc_inject(hyper_4xh, ops.rows(branch_1xh, 1), post_4x1, comb_t_4x4, memory_config=imc)
            ttnn.deallocate(hyper_4xh); ttnn.deallocate(branch_1xh); ttnn.deallocate(post_4x1); ttnn.deallocate(comb_t_4x4)
            return out
        ck = ops.compute_config("hifi4", matmul=True, device=self.dev)
        mixed_res = ttnn.matmul(comb_t_4x4, hyper_4xh, compute_kernel_config=ck)
        delta = ttnn.matmul(post_4x1, ops.rows(branch_1xh, 1), compute_kernel_config=ck)
        out = ttnn.add(mixed_res, delta)
        ttnn.deallocate(mixed_res); ttnn.deallocate(delta)
        ttnn.deallocate(hyper_4xh); ttnn.deallocate(branch_1xh); ttnn.deallocate(post_4x1); ttnn.deallocate(comb_t_4x4)
        return out

    def gather_inject_reduce4(self, hyper_4xh, y_local, post_4x1, comb_t_4x4, *, pack_row=False, already_packed=False):
        """Consume one partial row per rank and fold the reduction into mHC."""
        import os as _os, ttnn
        from tt_strata.kernels import strata_moe as sm
        if _os.environ.get("STRATA_FABRIC_MHC_INJECT") == "1" and self.chips == 4:
            from tt_strata.kernels import bh_fast_aux as fa, bh_fabric_reduce4 as fab
            y_pk = y_local
            if not already_packed:
                y_pk = fa.pack_decode_row(y_local)
                ttnn.deallocate(y_local)
            imc = ttnn.L1_MEMORY_CONFIG if _os.environ.get("STRATA_MHC_L1", "0") == "1" else None
            out = fab.fabric_mhc_inject_reduce4(hyper_4xh, y_pk, post_4x1, comb_t_4x4, cores=32, memory_config=imc)
            ttnn.deallocate(hyper_4xh); ttnn.deallocate(y_pk); ttnn.deallocate(post_4x1); ttnn.deallocate(comb_t_4x4)
            return out

        mc = sm.ccl_mem_cfg()
        if pack_row:
            import ttnn

            mc = ttnn.L1_MEMORY_CONFIG
        gathered, width = sm._gather_partials(
            y_local, mc, force_pack=pack_row, num_links=2 if pack_row else None,
            **({"can_pack": False} if already_packed else {}),
        )
        return self.inject_reduce4(hyper_4xh, gathered, post_4x1, comb_t_4x4, packed=already_packed or width is not None)

    def inject_reduce4(self, hyper_4xh, y_all_1x4h, post_4x1, comb_t_4x4, *, packed=False):
        import os as _os, ttnn
        from tt_strata.kernels import bh_fast_aux
        imc = ttnn.L1_MEMORY_CONFIG if _os.environ.get("STRATA_MHC_L1", "0") == "1" else None
        env_nc = _os.environ.get("STRATA_MHC_MIX_CORES", "").strip()
        if env_nc:
            nc = int(env_nc)
        else:
            kt = int(hyper_4xh.shape[-1]) // TILE
            nc = kt // 2 if (kt % 2 == 0 and kt >= 128) else 64
        out = bh_fast_aux.mhc_inject_reduce4(
            hyper_4xh, y_all_1x4h, post_4x1, comb_t_4x4, cores=nc, memory_config=imc, packed=packed,
        )
        ttnn.deallocate(hyper_4xh); ttnn.deallocate(y_all_1x4h); ttnn.deallocate(post_4x1); ttnn.deallocate(comb_t_4x4)
        return out

    def collapse_batch(self, streams: tuple):
        """Batched Sinkhorn-20 mHC collapse over 4 streams of [1, 1, t_pad, H] -> (mhc_out [24,1,t_pad,1], collapsed [1,1,t_pad,H])."""
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels.bh_sinkhorn_mhc import sinkhorn_mhc_4x4_batch

        t_pad = int(streams[0].shape[-2])
        H = int(streams[0].shape[-1])
        hifi = ops.compute_config("hifi4")
        ck = ops.compute_config("hifi4", matmul=True, device=self.dev)

        sq_sum = None
        for s in range(self.hc):
            sf = ttnn.typecast(streams[s], ttnn.float32)
            sq = ttnn.multiply(sf, sf); ttnn.deallocate(sf)
            ss = ttnn.sum(sq, dim=3, keepdim=True, compute_kernel_config=hifi, fast_and_approximate_mode=False); ttnn.deallocate(sq)
            if sq_sum is None:
                sq_sum = ss
            else:
                n2 = ttnn.add(sq_sum, ss); ttnn.deallocate(sq_sum); ttnn.deallocate(ss); sq_sum = n2
        ms = ttnn.multiply(sq_sum, 1.0 / (self.hc * H)); ttnn.deallocate(sq_sum)
        ms_e = ttnn.add(ms, self.rms_eps); ttnn.deallocate(ms)
        inv_rms = ttnn.rsqrt(ms_e, fast_and_approximate_mode=False); ttnn.deallocate(ms_e)

        proj = None
        for s in range(self.hc):
            sf = ttnn.typecast(streams[s], ttnn.float32)
            sn = ttnn.typecast(ttnn.multiply(sf, inv_rms), ttnn.bfloat16); ttnn.deallocate(sf)
            p_s = ttnn.matmul(sn, self.fn_t_splits[s], dtype=ttnn.float32, compute_kernel_config=ck); ttnn.deallocate(sn)
            if proj is None:
                proj = p_s
            else:
                p2 = ttnn.add(proj, p_s); ttnn.deallocate(proj); ttnn.deallocate(p_s); proj = p2
        ttnn.deallocate(inv_rms)

        mhc_out = sinkhorn_mhc_4x4_batch(proj, self.params_rm, t_pad=t_pad, iters=self.iters)
        ttnn.deallocate(proj)

        collapsed = None
        for s in range(self.hc):
            cs = ttnn.slice(mhc_out, [s, 0, 0, 0], [s + 1, 1, t_pad, 1])
            term = ttnn.multiply(streams[s], cs); ttnn.deallocate(cs)
            if collapsed is None:
                collapsed = term
            else:
                c2 = ttnn.add(collapsed, term); ttnn.deallocate(collapsed); ttnn.deallocate(term); collapsed = c2
        return mhc_out, collapsed

    def inject_batch(self, streams: tuple, branch, mhc_out):
        """Batched Sinkhorn-20 mHC inject over 4 streams of [1, 1, t_pad, H]."""
        import ttnn

        t_pad = int(streams[0].shape[-2])
        out_streams = []
        for r in range(self.hc):
            pr = ttnn.slice(mhc_out, [4 + r, 0, 0, 0], [5 + r, 1, t_pad, 1])
            acc = ttnn.multiply(branch, pr); ttnn.deallocate(pr)
            for c in range(self.hc):
                ch = 8 + r * self.hc + c
                cc = ttnn.slice(mhc_out, [ch, 0, 0, 0], [ch + 1, 1, t_pad, 1])
                term = ttnn.multiply(streams[c], cc); ttnn.deallocate(cc)
                a2 = ttnn.add(acc, term); ttnn.deallocate(acc); ttnn.deallocate(term); acc = a2
            out_streams.append(acc)
        for s in streams:
            ttnn.deallocate(s)
        ttnn.deallocate(branch); ttnn.deallocate(mhc_out)
        return tuple(out_streams)
