#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% On-NPU Blackhole TT-NN building blocks for Mistral Large 5 (NemoChonk-Flash-422B & Nano-95B).

Supports both 1-chip (unit tests) and 4-chip MeshShape(1, 4) TP4+EP4 (`FABRIC_1D_RING`),
with trace-safe in-place state updates:
  - BlackholeWideResidual / BlackholeWideReadout (3-stream static learned read/write/retention)
  - BlackholeClampedReLU2MLP (Megatron TP4 with smooth tanh-clamped `relu(16 * tanh(x / 16))^2`)
  - BlackholeGDP (Megatron head-parallel TP4 Gated DeltaProduct, num_householder=3, k=4 conv1d+silu,
                  L2-norm Q/K, bounded log-decay >= -20, fp32 sigmoid beta, gated RMSNorm)
  - BlackholeDSAMQA + BlackholeLightningIndexer (NoPE Sparse MQA, n_kv_heads=1, hd=256, topk=2048)
  - BlackholeLatentRouter (100% on-NPU sigmoid+bias top-10 router supporting "logit" and "score" bias spaces)
  - BlackholeFlashStrataMoE (Strata S2_K/S3_K EP4 or TP4_I Shortcut Latent MoE, act_mode="clamped_relu2")
  - BlackholeNanoLosslessMoE (100% lossless bfloat8_b EP4 Shortcut Latent MoE via tensix-kernels moe_relu2)
"""

from __future__ import annotations

import os
from typing import Any
from .decode_options import flash_option, head_rms

import torch

from ..kernels._source import path_in_use

TILE = 32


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


def clamped_relu2_ttnn(x, clamp_scale: float = 16.0, *, memory_config=None):
    """Exact smooth tanh-clamped ReLU^2: `relu(bf16(scale * tanh(fp32(x) / scale)))^2`."""
    import ttnn
    mc = memory_config or x.memory_config()
    xf = ttnn.typecast(x, ttnn.float32, memory_config=mc)
    xs = ttnn.multiply(xf, 1.0 / float(clamp_scale), memory_config=mc)
    ttnn.deallocate(xf)
    xt = ttnn.tanh(xs, memory_config=mc)
    ttnn.deallocate(xs)
    xc = ttnn.multiply(xt, float(clamp_scale), memory_config=mc)
    ttnn.deallocate(xt)
    xb = ttnn.typecast(xc, ttnn.bfloat16, memory_config=mc)
    ttnn.deallocate(xc)
    xr = ttnn.relu(xb, memory_config=mc)
    ttnn.deallocate(xb)
    y = ttnn.multiply(xr, xr, memory_config=mc)
    ttnn.deallocate(xr)
    return y


class BlackholeWideReadout:
    """Static learned linear readout over `S` wide-residual streams (`[s_0, ..., s_{S-1}]`)."""

    def __init__(self, read_logit: torch.Tensor):
        rl = read_logit.float().reshape(-1)
        self.num_streams = int(rl.numel())
        self.read_w = [float(torch.sigmoid(rl[s]).item()) for s in range(self.num_streams)]

    def read(self, streams: list, *, memory_config=None):
        import ttnn
        assert len(streams) == self.num_streams
        mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
        if os.environ.get("STRATA_FUSED_WIDE") == "1":
            from tt_strata.kernels import bh_wide

            if bh_wide.eligible(streams) and mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
                return bh_wide.wide_mix(streams, self.read_w, memory_config=mc)
        acc = ttnn.multiply(streams[0], self.read_w[0], memory_config=mc)
        for s in range(1, self.num_streams):
            term = ttnn.multiply(streams[s], self.read_w[s], memory_config=mc)
            nxt = ttnn.add(acc, term, memory_config=mc)
            ttnn.deallocate(acc)
            ttnn.deallocate(term)
            acc = nxt
        return acc

    def read_normed(self, streams: list, norm_w, eps: float, *, memory_config=None, flash_decode=False):
        import ttnn
        from . import bh_tp4_ops as tp4
        if flash_decode and os.environ.get("STRATA_NEMO_WIDE_PACK") == "1":
            from tt_strata.kernels import bh_nemo_wide

            out = bh_nemo_wide.read_normed(streams, ((self.read_w, norm_w),), eps, memory_config)
            if out is not None:
                return out[0]
        if os.environ.get("STRATA_NEMO_WIDE_NORM") == "1":
            from tt_strata.kernels import bh_wide_read_norm

            out = bh_wide_read_norm.wide_read_norm(
                streams, ((self.read_w, norm_w),), eps, memory_config=memory_config,
            )
            if out is not None:
                path_in_use("STRATA_NEMO_WIDE_NORM")
                return out[0]
        mix = self.read(streams, memory_config=memory_config)
        out = tp4.fast_rms_norm(mix, norm_w, eps, memory_config=memory_config)
        ttnn.deallocate(mix)
        return out

    def read_normed_pair(
        self,
        streams: list,
        norm_w,
        other: "BlackholeWideReadout",
        other_norm_w,
        eps: float,
        *,
        memory_config=None,
        flash_decode=False,
    ):
        if flash_decode and os.environ.get("STRATA_NEMO_WIDE_PACK") == "1":
            from tt_strata.kernels import bh_nemo_wide

            out = bh_nemo_wide.read_normed(
                streams, ((self.read_w, norm_w), (other.read_w, other_norm_w)), eps, memory_config,
            )
            if out is not None:
                return out
        if os.environ.get("STRATA_NEMO_WIDE_NORM") == "1":
            from tt_strata.kernels import bh_wide_read_norm

            out = bh_wide_read_norm.wide_read_norm(
                streams,
                ((self.read_w, norm_w), (other.read_w, other_norm_w)),
                eps,
                memory_config=memory_config,
            )
            if out is not None:
                path_in_use("STRATA_NEMO_WIDE_NORM")
                return out
        return (
            self.read_normed(streams, norm_w, eps, memory_config=memory_config, flash_decode=flash_decode),
            other.read_normed(streams, other_norm_w, eps, memory_config=memory_config, flash_decode=flash_decode),
        )


class BlackholeWideResidual(BlackholeWideReadout):
    """Static 3-stream WideResidualConnection: read + write with learned retention."""

    def __init__(
        self,
        read_logit: torch.Tensor,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        *,
        max_forget: float = 0.1,
    ):
        super().__init__(read_logit)
        wl = write_logit.float().reshape(-1)
        retl = retention_logit.float().reshape(-1)
        assert int(wl.numel()) == self.num_streams and int(retl.numel()) == self.num_streams
        self.write_w = [float((2.0 * torch.sigmoid(wl[s])).item()) for s in range(self.num_streams)]
        self.ret_w = [float((1.0 - float(max_forget) * torch.sigmoid(-retl[s])).item()) for s in range(self.num_streams)]

    def write(self, streams: list, update, *, dealloc_old: bool = True, memory_config=None) -> list:
        import ttnn
        assert len(streams) == self.num_streams
        mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
        if os.environ.get("STRATA_FUSED_WIDE") == "1":
            from tt_strata.kernels import bh_wide

            if bh_wide.eligible(streams, update) and mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
                out = bh_wide.wide_mix(
                    streams, self.ret_w, update=update, write_weights=self.write_w, memory_config=mc,
                )
                if dealloc_old:
                    for stream in streams:
                        ttnn.deallocate(stream)
                return out
        out = []
        for s in range(self.num_streams):
            kept = ttnn.multiply(streams[s], self.ret_w[s], memory_config=mc)
            add_t = ttnn.multiply(update, self.write_w[s], memory_config=mc)
            nxt = ttnn.add(kept, add_t, memory_config=mc)
            ttnn.deallocate(kept)
            ttnn.deallocate(add_t)
            if dealloc_old:
                ttnn.deallocate(streams[s])
            out.append(nxt)
        return out


class BlackholeClampedReLU2MLP:
    """Megatron TP4 ClampedReLU^2 FFN (`w2(clamped_relu2(w1(x)))`), 0 or 1 CCL total."""

    def __init__(
        self,
        dev,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        fmt: str = "bfp8",
        clamp_scale: float = 16.0,
        chips: int | None = None,
    ):
        from . import bh_tp4_ops as tp4

        if chips is None:
            chips = int(dev.get_num_devices()) if hasattr(dev, "get_num_devices") else 1
        self.dev = dev
        self.chips = int(chips)
        self.fmt = fmt
        self.clamp_scale = float(clamp_scale)
        self.megatron = (
            self.chips > 1
            and int(w1.shape[0]) % (TILE * self.chips) == 0
            and int(w2.shape[1]) % (TILE * self.chips) == 0
        )
        if self.megatron:
            self.w1 = tp4.sharded_col_matrix(dev, w1, fmt, self.chips)
            self.w2 = tp4.sharded_row_matrix(dev, w2, fmt, self.chips)
        else:
            self.w1 = tp4.replicated_matrix(dev, w1, fmt, self.chips)
            self.w2 = tp4.replicated_matrix(dev, w2, fmt, self.chips)

    def forward_partial(self, x, rows: int | None = None, *, out_mc=None, residual=None):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        mc = out_mc or ttnn.DRAM_MEMORY_CONFIG
        imc = mc if (rows == 1) else ttnn.DRAM_MEMORY_CONFIG
        h_raw = tp4.local_linear(x, self.w1, fid, mc=imc)
        h = clamped_relu2_ttnn(h_raw, self.clamp_scale, memory_config=imc)
        ttnn.deallocate(h_raw)
        if rows is not None:
            h = ops.rows(h, rows)
        y_loc = tp4.local_linear(h, self.w2, fid, mc=mc, residual=residual)
        ttnn.deallocate(h)
        return ops.rows(y_loc, rows) if rows is not None else y_loc

    def __call__(self, x, rows: int | None = None, *, reduce: bool = True, out_mc=None, flash_decode=False):
        from . import bh_tp4_ops as tp4

        y_loc = self.forward_partial(x, rows=rows, out_mc=out_mc)
        if (not reduce) or (not self.megatron) or self.chips <= 1:
            return y_loc
        if flash_decode and rows == 1 and flash_option("STRATA_NEMO_ROW_CCL", chips=self.chips):
            from tt_strata.kernels import bh_nemo_ccl
            return bh_nemo_ccl.reduce(y_loc, self.chips, out_mc, flash=True)
        return tp4.reduce_sum_mesh(y_loc, self.chips, memory_config=out_mc)


_GDP_WY_MASKS: dict[tuple[int, int, int, int], dict[str, Any]] = {}


def _get_gdp_wy_masks(dev, chips: int, C: int, U: int) -> dict[str, Any]:
    """Build & cache static FP32 TILE masks for exact Chunkwise Parallel WY GDP (`C=32`, `M=C*U`)."""
    import ttnn

    key = (id(dev), int(chips), int(C), int(U))
    cached = _GDP_WY_MASKS.get(key)
    if cached is not None:
        return cached

    M = C * U
    kw = _rep_kw(dev, chips)

    def _to_dev(t: torch.Tensor):
        return ttnn.as_tensor(
            t.reshape(1, 1, t.shape[0], t.shape[1]).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **kw,
        )

    m_cs_t = torch.tril(torch.ones(C, C, dtype=torch.float32)).T.contiguous()
    m_tril = torch.tril(torch.ones(M, M, dtype=torch.float32), diagonal=-1)
    m_qk = torch.zeros(C, M, dtype=torch.float32)
    for t in range(C):
        m_qk[t, : (t + 1) * U] = 1.0
    m_eye = torch.eye(M, dtype=torch.float32)
    m_offs = []
    b = 1
    while b < M:
        m = torch.zeros(M, M, dtype=torch.float32)
        for i in range(M):
            for j in range(M):
                if (i // (2 * b) == j // (2 * b)) and (i % (2 * b) >= b) and (j % (2 * b) < b):
                    m[i, j] = 1.0
        m_offs.append(_to_dev(m))
        b *= 2

    out = {
        "M_cs_T": _to_dev(m_cs_t),
        "M_tril": _to_dev(m_tril),
        "M_qk": _to_dev(m_qk),
        "M_eye": _to_dev(m_eye),
        "M_offs": m_offs,
    }
    _GDP_WY_MASKS[key] = out
    return out


def _gdp_wy_decay_copies(token_decay, microsteps: int):
    """Repeat each cumulative log-decay per microstep and select the chunk end."""
    import ttnn

    # A selector matmul rounds the FP32 input to TF32. Both operands of a
    # same-token decay difference must preserve the original FP32 value.
    chunks, heads, _, tokens = token_decay.shape
    rows = ttnn.to_layout(token_decay, ttnn.ROW_MAJOR_LAYOUT)
    if microsteps == 1:
        microstep_decay = ttnn.clone(token_decay)
    else:
        repeated = ttnn.repeat_interleave(rows, repeats=microsteps, dim=3)
        microstep_decay = ttnn.to_layout(repeated, ttnn.TILE_LAYOUT)
        ttnn.deallocate(repeated)
    last = ttnn.slice(rows, [0, 0, 0, tokens - 1], [chunks, heads, 1, tokens])
    chunk_end_decay = ttnn.to_layout(last, ttnn.TILE_LAYOUT)
    ttnn.deallocate(last)
    ttnn.deallocate(rows)
    return microstep_decay, chunk_end_decay


class BlackholeGDP:
    """Head-parallel TP4 Gated DeltaProduct (num_householder=3, k=4 conv1d+silu, FP32 state).

    Stores recurrent state as `[1, H_loc, Dk, Dv]` FP32 TILE so every Householder update uses direct
    batched matmuls without transposing the state matrix:
      - `pred = ku @ state`              ([1, H_loc, 1, Dk] @ [1, H_loc, Dk, Dv] -> [1, H_loc, 1, Dv])
      - `state += ku^T @ (bu*(vu-pred))` ([1, H_loc, Dk, 1] @ [1, H_loc, 1, Dv] -> [1, H_loc, Dk, Dv])
      - `out = q_n @ state`              ([1, H_loc, 1, Dk] @ [1, H_loc, Dk, Dv] -> [1, H_loc, 1, Dv])
    100% trace-safe in-place `conv_ring` & `state` updates!
    """

    def __init__(
        self,
        dev,
        chips: int,
        *,
        n_heads: int,
        qk_hd: int,
        v_hd: int,
        n_u: int,
        conv_k: int,
        decay_lower_bound: float | None,
        eps: float,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo_gate: torch.Tensor,
        wo: torch.Tensor,
        w_decay: torch.Tensor,
        w_beta: torch.Tensor,
        q_conv1d: torch.Tensor,
        k_conv1d: torch.Tensor,
        v_conv1d: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        o_norm: torch.Tensor,
        fmt: str = "bfp8",
    ):
        import ttnn
        from . import bh_tp4_ops as tp4

        self.dev = dev
        self.chips = int(chips)
        self.H = int(n_heads)
        self.Dk = int(qk_hd)
        self.Dv = int(v_hd)
        self.U = int(n_u)
        self.conv_k = int(conv_k)
        self.decay_lb = float(decay_lower_bound) if decay_lower_bound is not None else None
        self.eps = float(eps)
        self.fmt = fmt
        self.q_scale = float(self.Dk ** -0.5)
        kw = _rep_kw(dev, self.chips)

        self.head_parallel = (
            self.chips > 1
            and (self.H % self.chips == 0)
            and ((self.H // self.chips) * self.Dk % TILE == 0)
            and ((self.H // self.chips) * self.Dv % TILE == 0)
        )
        self.H_loc = self.H // self.chips if self.head_parallel else self.H
        self.q_loc = self.H_loc * self.Dk
        self.k_loc = self.H_loc * self.U * self.Dk
        self.v_loc = self.H_loc * self.U * self.Dv
        self.g_loc = self.H_loc * self.Dv
        self.c_conv = self.q_loc + self.k_loc + self.v_loc

        self.dec_pad = ((self.H_loc + TILE - 1) // TILE) * TILE
        self.bet_pad = ((self.H_loc * self.U + TILE - 1) // TILE) * TILE
        in_dim = int(wq.shape[1])

        qc = q_conv1d.float().reshape(self.H * self.Dk, self.conv_k)
        kc = k_conv1d.float().reshape(self.H * self.U * self.Dk, self.conv_k)
        vc = v_conv1d.float().reshape(self.H * self.U * self.Dv, self.conv_k)

        if self.head_parallel:
            # Fused column-parallel [wq_r | wk_r | wv_r | wo_gate_r] per chip!
            qkvg_ranks = []
            db_ranks = []
            cw_ranks = []
            for r in range(self.chips):
                q0, q1 = r * self.q_loc, (r + 1) * self.q_loc
                k0, k1 = r * self.k_loc, (r + 1) * self.k_loc
                v0, v1 = r * self.v_loc, (r + 1) * self.v_loc
                g0, g1 = r * self.g_loc, (r + 1) * self.g_loc
                qkvg_ranks.append(
                    torch.cat([wq[q0:q1], wk[k0:k1], wv[v0:v1], wo_gate[g0:g1]], dim=0).contiguous()
                )
                h0, h1 = r * self.H_loc, (r + 1) * self.H_loc
                b0, b1 = r * self.H_loc * self.U, (r + 1) * self.H_loc * self.U
                d_pad = torch.zeros((self.dec_pad, in_dim), dtype=torch.bfloat16)
                d_pad[: self.H_loc] = w_decay[h0:h1].to(torch.bfloat16)
                b_pad = torch.zeros((self.bet_pad, in_dim), dtype=torch.bfloat16)
                b_pad[: self.H_loc * self.U] = w_beta[b0:b1].to(torch.bfloat16)
                db_ranks.append(torch.cat([d_pad, b_pad], dim=0).contiguous())
                cw_ranks.append(torch.cat([qc[q0:q1], kc[k0:k1], vc[v0:v1]], dim=0).contiguous())

            self.w_qkvg = tp4.sharded_col_ranks(dev, qkvg_ranks, fmt, self.chips)
            self.w_db = tp4.sharded_col_ranks(dev, db_ranks, "bf16", self.chips, force_stock=True)
            self.w_o = tp4.sharded_row_matrix(dev, wo, fmt, self.chips)

            # Conv taps: [1, 1, 1, chips * c_conv] sharded along dim=-1
            self.conv_taps = [
                ttnn.as_tensor(
                    torch.cat([cwr[:, j] for cwr in cw_ranks], dim=0)
                    .to(torch.bfloat16)
                    .reshape(1, 1, 1, self.chips * self.c_conv)
                    .contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
                )
                for j in range(self.conv_k)
            ]
            # Per-rank A_log / dt_bias padded to dec_pad -> [1, 1, 1, chips * dec_pad] sharded dim=-1
            ea_ranks, dt_ranks = [], []
            ea_full = torch.exp(a_log.float()).reshape(self.H)
            dt_full = dt_bias.float().reshape(self.H)
            for r in range(self.chips):
                h0, h1 = r * self.H_loc, (r + 1) * self.H_loc
                ep = torch.zeros(self.dec_pad, dtype=torch.float32)
                dp = torch.zeros(self.dec_pad, dtype=torch.float32)
                ep[: self.H_loc] = ea_full[h0:h1]
                dp[: self.H_loc] = dt_full[h0:h1]
                ea_ranks.append(ep)
                dt_ranks.append(dp)
            self.neg_exp_a = ttnn.as_tensor(
                (-torch.cat(ea_ranks, dim=0)).reshape(1, 1, 1, self.chips * self.dec_pad).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
            self.dt_bias = ttnn.as_tensor(
                torch.cat(dt_ranks, dim=0).reshape(1, 1, 1, self.chips * self.dec_pad).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
            self.o_norm_w = ttnn.as_tensor(
                o_norm.float().reshape(1, self.H, 1, self.Dv).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=1),
            )
        else:
            w_qkvg_cat = torch.cat([wq, wk, wv, wo_gate], dim=0).contiguous()
            d_pad = torch.zeros((self.dec_pad, in_dim), dtype=torch.bfloat16)
            d_pad[: self.H_loc] = w_decay.to(torch.bfloat16)
            b_pad = torch.zeros((self.bet_pad, in_dim), dtype=torch.bfloat16)
            b_pad[: self.H_loc * self.U] = w_beta.to(torch.bfloat16)
            w_db_cat = torch.cat([d_pad, b_pad], dim=0).contiguous()
            self.w_qkvg = tp4.replicated_matrix(dev, w_qkvg_cat, fmt, self.chips)
            self.w_db = tp4.replicated_matrix(dev, w_db_cat, "bf16", self.chips)
            self.w_o = tp4.replicated_matrix(dev, wo, fmt, self.chips)

            cw = torch.cat([qc, kc, vc], dim=0)
            self.conv_taps = [
                ttnn.as_tensor(
                    cw[:, j].to(torch.bfloat16).reshape(1, 1, 1, self.c_conv).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    **kw,
                )
                for j in range(self.conv_k)
            ]
            ep = torch.zeros(self.dec_pad, dtype=torch.float32)
            dp = torch.zeros(self.dec_pad, dtype=torch.float32)
            ep[: self.H_loc] = torch.exp(a_log.float()).reshape(self.H_loc)
            dp[: self.H_loc] = dt_bias.float().reshape(self.H_loc)
            self.neg_exp_a = ttnn.as_tensor(
                (-ep).reshape(1, 1, 1, self.dec_pad).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.dt_bias = ttnn.as_tensor(
                dp.reshape(1, 1, 1, self.dec_pad).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.o_norm_w = ttnn.as_tensor(
                o_norm.float().reshape(1, self.H_loc, 1, self.Dv).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )

        self.conv_ring = [
            ttnn.from_torch(
                torch.zeros((1, 1, 1, self.c_conv), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **kw,
            )
            for _ in range(self.conv_k - 1)
        ]
        # Recurrent state in transposed [1, H_loc, Dk, Dv] FP32 TILE layout
        self.state = ttnn.from_torch(
            torch.zeros((1, self.H_loc, self.Dk, self.Dv), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **kw,
        )
        self._ck_f32 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def reset_state(self):
        import ttnn
        z_st = ttnn.zeros_like(self.state)
        ttnn.copy(z_st, self.state)
        ttnn.deallocate(z_st)
        for j in range(self.conv_k - 1):
            z_c = ttnn.zeros_like(self.conv_ring[j])
            ttnn.copy(z_c, self.conv_ring[j])
            ttnn.deallocate(z_c)

    def _l2_f32(self, x_1_h_1_d, *, decode_qk=False):
        import ttnn
        sq = ttnn.multiply(x_1_h_1_d, x_1_h_1_d)
        ss = ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=self._ck_f32, fast_and_approximate_mode=False)
        ttnn.deallocate(sq)
        if decode_qk:
            from tt_strata.kernels.bh_gdp_l1 import normalize_qk
            out = normalize_qk(x_1_h_1_d, ss)
            if out is not None:
                ttnn.deallocate(ss)
                return out
        ss_e = ttnn.add(ss, 1e-6)
        ttnn.deallocate(ss)
        inv = ttnn.rsqrt(ss_e, fast_and_approximate_mode=False)
        ttnn.deallocate(ss_e)
        out = ttnn.multiply(x_1_h_1_d, inv)
        ttnn.deallocate(inv)
        return out

    def _tiled_qkv(self, qkv, *, packed=False):
        """Batch Q and all Householder keys for one FP32 normalization."""
        import ttnn

        # The only valid row of each head starts on a tile boundary.
        # Views alias the sliced buffers until typecast completes.
        hl, u, dk, dv = self.H_loc, self.U, self.Dk, self.Dv
        split = self.q_loc + self.k_loc
        qk = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, 1, split])
        qk_f = ttnn.typecast(ttnn.experimental.view(qk, (1, hl * (u + 1), 1, dk)), ttnn.float32)
        ttnn.deallocate(qk)
        if packed and self._qk_l2_enabled():
            normalized = self._l2_f32(qk_f, decode_qk=True)
        else:
            normalized = self._l2_f32(qk_f)
        ttnn.deallocate(qk_f)
        if not packed:
            q = ttnn.slice(normalized, [0, 0, 0, 0], [1, hl, 1, dk])
            q_n = ttnn.multiply(q, self.q_scale)
            ttnn.deallocate(q)
            keys = ttnn.slice(normalized, [0, hl, 0, 0], [1, hl * (u + 1), 1, dk])
            ttnn.deallocate(normalized)
            keys = ttnn.fill_implicit_tile_padding(keys, 0.0)
        v = ttnn.slice(qkv, [0, 0, 0, split], [1, 1, 1, self.c_conv])
        values = ttnn.typecast(ttnn.experimental.view(v, (hl, u, 1, dv)), ttnn.float32)
        ttnn.deallocate(v)
        if packed:
            return normalized, values
        return q_n, ttnn.experimental.view(keys, (hl, u, 1, dk)), values

    def _convolve(self, qkv_raw):
        import ttnn
        # Causal depthwise conv1d (k=4) + SiLU + in-place ring shift
        acc = ttnn.multiply(qkv_raw, self.conv_taps[self.conv_k - 1])
        for j in range(self.conv_k - 1):
            term = ttnn.multiply(self.conv_ring[j], self.conv_taps[j])
            nxt = ttnn.add(acc, term); ttnn.deallocate(acc); ttnn.deallocate(term); acc = nxt
        for j in range(self.conv_k - 2):
            ttnn.copy(self.conv_ring[j + 1], self.conv_ring[j])
        ttnn.copy(qkv_raw, self.conv_ring[self.conv_k - 2])
        ttnn.deallocate(qkv_raw)
        qkv_c = ttnn.silu(acc); ttnn.deallocate(acc)
        return qkv_c

    def _convolve_projected(self, qkvg, db):
        import ttnn
        from tt_strata.kernels.bh_gdp_l1 import convolution

        acc, gate, decay, beta = convolution(qkvg, db, self.conv_ring, self.conv_taps)
        ttnn.deallocate(qkvg)
        ttnn.deallocate(db)
        qkv_c = ttnn.silu(acc)
        ttnn.deallocate(acc)
        return qkv_c, gate, decay, beta

    def _bounded_decay(self, dec_f32_row):
        import ttnn
        dec_sh = ttnn.add(dec_f32_row, self.dt_bias)
        sp = ttnn.softplus(dec_sh); ttnn.deallocate(dec_sh)
        g_pad = ttnn.multiply(self.neg_exp_a, sp); ttnn.deallocate(sp)
        if self.decay_lb is not None:
            g_cl = ttnn.clamp(g_pad, min=self.decay_lb); ttnn.deallocate(g_pad); g_pad = g_cl
        exp_g_pad = ttnn.exp(g_pad); ttnn.deallocate(g_pad)
        return exp_g_pad

    def _recurrence_one(self, qkv_c_row, gate_row, dec_f32_row, bet_f32_row, *, flash_decode=False):
        """Exact 1-token GDP Householder recurrence + RMSNormGated -> [1, 1, 1, g_loc] BF16 TILE."""
        import ttnn

        hl = self.H_loc
        use_rows = flash_decode and os.environ.get("STRATA_NEMO_GDP_ROWS") == "1"
        tiled = (os.environ.get("STRATA_TILE_GDP", "1" if use_rows else "0") == "1"
                 and self.Dk % TILE == self.Dv % TILE == 0
                 and self.U > 1 and not qkv_c_row.is_sharded() and not gate_row.is_sharded())
        packed = (tiled and use_rows
                  and (self.chips, hl, self.U, self.Dk, self.Dv, self.conv_k) == (4, 10, 3, 128, 64, 4)
                  and not dec_f32_row.is_sharded() and not bet_f32_row.is_sharded())
        prepared = None
        if (packed and os.environ.get("STRATA_NEMO_GDP_L1") == "1"
                and flash_option("STRATA_NEMO_GDP_PREP", chips=self.chips)):
            from tt_strata.kernels.bh_nemo_rows import prepare
            prepared = prepare(qkv_c_row, dec_f32_row, bet_f32_row, self.dt_bias, self.neg_exp_a, self.decay_lb)
        if prepared is not None:
            qk_f, values, exp_g_pad, bet_sig = prepared
            normalized = self._l2_f32(qk_f, decode_qk=self._qk_l2_enabled())
            ttnn.deallocate(qk_f)
        elif packed:
            normalized, values = self._tiled_qkv(qkv_c_row, packed=True)
        elif tiled:
            q_n, k_r4, v_r4 = self._tiled_qkv(qkv_c_row)
        else:
            # 1) Split convolved q, k, v in TILE (all exact multiples of 32!)
            q_flat = ttnn.slice(qkv_c_row, [0, 0, 0, 0], [1, 1, 1, self.q_loc])
            k_flat = ttnn.slice(qkv_c_row, [0, 0, 0, self.q_loc], [1, 1, 1, self.q_loc + self.k_loc])
            v_flat = ttnn.slice(qkv_c_row, [0, 0, 0, self.q_loc + self.k_loc], [1, 1, 1, self.c_conv])

            q_rm = ttnn.to_layout(q_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_flat)
            q_t = ttnn.to_layout(ttnn.reshape(q_rm, (1, hl, 1, self.Dk)), ttnn.TILE_LAYOUT); ttnn.deallocate(q_rm)
            q_f = ttnn.typecast(q_t, ttnn.float32); ttnn.deallocate(q_t)
            q_l2 = self._l2_f32(q_f); ttnn.deallocate(q_f)
            q_n = ttnn.multiply(q_l2, self.q_scale); ttnn.deallocate(q_l2)

            k_rm = ttnn.to_layout(k_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(k_flat)
            k_r4 = ttnn.reshape(k_rm, (1, hl, self.U, self.Dk))
            v_rm = ttnn.to_layout(v_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(v_flat)
            v_r4 = ttnn.reshape(v_rm, (1, hl, self.U, self.Dv))

        # 2) Bounded log-decay in FP32: g = clamp(-exp(A_log) * softplus(dec + dt_bias), min=decay_lb)
        if prepared is None:
            exp_g_pad = self._bounded_decay(dec_f32_row)
        if not packed:
            exp_g_rm = ttnn.to_layout(exp_g_pad, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(exp_g_pad)
            exp_g_sl = ttnn.slice(exp_g_rm, [0, 0, 0, 0], [1, 1, 1, hl]); ttnn.deallocate(exp_g_rm)
            exp_g = ttnn.to_layout(ttnn.reshape(exp_g_sl, (1, hl, 1, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(exp_g_sl)

        # 3) FP32 sigmoid beta: [1, 1, 1, bet_pad] -> [1, H_loc, U, 1] RM
        if prepared is None:
            bet_sig = ttnn.sigmoid(bet_f32_row)
        if packed and os.environ.get("STRATA_NEMO_GDP_L1") == "1":
            from tt_strata.kernels.bh_gdp_l1 import recurrence

            out = recurrence(normalized, values, exp_g_pad, bet_sig, self.state, self.q_scale)
            for src in (normalized, values, exp_g_pad, bet_sig):
                ttnn.deallocate(src)
            return self._gate_output(out, gate_row, tiled=True, flash_decode=flash_decode)

        if packed:
            from tt_strata.kernels.bh_gdp_rows import split

            q, keys_u, values_u, exp_g, betas_u = split(normalized, values, exp_g_pad, bet_sig)
            for src in (normalized, values, exp_g_pad, bet_sig):
                ttnn.deallocate(src)
            q_n = ttnn.multiply(q, self.q_scale)
            ttnn.deallocate(q)
        else:
            bet_rm = ttnn.to_layout(bet_sig, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(bet_sig)
            bet_sl = ttnn.slice(bet_rm, [0, 0, 0, 0], [1, 1, 1, hl * self.U]); ttnn.deallocate(bet_rm)
            bet_r4 = ttnn.reshape(bet_sl, (1, hl, self.U, 1))

        # 4) Decay state + U Householder updates in FP32
        st = ttnn.multiply(self.state, exp_g)
        ttnn.deallocate(exp_g)
        for u in range(self.U):
            if packed:
                ku, vu, bu = keys_u[u], values_u[u], betas_u[u]
            elif tiled:
                ku = ttnn.experimental.view(
                    ttnn.slice(k_r4, [0, u, 0, 0], [hl, u + 1, 1, self.Dk]), (1, hl, 1, self.Dk))
                vu = ttnn.experimental.view(
                    ttnn.slice(v_r4, [0, u, 0, 0], [hl, u + 1, 1, self.Dv]), (1, hl, 1, self.Dv))
            else:
                ku_rm = ttnn.slice(k_r4, [0, 0, u, 0], [1, hl, u + 1, self.Dk])
                ku_t = ttnn.to_layout(ku_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(ku_rm)
                ku_f = ttnn.typecast(ku_t, ttnn.float32); ttnn.deallocate(ku_t)
                ku = self._l2_f32(ku_f); ttnn.deallocate(ku_f)
                ku = ttnn.fill_implicit_tile_padding(ku, 0.0)

                vu_rm = ttnn.slice(v_r4, [0, 0, u, 0], [1, hl, u + 1, self.Dv])
                vu_t = ttnn.to_layout(vu_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(vu_rm)
                vu = ttnn.typecast(vu_t, ttnn.float32); ttnn.deallocate(vu_t)

            if not packed:
                bu_rm = ttnn.slice(bet_r4, [0, 0, u, 0], [1, hl, u + 1, 1])
                bu = ttnn.to_layout(bu_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(bu_rm)

            pred = ttnn.matmul(ku, st, compute_kernel_config=self._ck_f32)
            diff = ttnn.subtract(vu, pred); ttnn.deallocate(vu); ttnn.deallocate(pred)
            delta = ttnn.multiply(diff, bu); ttnn.deallocate(diff); ttnn.deallocate(bu)
            delta = ttnn.fill_implicit_tile_padding(delta, 0.0)

            upd = ttnn.matmul(ku, delta, transpose_a=True, compute_kernel_config=self._ck_f32)
            ttnn.deallocate(ku); ttnn.deallocate(delta)
            st_nxt = ttnn.add(st, upd); ttnn.deallocate(st); ttnn.deallocate(upd)
            st = st_nxt

        if not packed:
            ttnn.deallocate(k_r4 if tiled else k_rm)
            ttnn.deallocate(v_r4 if tiled else v_rm)
            ttnn.deallocate(bet_sl)
        ttnn.copy(st, self.state)
        out = ttnn.matmul(q_n, st, compute_kernel_config=self._ck_f32)  # [1, hl, 1, Dv] FP32
        ttnn.deallocate(q_n); ttnn.deallocate(st)

        return self._gate_output(out, gate_row, tiled, flash_decode=flash_decode)

    def _gate_output(self, out, gate_row, tiled, *, flash_decode=False):
        import ttnn
        hl = self.H_loc
        if (flash_decode and tiled and (self.chips, hl, self.Dv) == (4, 10, 64)
                and head_rms("nemochonk_flash")):
            from tt_strata.kernels.bh_head_rms import head_rms as fused_norm
            result = fused_norm(out, self.eps, gate=gate_row, weight=self.o_norm_w)
            if result is not None:
                ttnn.deallocate(out)
                return result

        # 5) RMSNormGated(norm_before_gate=False, group_size=Dv, activation="silu")
        if tiled:
            g_f = ttnn.typecast(ttnn.experimental.view(gate_row, (1, hl, 1, self.Dv)), ttnn.float32)
        else:
            g_rm = ttnn.to_layout(gate_row, ttnn.ROW_MAJOR_LAYOUT)
            g_t = ttnn.to_layout(ttnn.reshape(g_rm, (1, hl, 1, self.Dv)), ttnn.TILE_LAYOUT); ttnn.deallocate(g_rm)
            g_f = ttnn.typecast(g_t, ttnn.float32); ttnn.deallocate(g_t)
        g_silu = ttnn.silu(g_f); ttnn.deallocate(g_f)
        gated = ttnn.multiply(out, g_silu); ttnn.deallocate(out); ttnn.deallocate(g_silu)

        sq = ttnn.multiply(gated, gated)
        var = ttnn.multiply(
            ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=self._ck_f32, fast_and_approximate_mode=False),
            1.0 / float(self.Dv),
        )
        ttnn.deallocate(sq)
        var_e = ttnn.add(var, self.eps); ttnn.deallocate(var)
        rstd = ttnn.rsqrt(var_e, fast_and_approximate_mode=False); ttnn.deallocate(var_e)
        normed = ttnn.multiply(ttnn.multiply(gated, rstd), self.o_norm_w)
        ttnn.deallocate(gated); ttnn.deallocate(rstd)

        norm_bf = ttnn.typecast(normed, ttnn.bfloat16); ttnn.deallocate(normed)
        if tiled:
            return ttnn.experimental.view(norm_bf, (1, 1, 1, self.g_loc))
        norm_rm = ttnn.to_layout(norm_bf, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(norm_bf)
        flat = ttnn.to_layout(ttnn.reshape(norm_rm, (1, 1, 1, self.g_loc)), ttnn.TILE_LAYOUT); ttnn.deallocate(norm_rm)
        return flat

    def _qk_l2_enabled(self) -> bool:
        eligible = (os.environ.get("STRATA_NEMO_GDP_ROWS") == "1"
                    and os.environ.get("STRATA_TILE_GDP", "1") == "1"
                    and os.environ.get("STRATA_FUSED_GDP") != "1")
        return flash_option("STRATA_NEMO_QK_L2", chips=self.chips if eligible else 0)

    def decode(self, x_row, *, reduce: bool = True, out_mc=None, flash_decode=False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        if flash_decode:
            qk_l2 = self._qk_l2_enabled()
            if os.environ.get("STRATA_FUSED_GDP") == "1" and (qk_l2 or head_rms("nemochonk_flash")):
                raise ValueError("STRATA_NEMO_QK_L2 and STRATA_HEAD_RMS require STRATA_FUSED_GDP=0")
            if qk_l2 and (os.environ.get("STRATA_NEMO_GDP_ROWS") != "1"
                          or os.environ.get("STRATA_TILE_GDP", "1") != "1"):
                raise ValueError("STRATA_NEMO_QK_L2 requires STRATA_NEMO_GDP_ROWS=1 and tiled GDP")

        fid = ops.fidelity_for(self.fmt)
        x1 = ops.rows(x_row, 1)
        qkvg = None
        if (flash_decode and flash_option("STRATA_NEMO_QKVG", chips=self.chips) and self.chips == 4 and self.fmt == "bfp4"
                and self.c_conv == 7040 and self.g_loc == 640 and isinstance(self.w_qkvg, ttnn.Tensor)):
            from tt_strata.kernels import bh_nemo_qkvg
            mc = ttnn.DRAM_MEMORY_CONFIG
            if bh_nemo_qkvg.eligible(x1, self.w_qkvg):
                width = bh_nemo_qkvg.k_block(ops.decode_program(x1, self.w_qkvg, mc))
                ck = ops.compute_config(fid, matmul=True, device=x1.device())
                if width is not None and hasattr(ck, "packer_l1_acc"):
                    qkvg = bh_nemo_qkvg.project(x1, self.w_qkvg, mc, ck, width)
        if qkvg is None:
            qkvg = tp4.local_linear(x1, self.w_qkvg, fid)
        use_conv = (flash_decode and os.environ.get("STRATA_NEMO_GDP_CONV") == "1"
                    and os.environ.get("STRATA_FUSED_GDP") != "1"
                    and (self.chips, self.c_conv, self.conv_k, self.g_loc, self.dec_pad, self.bet_pad)
                    == (4, 7040, 4, 640, 32, 32)
                    and not qkvg.is_sharded() and qkvg.dtype == ttnn.bfloat16)
        if not use_conv:
            qkv_raw = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, 1, self.c_conv])
            gate_row = ttnn.slice(qkvg, [0, 0, 0, self.c_conv], [1, 1, 1, self.c_conv + self.g_loc])
            ttnn.deallocate(qkvg)

        db = tp4.local_linear(x1, self.w_db, "hifi4", out32=True)
        if use_conv:
            qkv_c, gate_row, dec_row, bet_row = self._convolve_projected(qkvg, db)
        else:
            dec_row = ttnn.slice(db, [0, 0, 0, 0], [1, 1, 1, self.dec_pad])
            bet_row = ttnn.slice(db, [0, 0, 0, self.dec_pad], [1, 1, 1, self.dec_pad + self.bet_pad])
            ttnn.deallocate(db)

        use_fused = False
        if os.environ.get("STRATA_FUSED_GDP") == "1":
            from tt_strata.kernels import bh_gdp_step

            use_fused = bh_gdp_step.eligible(
                qkv_raw, gate_row, dec_row, bet_row, self.conv_ring, self.state,
                self.conv_taps, self.neg_exp_a, self.dt_bias, self.o_norm_w,
                n_heads=self.H_loc, qk_hd=self.Dk, v_hd=self.Dv, n_u=self.U, conv_k=self.conv_k,
            )
        if use_fused:
            path_in_use("STRATA_FUSED_GDP")
            o_flat = bh_gdp_step.gdp_decode_step(
                qkv_raw, gate_row, dec_row, bet_row,
                self.conv_ring, self.state, self.conv_taps,
                self.neg_exp_a, self.dt_bias, self.o_norm_w,
                n_heads=self.H_loc, qk_hd=self.Dk, v_hd=self.Dv, n_u=self.U,
                decay_lower_bound=self.decay_lb, eps=self.eps,
            )
            ttnn.deallocate(qkv_raw); ttnn.deallocate(gate_row)
            ttnn.deallocate(dec_row); ttnn.deallocate(bet_row)
        else:
            if not use_conv:
                qkv_c = self._convolve(qkv_raw)
            o_flat = self._recurrence_one(qkv_c, gate_row, dec_row, bet_row, flash_decode=flash_decode)
            ttnn.deallocate(qkv_c); ttnn.deallocate(gate_row); ttnn.deallocate(dec_row); ttnn.deallocate(bet_row)

        y_part = tp4.local_linear(o_flat, self.w_o, fid, mc=out_mc)
        ttnn.deallocate(o_flat)
        if (not reduce) or (not self.head_parallel) or self.chips <= 1:
            return ops.rows(y_part, 1)
        if flash_decode and flash_option("STRATA_NEMO_ROW_CCL", chips=self.chips):
            from tt_strata.kernels import bh_nemo_ccl
            return ops.rows(bh_nemo_ccl.reduce(y_part, self.chips, out_mc, flash=True), 1)
        return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips, memory_config=out_mc), 1)

    def prefill(self, x, real_n: int):
        """Exact Chunkwise Parallel WY Gated Delta Product prefill (100% on-NPU, chunk C=32).

        Mathematically identical to sequential `_recurrence_one` (~1e-6 FP32 error, 1.000000 PCC)
        for any `real_n >= 1` and any `decay_lb` (bounded or unbounded), using exact block-doubling
        inversion of `(I + A)` in FP32 HiFi4 tile matmuls.
        """
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        t_pad = int(x.shape[-2])
        qkvg = tp4.local_linear(x, self.w_qkvg, fid)
        qkv_raw = ttnn.slice(qkvg, [0, 0, 0, 0], [1, 1, t_pad, self.c_conv])
        gate_all = ttnn.slice(qkvg, [0, 0, 0, self.c_conv], [1, 1, t_pad, self.c_conv + self.g_loc])
        ttnn.deallocate(qkvg)

        db_all = tp4.local_linear(x, self.w_db, "hifi4", out32=True)
        dec_all = ttnn.slice(db_all, [0, 0, 0, 0], [1, 1, t_pad, self.dec_pad])
        bet_all = ttnn.slice(db_all, [0, 0, 0, self.dec_pad], [1, 1, t_pad, self.dec_pad + self.bet_pad])
        ttnn.deallocate(db_all)

        # 1) Vectorized causal depthwise conv1d over all t_pad rows (constant multiple of 32 -> ZERO per-real_n JIT!)
        qkv_rm_all = ttnn.to_layout(qkv_raw, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qkv_raw)
        ring_rms = [ttnn.to_layout(self.conv_ring[j], ttnn.ROW_MAJOR_LAYOUT) for j in range(self.conv_k - 1)]
        buf = ttnn.concat(ring_rms + [qkv_rm_all], dim=2)
        for rr in ring_rms:
            ttnn.deallocate(rr)
        ttnn.deallocate(qkv_rm_all)
        tot_real = (self.conv_k - 1) + real_n
        for j in range(self.conv_k - 1):
            row_j = ttnn.slice(buf, [0, 0, tot_real - (self.conv_k - 1) + j, 0], [1, 1, tot_real - (self.conv_k - 1) + j + 1, self.c_conv])
            row_t = ttnn.to_layout(row_j, ttnn.TILE_LAYOUT); ttnn.deallocate(row_j)
            ttnn.copy(row_t, self.conv_ring[j]); ttnn.deallocate(row_t)

        acc = None
        for j in range(self.conv_k):
            sl_rm = ttnn.slice(buf, [0, 0, j, 0], [1, 1, j + t_pad, self.c_conv])
            sl_t = ttnn.to_layout(sl_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(sl_rm)
            term = ttnn.multiply(sl_t, self.conv_taps[j]); ttnn.deallocate(sl_t)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term); ttnn.deallocate(acc); ttnn.deallocate(term); acc = nxt
        ttnn.deallocate(buf)
        qkv_c_all = ttnn.silu(acc); ttnn.deallocate(acc)

        # 2) Vectorized chunk setup: C=32 tokens/chunk -> M = C * U micro-steps/chunk (T_c == t_pad ALWAYS!)
        C = TILE
        U = self.U
        M = C * U
        hl = self.H_loc
        nc = t_pad // C
        T_c = t_pad
        masks = _get_gdp_wy_masks(self.dev, self.chips, C, U)

        m_valid_bf = m_valid_f32 = None
        if real_n < t_pad:
            kw = _rep_kw(self.dev, self.chips)
            mv = torch.zeros((1, 1, t_pad, 1), dtype=torch.float32)
            mv[:, :, :real_n, :] = 1.0
            m_valid_f32 = ttnn.as_tensor(mv, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
            m_valid_bf = ttnn.as_tensor(mv.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
            qkv_m = ttnn.multiply(qkv_c_all, m_valid_bf); ttnn.deallocate(qkv_c_all); qkv_c_all = qkv_m

        qkv_c_rm = ttnn.to_layout(qkv_c_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qkv_c_all)
        q_rm = ttnn.slice(qkv_c_rm, [0, 0, 0, 0], [1, 1, T_c, self.q_loc])
        k_rm = ttnn.slice(qkv_c_rm, [0, 0, 0, self.q_loc], [1, 1, T_c, self.q_loc + self.k_loc])
        v_rm = ttnn.slice(qkv_c_rm, [0, 0, 0, self.q_loc + self.k_loc], [1, 1, T_c, self.c_conv])
        ttnn.deallocate(qkv_c_rm)

        # Q: [nc, hl, C, Dk] FP32 L2-normalized * q_scale
        q_p4 = ttnn.permute(ttnn.reshape(q_rm, (nc, C, hl, self.Dk)), (0, 2, 1, 3)); ttnn.deallocate(q_rm)
        q_t = ttnn.to_layout(q_p4, ttnn.TILE_LAYOUT); ttnn.deallocate(q_p4)
        q_f = ttnn.typecast(q_t, ttnn.float32); ttnn.deallocate(q_t)
        q_l2 = self._l2_f32(q_f); ttnn.deallocate(q_f)
        qc = ttnn.multiply(q_l2, self.q_scale); ttnn.deallocate(q_l2)

        # K: [nc, hl, M, Dk] FP32 L2-normalized
        k_p4 = ttnn.permute(ttnn.reshape(k_rm, (nc, C, hl, U * self.Dk)), (0, 2, 1, 3)); ttnn.deallocate(k_rm)
        k_t = ttnn.to_layout(ttnn.reshape(k_p4, (nc, hl, M, self.Dk)), ttnn.TILE_LAYOUT); ttnn.deallocate(k_p4)
        k_f = ttnn.typecast(k_t, ttnn.float32); ttnn.deallocate(k_t)
        kc = self._l2_f32(k_f); ttnn.deallocate(k_f)

        # V: [nc, hl, M, Dv] FP32
        v_p4 = ttnn.permute(ttnn.reshape(v_rm, (nc, C, hl, U * self.Dv)), (0, 2, 1, 3)); ttnn.deallocate(v_rm)
        v_t = ttnn.to_layout(ttnn.reshape(v_p4, (nc, hl, M, self.Dv)), ttnn.TILE_LAYOUT); ttnn.deallocate(v_p4)
        vc = ttnn.typecast(v_t, ttnn.float32); ttnn.deallocate(v_t)

        # Decay log-g: vectorized over all t_pad rows, strictly 0.0 on padded rows -> [nc, hl, 1, C] FP32 TILE
        dec_sh = ttnn.add(dec_all, self.dt_bias); ttnn.deallocate(dec_all)
        sp = ttnn.softplus(dec_sh); ttnn.deallocate(dec_sh)
        g_pad = ttnn.multiply(self.neg_exp_a, sp); ttnn.deallocate(sp)
        if self.decay_lb is not None:
            g_cl = ttnn.clamp(g_pad, min=self.decay_lb); ttnn.deallocate(g_pad); g_pad = g_cl
        if m_valid_f32 is not None:
            g_m = ttnn.multiply(g_pad, m_valid_f32); ttnn.deallocate(g_pad); g_pad = g_m
        g_rm_all = ttnn.to_layout(g_pad, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(g_pad)
        if hl == int(g_rm_all.shape[-1]):
            g_rm = g_rm_all
        else:
            g_rm = ttnn.slice(g_rm_all, [0, 0, 0, 0], [1, 1, T_c, hl]); ttnn.deallocate(g_rm_all)
        g_p4 = ttnn.permute(ttnn.reshape(g_rm, (nc, C, hl, 1)), (0, 2, 3, 1)); ttnn.deallocate(g_rm)
        gc_row = ttnn.to_layout(g_p4, ttnn.TILE_LAYOUT); ttnn.deallocate(g_p4)

        # Beta: vectorized sigmoid over all t_pad rows, strictly 0.0 on padded rows -> [nc, hl, M, 1] FP32 TILE
        bet_sig = ttnn.sigmoid(bet_all); ttnn.deallocate(bet_all)
        if m_valid_f32 is not None:
            b_m = ttnn.multiply(bet_sig, m_valid_f32); ttnn.deallocate(bet_sig); bet_sig = b_m
            ttnn.deallocate(m_valid_f32)
        bet_rm_all = ttnn.to_layout(bet_sig, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(bet_sig)
        if (hl * U) == int(bet_rm_all.shape[-1]):
            bet_rm = bet_rm_all
        else:
            bet_rm = ttnn.slice(bet_rm_all, [0, 0, 0, 0], [1, 1, T_c, hl * U]); ttnn.deallocate(bet_rm_all)
        b_p4 = ttnn.permute(ttnn.reshape(bet_rm, (nc, C, hl, U)), (0, 2, 1, 3)); ttnn.deallocate(bet_rm)
        bc = ttnn.to_layout(ttnn.reshape(b_p4, (nc, hl, M, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(b_p4)

        # 3) Parallel WY precomputation across all nc chunks (ZERO token loop!)
        ck = self._ck_f32
        G_tok_row = ttnn.matmul(gc_row, masks["M_cs_T"], compute_kernel_config=ck); ttnn.deallocate(gc_row)
        G_mic_row, G_end = _gdp_wy_decay_copies(G_tok_row, U)
        G_tok = ttnn.transpose(G_tok_row, 2, 3); ttnn.deallocate(G_tok_row)
        G_mic = ttnn.transpose(G_mic_row, 2, 3)

        # Strictly lower-triangular A[i,j] = bc[i] * exp(G_mic[i] - G_mic[j]) * (kc[i].kc[j]) for i > j
        gd_raw = ttnn.subtract(G_mic, G_mic_row)
        gd_m = ttnn.multiply(gd_raw, masks["M_tril"]); ttnn.deallocate(gd_raw)
        exp_gd = ttnn.exp(gd_m); ttnn.deallocate(gd_m)
        kk = ttnn.matmul(kc, kc, transpose_b=True, compute_kernel_config=ck)
        a0 = ttnn.multiply(exp_gd, kk); ttnn.deallocate(exp_gd); ttnn.deallocate(kk)
        a1 = ttnn.multiply(a0, bc); ttnn.deallocate(a0)
        A = ttnn.multiply(a1, masks["M_tril"]); ttnn.deallocate(a1)

        # Exact block-doubling inverse of unit lower-triangular (I + A) in FP32 HiFi4
        a_off0 = ttnn.multiply(A, masks["M_offs"][0])
        X = ttnn.subtract(masks["M_eye"], a_off0); ttnn.deallocate(a_off0)
        for m_off in masks["M_offs"][1:]:
            L21 = ttnn.multiply(A, m_off)
            t1 = ttnn.matmul(L21, X, compute_kernel_config=ck); ttnn.deallocate(L21)
            t2 = ttnn.matmul(X, t1, compute_kernel_config=ck); ttnn.deallocate(t1)
            X_nxt = ttnn.subtract(X, t2); ttnn.deallocate(X); ttnn.deallocate(t2); X = X_nxt
        ttnn.deallocate(A)

        exp_G_mic = ttnn.exp(G_mic)
        bc_eg = ttnn.multiply(bc, exp_G_mic); ttnn.deallocate(exp_G_mic)
        bk_w = ttnn.multiply(bc_eg, kc); ttnn.deallocate(bc_eg)
        W = ttnn.matmul(X, bk_w, compute_kernel_config=ck); ttnn.deallocate(bk_w)
        bv = ttnn.multiply(bc, vc); ttnn.deallocate(bc); ttnn.deallocate(vc)
        U_wy = ttnn.matmul(X, bv, compute_kernel_config=ck); ttnn.deallocate(X); ttnn.deallocate(bv)

        # Intra-chunk causal attention P [nc, hl, C, M] + Q_dec + end-of-chunk decay/keys
        gqk_raw = ttnn.subtract(G_tok, G_mic_row); ttnn.deallocate(G_mic_row)
        gqk_m = ttnn.multiply(gqk_raw, masks["M_qk"]); ttnn.deallocate(gqk_raw)
        exp_gqk = ttnn.exp(gqk_m); ttnn.deallocate(gqk_m)
        qk = ttnn.matmul(qc, kc, transpose_b=True, compute_kernel_config=ck)
        p0 = ttnn.multiply(exp_gqk, qk); ttnn.deallocate(exp_gqk); ttnn.deallocate(qk)
        P = ttnn.multiply(p0, masks["M_qk"]); ttnn.deallocate(p0)

        exp_G_tok = ttnn.exp(G_tok); ttnn.deallocate(G_tok)
        Q_dec = ttnn.multiply(qc, exp_G_tok); ttnn.deallocate(qc); ttnn.deallocate(exp_G_tok)

        gamma_end = ttnn.exp(G_end)
        g_end_diff = ttnn.subtract(G_end, G_mic); ttnn.deallocate(G_end); ttnn.deallocate(G_mic)
        exp_ge = ttnn.exp(g_end_diff); ttnn.deallocate(g_end_diff)
        K_end = ttnn.multiply(kc, exp_ge); ttnn.deallocate(kc); ttnn.deallocate(exp_ge)

        # 4) Inter-chunk recurrence (ONLY nc iterations — 16 for p512!)
        st = ttnn.clone(self.state)
        out_chunks = []
        for c in range(nc):
            if nc == 1:
                W_c, U_c, Q_c, P_c, K_c, g_c = W, U_wy, Q_dec, P, K_end, gamma_end
            else:
                W_c = ttnn.slice(W, [c, 0, 0, 0], [c + 1, hl, M, self.Dk])
                U_c = ttnn.slice(U_wy, [c, 0, 0, 0], [c + 1, hl, M, self.Dv])
                Q_c = ttnn.slice(Q_dec, [c, 0, 0, 0], [c + 1, hl, C, self.Dk])
                P_c = ttnn.slice(P, [c, 0, 0, 0], [c + 1, hl, C, M])
                K_c = ttnn.slice(K_end, [c, 0, 0, 0], [c + 1, hl, M, self.Dk])
                g_c = ttnn.slice(gamma_end, [c, 0, 0, 0], [c + 1, hl, 1, 1])

            ws = ttnn.matmul(W_c, st, compute_kernel_config=ck)
            v_new = ttnn.subtract(U_c, ws); ttnn.deallocate(ws)
            o_inter = ttnn.matmul(Q_c, st, compute_kernel_config=ck)
            o_intra = ttnn.matmul(P_c, v_new, compute_kernel_config=ck)
            o_c = ttnn.add(o_inter, o_intra); ttnn.deallocate(o_inter); ttnn.deallocate(o_intra)
            out_chunks.append(o_c)

            st_dec = ttnn.multiply(st, g_c); ttnn.deallocate(st)
            st_upd = ttnn.matmul(K_c, v_new, transpose_a=True, compute_kernel_config=ck); ttnn.deallocate(v_new)
            st = ttnn.add(st_dec, st_upd); ttnn.deallocate(st_dec); ttnn.deallocate(st_upd)

            if nc > 1:
                ttnn.deallocate(W_c); ttnn.deallocate(U_c); ttnn.deallocate(Q_c)
                ttnn.deallocate(P_c); ttnn.deallocate(K_c); ttnn.deallocate(g_c)

        ttnn.deallocate(W); ttnn.deallocate(U_wy); ttnn.deallocate(Q_dec)
        ttnn.deallocate(P); ttnn.deallocate(K_end); ttnn.deallocate(gamma_end)
        ttnn.copy(st, self.state); ttnn.deallocate(st)

        # 5) Vectorized RMSNormGated over all T_c == t_pad rows at once!
        o_all = _concat_chunked(out_chunks, dim=2, chunk=16)  # [1, hl, T_c, Dv] FP32 TILE
        if m_valid_bf is not None:
            g_m = ttnn.multiply(gate_all, m_valid_bf); ttnn.deallocate(gate_all); gate_all = g_m
            ttnn.deallocate(m_valid_bf)
        gate_rm_all = ttnn.to_layout(gate_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(gate_all)
        g_p4 = ttnn.permute(ttnn.reshape(gate_rm_all, (1, T_c, hl, self.Dv)), (0, 2, 1, 3)); ttnn.deallocate(gate_rm_all)
        g_t = ttnn.to_layout(g_p4, ttnn.TILE_LAYOUT); ttnn.deallocate(g_p4)
        g_f = ttnn.typecast(g_t, ttnn.float32); ttnn.deallocate(g_t)
        g_silu = ttnn.silu(g_f); ttnn.deallocate(g_f)
        gated = ttnn.multiply(o_all, g_silu); ttnn.deallocate(o_all); ttnn.deallocate(g_silu)

        sq = ttnn.multiply(gated, gated)
        var = ttnn.multiply(
            ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=ck, fast_and_approximate_mode=False),
            1.0 / float(self.Dv),
        )
        ttnn.deallocate(sq)
        var_e = ttnn.add(var, self.eps); ttnn.deallocate(var)
        rstd = ttnn.rsqrt(var_e, fast_and_approximate_mode=False); ttnn.deallocate(var_e)
        norm_g = ttnn.multiply(gated, rstd); ttnn.deallocate(gated); ttnn.deallocate(rstd)
        normed = ttnn.multiply(norm_g, self.o_norm_w); ttnn.deallocate(norm_g)

        norm_bf = ttnn.typecast(normed, ttnn.bfloat16); ttnn.deallocate(normed)
        norm_rm = ttnn.to_layout(norm_bf, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(norm_bf)
        norm_p = ttnn.permute(norm_rm, (0, 2, 1, 3)); ttnn.deallocate(norm_rm)
        o_flat = ttnn.reshape(norm_p, (1, 1, T_c, self.g_loc))
        if T_c < t_pad:
            o_p = ttnn.pad(o_flat, [(0, 0), (0, 0), (0, t_pad - T_c), (0, 0)], 0.0)
            ttnn.deallocate(norm_p); o_flat = o_p
        else:
            o_flat = norm_p
        o_tile = ttnn.to_layout(ttnn.reshape(o_flat, (1, 1, t_pad, self.g_loc)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(o_flat)
        y_part = tp4.local_linear(o_tile, self.w_o, fid)
        ttnn.deallocate(o_tile)
        if self.head_parallel and self.chips > 1:
            return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), t_pad)
        return ops.rows(y_part, t_pad)


class BlackholeDSAMQA:
    """Head-parallel TP4 NoPE Sparse MQA (`n_kv_heads=1, head_dim=256`) + Lightning Indexer (`topk=2048`)."""

    def __init__(
        self,
        dev,
        chips: int,
        *,
        n_heads: int,
        head_dim: int,
        max_seq: int,
        topk: int,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        idx_heads: int = 8,
        idx_hd: int = 128,
        idx_eps: float = 1e-6,
        idx_q_norm_w: torch.Tensor | None = None,
        idx_q_norm_b: torch.Tensor | None = None,
        idx_wq_b: torch.Tensor | None = None,
        idx_wk: torch.Tensor | None = None,
        idx_k_norm_w: torch.Tensor | None = None,
        idx_k_norm_b: torch.Tensor | None = None,
        idx_w_proj: torch.Tensor | None = None,
        fmt: str = "bfp8",
    ):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        self.dev = dev
        self.chips = int(chips)
        self.H = int(n_heads)
        self.D = int(head_dim)
        self.max_seq = int(max_seq)
        self.topk = int(topk)
        self.fmt = fmt
        self.scale = float(self.D ** -0.5)
        self.idx_heads = int(idx_heads)
        self.idx_hd = int(idx_hd)
        self.idx_eps = float(idx_eps)
        self.idx_w_scale = float((self.idx_hd ** -0.5) * (self.idx_heads ** -0.5))
        kw = _rep_kw(dev, self.chips)

        self.head_parallel = (
            self.chips > 1
            and (self.H % self.chips == 0)
            and ((self.H // self.chips) * self.D % TILE == 0)
        )
        self.H_loc = self.H // self.chips if self.head_parallel else self.H
        self.q_loc = self.H_loc * self.D

        if self.head_parallel:
            qkv_ranks = []
            for r in range(self.chips):
                q0, q1 = r * self.q_loc, (r + 1) * self.q_loc
                qkv_ranks.append(torch.cat([wq[q0:q1], wk, wv], dim=0).contiguous())
            self.w_qkv = tp4.sharded_col_ranks(dev, qkv_ranks, fmt, self.chips)
            self.w_o = tp4.sharded_row_matrix(dev, wo, fmt, self.chips)
        else:
            self.w_qkv = tp4.replicated_matrix(dev, torch.cat([wq, wk, wv], dim=0).contiguous(), fmt, self.chips)
            self.w_o = tp4.replicated_matrix(dev, wo, fmt, self.chips)

        # KV cache: [1, 1, max_seq, D] BF16 TILE (n_kv_heads=1 replicated across chips!)
        self.k_cache = ttnn.zeros([1, 1, self.max_seq, self.D], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.v_cache = ttnn.zeros([1, 1, self.max_seq, self.D], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.kv_shard = ttnn.create_sharded_memory_config(
            shape=(TILE, self.D),
            core_grid=ops.user_grid(dev, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        k_chunk = 128 if (self.max_seq % 128 == 0) else (64 if (self.max_seq % 64 == 0) else 32)
        self._sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=k_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        self._sdpa_dec_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=0,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        self._ck_f32 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Lightning Indexer (replicated across chips; tiny!)
        self.has_indexer = idx_wq_b is not None
        if self.has_indexer:
            in_dim = int(wq.shape[1])
            self.idx_q_norm_w = ttnn.as_tensor(
                idx_q_norm_w.float().to(torch.bfloat16).reshape(1, 1, 1, in_dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.idx_q_norm_b = ttnn.as_tensor(
                idx_q_norm_b.float().to(torch.bfloat16).reshape(1, 1, 1, in_dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.idx_wq_b = tp4.replicated_matrix(dev, idx_wq_b, fmt, self.chips)
            self.idx_wk = tp4.replicated_matrix(dev, idx_wk, "bf16", self.chips)
            self.idx_k_norm_w = ttnn.as_tensor(
                idx_k_norm_w.float().to(torch.bfloat16).reshape(1, 1, 1, self.idx_hd).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            self.idx_k_norm_b = ttnn.as_tensor(
                idx_k_norm_b.float().to(torch.bfloat16).reshape(1, 1, 1, self.idx_hd).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            )
            wp_pad = torch.zeros((TILE, in_dim), dtype=torch.bfloat16)
            wp_pad[: self.idx_heads] = (idx_w_proj.float() * self.idx_w_scale).to(torch.bfloat16)
            self.idx_w_proj = tp4.replicated_matrix(dev, wp_pad, "bf16", self.chips)
            self.idx_k_cache = ttnn.zeros([1, 1, self.max_seq, self.idx_hd], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self.idx_shard = ttnn.create_sharded_memory_config(
                shape=(TILE, self.idx_hd),
                core_grid=ops.user_grid(dev, 1),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

    def reset_cache(self):
        import ttnn
        for buf in (self.k_cache, self.v_cache):
            z = ttnn.zeros_like(buf)
            ttnn.copy(z, buf)
            ttnn.deallocate(z)
        if self.has_indexer:
            z = ttnn.zeros_like(self.idx_k_cache)
            ttnn.copy(z, self.idx_k_cache)
            ttnn.deallocate(z)

    def _update_indexer_decode(self, x1, cur_pos, *, keys_only=False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        ik_raw = tp4.local_linear(x1, self.idx_wk, "hifi4")
        ik_n = ttnn.layer_norm(ik_raw, weight=self.idx_k_norm_w, bias=self.idx_k_norm_b, epsilon=self.idx_eps, compute_kernel_config=self._ck_f32)
        ttnn.deallocate(ik_raw)
        ik_sh = ttnn.interleaved_to_sharded(ik_n, self.idx_shard); ttnn.deallocate(ik_n)
        ttnn.experimental.paged_update_cache(self.idx_k_cache, ik_sh, update_idxs_tensor=cur_pos)
        ttnn.deallocate(ik_sh)
        if keys_only:
            return None, None

        q_in = ttnn.layer_norm(x1, weight=self.idx_q_norm_w, bias=self.idx_q_norm_b, epsilon=self.idx_eps, compute_kernel_config=self._ck_f32)
        iq_flat = tp4.local_linear(q_in, self.idx_wq_b, fid); ttnn.deallocate(q_in)
        iq_rm = ttnn.to_layout(iq_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(iq_flat)
        iq = ttnn.to_layout(ttnn.reshape(iq_rm, (1, 1, self.idx_heads, self.idx_hd)), ttnn.TILE_LAYOUT); ttnn.deallocate(iq_rm)

        iw_pad = tp4.local_linear(x1, self.idx_w_proj, "hifi4", out32=True)
        iw_rm = ttnn.to_layout(iw_pad, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(iw_pad)
        iw_sl = ttnn.slice(iw_rm, [0, 0, 0, 0], [1, 1, 1, self.idx_heads]); ttnn.deallocate(iw_rm)
        iw = ttnn.to_layout(ttnn.reshape(iw_sl, (1, 1, self.idx_heads, 1)), ttnn.TILE_LAYOUT); ttnn.deallocate(iw_sl)
        return iq, iw

    def _prepare_decode(self, x1, cur_pos, fid, *, short):
        import ttnn
        from . import bh_tp4_ops as tp4

        if (short and flash_option("STRATA_NEMO_SHORT_DSA", chips=self.chips)
                and (self.chips, self.H_loc, self.D, self.fmt) == (4, 8, 256, "bfp8")):
            from tt_strata.kernels.bh_nemo_dsa import project

            q = project(x1, self.w_qkv, cur_pos, self.k_cache, self.v_cache, fid)
            if q is not None:
                if self.has_indexer:
                    self._update_indexer_decode(x1, cur_pos, keys_only=True)
                return q, None, None

        qkv = tp4.local_linear(x1, self.w_qkv, fid)
        q_flat = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, 1, self.q_loc])
        k_new = ttnn.slice(qkv, [0, 0, 0, self.q_loc], [1, 1, 1, self.q_loc + self.D])
        v_new = ttnn.slice(qkv, [0, 0, 0, self.q_loc + self.D], [1, 1, 1, self.q_loc + 2 * self.D])
        ttnn.deallocate(qkv)

        k_sh = ttnn.interleaved_to_sharded(k_new, self.kv_shard); ttnn.deallocate(k_new)
        v_sh = ttnn.interleaved_to_sharded(v_new, self.kv_shard); ttnn.deallocate(v_new)
        ttnn.experimental.paged_update_cache(self.k_cache, k_sh, update_idxs_tensor=cur_pos)
        ttnn.experimental.paged_update_cache(self.v_cache, v_sh, update_idxs_tensor=cur_pos)
        ttnn.deallocate(k_sh); ttnn.deallocate(v_sh)

        iq = iw = None
        if self.has_indexer:
            iq, iw = self._update_indexer_decode(x1, cur_pos)

        q_rm = ttnn.to_layout(q_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_flat)
        q_11hd = ttnn.to_layout(ttnn.reshape(q_rm, (1, 1, self.H_loc, self.D)), ttnn.TILE_LAYOUT); ttnn.deallocate(q_rm)
        return q_11hd, iq, iw

    def decode(
        self,
        x_row,
        cur_pos,
        *,
        pos_int: int | None = None,
        mask_row_tile=None,
        use_sparse: bool = False,
        flash_decode: bool = False,
        reduce: bool = True,
        out_mc=None,
    ):
        """1-token trace-safe DSA MQA decode.

        When `use_sparse=False` (exact for `pos_int < topk`), runs Flash SDPA decode (updating `idx_k_cache`
        so long contexts past `topk` stay exact). When `use_sparse=True` (`pos_int >= topk`), runs exact
        on-NPU Lightning Indexer top-k masked attention using `idx_k_cache` + `mask_row_tile`!
        """
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        x1 = ops.rows(x_row, 1)
        sparse_window = use_sparse or (pos_int is not None and pos_int >= self.topk)
        run_sparse = self.has_indexer and sparse_window
        q_11hd, iq, iw = self._prepare_decode(x1, cur_pos, fid, short=flash_decode and not sparse_window)
        if not run_sparse:
            if iq is not None:
                ttnn.deallocate(iq); ttnn.deallocate(iw)
            ctx_11hd = ttnn.transformer.scaled_dot_product_attention_decode(
                q_11hd,
                self.k_cache,
                self.v_cache,
                is_causal=True,
                cur_pos_tensor=cur_pos,
                scale=self.scale,
                program_config=self._sdpa_dec_cfg,
                compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(q_11hd)
        else:
            from tt_strata.kernels.bh_dsa_topk_mask import dsa_topk_mask
            # Exact Lightning Indexer score: iscore[s] = sum_h iw[h] * relu(iq[h] . idx_k[s])
            # iq: [1, 1, 8, 128], idx_k_cache: [1, 1, max_seq, 128] -> isk: [1, 1, 8, max_seq]
            isk = ttnn.matmul(iq, self.idx_k_cache, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=self._ck_f32)
            ttnn.deallocate(iq)
            isk_r = ttnn.relu(isk); ttnn.deallocate(isk)
            isk_w = ttnn.multiply(isk_r, iw); ttnn.deallocate(isk_r); ttnn.deallocate(iw)
            isk_w = ttnn.fill_implicit_tile_padding(isk_w, 0.0)
            iscore = ttnn.sum(isk_w, dim=2, keepdim=True, compute_kernel_config=self._ck_f32, fast_and_approximate_mode=False)
            ttnn.deallocate(isk_w)  # [1, 1, 1, max_seq] FP32
            sp_mask = dsa_topk_mask(iscore, cur_pos, max_seq=self.max_seq, topk=self.topk, neg_mask=-1e4)
            ttnn.deallocate(iscore)

            # Attention: scores = (q @ k_cache^T) * scale + sp_mask
            sc = ttnn.matmul(q_11hd, self.k_cache, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=self._ck_f32)
            ttnn.deallocate(q_11hd)
            sc_s = ttnn.multiply(sc, self.scale); ttnn.deallocate(sc)
            sc_m = ttnn.add(sc_s, sp_mask); ttnn.deallocate(sc_s); ttnn.deallocate(sp_mask)
            probs = ttnn.softmax(sc_m, dim=-1, compute_kernel_config=self._ck_f32); ttnn.deallocate(sc_m)
            probs_bf = ttnn.typecast(probs, ttnn.bfloat16); ttnn.deallocate(probs)
            ctx_11hd = ttnn.matmul(probs_bf, self.v_cache, compute_kernel_config=self._ck_f32)
            ttnn.deallocate(probs_bf)

        ctx_rm = ttnn.to_layout(ctx_11hd, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ctx_11hd)
        ctx_flat = ttnn.to_layout(ttnn.reshape(ctx_rm, (1, 1, 1, self.q_loc)), ttnn.TILE_LAYOUT); ttnn.deallocate(ctx_rm)
        y_part = tp4.local_linear(ctx_flat, self.w_o, fid, mc=out_mc)
        ttnn.deallocate(ctx_flat)
        if (not reduce) or (not self.head_parallel) or self.chips <= 1:
            return ops.rows(y_part, 1)
        if flash_decode and flash_option("STRATA_NEMO_ROW_CCL", chips=self.chips):
            from tt_strata.kernels import bh_nemo_ccl
            return ops.rows(bh_nemo_ccl.reduce(y_part, self.chips, out_mc, flash=True), 1)
        return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips, memory_config=out_mc), 1)

    def prefill(self, x, real_n: int, *, pos_start: int = 0, mask=None):
        """Prefill real_n tokens from pos_start on (fills k_cache, v_cache, and idx_k_cache; exact causal MQA).

        After the first piece of a prompt, `mask` ([1, 1, rows, max_seq], see `later_piece_mask`) hides what follows.
        """
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        assert pos_start + real_n <= self.topk and (mask is not None) == (pos_start > 0), (
            f"DSA prefill reaches topk ({self.topk}) at most and needs a mask from the second piece on, "
            f"got pos={pos_start}, n={real_n}, mask={mask is not None}"
        )
        fid = ops.fidelity_for(self.fmt)
        t_pad = int(x.shape[-2])
        qkv = tp4.local_linear(x, self.w_qkv, fid)
        q_flat = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, t_pad, self.q_loc])
        k_new = ttnn.slice(qkv, [0, 0, 0, self.q_loc], [1, 1, t_pad, self.q_loc + self.D])
        v_new = ttnn.slice(qkv, [0, 0, 0, self.q_loc + self.D], [1, 1, t_pad, self.q_loc + 2 * self.D])
        ttnn.deallocate(qkv)

        # Fill KV caches from pos_start on
        ttnn.fill_cache(self.k_cache, k_new, 0, update_idx=pos_start)
        ttnn.fill_cache(self.v_cache, v_new, 0, update_idx=pos_start)

        # Also fill idx_k_cache so later decode past topk (e.g. d4096) has exact prefix indexer keys!
        if self.has_indexer:
            ik_raw = tp4.local_linear(x, self.idx_wk, "hifi4")
            ik_n = ttnn.layer_norm(ik_raw, weight=self.idx_k_norm_w, bias=self.idx_k_norm_b, epsilon=self.idx_eps, compute_kernel_config=self._ck_f32)
            ttnn.deallocate(ik_raw)
            ttnn.fill_cache(self.idx_k_cache, ik_n, 0, update_idx=pos_start)
            ttnn.deallocate(ik_n)

        # Reshape Q [1, 1, t_pad, H_loc*D] -> [1, H_loc, t_pad, D]
        q_rm = ttnn.to_layout(q_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(q_flat)
        q_r4 = ttnn.reshape(q_rm, (1, t_pad, self.H_loc, self.D))
        q_p4 = ttnn.permute(q_r4, (0, 2, 1, 3)); ttnn.deallocate(q_rm)
        q_bh = ttnn.to_layout(q_p4, ttnn.TILE_LAYOUT); ttnn.deallocate(q_p4)

        ctx_bh = ttnn.transformer.scaled_dot_product_attention(
            q_bh,
            self.k_cache if pos_start else k_new,
            self.v_cache if pos_start else v_new,
            attn_mask=mask,
            is_causal=mask is None,
            scale=self.scale,
            program_config=self._sdpa_cfg,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev),
        )
        ttnn.deallocate(q_bh); ttnn.deallocate(k_new); ttnn.deallocate(v_new)

        ctx_rm = ttnn.to_layout(ctx_bh, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ctx_bh)
        ctx_p = ttnn.permute(ctx_rm, (0, 2, 1, 3)); ttnn.deallocate(ctx_rm)
        ctx_flat = ttnn.to_layout(ttnn.reshape(ctx_p, (1, 1, t_pad, self.q_loc)), ttnn.TILE_LAYOUT); ttnn.deallocate(ctx_p)
        y_part = tp4.local_linear(ctx_flat, self.w_o, fid)
        ttnn.deallocate(ctx_flat)
        if self.head_parallel and self.chips > 1:
            return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), t_pad)
        return ops.rows(y_part, t_pad)


class BlackholeLatentRouter:
    """100% on-NPU sigmoid + bias top-k router for Mistral Large 5 ("logit" on Flash, "score" on Nano)."""

    def __init__(
        self,
        dev,
        chips: int,
        w_gate: torch.Tensor,
        bias: torch.Tensor,
        *,
        top_k: int = 10,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
    ):
        import ttnn
        from . import bh_tp4_ops as tp4

        assert bias_space in ("logit", "score"), f"Unknown bias_space={bias_space!r}"
        self.dev = dev
        self.chips = int(chips)
        self.E = int(w_gate.shape[0])
        self.top_k = int(top_k)
        self.scale = float(routed_scale)
        self.bias_space = bias_space
        kw = _rep_kw(dev, self.chips)

        self.w_gate = tp4.replicated_matrix(dev, w_gate.float(), "bf16", self.chips)
        self.bias = ttnn.as_tensor(
            bias.float().reshape(1, 1, 1, self.E).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **kw,
        )

    def route_row(self, x_row, *, flash_decode=False):
        """Route one `[1, 1, 1, D]` token -> `(ids_u16 [1,1,1,32] L1 RM, w_bf16 [1,1,1,32] L1 RM)`."""
        import ttnn
        from tt_strata.kernels.bh_group_router import sigmoid_group_router_fused
        from . import bh_tp4_ops as tp4

        logits = tp4.local_linear(x_row, self.w_gate, "hifi4", out32=True)
        if (flash_decode and os.environ.get("STRATA_NEMO_ROUTER") == "1" and self.bias_space == "logit"
                and (self.chips, self.E, self.top_k) == (4, 512, 10)):
            from tt_strata.kernels.bh_group_router import sigmoid_group_router_from_logits

            result = sigmoid_group_router_from_logits(
                logits, self.bias, E=512, top_k=10, n_group=1, topk_group=1,
                routed_scaling_factor=self.scale, score_mode="logit_bias")
            ttnn.deallocate(logits)
            path_in_use("STRATA_NEMO_ROUTER")
            return result

        scores = ttnn.sigmoid(logits)
        choice = ttnn.add(logits if self.bias_space == "logit" else scores, self.bias)
        ttnn.deallocate(logits)
        ids_l1, w_l1 = sigmoid_group_router_fused(
            scores,
            choice,
            E=self.E,
            top_k=self.top_k,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=self.scale,
        )
        ttnn.deallocate(scores)
        ttnn.deallocate(choice)
        return ids_l1, w_l1

    def route_batch(self, x_tile, T: int):
        """Route T tokens `[1, 1, t_pad, D]` -> `(ids_rm [1,1,T,32] u16, w_rm [1,1,T,32] bf16)`."""
        import ttnn
        from tt_strata.kernels.bh_group_router import sigmoid_group_router_batched
        from . import bh_tp4_ops as tp4

        logits = tp4.local_linear(x_tile, self.w_gate, "hifi4", out32=True)
        scores = ttnn.sigmoid(logits)
        choice = ttnn.add(logits if self.bias_space == "logit" else scores, self.bias)
        ttnn.deallocate(logits)
        ids_rm, w_rm = sigmoid_group_router_batched(
            scores,
            choice,
            T=T,
            E=self.E,
            top_k=self.top_k,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=self.scale,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(scores)
        ttnn.deallocate(choice)
        return ids_rm, w_rm


class BlackholeFlashStrataMoE:
    """Shortcut Latent MoE for NemoChonk-Flash-422B (4-slice EP4 or 1-slice TP4_I Strata S2_K/S3_K)."""

    def __init__(
        self,
        dev,
        chips: int,
        *,
        h128,
        p_slices: list[dict],
        w_gate: torch.Tensor,
        router_biases: torch.Tensor,
        w_routed_down: torch.Tensor,
        routed_norm_w: torch.Tensor,
        w_routed_up: torch.Tensor,
        w_shared_w1: torch.Tensor,
        w_shared_w2: torch.Tensor,
        top_k: int = 10,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        clamp_scale: float = 16.0,
        eps: float = 1e-5,
        latent_fmt: str = "bfp8",
        shared_fmt: str = "bfp8",
        gu_exp_cpb: int = 5,
        sharding: str = "ep",
    ):
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        assert sharding in ("ep", "tp4_i"), f"Unsupported sharding={sharding!r}"
        self.dev = dev
        self.chips = int(chips)
        self.h128 = h128
        self.p_slices = list(p_slices)
        self.sharding = sharding
        if self.sharding == "tp4_i":
            assert len(self.p_slices) == 1, f"TP4_I expects 1 per-chip slice, got {len(self.p_slices)}"
        self.k = int(top_k)
        self.clamp_scale = float(clamp_scale)
        self.eps = float(eps)
        self.latent_fmt = latent_fmt
        self.gu_exp_cpb = int(gu_exp_cpb)
        self.dim = int(w_routed_up.shape[0])
        self.latent_dim = int(w_routed_down.shape[0])

        self.router = BlackholeLatentRouter(
            dev,
            self.chips,
            w_gate,
            router_biases,
            top_k=self.k,
            routed_scale=routed_scale,
            bias_space=bias_space,
        )
        self.w_down = tp4.replicated_matrix(dev, w_routed_down, latent_fmt, self.chips)
        self.routed_norm_w = ops.norm_weight(dev, routed_norm_w, offset=0.0)
        self.sharded_up = (self.chips > 1) and (self.dim % (TILE * self.chips) == 0)
        if self.sharded_up:
            self.w_up = tp4.sharded_col_matrix(dev, w_routed_up, latent_fmt, self.chips)
        else:
            self.w_up = tp4.replicated_matrix(dev, w_routed_up, latent_fmt, self.chips)
        self.shared_mlp = BlackholeClampedReLU2MLP(
            dev,
            w_shared_w1,
            w_shared_w2,
            fmt=shared_fmt,
            clamp_scale=clamp_scale,
            chips=self.chips,
        )

    def _route_down(self, x_sc, fid, *, flash_decode):
        import ttnn
        from . import bh_tp4_ops as tp4

        if flash_decode and flash_option("STRATA_NEMO_ROUTER_DOWN", chips=self.chips):
            from tt_strata.kernels.bh_nemo_router_down import route_down

            result = route_down(x_sc, self.router, self.w_down, fid)
            if result is not None:
                return result
        ids_l1, w_l1 = self.router.route_row(x_sc, flash_decode=flash_decode)
        z = tp4.local_linear(x_sc, self.w_down, fid, mc=ttnn.L1_MEMORY_CONFIG)
        return ids_l1, w_l1, z

    def decode(self, ffn_in_row, shortcut_row, *, flash_decode=False):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.latent_fmt)
        x_sc = ops.rows(shortcut_row, 1)
        x_ffn = ops.rows(ffn_in_row, 1)

        from tt_strata.kernels import bh_nemo_ccl

        rows_ccl = bh_nemo_ccl.enabled(flash_decode, self.chips)
        joint = rows_ccl and self.sharded_up and self.shared_mlp.megatron
        ids_l1, w_l1, z = self._route_down(x_sc, fid, flash_decode=flash_decode)
        z_rot = sm.fwht128(z, self.h128, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(z)

        yr_loc = None
        for P in self.p_slices:
            y_s = sm.moe_layer_ep(
                None,
                P,
                ids_l1,
                w_l1,
                self.k,
                self.h128,
                gu_exp_cpb=self.gu_exp_cpb,
                swiglu_limit=self.clamp_scale,
                act_mode="clamped_relu2",
                x_rot=z_rot,
                reduce=False,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                flash_decode=flash_decode,
            )
            if yr_loc is None:
                yr_loc = y_s
            else:
                nxt = ttnn.add(yr_loc, y_s, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(yr_loc); ttnn.deallocate(y_s)
                yr_loc = nxt
        ttnn.deallocate(z_rot); ttnn.deallocate(ids_l1); ttnn.deallocate(w_l1)

        if rows_ccl:
            yr = bh_nemo_ccl.reduce(yr_loc, self.chips, ttnn.L1_MEMORY_CONFIG, flash=True)
        else:
            yr = sm.reduce_sum_mesh(yr_loc, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG) if self.chips > 1 else yr_loc
        yr_norm = tp4.fast_rms_norm(yr, self.routed_norm_w, self.eps, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(yr)

        if self.sharded_up:
            up_loc = tp4.local_linear(yr_norm, self.w_up, fid, mc=sm.ccl_mem_cfg())
            ttnn.deallocate(yr_norm)
            if not joint:
                routed_out = sm.all_gather_mesh(up_loc, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            routed_out = tp4.local_linear(yr_norm, self.w_up, fid, mc=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(yr_norm)

        mc = ttnn.DRAM_MEMORY_CONFIG
        shared_out = self.shared_mlp(x_ffn, rows=1, reduce=not joint, out_mc=mc)
        if joint:
            shared_out, routed_out = bh_nemo_ccl.reduce(shared_out, self.chips, mc, flash=True, up=up_loc)
        out = ttnn.add(routed_out, shared_out)
        ttnn.deallocate(routed_out); ttnn.deallocate(shared_out)
        return ops.rows(out, 1)

    def prefill(self, ffn_in, shortcut, real_n: int):
        import ttnn
        from tensix_runner import ops
        from tt_strata.format.mckp_metadata import mckp_bucket_capacity
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels import strata_moe_prefill as smp
        from . import bh_tp4_ops as tp4
        from .prompt_pieces import prompt_lengths

        fid = ops.fidelity_for(self.latent_fmt)
        t_pad = int(ffn_in.shape[-2])
        # Run routed MoE before shared_mlp so shared_out does not overlap the MoE bucket peak.
        z_all = tp4.local_linear(shortcut, self.w_down, fid)
        real_n = max(real_n, 4)  # fewer rows would need kernels of their own
        ids_rm, w_rm = self.router.route_batch(shortcut, real_n)

        if real_n <= prompt_lengths()[-1] and os.environ.get("STRATA_BATCHED_PREFILL", "1") == "1":
            P0 = self.p_slices[0]
            E_loc = int(P0["E_loc"])
            max_buckets = mckp_bucket_capacity(E_loc, self.k, t_pad)
            hdr, desc, bw = smp.bucket_local_experts(
                ids_rm, w_rm, P0, T=real_n, k=self.k, max_buckets=max_buckets, padded_rows=t_pad,
            )
            ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
            z_rot_rm = smp._fwht128_batched_tile(
                z_all, self.h128, rows_pad=t_pad, dim=self.latent_dim, deallocate_input=True,
            )
            pre = (hdr, desc, bw, z_rot_rm, max_buckets)
            yr_loc_tile = None
            for P in self.p_slices:
                y_s = smp.moe_prefill_mckp_ep(
                    None, P, None, None,
                    T=real_n, k=self.k, h128=self.h128,
                    gu_exp_cpb=3, swiglu_limit=self.clamp_scale,
                    act_mode="clamped_relu2", reduce=False, precomputed=pre,
                )
                if yr_loc_tile is None:
                    yr_loc_tile = y_s
                else:
                    nxt = ttnn.add(yr_loc_tile, y_s)
                    ttnn.deallocate(yr_loc_tile); ttnn.deallocate(y_s); yr_loc_tile = nxt
            ttnn.deallocate(z_rot_rm)
            ttnn.deallocate(hdr); ttnn.deallocate(desc); ttnn.deallocate(bw)
            yr_tile = sm.reduce_sum_mesh(yr_loc_tile, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG) if self.chips > 1 else yr_loc_tile
        else:
            z_rot_rm = smp._fwht128_batched_tile(
                z_all, self.h128, rows_pad=t_pad, dim=self.latent_dim, deallocate_input=True,
            )
            z_rows = int(z_rot_rm.shape[-2])
            ids_rows = int(ids_rm.shape[-2])

            yr_rows_rm = []
            for r in range(real_n):
                if r == 0 and z_rows == 1:
                    zr_rm = z_rot_rm
                else:
                    zr_rm = ttnn.slice(z_rot_rm, [0, 0, r, 0], [1, 1, r + 1, self.latent_dim])
                zr_t = ttnn.to_layout(zr_rm, ttnn.TILE_LAYOUT)
                if zr_rm is not z_rot_rm:
                    ttnn.deallocate(zr_rm)
                z_rot = ttnn.to_memory_config(zr_t, ttnn.L1_MEMORY_CONFIG); ttnn.deallocate(zr_t)

                if r == 0 and ids_rows == 1:
                    ir_d, wr_d = ids_rm, w_rm
                else:
                    ir_d = ttnn.slice(ids_rm, [0, 0, r, 0], [1, 1, r + 1, 32])
                    wr_d = ttnn.slice(w_rm, [0, 0, r, 0], [1, 1, r + 1, 32])
                ir_l1 = ttnn.to_memory_config(ir_d, ttnn.L1_MEMORY_CONFIG)
                wr_l1 = ttnn.to_memory_config(wr_d, ttnn.L1_MEMORY_CONFIG)
                if ir_d is not ids_rm:
                    ttnn.deallocate(ir_d); ttnn.deallocate(wr_d)

                yr_loc = None
                for P in self.p_slices:
                    y_s = sm.moe_layer_ep(
                        None, P, ir_l1, wr_l1, self.k, self.h128,
                        gu_exp_cpb=self.gu_exp_cpb, swiglu_limit=self.clamp_scale,
                        act_mode="clamped_relu2", x_rot=z_rot, reduce=False,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    if yr_loc is None:
                        yr_loc = y_s
                    else:
                        nxt = ttnn.add(yr_loc, y_s, memory_config=ttnn.L1_MEMORY_CONFIG)
                        ttnn.deallocate(yr_loc); ttnn.deallocate(y_s); yr_loc = nxt
                ttnn.deallocate(z_rot); ttnn.deallocate(ir_l1); ttnn.deallocate(wr_l1)
                yr_rows_rm.append(ttnn.to_layout(yr_loc, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG))
                ttnn.deallocate(yr_loc)
            ttnn.deallocate(z_rot_rm); ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)

            yr_cat = _concat_chunked(yr_rows_rm, dim=2, chunk=16)
            if real_n < t_pad:
                yr_pad = ttnn.pad(yr_cat, [(0, 0), (0, 0), (0, t_pad - real_n), (0, 0)], 0.0)
                ttnn.deallocate(yr_cat); yr_cat = yr_pad
            yr_loc_tile = ttnn.to_layout(yr_cat, ttnn.TILE_LAYOUT); ttnn.deallocate(yr_cat)
            yr_tile = sm.reduce_sum_mesh(yr_loc_tile, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG) if self.chips > 1 else yr_loc_tile
        yr_norm = tp4.fast_rms_norm(yr_tile, self.routed_norm_w, self.eps); ttnn.deallocate(yr_tile)
        if self.sharded_up:
            up_loc = tp4.local_linear(yr_norm, self.w_up, fid)
            ttnn.deallocate(yr_norm)
            routed_out = sm.all_gather_mesh(up_loc, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            routed_out = tp4.local_linear(yr_norm, self.w_up, fid)
            ttnn.deallocate(yr_norm)
        shared_out = self.shared_mlp(ffn_in, rows=t_pad, reduce=True, out_mc=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.add(routed_out, shared_out)
        ttnn.deallocate(routed_out); ttnn.deallocate(shared_out)
        return ops.rows(out, t_pad)


class BlackholeNanoLosslessMoE:
    """100% Lossless `bfloat8_b` EP4 Shortcut Latent MoE for NemoChonk-Nano-95B.

    Uses `bh_ep_remap_ids` (1-core BRISC, 100% on-NPU, trace-safe) + `tensix-kernels`
    `moe_relu2.up_relu2_fast(..., clamp_limit=16.0)` + `moe_fast.down_fast(..., ep_skip=True)`
    on decode, and `moe_relu2.up_relu2_rows` + `moe8.down_rows` on prefill!
    Every OCP MXFP4 E2M1 expert weight unpacks bit-exact into `bfloat8_b` (`0.000000` extra quant error).
    """

    def __init__(
        self,
        dev,
        chips: int,
        *,
        p_moe: dict,
        rank_t,
        w_gate: torch.Tensor,
        router_biases: torch.Tensor,
        w_routed_down: torch.Tensor,
        routed_norm_w: torch.Tensor,
        w_routed_up: torch.Tensor,
        w_shared_w1: torch.Tensor,
        w_shared_w2: torch.Tensor,
        top_k: int = 10,
        routed_scale: float = 3.16,
        bias_space: str = "score",
        clamp_scale: float = 16.0,
        eps: float = 1e-5,
        trunk_fmt: str = "bf16",
    ):
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        self.dev = dev
        self.chips = int(chips)
        self.P = p_moe
        self.rank_t = rank_t
        self.k = int(top_k)
        self.clamp_scale = float(clamp_scale)
        self.eps = float(eps)
        self.trunk_fmt = trunk_fmt
        self.dim = int(w_routed_up.shape[0])
        self.latent_dim = int(w_routed_down.shape[0])
        self.kw_up = 6 if (self.latent_dim // TILE) % 6 == 0 else 4
        self.kw_dn = 8 if (int(p_moe["I"]) // TILE) % 8 == 0 else 4

        self.router = BlackholeLatentRouter(
            dev,
            self.chips,
            w_gate,
            router_biases,
            top_k=self.k,
            routed_scale=routed_scale,
            bias_space=bias_space,
        )
        self.w_down = tp4.replicated_matrix(dev, w_routed_down, trunk_fmt, self.chips)
        self.routed_norm_w = ops.norm_weight(dev, routed_norm_w, offset=0.0)
        self.sharded_up = (self.chips > 1) and (self.dim % (TILE * self.chips) == 0)
        if self.sharded_up:
            self.w_up = tp4.sharded_col_matrix(dev, w_routed_up, trunk_fmt, self.chips)
        else:
            self.w_up = tp4.replicated_matrix(dev, w_routed_up, trunk_fmt, self.chips)
        self.shared_mlp = BlackholeClampedReLU2MLP(
            dev,
            w_shared_w1,
            w_shared_w2,
            fmt=trunk_fmt,
            clamp_scale=clamp_scale,
            chips=self.chips,
        )

    def decode(self, ffn_in_row, shortcut_row):
        import ttnn
        from tensix_runner import ops
        from moe import moe_fast, moe_relu2
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels.bh_ep_remap_ids import ep_remap_ids
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.trunk_fmt)
        x_sc = ops.rows(shortcut_row, 1)
        x_ffn = ops.rows(ffn_in_row, 1)

        ids_glob, w_l1 = self.router.route_row(x_sc)
        if self.chips > 1:
            ids_loc = ep_remap_ids(ids_glob, self.rank_t, chips=self.chips, k=self.k, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(ids_glob)
        else:
            ids_loc = ids_glob

        z = tp4.local_linear(x_sc, self.w_down, fid, mc=ttnn.L1_MEMORY_CONFIG)
        h = moe_relu2.up_relu2_fast(
            z,
            self.P,
            ids_loc,
            w_l1,
            self.k,
            kw=self.kw_up,
            fidelity="hifi4",
            clamp_limit=self.clamp_scale,
        )
        ttnn.deallocate(z)
        ttnn.deallocate(w_l1)
        yr_loc = moe_fast.down_fast(
            h,
            self.P,
            ids_loc,
            self.k,
            kw=self.kw_dn,
            fidelity="hifi4",
            ep_skip=(self.chips > 1),
        )
        ttnn.deallocate(h)
        ttnn.deallocate(ids_loc)

        yr = sm.reduce_sum_mesh(yr_loc, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG) if self.chips > 1 else yr_loc
        yr_norm = tp4.fast_rms_norm(yr, self.routed_norm_w, self.eps, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(yr)

        if self.sharded_up:
            up_loc = tp4.local_linear(yr_norm, self.w_up, fid, mc=sm.ccl_mem_cfg())
            ttnn.deallocate(yr_norm)
            routed_out = sm.all_gather_mesh(up_loc, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            routed_out = tp4.local_linear(yr_norm, self.w_up, fid, mc=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(yr_norm)

        shared_out = self.shared_mlp(x_ffn, rows=1, reduce=True, out_mc=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.add(routed_out, shared_out)
        ttnn.deallocate(routed_out)
        ttnn.deallocate(shared_out)
        return ops.rows(out, 1)

    def prefill(self, ffn_in, shortcut, real_n: int):
        import ttnn
        from tensix_runner import ops
        from moe import moe8, moe_relu2
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels.bh_ep_remap_ids import ep_remap_ids
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.trunk_fmt)
        t_pad = int(ffn_in.shape[-2])
        shared_out = self.shared_mlp(ffn_in, rows=t_pad, reduce=True, out_mc=ttnn.DRAM_MEMORY_CONFIG)
        z_all = tp4.local_linear(shortcut, self.w_down, fid)
        # Route & compute all t_pad rows in constant 32-row chunks -> ZERO per-real_n JIT compiles!
        ids_glob_rm, w_rm = self.router.route_batch(shortcut, t_pad)
        if self.chips > 1:
            ids_loc_rm = ep_remap_ids(ids_glob_rm, self.rank_t, chips=self.chips, k=self.k, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(ids_glob_rm)
        else:
            ids_loc_rm = ids_glob_rm

        z_rm = ttnn.to_layout(z_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(z_all)
        yr_chunks = []
        for r0 in range(0, t_pad, TILE):
            if r0 == 0 and t_pad == TILE:
                zc_rm, ic_rm, wc_rm = z_rm, ids_loc_rm, w_rm
            else:
                zc_rm = ttnn.slice(z_rm, [0, 0, r0, 0], [1, 1, r0 + TILE, self.latent_dim])
                ic_rm = ttnn.slice(ids_loc_rm, [0, 0, r0, 0], [1, 1, r0 + TILE, 32])
                wc_rm = ttnn.slice(w_rm, [0, 0, r0, 0], [1, 1, r0 + TILE, 32])
            zc_t = ttnn.to_layout(zc_rm, ttnn.TILE_LAYOUT)
            if zc_rm is not z_rm:
                ttnn.deallocate(zc_rm)
            ic_t = ttnn.to_layout(ic_rm, ttnn.TILE_LAYOUT)
            if ic_rm is not ids_loc_rm:
                ttnn.deallocate(ic_rm)
            wc_t = ttnn.to_layout(wc_rm, ttnn.TILE_LAYOUT)
            if wc_rm is not w_rm:
                ttnn.deallocate(wc_rm)
            hc = moe_relu2.up_relu2_rows(
                zc_t, self.P, ic_t, wc_t, self.k, TILE,
                kw=self.kw_up, fidelity="hifi4", clamp_limit=self.clamp_scale,
            )
            ttnn.deallocate(zc_t); ttnn.deallocate(wc_t)
            yc_loc = moe8.down_rows(hc, self.P, ic_t, self.k, TILE, kw=self.kw_dn, fidelity="hifi4")
            ttnn.deallocate(hc); ttnn.deallocate(ic_t)
            yc = sm.reduce_sum_mesh(yc_loc, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG) if self.chips > 1 else yc_loc
            yr_chunks.append(yc)
        ttnn.deallocate(z_rm); ttnn.deallocate(ids_loc_rm); ttnn.deallocate(w_rm)

        yr_tile = _concat_chunked(yr_chunks, dim=2, chunk=16)
        yr_norm = tp4.fast_rms_norm(yr_tile, self.routed_norm_w, self.eps); ttnn.deallocate(yr_tile)
        if self.sharded_up:
            up_loc = tp4.local_linear(yr_norm, self.w_up, fid)
            ttnn.deallocate(yr_norm)
            routed_out = sm.all_gather_mesh(up_loc, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            routed_out = tp4.local_linear(yr_norm, self.w_up, fid)
            ttnn.deallocate(yr_norm)
        out = ttnn.add(routed_out, shared_out)
        ttnn.deallocate(routed_out); ttnn.deallocate(shared_out)
        return ops.rows(out, t_pad)
