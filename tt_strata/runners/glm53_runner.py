#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 45-Layer 4-Chip Blackhole Strata Runner for zai-org/GLM-5.3-Flash (glm5_next, 328 GB FP8 -> 104.7 GiB MCKP_2.55).

Supports:
  - --mode tp4ep4 : 1 x MeshShape(1, 4), with EP4 or optional TP4_I routed experts.
  - --mode tp2pp2 : 2 x MeshShape(1, 2) (Board A [0,1]: L0..21 + embed, ~25.5 GiB/chip;
                    Board B [2,3]: L22..44 + hyper_head + norm + lm_head, ~26.0 GiB/chip) + 1 x 32 KiB SHM hop!
  - --mode pp4    : 4 x single-chip p150 ([11, 11, 11, 12], ~26.8 GiB/chip) + 3 x 32 KiB SHM hops.

100% on-NPU compute: embed, Sinkhorn-20 mHC (4 streams), 34x KDA (64H x 128, lower_bound=-5.0),
11x Absorbed NoPE MLA (kv_lora=512, q_lora=1536, 45 MiB total KV @ 4224!), 3x dense clamped SwiGLU,
42x sigmoid top-8 router + mixed S3_K/S2_K Strata MoE (EP2/EP1, swiglu_limit=10.0) + shared SwiGLU,
HyperHead mean, RMSNorm, lm_head, and argmax all run on Blackhole silicon.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time

import torch

from tt_strata.kernels.upload_check import checks_uploads
from tt_strata.kernels import ccl, mckp_dispatch
from ..kernels._source import path_in_use
from ..kernels.host_memory import WeightsFile
from . import kept_trace, paths as _paths, server_stop
from .compressed_decode import DecodeTraceError
from .decode_options import enable_measured
from .expert_sharding import expert_dims as _expert_dims, resolve_expert_sharding as _resolve_expert_sharding
from .expert_sharding import mckp_tp4i_shape, pack_tp4i, tp4i_source as _tp4i_source
from .prompt_pieces import later_piece_mask, one_row, prompt_lengths, prompt_pieces, warm_up_steps
from .trace_inputs import cached_decode_inputs
from .trace_stats import trace_stats

_paths.ensure_kernels_on_path()

from .bh_kda_mla import (
    BlackholeAbsorbedMLA,
    BlackholeKDA,
    BlackholeSigmoidGroupRouter,
    BlackholeSinkhornMHC,
    BlackholeSwiGLUClamped,
    TILE,
    _concat_chunked,
    _make_causal_mask_tile,
    _rep_kw,
)
from .ling32_runner import PowerSampler, dram_usage_summary

PREFIX = "model.language_model."
MD_DIR = _paths.mesh_graph_descriptor_dir()
GLM53_REPO = "zai-org/GLM-5.3-Flash"


def _tp4i_shape(cfg: dict) -> dict:
    _, _, E = _expert_dims(cfg)
    shape = mckp_tp4i_shape(cfg)
    k = int(cfg["num_experts_per_tok"])
    groups, top_groups = int(cfg.get("n_group", 1)), int(cfg.get("topk_group", 1))
    if not (0 < top_groups <= groups and E % groups == 0 and E <= 512 and E % TILE == 0
            and 0 < k <= min(16, top_groups * (E // groups))):
        raise ValueError(f"unsupported routing shape E={E}, k={k}, n_group={groups}, topk_group={top_groups}")
    return shape


class Glm53Store:
    def __init__(self, store_dir: str | Path):
        self.root = Path(store_dir)
        raw = json.loads((self.root / "config.json").read_text())
        self.cfg = raw.get("text_config", raw)
        self.source_repo = _store_source_repo(self.root)
        self._handles: dict[str, object] = {}

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def get(self, key: str) -> torch.Tensor:
        if ".layers." in key:
            lay = int(key.split(".layers.", 1)[1].split(".", 1)[0])
            return self._open(self.root / f"dense/layer_{lay:02d}.safetensors").get_tensor(key)
        return self._open(self.root / "dense/global.safetensors").get_tensor(key)

    def expert_prefix(self, layer: int) -> Path:
        return self.root / f"experts/layer_{layer:02d}.mckp"

    def pack_tp4i(self, layer: int, shape: dict) -> dict:
        return pack_tp4i(self.expert_prefix(layer), shape)


def validate_expert_sharding(store: Glm53Store, chips: int, sharding: str, layers: list[int]) -> None:
    """Check the requested layout on the host before opening a device."""
    if sharding == "tp4_i":
        if chips != 4:
            raise ValueError("--expert-sharding tp4_i requires --mode tp4ep4 on four chips")
        try:
            shape = _tp4i_shape(store.cfg)
        except ValueError as exc:
            raise ValueError(f"Store shape is incompatible with TP4_I ({exc}). Use --expert-sharding ep.") from exc
    elif sharding != "ep":
        raise ValueError(f"Unknown --expert-sharding {sharding!r}. Use ep or tp4_i.")
    H, I, E = _expert_dims(store.cfg)
    for layer in layers:
        if store.cfg["mlp_layer_types"][layer] != "sparse":
            continue
        prefix = store.expert_prefix(layer)
        if sharding == "tp4_i":
            _tp4i_source(prefix, shape)
            continue

        manifest = Path(f"{prefix}.json")
        ep_meta = Path(f"{prefix}.bh_ep{chips}.json")
        has_mckp = manifest.is_file() and Path(f"{prefix}.bin").is_file()
        has_ep = ep_meta.is_file() and Path(f"{prefix}.bh_ep{chips}.bin").is_file()
        if not (has_mckp or has_ep):
            raise ValueError(f"{prefix}: EP requires MCKP codes or a matching EP{chips} image. "
                             "Restore them, or select --expert-sharding tp4_i with --mode tp4ep4.")
        if manifest.is_file():
            m = json.loads(manifest.read_text())
            if (m["H"], m["I"], m["E"]) != (H, I, E):
                raise ValueError(f"{manifest}: store shape differs from config.json. Restore the matching EP store.")
        if not has_mckp:
            from tt_strata.packers.prepack_glm53_bh_ep4 import sidecar_matches_mckp

            m = json.loads(ep_meta.read_text())
            if (m["H"], m["I"], m["E"], m.get("chips", chips)) != (H, I, E, chips):
                raise ValueError(f"{ep_meta}: EP image differs from the requested shape. Restore the .mckp.bin file.")
            if not sidecar_matches_mckp(prefix, m):
                raise ValueError(f"{ep_meta}: EP image comes from different MCKP codes. Restore the matching pair.")


def _batched_prefill_enabled() -> bool:
    return os.environ.get("STRATA_BATCHED_PREFILL", "1") == "1"


def _prefill_plan(k: int, max_seq: int) -> tuple[int, tuple[int, ...]] | None:
    if not _batched_prefill_enabled():
        return None
    configured = prompt_lengths()
    _, _, tail_rows = prompt_pieces(max_seq, max_seq, configured)[-1]
    lengths = {rows for rows in configured if rows <= max_seq}
    return k, tuple(sorted(lengths | {tail_rows}))


class Glm53StrataMoELayer:
    def __init__(self, host, layer_id: int):
        from tt_strata.kernels import strata_moe as sm

        st, dev, c = host.store, host.device, host.cfg
        self.host = host
        self.dim, I_exp, E_base = _expert_dims(c)
        self.k = int(c["num_experts_per_tok"])
        self.chips = host.chips
        self.limit = float(c.get("swiglu_limit", 10.0))
        self.tp4i = host.expert_sharding == "tp4_i"

        p = f"{PREFIX}layers.{layer_id}.mlp."
        w_sh_g = st.get(p + "shared_experts.gate_proj.weight")
        w_sh_u = st.get(p + "shared_experts.up_proj.weight")
        w_sh_d = st.get(p + "shared_experts.down_proj.weight")
        self.fuse_shared = (
            os.environ.get("STRATA_FUSED_SHARED", "0") == "1"
            and os.environ.get("STRATA_FAST_ROUTER", "0") == "1"
            and int(w_sh_g.shape[0]) == I_exp
            and (self.k + 1) <= 16
        )
        if self.fuse_shared:
            path_in_use("STRATA_FUSED_SHARED")
        self.k_decode = self.k + 1 if self.fuse_shared else self.k
        self.router = BlackholeSigmoidGroupRouter(
            dev, self.chips,
            st.get(p + "gate.weight"),
            st.get(p + "gate.e_score_correction_bias"),
            top_k=self.k,
            n_group=int(c.get("n_group", 1)),
            topk_group=int(c.get("topk_group", 1)),
            routed_scaling_factor=float(c.get("routed_scaling_factor", 2.5)),
            extra_cnt=(1 if self.fuse_shared else 0),
            extra_id0=(E_base if self.fuse_shared else 0),
        )
        self.shared_mlp = BlackholeSwiGLUClamped(
            dev,
            w_sh_g,
            w_sh_u,
            w_sh_d,
            fmt="bfp8",
            swiglu_limit=self.limit,
        )
        prefill = _prefill_plan(self.k, host.max_seq)
        if self.tp4i:
            from tt_strata.kernels.strata_moe_tp4i import append_shared_bfp4_expert, upload_packed_layer

            shape = _tp4i_shape(c)
            packed = st.pack_tp4i(layer_id, shape)
            if self.fuse_shared:
                packed = append_shared_bfp4_expert(packed, w_sh_g, w_sh_u, w_sh_d)
            self.P = upload_packed_layer(dev, packed, dn_cpb_override=shape["dn_cpb"], prefill=prefill)
        else:
            extra_exps = [(w_sh_g, w_sh_u, w_sh_d, layer_id % max(self.chips, 1))] if self.fuse_shared else None
            self.P = sm.pack_layer_from_mixed_store(
                dev, st.expert_prefix(layer_id),
                H=self.dim, I=I_exp, E=E_base,
                chips=self.chips, dn_cpb=10,
                extra_bfp4_experts=extra_exps, prefill=prefill,
            )
        if self.chips == 4 and (self.dim, I_exp, E_base) == (4096, 2048, 288):
            mckp_dispatch.configure(self.P, "glm53", selector=host._mckp_selector)
        # Batched prefill routes only the base experts and keeps the same bucket sizes.
        self.prefill_P = dict(self.P, E=E_base, mckp_decode_only=0) if self.fuse_shared else self.P
        if self.tp4i and self.fuse_shared:
            self.prefill_P["E_loc"] = E_base

    def _run_routed_row(self, x_row, *, reduce: bool = True, out_mc=None, prefill: bool = False, decode_only=True):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        carry = decode_only and not prefill and self.chips == 4
        if carry and os.getenv("STRATA_CARRY_ROUTER") == "1":
            ids_l1, w_l1 = self.router.route_row(x_row, split_gate=True)
        else:
            ids_l1, w_l1 = self.router.route_row(x_row, include_extra=not prefill)
        x_l1 = x_row
        try:
            if x_row.memory_config().buffer_type != ttnn.BufferType.L1:
                x_l1 = ttnn.to_memory_config(x_row, ttnn.L1_MEMORY_CONFIG)
            P, k_use = (self.prefill_P, self.k) if prefill else (self.P, self.k_decode)
            if carry and os.getenv("STRATA_CARRY_EXPERT") == "1":
                P = dict(P, pair_gu=True)
            exp_cpb = max(8, k_use) if self.tp4i else 4
            kw = {"gu_exp_cpb": exp_cpb, "memory_config": out_mc or ttnn.DRAM_MEMORY_CONFIG, "swiglu_limit": self.limit}
            if self.chips > 1:
                return sm.moe_layer_ep(x_l1, P, ids_l1, w_l1, k_use, self.host.h128, reduce=reduce, **kw)
            return sm.moe_layer(x_l1, P, ids_l1, w_l1, k_use, self.host.h128, **kw)
        finally:
            if x_l1 is not x_row:
                ttnn.deallocate(x_l1)
            ttnn.deallocate(ids_l1)
            ttnn.deallocate(w_l1)

    def decode(self, x_row, *, reduce: bool = True, prefill: bool = False, decode_only=True):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        x1 = ops.rows(x_row, 1)
        if self.fuse_shared and not prefill:
            y_loc = self._run_routed_row(x1, reduce=(reduce if self.chips <= 1 else False), out_mc=sm.ccl_mem_cfg(), decode_only=decode_only)
            if self.chips <= 1 or not reduce:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        if self.chips > 1 and self.shared_mlp.megatron:
            yr_loc = self._run_routed_row(x1, reduce=False, out_mc=ttnn.L1_MEMORY_CONFIG, prefill=prefill, decode_only=decode_only)
            if os.environ.get("STRATA_SHARED_FL_DOWN", "0") == "1":
                y_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=sm.ccl_mem_cfg(), residual=yr_loc)
                ttnn.deallocate(yr_loc)
            else:
                ys_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=ttnn.L1_MEMORY_CONFIG)
                y_loc = ttnn.add(yr_loc, ys_loc, memory_config=sm.ccl_mem_cfg())
                ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            if not reduce:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        yr = self._run_routed_row(x1, reduce=True, prefill=prefill, decode_only=decode_only)
        ys = self.shared_mlp(x1, rows=1)
        out = ttnn.add(yr, ys)
        ttnn.deallocate(yr); ttnn.deallocate(ys)
        return out

    def prefill(self, x, real_n: int):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        t = int(x.shape[-2])
        real_n = max(real_n, 4)  # fewer rows would need kernels of their own
        if real_n <= prompt_lengths()[-1] and _batched_prefill_enabled():
            from tt_strata.kernels import strata_moe_prefill as smp
            # Route a fixed tensor shape in TP4_I. The bucketer and scatter still use the real row count.
            ids_rm, w_rm = self.router.route_batch(x, t if self.tp4i else real_n)
            gu_exp_cpb = 8 if self.tp4i else 3
            if self.chips > 1 and self.shared_mlp.megatron:
                yr_loc = smp.moe_prefill_mckp_ep(
                    x, self.prefill_P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                    gu_exp_cpb=gu_exp_cpb, swiglu_limit=self.limit, reduce=False,
                )
                ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
                ys_loc = self.shared_mlp.forward_partial(x, rows=t)
                y_loc = ttnn.add(yr_loc, ys_loc); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
                return ops.rows(sm.reduce_sum_mesh(y_loc, self.chips), t)
            yr = smp.moe_prefill_mckp_ep(
                x, self.prefill_P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                gu_exp_cpb=gu_exp_cpb, swiglu_limit=self.limit, reduce=True,
            )
            ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
            ys = self.shared_mlp(x, rows=t)
            out = ttnn.add(yr, ys); ttnn.deallocate(yr); ttnn.deallocate(ys)
            return ops.rows(out, t)

        rows = []
        for r in range(real_n):
            xr = ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, self.dim])
            rows.append(self.decode(xr, prefill=self.tp4i, decode_only=False))
            ttnn.deallocate(xr)
        out = _concat_chunked(rows, dim=2, chunk=16)
        if real_n < t:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, t - real_n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT); ttnn.deallocate(rm)
        return ops.rows(out, t)


class Glm53DecoderLayer:
    def __init__(self, host, layer_id: int):
        from tensix_runner import ops

        st, dev, c = host.store, host.device, host.cfg
        self.layer_id = layer_id
        self.chips = int(host.chips)
        self.eps = float(c["rms_norm_eps"])
        self.hc_mult = int(c.get("hc_mult", 4))
        p = f"{PREFIX}layers.{layer_id}."

        self.attn_hc = BlackholeSinkhornMHC(
            dev, host.chips, st.get(p + "hc_attn_fn"), st.get(p + "hc_attn_base"), st.get(p + "hc_attn_scale"),
            hc_mult=self.hc_mult, iters=int(c.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(c.get("hc_eps", 1e-6)), rms_eps=self.eps,
        )
        self.ffn_hc = BlackholeSinkhornMHC(
            dev, host.chips, st.get(p + "hc_ffn_fn"), st.get(p + "hc_ffn_base"), st.get(p + "hc_ffn_scale"),
            hc_mult=self.hc_mult, iters=int(c.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(c.get("hc_eps", 1e-6)), rms_eps=self.eps,
        )
        self.in_norm = ops.norm_weight(dev, st.get(p + "input_layernorm.weight"), offset=0.0)
        self.post_norm = ops.norm_weight(dev, st.get(p + "post_attention_layernorm.weight"), offset=0.0)

        self.is_mla = (c["layer_types"][layer_id] != "linear_attention")
        ap = p + "self_attn."
        if self.is_mla:
            self.attn = BlackholeAbsorbedMLA(
                dev, host.chips,
                n_heads=int(c["num_attention_heads"]),
                kv_lora_rank=int(c["kv_lora_rank"]),
                qk_nope_dim=int(c["qk_nope_head_dim"]),
                qk_rope_dim=int(c["qk_rope_head_dim"]),  # 0 -> pure NoPE!
                v_dim=int(c["v_head_dim"]),
                max_seq=host.max_seq,
                eps=self.eps,
                w_qa=st.get(ap + "q_a_proj.weight"),
                qa_norm_w=st.get(ap + "q_a_layernorm.weight"),
                w_qb=st.get(ap + "q_b_proj.weight"),
                w_kv_a=st.get(ap + "kv_a_proj_with_mqa.weight"),
                kv_a_norm_w=st.get(ap + "kv_a_layernorm.weight"),
                w_kv_b=st.get(ap + "kv_b_proj.weight"),
                w_o=st.get(ap + "o_proj.weight"),
                fmt="bfp8",
            )
        else:
            lac = c["linear_attn_config"]
            self.attn = BlackholeKDA(
                dev, host.chips,
                num_heads=int(lac["num_heads"]),
                head_dim=int(lac["head_dim"]),
                conv_k=int(lac.get("short_conv_kernel_size", 4)),
                lower_bound=lac.get("gate_lower_bound", -5.0),
                eps=self.eps,
                w_q=st.get(ap + "q_proj.weight"), w_k=st.get(ap + "k_proj.weight"), w_v=st.get(ap + "v_proj.weight"),
                q_conv_w=st.get(ap + "q_conv1d.weight"), k_conv_w=st.get(ap + "k_conv1d.weight"), v_conv_w=st.get(ap + "v_conv1d.weight"),
                w_fa=st.get(ap + "f_a_proj.weight"), w_fb=st.get(ap + "f_b_proj.weight"),
                w_ga=st.get(ap + "g_a_proj.weight"), w_gb=st.get(ap + "g_b_proj.weight"),
                w_b=st.get(ap + "b_proj.weight"), a_log=st.get(ap + "A_log"), dt_bias=st.get(ap + "dt_bias"),
                o_norm_w=st.get(ap + "o_norm.weight"), w_o=st.get(ap + "o_proj.weight"),
                fmt="bfp8",
            )

        self.is_moe = (c["mlp_layer_types"][layer_id] == "sparse")
        if self.is_moe:
            self.mlp = Glm53StrataMoELayer(host, layer_id)
        else:
            mp_p = p + "mlp."
            self.mlp = BlackholeSwiGLUClamped(
                dev,
                st.get(mp_p + "gate_proj.weight"), st.get(mp_p + "up_proj.weight"), st.get(mp_p + "down_proj.weight"),
                fmt="bfp8", swiglu_limit=float(c.get("swiglu_limit", 10.0)),
            )

    def prefill(self, streams: tuple, real_n: int, mask_tab, *, pos_start: int = 0, mask=None):
        import ttnn
        from tensix_runner import ops
        mhc_a, col_a = self.attn_hc.collapse_batch(streams)
        ha = ops.rms_norm(col_a, self.in_norm, self.eps); ttnn.deallocate(col_a)
        ya = self.attn.prefill(ha, real_n, mask_tab, pos_start=pos_start, mask=mask) if self.is_mla else self.attn.prefill(ha, real_n, pos_start=pos_start)
        ttnn.deallocate(ha)
        streams = self.attn_hc.inject_batch(streams, ya, mhc_a)

        mhc_m, col_m = self.ffn_hc.collapse_batch(streams)
        hm = ops.rms_norm(col_m, self.post_norm, self.eps); ttnn.deallocate(col_m)
        ym = self.mlp.prefill(hm, real_n) if self.is_moe else self.mlp(hm, rows=int(hm.shape[-2]))
        ttnn.deallocate(hm)
        streams = self.ffn_hc.inject_batch(streams, ym, mhc_m)
        return streams

    def decode_step(self, hyper_4xh, cur_pos, idx_pos, mask_row):
        import ttnn
        from tt_strata.kernels import strata_moe as sm
        fuse_r4 = (self.chips == 4 and os.environ.get("STRATA_FUSED_MHC_R4", "0") == "1" and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4")
        fuse_prepare = os.environ.get("STRATA_FUSED_MHC_PREPARE", "1") == "1"
        post_a, comb_a, ha = self.attn_hc.prepare_decode(hyper_4xh, self.in_norm, self.eps, fuse=fuse_prepare)
        if fuse_r4:
            ya_loc = self.attn.decode(ha, cur_pos, idx_pos, mask_row, reduce=False) if self.is_mla else self.attn.decode(ha, reduce=False)
            ttnn.deallocate(ha)
            hyper_4xh = self.attn_hc.gather_inject_reduce4(hyper_4xh, ya_loc, post_a, comb_a)
        else:
            ya = self.attn.decode(ha, cur_pos, idx_pos, mask_row) if self.is_mla else self.attn.decode(ha)
            ttnn.deallocate(ha)
            hyper_4xh = self.attn_hc.inject(hyper_4xh, ya, post_a, comb_a)

        post_m, comb_m, hm = self.ffn_hc.prepare_decode(hyper_4xh, self.post_norm, self.eps, fuse=fuse_prepare)
        try:
            if self.is_moe:
                ym = self.mlp.decode(hm, reduce=not fuse_r4)
            elif fuse_r4:
                ym = self.mlp.forward_partial(hm, rows=1, out_mc=sm.ccl_mem_cfg())
            else:
                ym = self.mlp(hm, rows=1)
        except mckp_dispatch.RetryMckpTrace:
            # The injection normally consumes these, including the attention-updated residual.
            ttnn.deallocate(hyper_4xh)
            ttnn.deallocate(post_m)
            if comb_m is not None:
                ttnn.deallocate(comb_m)
            raise
        finally:
            ttnn.deallocate(hm)
        if fuse_r4:
            return self.ffn_hc.gather_inject_reduce4(hyper_4xh, ym, post_m, comb_m)
        return self.ffn_hc.inject(hyper_4xh, ym, post_m, comb_m)


class Glm53StageHost:
    @checks_uploads
    def __init__(self, store: Glm53Store, dev, layer_ids: list[int], *, chips: int, has_embed: bool, has_head: bool,
                 max_seq: int = 4224, use_trace: bool = False, expert_sharding: str | None = None):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        self.store = store
        self.device = dev
        self.chips = chips
        self.expert_sharding = _resolve_expert_sharding(expert_sharding)
        self._mckp_selector = mckp_dispatch.ModeSelector(
            "glm53", self.expert_sharding, chips,
            # Hydra shares the runner and shape. Use the source recorded by the packer.
            default=getattr(store, "source_repo", None) == GLM53_REPO,
        )
        if self.expert_sharding != "ep":
            validate_expert_sharding(store, chips, self.expert_sharding, layer_ids)
        self.cfg = c = store.cfg
        self.dim = int(c["hidden_size"])
        self.vocab = int(c["vocab_size"])
        self.hc_mult = int(c.get("hc_mult", 4))
        self.eps = float(c["rms_norm_eps"])
        self.max_seq = max_seq
        self.use_trace = bool(use_trace)
        self._trace = self._trace_in = self._trace_out = None
        self._trace_failed = False
        self._trace_replays = 0

        self.h128 = sm.fwht128_matrix(dev)
        self.mask_tab = _make_causal_mask_tile(dev, chips, max_seq)
        self.layer_ids = sorted(layer_ids)
        self.has_embed = has_embed
        self.has_head = has_head

        self.embedding = None
        if has_embed:
            ew = store.get(PREFIX + "embed_tokens.weight").to(torch.bfloat16)
            self.embedding = ttnn.as_tensor(
                ew, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **({"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if chips > 1 else {}),
            )

        t0 = time.time()
        self.layers = {}
        for idx_l, lid in enumerate(self.layer_ids):
            self.layers[lid] = Glm53DecoderLayer(self, lid)
            ttnn.synchronize_device(dev)
            if (idx_l + 1) % 5 == 0 or idx_l == len(self.layer_ids) - 1:
                print(f"    [GLM53 chips={chips} L{lid:02d}] {idx_l+1}/{len(self.layer_ids)} ({time.time()-t0:.1f}s) dram={dram_usage_summary(dev)}", flush=True)
            else:
                print(f"    [GLM53 chips={chips} L{lid:02d}] {idx_l+1}/{len(self.layer_ids)} ({time.time()-t0:.1f}s)", flush=True)
        self.final_norm = None
        self.lm_head = None
        if has_head:
            from . import bh_tp4_ops as tp4
            self.final_norm = ops.norm_weight(dev, store.get(PREFIX + "norm.weight"), offset=0.0)
            self.lm_head = tp4.sharded_col_lm_head(dev, store.get("lm_head.weight"), "bfp8", chips)
        print(f"  [GLM53 STAGE chips={chips} L{self.layer_ids[0]}..{self.layer_ids[-1]}] loaded in {time.time()-t0:.1f}s | dram={dram_usage_summary(dev)}", flush=True)

    def _make_ids(self, tokens: list[int], *, device: bool, rows: int = TILE):
        import ttnn
        pad_to = ((max(rows, len(tokens)) + TILE - 1) // TILE) * TILE
        t = torch.zeros((1, pad_to), dtype=torch.int32)
        t[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        return ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **_rep_kw(self.device, self.chips),
        )

    def _position(self, pos: int, *, device: bool):
        import ttnn
        p = torch.tensor([pos], dtype=torch.int32)
        kw = _rep_kw(self.device, self.chips)
        cur = ttnn.from_torch(p, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device if device else None, **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}), **kw)
        idx = ttnn.from_torch(p.reshape(1, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device if device else None, **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}), **kw)
        return cur, idx

    def _embed_hyper(self, tok_t):
        import ttnn
        from tensix_runner import ops
        e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        e4 = ttnn.reshape(e, (1, 1, e.shape[-2], e.shape[-1]))
        if self.chips > 1:
            ef = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4); e4 = ef
        e1 = ops.rows(e4, 1)
        e_rm = ttnn.to_layout(e1, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(e1)
        h_rm = ttnn.concat([e_rm] * self.hc_mult, dim=2); ttnn.deallocate(e_rm)
        hyper = ttnn.to_layout(h_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(h_rm)
        return hyper

    def release_trace(self):
        import ttnn

        trace, inputs, output = self._trace, self._trace_in, self._trace_out
        self._trace = self._trace_in = self._trace_out = None
        if (trace is not None or self._trace_failed) and ttnn.is_trace_capture_active(self.device):
            # The queue cannot run eager work or release the trace while it is recording.
            raise DecodeTraceError("GLM decode trace did not finish recording")
        if trace is not None:
            ttnn.synchronize_device(self.device, cq_id=0)
            try: ttnn.release_trace(self.device, trace)
            except Exception: pass
        for t in (inputs or []):
            try: ttnn.deallocate(t)
            except Exception: pass
        if output is not None:
            try: ttnn.deallocate(output)
            except Exception: pass

    def reset_states(self):
        import ttnn
        kept_trace.before_prompt(self)
        for lay in self.layers.values():
            if not lay.is_mla:
                zs = ttnn.zeros_like(lay.attn.state); ttnn.copy(zs, lay.attn.state); ttnn.deallocate(zs)
                for s in lay.attn.conv_ring:
                    zr = ttnn.zeros_like(s); ttnn.copy(zr, s); ttnn.deallocate(zr)
                if getattr(lay.attn, "conv_state_3d", None) is not None:
                    zc = ttnn.zeros_like(lay.attn.conv_state_3d); ttnn.copy(zc, lay.attn.conv_state_3d); ttnn.deallocate(zc)

    def warm_up_steps(self):
        return warm_up_steps(
            reset=self.reset_states, prefill=lambda ids: self.prefill_stage(ids, None)[0],
            decode=lambda tok, pos: self.step(tok, pos, None)[0], limit=self.max_seq - 1,
        )

    def _prefill_piece(self, tokens: list[int], start: int, t_pad: int):
        """Run a piece of a prompt that another one follows. States and caches carry over."""
        import ttnn

        for s in self._prefill_layers(self._embed_streams(tokens, t_pad), len(tokens), start, t_pad):
            ttnn.deallocate(s)

    def _embed_streams(self, tokens: list[int], t_pad: int) -> tuple:
        import ttnn
        from tensix_runner import ops

        tok_t = self._make_ids(tokens, device=True, rows=t_pad)
        e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tok_t)
        e4 = ttnn.reshape(e, (1, 1, e.shape[-2], e.shape[-1]))
        if self.chips > 1:
            ef = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4); e4 = ef
        e_pad = ops.rows(e4, t_pad)
        return tuple([e_pad] + [ttnn.clone(e_pad) for _ in range(self.hc_mult - 1)])

    def _prefill_layers(self, streams: tuple, n: int, start: int, t_pad: int, dump_layers=None, dumps=None) -> tuple:
        import ttnn

        mask = later_piece_mask(self.device, self.chips, start, t_pad, self.max_seq, hidden_value=-1e4) if start else None
        for lid in self.layer_ids:
            streams = self.layers[lid].prefill(streams, n, self.mask_tab, pos_start=start, mask=mask)
            if dump_layers and lid in dump_layers:
                dumps[f"L{lid:02d}"] = torch.stack(
                    [ttnn.to_torch(streams[s]).reshape(t_pad, self.dim)[n - 1] for s in range(self.hc_mult)],
                    dim=0,
                ).to(torch.bfloat16).contiguous()
        if mask is not None:
            ttnn.deallocate(mask)
        return streams

    def prefill_stage(self, tokens: list[int], streams_host_bf16: torch.Tensor | None = None, *, dump_layers: set[int] | None = None, return_logits: bool = False):
        import ttnn
        from tensix_runner import ops

        kept_trace.before_prompt(self)
        *earlier, (start, n, t_pad) = prompt_pieces(len(tokens), self.max_seq)
        if earlier and not (self.has_embed and self.has_head):
            start, n = 0, len(tokens)
            t_pad = (n + TILE - 1) // TILE * TILE
            earlier = []
        for first, count, rows in earlier:
            self._prefill_piece(tokens[first:first + count], first, rows)
        dumps: dict[str, torch.Tensor] = {}
        if self.has_embed:
            streams = self._embed_streams(tokens[start:], t_pad)
        else:
            streams = tuple(
                ttnn.from_torch(
                    streams_host_bf16[s].reshape(1, 1, t_pad, self.dim).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw(self.device, self.chips),
                )
                for s in range(self.hc_mult)
            )
        streams = self._prefill_layers(streams, n, start, t_pad, dump_layers, dumps)
        if self.has_head:
            summed = None
            for s in range(self.hc_mult):
                row_s = one_row(streams[s], n - 1)
                if summed is None:
                    summed = row_s
                else:
                    s2 = ttnn.add(summed, row_s); ttnn.deallocate(summed); ttnn.deallocate(row_s); summed = s2
            mean_h = ttnn.multiply(summed, 1.0 / self.hc_mult); ttnn.deallocate(summed)
            normed = ops.rms_norm(ops.rows(mean_h, 1), self.final_norm, self.eps); ttnn.deallocate(mean_h)
            from . import bh_tp4_ops as tp4
            head_fid = os.environ.get("STRATA_LM_HEAD_FID", "hifi2")
            logits = tp4.lm_head_linear(normed, self.lm_head, self.chips, head_fid); ttnn.deallocate(normed)
            if return_logits:
                dumps["logits"] = ttnn.to_torch(logits).reshape(-1)[: self.vocab].float().contiguous()
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            tok_id = int(ttnn.to_torch(top).reshape(-1)[0].item()); ttnn.deallocate(top)
            return tok_id, dumps
        out_h = torch.stack(
            [ttnn.to_torch(streams[s]).reshape(t_pad, self.dim) for s in range(self.hc_mult)],
            dim=0,
        ).to(torch.bfloat16).contiguous()
        for s in streams:
            ttnn.deallocate(s)
        return out_h, dumps

    def _decode_body(self, primary, cur, idx, dump_layers: set[int] | None = None, dumps_out: dict | None = None, ret_logits: bool = False):
        import ttnn
        from tensix_runner import ops
        hyper = self._embed_hyper(primary) if self.has_embed else ttnn.clone(primary)
        mrow = None if self.mask_tab is None else ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self.mask_tab, layout=ttnn.TILE_LAYOUT))
        try:
            for lid in self.layer_ids:
                hyper = self.layers[lid].decode_step(hyper, cur, idx, mrow)
                if dump_layers and lid in dump_layers and dumps_out is not None:
                    dumps_out[f"L{lid:02d}"] = ttnn.to_torch(hyper).reshape(self.hc_mult, self.dim).to(torch.bfloat16).contiguous()
        finally:
            if mrow is not None:
                ttnn.deallocate(mrow)
        if self.has_head:
            # Glm5NextTextHyperHead: unweighted mean over hc_mult=4 streams!
            summed = ttnn.sum(hyper, dim=2, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
            ttnn.deallocate(hyper)
            mean_h = ttnn.multiply(summed, 1.0 / self.hc_mult); ttnn.deallocate(summed)
            from . import bh_tp4_ops as tp4
            normed = tp4.fast_rms_norm(ops.rows(mean_h, 1), self.final_norm, self.eps); ttnn.deallocate(mean_h)
            head_fid = os.environ.get("STRATA_LM_HEAD_FID", "hifi2")
            capture = getattr(self, "_read_decode_logits", None) is not None
            if not capture and not ret_logits and os.environ.get("STRATA_FAST_HEAD", "0") == "1" and self.chips > 1:
                top_m16, v_loc = tp4.lm_head_fast_top1(normed, self.lm_head, self.chips, head_fid)
                if top_m16 is not None:
                    ttnn.deallocate(normed)
                    self._fast_head_vloc = v_loc
                    return top_m16
            self._fast_head_vloc = 0
            logits = tp4.lm_head_linear(normed, self.lm_head, self.chips, head_fid); ttnn.deallocate(normed)
            if capture:
                return logits  # Keep the gathered tensor alive across trace replays.
            if ret_logits and dumps_out is not None:
                dumps_out["logits"] = ttnn.to_torch(logits).reshape(-1)[: self.vocab].float().contiguous()
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            return top
        return hyper

    def _decode_inputs(self, token: int, pos: int, hyper_host_bf16: torch.Tensor | None, *, device: bool):
        import ttnn
        if not device and self.has_embed:
            host = cached_decode_inputs(self, token, pos)
            if host is not None:
                return host
        if self.has_embed:
            primary = self._make_ids([token], device=device)
        else:
            primary = ttnn.from_torch(
                hyper_host_bf16.reshape(1, 1, self.hc_mult, self.dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device if device else None,
                **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
                **_rep_kw(self.device, self.chips),
            )
        cur, idx = self._position(pos, device=device)
        return (primary, cur, idx)

    def _read_out(self, out_dev):
        import ttnn
        if self.has_head:
            if read_logits := getattr(self, "_read_decode_logits", None):
                return read_logits(out_dev)
            if getattr(self, "_fast_head_vloc", 0) > 0:
                from . import bh_tp4_ops as tp4
                return tp4.read_picked_token(out_dev, self.chips)
            return int(ttnn.to_torch(out_dev).reshape(-1)[0].item())
        return ttnn.to_torch(out_dev).reshape(self.hc_mult, self.dim).to(torch.bfloat16).contiguous()

    def step(self, token: int, pos: int, hyper_host_bf16: torch.Tensor | None, *, dump_layers: set[int] | None = None, ret_logits: bool = False):
        import ttnn
        if self._trace_failed and ttnn.is_trace_capture_active(self.device):
            raise DecodeTraceError("GLM decode trace is still recording")
        if dump_layers or ret_logits:
            dumps = {}
            ins = self._decode_inputs(token, pos, hyper_host_bf16, device=True)
            od = self._decode_body(*ins, dump_layers=dump_layers, dumps_out=dumps, ret_logits=ret_logits)
            res = self._read_out(od); ttnn.deallocate(od)
            for t in ins: ttnn.deallocate(t)
            return res, dumps

        if self.use_trace and not self._trace_failed:
            kept_trace.before_step(self)
            if self._trace is None:
                try:
                    self._trace_in = list(self._decode_inputs(token, pos, hyper_host_bf16, device=True))
                    oe = self._decode_body(*self._trace_in)
                    res = self._read_out(oe); ttnn.deallocate(oe)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._trace = tid
                    try: self._trace_out = self._decode_body(*self._trace_in)
                    finally: ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    kept_trace.recorded(self)
                    return res, {}
                except Exception as exc:
                    self._trace_failed = True
                    self.release_trace()
                    if isinstance(exc, mckp_dispatch.RetryMckpTrace):
                        # The next step warms the fallback before recapturing.
                        self._trace_failed = False
                    else:
                        print(f"  [GLM53 TRACE FALLBACK -> EAGER] L{self.layer_ids[0]}..{self.layer_ids[-1]}: {exc}", flush=True)
                    if "res" in locals():
                        return res, {}
                    raise  # A partial eager step may already have updated the cache.
            else:
                # A trace retains the MCKP workload selected when captured.
                # Release it before capturing a different unpack mode.
                for h, d in zip(self._decode_inputs(token, pos, hyper_host_bf16, device=False), self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
                ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
                self._trace_replays += 1
                return self._read_out(self._trace_out), {}

        ins = self._decode_inputs(token, pos, hyper_host_bf16, device=True)
        od = self._decode_body(*ins)
        res = self._read_out(od); ttnn.deallocate(od)
        for t in ins: ttnn.deallocate(t)
        return res, {}


def _stage_worker(sid: int, spec: dict, store_dir: str, max_seq: int, use_trace: bool, in_q, out_q, cmd_q):
    os.environ["TT_VISIBLE_DEVICES"] = spec["visible"]
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = spec["mgd"]
    os.environ["TT_METAL_CACHE"] = spec["cache"]
    os.environ["TENSIX_DECODE_PROGRAM"] = "fast"
    os.environ["OMP_NUM_THREADS"] = "8"
    try: os.sched_setaffinity(0, set(spec["cpus"]))
    except Exception: pass

    from tensix_runner import ops
    from . import bh_tp4_ops as tp4

    chips = len(spec["visible"].split(","))
    server_stop.exit_on_sigterm()
    dev = stage = None
    try:
        dev = tp4.open_mesh(chips=chips, trace_region_size=(96 * 1024 * 1024 if use_trace else 0))
        stage = Glm53StageHost(
            Glm53Store(store_dir), dev, spec["layers"],
            chips=chips, has_embed=spec["has_embed"], has_head=spec["has_head"],
            max_seq=max_seq, use_trace=use_trace,
        )
        cmd_q.put(("READY", sid, dram_usage_summary(dev)))
        while True:
            msg = in_q.get()
            if msg is None: break
            if msg[0] == "RESET":
                stage.reset_states(); out_q.put(("RESET_OK",))
            elif msg[0] == "PREFILL":
                _, toks, payload, dset, rlog = msg
                res, dumps = stage.prefill_stage(toks, payload, dump_layers=dset, return_logits=rlog)
                out_q.put(("PREFILL_RES", res, dumps))
            elif msg[0] == "STEP":
                _, tok, pos, payload, dset, rlog = msg
                res, dumps = stage.step(tok, pos, payload, dump_layers=dset, ret_logits=rlog)
                out_q.put(("STEP_RES", res, dumps))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        server_stop.report_worker_error(cmd_q, sid, exc)
        raise
    finally:
        if dev is not None:
            tp4.close_stage(dev, chips, stage)
        ops._COLUMN_SPLIT.clear()


def build_stage_specs(
    mode: str,
    split_a: int = 22,
    *,
    cache_dir: str | None = None,
    mgd_override: str | None = None,
) -> list[dict]:
    md_dir = MD_DIR or _paths.mesh_graph_descriptor_dir()
    if mode == "tp4ep4":
        return [{
            "visible": "0,1,2,3",
            "mgd": _paths.default_1x4_mgd(mgd_override),
            "cache": _paths.default_cache_dir("glm53_tp4ep4", cache_dir),
            "cpus": list(range(32)),
            "layers": list(range(45)),
            "has_embed": True,
            "has_head": True,
        }]
    if mode == "tp2pp2":
        mgd = mgd_override or f"{md_dir}/p300_mesh_graph_descriptor.textproto"
        return [
            {"visible": "0,1", "mgd": mgd, "cache": _paths.default_cache_dir("glm53_boardA", cache_dir), "cpus": list(range(0, 8)) + list(range(16, 24)), "layers": list(range(0, split_a)), "has_embed": True, "has_head": False},
            {"visible": "2,3", "mgd": mgd, "cache": _paths.default_cache_dir("glm53_boardB", cache_dir), "cpus": list(range(8, 16)) + list(range(24, 32)), "layers": list(range(split_a, 45)), "has_embed": False, "has_head": True},
        ]
    mgd = mgd_override or f"{md_dir}/p150_mesh_graph_descriptor.textproto"
    splits = [list(range(0, 11)), list(range(11, 22)), list(range(22, 33)), list(range(33, 45))]
    cpus = [[0,1,2,3,16,17,18,19],[4,5,6,7,20,21,22,23],[8,9,10,11,24,25,26,27],[12,13,14,15,28,29,30,31]]
    return [{"visible": str(i), "mgd": mgd, "cache": _paths.default_cache_dir(f"glm53_chip{i}", cache_dir), "cpus": cpus[i], "layers": splits[i], "has_embed": (i == 0), "has_head": (i == 3)} for i in range(4)]


def _store_source_repo(store: Path) -> str | None:
    try:
        state = json.loads((store / "pack_state.json").read_text())
    except (OSError, ValueError):
        return None
    repo = state.get("repo") if isinstance(state, dict) else None
    return str(repo) if repo else None


def _resolve_model_name(store: Path, override: str = "") -> str:
    return override or _store_source_repo(store) or GLM53_REPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("glm53_store"))
    ap.add_argument("--model-name", default="", help="Model name recorded in JSON outputs (defaults to pack_state.json repo or zai-org/GLM-5.3-Flash)")
    ap.add_argument("--cache-dir", default="", help="TT-NN compile cache root (or set TENSIX_STRATA_CACHE)")
    ap.add_argument("--mgd", default="", help="Override mesh graph descriptor path (or set TENSIX_1X4_MGD)")
    ap.add_argument("--mode", choices=["tp4ep4", "tp2pp2", "pp4"], default="tp4ep4")
    ap.add_argument("--expert-sharding", choices=("ep", "tp4_i"), default=None,
                    help="Whole experts on individual chips (ep, the default), or every expert across four chips (tp4_i). Also STRATA_MOE_SHARDING")
    ap.add_argument("--fabric", default="FABRIC_1D")
    ap.add_argument("--split", type=int, default=22)
    ap.add_argument("--prompt", default="Explain what a mixture-of-experts transformer is in two sentences.")
    ap.add_argument("--prompt-ids-json", type=Path, help="Use an exact prompt from a JSON array of token IDs")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=4224)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-prefill-only", action="store_true", help="Run only warm pp32 + pp512 prefill suite with 4 Hz power")
    ap.add_argument("--dump-checkpoints", default="")
    ap.add_argument("--out-json", default=_paths.default_results_path("phase3_glm53_4chip.json"))
    args = ap.parse_args()

    args.expert_sharding = _resolve_expert_sharding(args.expert_sharding)
    store = Path(args.store)
    specs = build_stage_specs(args.mode, split_a=args.split, cache_dir=getattr(args, "cache_dir", None) or None, mgd_override=getattr(args, "mgd", None) or None)
    try:
        prompt_lengths()
        store_info = Glm53Store(store)
        for spec in specs:
            validate_expert_sharding(store_info, len(spec["visible"].split(",")), args.expert_sharding, spec["layers"])
    except (KeyError, OSError, ValueError) as exc:
        ap.error(str(exc))
    from tokenizers import Tokenizer

    model_name = _resolve_model_name(store, args.model_name)
    if (_store_source_repo(store) or GLM53_REPO) == GLM53_REPO:  # only hydra-1-flash, which shares this runner, was measured with all bits
        os.environ.setdefault("STRATA_ROUTER_FULL_BITS", "0")
    tok = Tokenizer.from_file(str(store / "tokenizer.json"))
    if args.prompt_ids_json is None:
        prompt_ids = tok.encode(args.prompt, add_special_tokens=False).ids
    else:
        try:
            prompt_ids = json.loads(args.prompt_ids_json.read_text())
            vocab = int(store_info.cfg["vocab_size"])
            if not isinstance(prompt_ids, list) or not prompt_ids or any(
                type(token) is not int or not 0 <= token < vocab for token in prompt_ids
            ):
                raise ValueError("expected a nonempty JSON array of model token IDs")
            if len(prompt_ids) + max(0, args.max_new_tokens - 1) > args.max_seq:
                raise ValueError("prompt and decode steps exceed --max-seq")
        except (KeyError, OSError, ValueError) as exc:
            ap.error(str(exc))

    t_load0 = time.perf_counter()
    stage_dram = {}
    procs = []
    in_qs = []
    direct_stage = None
    direct_dev = None

    try:
        if args.mode == "tp4ep4":
            sp = specs[0]
            os.environ["TT_VISIBLE_DEVICES"] = sp["visible"]
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = sp["mgd"]
            os.environ["TT_METAL_CACHE"] = sp["cache"]
            os.environ["TENSIX_DECODE_PROGRAM"] = "fast"
            os.environ["STRATA_FABRIC"] = args.fabric
            enable_measured("glm53")
            Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
            from . import bh_tp4_ops as tp4
            direct_dev = tp4.open_mesh(chips=4, trace_region_size=(96 * 1024 * 1024 if args.trace else 0), fabric=args.fabric)
            direct_stage = Glm53StageHost(
                store_info, direct_dev, sp["layers"],
                chips=4, has_embed=True, has_head=True, max_seq=args.max_seq, use_trace=args.trace,
                expert_sharding=args.expert_sharding,
            )
            stage_dram["stage_0"] = dram_usage_summary(direct_dev)
            load_s = time.perf_counter() - t_load0
            layout = "TP4+EP4" if args.expert_sharding == "ep" else "TP4_I"
            print(f"[GLM53 4-CHIP {layout} READY in {load_s:.1f}s] dram={stage_dram['stage_0']}", flush=True)

            def _reset():
                direct_stage.reset_states()

            def _prefill(toks, dset=None, rlog=False):
                tok_id, dmps = direct_stage.prefill_stage(toks, None, dump_layers=dset, return_logits=rlog)
                return int(tok_id), dmps

            def _step(tok_id, pos, dset=None, rlog=False):
                res, dmps = direct_stage.step(tok_id, pos, None, dump_layers=dset, ret_logits=rlog)
                return int(res), dmps
        else:
            ctx = mp.get_context("spawn")
            in_qs = [ctx.Queue() for _ in specs]
            out_qs = [ctx.Queue() for _ in specs]
            cmd_q = ctx.Queue()
            for sid, sp in enumerate(specs):
                Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
                p = ctx.Process(target=_stage_worker, args=(sid, sp, str(store), args.max_seq, args.trace, in_qs[sid], out_qs[sid], cmd_q))
                p.start(); procs.append(p)

            for _ in specs:
                tag, sid, dinfo = cmd_q.get(timeout=400)
                if tag != "READY":
                    raise RuntimeError(f"Stage {sid} failed: {dinfo}")
                stage_dram[f"stage_{sid}"] = dinfo
                print(f"  [GLM53 STAGE {sid} READY] dram={dinfo}", flush=True)
            load_s = time.perf_counter() - t_load0
            print(f"[GLM53 ALL 4 CHIPS READY in {load_s:.1f}s]", flush=True)

            def _reset():
                for sid in range(len(in_qs)):
                    in_qs[sid].put(("RESET",)); out_qs[sid].get(timeout=60)

            def _prefill(toks, dset=None, rlog=False):
                pl, dmps = None, {}
                for sid in range(len(in_qs)):
                    in_qs[sid].put(("PREFILL", toks, pl, dset, rlog))
                    _, pl, d = out_qs[sid].get(timeout=300)
                    dmps.update(d)
                return int(pl), dmps

            def _step(tok_id, pos, dset=None, rlog=False):
                pl, dmps = None, {}
                for sid in range(len(in_qs)):
                    in_qs[sid].put(("STEP", tok_id, pos, pl, dset, rlog))
                    _, pl, d = out_qs[sid].get(timeout=180)
                    dmps.update(d)
                return int(pl), dmps

        use_batched_pf = _batched_prefill_enabled()
        if args.bench_prefill_only:
            print("\n=== RUNNING GLM-5.3-FLASH PREFILL (pp32 + pp512) BENCHMARK SUITE ===", flush=True)
            fox_ids = tok.encode(" ".join(["The quick brown fox jumps over the lazy dog."] * 100), add_special_tokens=False).ids
            # Warmup pp32 (warms JIT)
            _reset()
            if use_batched_pf:
                _prefill(fox_ids[:32])
            else:
                for i in range(4):
                    _step(fox_ids[i], i)
            # Timed pp32
            _reset()
            ps32 = PowerSampler(4.0); ps32.start(); t0 = time.perf_counter()
            if use_batched_pf:
                _prefill(fox_ids[:32])
            else:
                for i in range(32):
                    _step(fox_ids[i], i)
            t1 = time.perf_counter()
            pp32_tps = round(32.0 / (t1 - t0), 2)
            pp32_pwr = ps32.stop_and_summarize(t0, t1, 32)
            print(f"| pp32 | depth=0 | {pp32_tps:.2f} tok/s ({t1-t0:.2f}s) | {pp32_pwr['total_w']:.1f} W | {pp32_pwr['energy_j_per_tok']:.2f} J/tok |", flush=True)
            # Timed pp512
            _reset()
            ps512 = PowerSampler(4.0); ps512.start(); t0 = time.perf_counter()
            if use_batched_pf:
                _prefill(fox_ids[:512])
            else:
                for i in range(512):
                    _step(fox_ids[i], i)
            t1 = time.perf_counter()
            pp512_tps = round(512.0 / (t1 - t0), 2)
            pp512_pwr = ps512.stop_and_summarize(t0, t1, 512)
            print(f"| pp512 | depth=0 | {pp512_tps:.2f} tok/s ({t1-t0:.2f}s) | {pp512_pwr['total_w']:.1f} W | {pp512_pwr['energy_j_per_tok']:.2f} J/tok |", flush=True)
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps({
                "model": model_name, "mode": args.mode, "expert_sharding": args.expert_sharding,
                **trace_stats(direct_stage, args.trace), "load_s": round(load_s, 2),
                "stage_dram": stage_dram,
                "pp32_tok_s": pp32_tps, "pp32_power": pp32_pwr,
                "pp512_tok_s": pp512_tps, "pp512_s": round(t1 - t0, 3), "pp512_power": pp512_pwr,
            }, indent=2))
            return

        _reset()
        t_p0 = time.perf_counter()
        dumps = {}
        dump_set = {0, 2, 3, args.split - 1, args.split, 44} if args.dump_checkpoints else None
        if use_batched_pf and 4 <= len(prompt_ids) <= prompt_lengths()[-1]:
            nxt, dumps = _prefill(prompt_ids, dump_set, bool(args.dump_checkpoints))
        else:
            nxt = prompt_ids[0]
            for i, tid in enumerate(prompt_ids):
                is_last = (i == len(prompt_ids) - 1)
                nxt, d = _step(tid, i, dump_set if is_last else None, bool(args.dump_checkpoints and is_last))
                if is_last: dumps = d
        dt_pf = time.perf_counter() - t_p0
        gen = [nxt]
        ps = PowerSampler(4.0); ps.start()
        t_d0 = time.perf_counter()
        step_ms = []
        for s in range(args.max_new_tokens - 1):
            ts = time.perf_counter()
            nxt, _ = _step(nxt, len(prompt_ids) + s)
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            gen.append(nxt)
        t_d1 = time.perf_counter()
        pwr_gen = ps.stop_and_summarize(t_d0, t_d1, max(len(gen) - 1, 1))
        steady = step_ms[1:] if len(step_ms) > 1 else step_ms
        text = tok.decode(gen)
        print(f"[GLM53 4-CHIP] steady={1000.0/(sum(steady)/len(steady)):.2f} tok/s (med={statistics.median(steady):.2f} ms) | pwr={pwr_gen}\n{text}", flush=True)

        if args.dump_checkpoints:
            Path(args.dump_checkpoints).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": model_name,
                "prompt": args.prompt,
                "prompt_ids": prompt_ids,
                "generated_ids": gen,
                "generated_text": text,
                "checkpoints": dumps,
            }, args.dump_checkpoints)
            print(f"[SAVED CHECKPOINTS] {args.dump_checkpoints}", flush=True)

        bench = {}
        if args.bench:
            print("\n=== RUNNING GLM-5.3-FLASH PLAIN-DECODE (MTP OFF) BENCHMARK SUITE ===", flush=True)
            fox_ids = tok.encode(" ".join(["The quick brown fox jumps over the lazy dog."] * 100), add_special_tokens=False).ids
            if use_batched_pf:
                _reset(); _prefill(fox_ids[:32])
                _reset()
                ps32 = PowerSampler(4.0); ps32.start(); t0 = time.perf_counter(); _prefill(fox_ids[:32]); t1 = time.perf_counter()
                bench["pp32_tok_s"] = round(32.0 / (t1 - t0), 2)
                bench["pp32_power"] = ps32.stop_and_summarize(t0, t1, 32)
                print(f"| pp32 | depth=0 | {bench['pp32_tok_s']:.2f} tok/s ({t1-t0:.2f}s) | {bench['pp32_power']['total_w']:.1f} W | {bench['pp32_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
                _reset()
                _prefill(fox_ids[:512])  # warm JIT for T=512 max_buckets
                _reset()
                ps512 = PowerSampler(4.0); ps512.start(); t0 = time.perf_counter(); _prefill(fox_ids[:512]); t1 = time.perf_counter()
                bench["pp512_tok_s"] = round(512.0 / (t1 - t0), 2); bench["pp512_s"] = round(t1 - t0, 3)
                bench["pp512_power"] = ps512.stop_and_summarize(t0, t1, 512)
                print(f"| pp512 | depth=0 | {bench['pp512_tok_s']:.2f} tok/s ({t1-t0:.2f}s) | {bench['pp512_power']['total_w']:.1f} W | {bench['pp512_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            _reset(); t_tok, _ = _step(fox_ids[0], 0); t_tok, _ = _step(t_tok, 1)
            ps0 = PowerSampler(4.0); ps0.start(); t0 = time.perf_counter()
            for k in range(128): t_tok, _ = _step(t_tok, 2 + k)
            t1 = time.perf_counter()
            bench["tg128_d0_tok_s"] = round(128.0 / (t1 - t0), 2)
            bench["tg128_d0_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
            bench["tg128_d0_power"] = ps0.stop_and_summarize(t0, t1, 128)
            print(f"| tg128 | depth=0 | {bench['tg128_d0_tok_s']:.2f} tok/s ({bench['tg128_d0_ms_tok']:.2f} ms/tok) | {bench['tg128_d0_power']['total_w']:.1f} W | {bench['tg128_d0_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            if args.max_seq >= 4224:
                _reset(); t_tok, _ = _step(fox_ids[0], 4095)
                ps4 = PowerSampler(4.0); ps4.start(); t0 = time.perf_counter()
                for k in range(128): t_tok, _ = _step(t_tok, 4096 + k)
                t1 = time.perf_counter()
                bench["tg128_d4096_tok_s"] = round(128.0 / (t1 - t0), 2)
                bench["tg128_d4096_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
                bench["tg128_d4096_power"] = ps4.stop_and_summarize(t0, t1, 128)
                print(f"| tg128 | depth=4096 | {bench['tg128_d4096_tok_s']:.2f} tok/s ({bench['tg128_d4096_ms_tok']:.2f} ms/tok) | {bench['tg128_d4096_power']['total_w']:.1f} W | {bench['tg128_d4096_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)

        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({
            "model": model_name, "mode": args.mode, "expert_sharding": args.expert_sharding,
            **trace_stats(direct_stage, args.trace), "load_s": round(load_s, 2),
            "stage_dram": stage_dram, "prompt_tokens": len(prompt_ids), "generated_ids": gen, "generated_text": text,
            "prefill_ms": round(dt_pf * 1000.0, 2), "decode_median_ms": round(statistics.median(steady), 2),
            "decode_steady_tok_s": round(1000.0 / (sum(steady) / len(steady)), 2), "power_gen": pwr_gen, "bench": bench,
        }, indent=2))
    finally:
        if direct_dev is not None:
            tp4.close_stage(direct_dev, 4, direct_stage)
        server_stop.stop_workers(in_qs, procs)


if __name__ == "__main__":
    main()
