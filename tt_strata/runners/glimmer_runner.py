#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Blackhole `tt-strata` runner for `meta-models/Muse-Glimmer-1.5-30B` (`muse_glimmer`, 52L, H=6656, I=19968).

Runs 100% on-NPU across 4-chip Blackhole `P300x2` (TP4+EP4) OR single-chip `p300c`:
  - On-NPU token embedding lookup + weightless RMSNorm (`eps=1e-5`)
  - 52 decoder layers: 39 sliding-window (`window=2048`, NeoX RoPE `theta=500000`) + 13 global NoPE (`l % 4 == 3`)
  - 4 centered RMSNorms per layer (`1.0 + weight`, `rms_norm_eps=1e-5` / `post_norm_eps=1e-8`)
  - Gated GQA (`32Q` TP-sharded across chips / `2KV` replicated, weightless Q/K RMSNorm, `scale = 3.87 / sqrt(128)`,
    `sigmoid(gate_proj(x)) * attn_out`)
  - Strata `S3_K` / `S2_K` FWHT-128 virtual-expert SwiGLU MLP (`E=16, I_v=1280`, 4 experts/chip on EP4,
    batched `moe_prefill_mckp_ep` prefill + fused `moe_layer_ep` decode)
  - Final RMSNorm (`offset=0.0`), TP4-sharded `lm_head` with on-NPU `lm_head_fast_top1` argmax
    (monotonic `output_multiplier=0.19611613513818404` & softcap `20*tanh(x/20)`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import torch

from tt_strata.kernels._source import path_in_use
from tt_strata.kernels.upload_check import checks_uploads
from ..kernels.host_memory import WeightsFile
from . import paths as _paths
from . import server_stop, server_warmup
from .chat_requests import (
    REQUEST_ERRORS,
    completion_budget,
    normalize_tool_history,
    order_tool_results,
    read_request,
    request_effort,
    request_max_tokens,
    request_messages,
    template_options,
    validate_tools,
)
from .generation_config import load_stop_ids
from .glimmer_format import GlimmerReply, check_tool_names
from .prompt_pieces import attend_paged, one_row, prefill_rope, prompt_pieces, warm_up_steps
from .trace_stats import out_of_dram, trace_stats

_paths.ensure_kernels_on_path()

TILE = 32
TRACE_REGION_SIZE = 96 << 20
ANS7 = [
    ("capital_france", "What is the capital of France? Answer with the city name only.", ("paris",)),
    ("mul_17_23", "What is 17 * 23? Answer with the integer only.", ("391",)),
    ("element_au", "What chemical element has the symbol Au? Answer with the element name only.", ("gold",)),
    ("planet_red", "Which planet is known as the Red Planet? Answer with the planet name only.", ("mars",)),
    ("korean_hello", "Translate 'thank you' into polite Korean (one word/phrase).", ("감사합니다", "고맙습니다")),
    ("python_sq", "Write a one-line Python expression for the sum of squares from 1 to 10 (no explanation).", ("sum(", "range(", "385")),
    ("bool_logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer Yes or No.", ("yes",)),
]


class _DecodeTraceError(RuntimeError):
    pass


class GlimmerStore:
    """Loads Strata quantized MLP experts from `store_dir/experts/` and dense trunk/attn weights from
    either `store_dir/dense/` OR directly from an upstream `meta-models/Muse-Glimmer-1.5-30B` HF snapshot."""

    def __init__(self, store_dir: str | Path, upstream_dir: str | Path | None = None):
        self.root = Path(store_dir)
        self.upstream_dir = Path(upstream_dir) if upstream_dir else None
        raw = json.loads((self.root / "config.json").read_text())
        self.cfg = raw.get("text_config", raw)
        self.meta = json.loads((self.root / "pack_meta.json").read_text())
        self._handles: dict[str, object] = {}
        self._has_dense = (self.root / "dense" / "global.safetensors").is_file()
        self._wm: dict[str, str] | None = None
        if not self._has_dense:
            if self.upstream_dir is None:
                cand = self.root / "upstream"
                if (cand / "model.safetensors.index.json").is_file():
                    self.upstream_dir = cand
            if self.upstream_dir is None or not (self.upstream_dir / "model.safetensors.index.json").is_file():
                raise FileNotFoundError(
                    f"Neither {self.root}/dense/global.safetensors nor --upstream-dir model.safetensors.index.json found"
                )
            self._wm = json.loads((self.upstream_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def _get_upstream(self, key: str) -> torch.Tensor:
        assert self.upstream_dir is not None and self._wm is not None
        return self._open(self.upstream_dir / self._wm[key]).get_tensor(key)

    def get_global(self, key: str) -> torch.Tensor:
        if self._has_dense:
            return self._open(self.root / "dense" / "global.safetensors").get_tensor(key)
        assert self._wm is not None
        for cand in (key, f"model.language_model.{key}", f"model.{key}"):
            if cand in self._wm:
                return self._get_upstream(cand)
        raise KeyError(f"Global key {key!r} not found in upstream weight_map")

    def get_layer(self, lid: int, key: str) -> torch.Tensor:
        if self._has_dense:
            return self._open(self.root / "dense" / f"layer_{lid:02d}.safetensors").get_tensor(key)
        assert self._wm is not None
        for pfx in (f"model.language_model.layers.{lid}.", f"model.layers.{lid}.", f"layers.{lid}."):
            cand = pfx + key
            if cand in self._wm:
                return self._get_upstream(cand)
        raise KeyError(f"Layer {lid} key {key!r} not found in upstream weight_map")

    def expert_prefix(self, lid: int) -> Path:
        return self.root / "experts" / f"layer_{lid:02d}.mckp"

    def calibrated_experts(self, lid: int) -> Path | None:
        from tt_strata.kernels.glimmer_calibrated import FORMAT

        if self.meta.get("mlp_format") == FORMAT:
            return self.root / "experts" / f"mlp_{lid:02d}.safetensors"
        return None


def _chat_ids(tok, msgs: list[dict], **options) -> list[int]:
    msgs = order_tool_results(msgs)
    out = tok.apply_chat_template(normalize_tool_history(msgs), add_generation_prompt=True, **options)
    if isinstance(out, list):
        return [int(x) for x in out]
    if hasattr(out, "input_ids"):
        ids = out.input_ids
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]
    if isinstance(out, dict) and "input_ids" in out:
        ids = out["input_ids"]
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]
    return [int(x) for x in tok.encode(str(out))]


def _to_mc_consume(t, mc):
    import ttnn
    if t.memory_config() == mc:
        return t
    out = ttnn.to_memory_config(t, mc)
    ttnn.deallocate(t)
    return out


def _to_dev_rep(dev, t: torch.Tensor, chips: int, *, dtype=None, layout=None, mc=None):
    import ttnn
    from . import bh_tp4_ops as tp4

    dt = dtype or ttnn.bfloat16
    lo = layout or ttnn.TILE_LAYOUT
    m = mc or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(t, dtype=dt, layout=lo, device=dev, memory_config=m, **tp4.rep_kw(dev, chips))


def _concat_chunked(tensors: list, *, dim: int = 2, chunk: int = 16):
    import ttnn

    cur = list(tensors)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), chunk):
            part = cur[i : i + chunk]
            if len(part) == 1:
                nxt.append(part[0])
            else:
                nxt.append(ttnn.concat(part, dim=dim))
                for t in part:
                    ttnn.deallocate(t)
        cur = nxt
    return cur[0]


GLIMMER_DECODE_DEFAULT = "1"  # on four chips


def _glim(option: str, chips: int) -> bool:
    return os.environ.get("STRATA_GLIM_" + option, GLIMMER_DECODE_DEFAULT if chips == 4 else "0") == "1"


def _explicit_glim(option: str) -> bool:
    return os.environ.get("STRATA_GLIM_" + option) == "1"


def _pack_norm_weight_cpu(weight, *, offset):
    gamma = (weight.float().reshape(-1) + offset).to(torch.bfloat16)
    padded = torch.nn.functional.pad(gamma, (0, -gamma.numel() % (TILE * TILE)))
    tiles = padded.reshape(-1, TILE, TILE).transpose(0, 1)
    return tiles.reshape(1, 1, TILE, -1).contiguous()


def _pack_norm_weight(dev, weight, chips, *, offset):
    return _to_dev_rep(dev, _pack_norm_weight_cpu(weight, offset=offset), chips)


def _qkvg_ranks(wq, wk, wv, wg, chips, kv_slices, head_dim):
    """Put Q/K/V first so the existing decode head splitter can consume a single slice."""
    q_ranks, g_ranks = wq.chunk(chips), wg.chunk(chips)
    # Match the stock TP4 KV upload's BF16 conversion. Q/G keep their source dtype.
    k, v = wk.to(torch.bfloat16), wv.to(torch.bfloat16)
    return [
        torch.cat((q_ranks[r], k[a * head_dim:b * head_dim], v[a * head_dim:b * head_dim], g_ranks[r]))
        for r, (a, b) in enumerate(kv_slices)
    ]


class BlackholeGlimmerAttention:
    attn_fast = False  # set from STRATA_GLIM_* in __init__

    def __init__(
        self,
        dev,
        chips: int,
        store: GlimmerStore,
        lid: int,
        *,
        max_seq: int,
        attn_fmt: str = "bfp8",
    ):
        from tensix_runner.kv import PagedKV
        from . import bh_tp4_ops as tp4

        c = store.cfg
        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(c["hidden_size"])
        self.n_q = int(c["num_attention_heads"])
        self.n_kv = int(c["num_key_value_heads"])
        self.D = int(c.get("head_dim", 128))
        assert self.n_q % chips == 0
        self.H_loc = self.n_q // chips
        self.q_loc = self.H_loc * self.D
        grp = self.n_q // self.n_kv
        kv_slices = []
        for r in range(chips):
            h0 = r * self.H_loc
            h1 = h0 + self.H_loc - 1
            kv_slices.append((h0 // grp, (h1 // grp) + 1))
        self.local_kv_heads = kv_slices[0][1] - kv_slices[0][0]
        assert all((s1 - s0) == self.local_kv_heads for s0, s1 in kv_slices)
        self.eps = float(c.get("rms_norm_eps", 1e-5))
        self.scale = float(c.get("qk_scale_factor", 3.87)) * (self.D ** -0.5)
        lt = c.get("layer_types")
        self.is_sliding = (lt[lid] == "sliding_attention") if lt else (lid % 4 != 3)
        raw_thetas = c.get("layer_rope_theta")
        self.use_rope = (float(raw_thetas[lid]) != 0.0) if raw_thetas else self.is_sliding
        self.window = int(c.get("sliding_window", 2048)) if self.is_sliding else None
        self.fmt = attn_fmt

        wq = store.get_layer(lid, "self_attn.q_proj.weight")
        wg = store.get_layer(lid, "self_attn.gate_proj.weight")
        wk = store.get_layer(lid, "self_attn.k_proj.weight")
        wv = store.get_layer(lid, "self_attn.v_proj.weight")
        wo = store.get_layer(lid, "self_attn.o_proj.weight")

        fits = (chips, self.H, self.H_loc, self.local_kv_heads, self.D, attn_fmt) == (4, 6656, 8, 1, 128, "bfp8")
        self.attn_fast = _glim("ATTN_FAST", chips) and fits
        qkvg = _qkvg_ranks(wq, wk, wv, wg, chips, kv_slices, self.D) if self.attn_fast else None
        self.prompt_qkvg = None
        # Decode already has a separate packed projection on this path. Use
        # the space of the four ordinary matrices for one tiled prompt matrix.
        if (self.attn_fast and not tp4._use_dr()
                and tp4._fl_layout(dev, self.q_loc, self.H, attn_fmt) is None
                and tp4._fl_layout(dev, self.local_kv_heads * self.D, self.H, attn_fmt) is None
                and os.environ.get("STRATA_GLIM_PREFILL", "1") == "1"
                and os.environ.get("STRATA_GLIM_PREFILL_QKVG", "1") == "1"):
            self.prompt_qkvg = tp4.sharded_col_ranks(
                dev, qkvg, attn_fmt, chips, force_stock=True,
            )
        else:
            self.w_q = tp4.sharded_col_matrix(dev, wq, attn_fmt, chips)
            self.w_g = tp4.sharded_col_matrix(dev, wg, attn_fmt, chips)
            if chips > 1:
                k_ranks = [wk[s0 * self.D : s1 * self.D].contiguous() for s0, s1 in kv_slices]
                v_ranks = [wv[s0 * self.D : s1 * self.D].contiguous() for s0, s1 in kv_slices]
                self.w_k = tp4.sharded_col_ranks(dev, k_ranks, attn_fmt, chips)
                self.w_v = tp4.sharded_col_ranks(dev, v_ranks, attn_fmt, chips)
            else:
                self.w_k = tp4.replicated_matrix(dev, wk, attn_fmt, 1)
                self.w_v = tp4.replicated_matrix(dev, wv, attn_fmt, 1)
        self.w_o = tp4.sharded_row_matrix(dev, wo, attn_fmt, chips)
        if not fits and os.environ.get("STRATA_GLIM_ATTN_FAST") == "1":
            raise ValueError("STRATA_GLIM_ATTN_FAST requires Glimmer BFP8 TP4 attention")
        if _explicit_glim("PREP_ONE") and not self.attn_fast:
            raise ValueError("STRATA_GLIM_PREP_ONE requires ATTN_FAST on Glimmer TP4")
        if self.attn_fast:
            _paths.ensure_kernels_on_path("attention")
            from prep import gated_join

            self.gated_join = gated_join
            self.w_qkvg = tp4.sharded_col_ranks(
                dev, qkvg, attn_fmt, chips, force_fl=True, tight=True,
            )
            self.w_o_fast = tp4.sharded_row_matrix(dev, wo, attn_fmt, chips, force_fl=True, tight=True)
            if not all(isinstance(w, tp4._FLWeight) for w in (self.w_qkvg, self.w_o_fast)):
                raise RuntimeError("STRATA_GLIM_ATTN_FAST requires fast_linear weight packing")
        self.kv = PagedKV(dev, self.local_kv_heads, self.D, max_seq)

    def reset(self) -> None:
        import ttnn

        for buf in (self.kv.k, self.kv.v):
            z = ttnn.zeros_like(buf)
            ttnn.copy(z, buf)
            ttnn.deallocate(z)

    def _head_norm(self, x, decode: bool):
        import ttnn
        from tensix_runner import ops

        if not decode:
            out = ops.rms_norm(x, None, self.eps)
            ttnn.deallocate(x)
            return out
        mc = x.memory_config()
        x_l1 = _to_mc_consume(x, ttnn.L1_MEMORY_CONFIG)
        y = ops.rms_norm(x_l1, None, self.eps, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x_l1)
        return _to_mc_consume(y, mc)

    def _prompt_projections(self, x, fid):
        import ttnn
        from . import bh_tp4_ops as tp4

        w = self.prompt_qkvg
        rows = int(x.shape[-2])
        q, kv = self.q_loc, self.local_kv_heads * self.D
        width = q + 2 * kv
        if w is not None and rows == 512:
            path_in_use("STRATA_GLIM_PREFILL_QKVG")
            raw = tp4.local_linear(x, w, fid)
            qkv = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, rows, width])
            gate = ttnn.slice(raw, [0, 0, 0, width], [1, 1, rows, width + q])
            ttnn.deallocate(raw)
            return qkv, gate

        if w is not None:
            # At 128 rows the wider matmul changes the result. Recover the
            # original four shapes with whole-tile slices of the BFP8 matrix.
            def part(start, end):
                weight = ttnn.slice(w, [0, start], [self.H, end])
                result = tp4.local_linear(x, weight, fid)
                ttnn.deallocate(weight)
                return result

            query, gate = part(0, q), part(width, width + q)
            key, value = part(q, q + kv), part(q + kv, width)
        else:
            query = tp4.local_linear(x, self.w_q, fid)
            gate = tp4.local_linear(x, self.w_g, fid)
            key = tp4.local_linear(x, self.w_k, fid)
            value = tp4.local_linear(x, self.w_v, fid)
        qkv = ttnn.concat([query, key, value], dim=3)
        for t in (query, key, value):
            ttnn.deallocate(t)
        return qkv, gate

    def prefill(self, x, cos, sin, pos_start: int = 0):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        qkv, g_flat = self._prompt_projections(x, fid)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.H_loc,
            num_kv_heads=self.local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)

        q = self._head_norm(q, False)
        k = self._head_norm(k, False)
        if self.use_rope:
            q_r = ttnn.experimental.rotary_embedding_hf(q, cos, sin, is_decode_mode=False)
            ttnn.deallocate(q)
            q = q_r
            k_r = ttnn.experimental.rotary_embedding_hf(k, cos, sin, is_decode_mode=False)
            ttnn.deallocate(k)
            k = k_r

        sdpa_kw = {"sliding_window_size": self.window} if self.window is not None else {}
        if (self.window == 2048 and self.chips == 4 and pos_start % 512 == 0
                and os.environ.get("STRATA_GLIM_PREFILL", "1") == "1"
                and os.environ.get("STRATA_GLIM_PREFILL_WINDOW", "1") == "1"):
            sdpa_kw["bound_window"] = True
        a = attend_paged(
            self.kv,
            q,
            k,
            v,
            pos_start,
            scale=self.scale,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=self.dev),
            program_config=ops.sdpa_config(self.dev),
            **sdpa_kw,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        gated = ttnn.multiply(g_flat, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(g_flat)
        ttnn.deallocate(o)

        y_part = tp4.local_linear(gated, self.w_o, fid)
        ttnn.deallocate(gated)
        if self.chips == 4:
            from tt_strata.kernels.glimmer_prefill import reduce_prompt

            return reduce_prompt(y_part, self.chips)
        return tp4.reduce_sum_mesh(y_part, self.chips) if self.chips > 1 else y_part

    def decode(self, x_row, cur_pos_i32, cos_dec, sin_dec, mcs: dict, *, defer_reduce: bool = False):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import bh_fast_aux as fa, strata_moe as sm
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        x1 = ops.rows(x_row, 1)
        fast = self.attn_fast
        want_one = _glim("PREP_ONE", self.chips)
        if want_one and not fast and _explicit_glim("PREP_ONE"):
            raise ValueError("STRATA_GLIM_PREP_ONE requires ATTN_FAST on Glimmer TP4")
        one = False
        if fast:
            # One worker per subblock on each of eight banks. QKVG has
            # nine single-tile blocks and the output has 13 two-tile blocks.
            raw = tp4.local_linear(x1, self.w_qkvg, fid, mc=ttnn.L1_MEMORY_CONFIG, cpb=9)
            qkv_width = self.q_loc + 2 * self.local_kv_heads * self.D
            if want_one:
                from tt_strata.kernels import bh_glimmer_decode

                if bh_glimmer_decode.can_prep_one(raw):
                    q, k, v = bh_glimmer_decode.prep_one(raw, self.eps, mcs["heads"])
                    one = True
                elif _explicit_glim("PREP_ONE"):
                    bh_glimmer_decode.prep_one(raw, self.eps, mcs["heads"])
            if not one:
                qkv = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, 1, qkv_width], memory_config=ttnn.L1_MEMORY_CONFIG)
        else:
            q_flat = tp4.local_linear(x1, self.w_q, fid, mc=ttnn.L1_MEMORY_CONFIG)
            g_flat = tp4.local_linear(x1, self.w_g, fid, mc=ttnn.L1_MEMORY_CONFIG)
            k_flat = tp4.local_linear(x1, self.w_k, fid, mc=ttnn.L1_MEMORY_CONFIG)
            v_flat = tp4.local_linear(x1, self.w_v, fid, mc=ttnn.L1_MEMORY_CONFIG)
            qkv = ttnn.concat([q_flat, k_flat, v_flat], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(q_flat)
            ttnn.deallocate(k_flat)
            ttnn.deallocate(v_flat)

        if not one:
            w_tot = int(qkv.shape[-1])
            qkv = ttnn.reshape(qkv, (1, 1, 1, w_tot), (1, 1, TILE, w_tot))
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                qkv,
                num_heads=self.H_loc,
                num_kv_heads=self.local_kv_heads,
                memory_config=mcs["heads"],
            )
            ttnn.deallocate(qkv)

            q = self._head_norm(q, True)
            k = self._head_norm(k, True)
        if self.use_rope:
            q_r = ttnn.experimental.rotary_embedding_hf(q, cos_dec, sin_dec, is_decode_mode=True)
            ttnn.deallocate(q)
            q = q_r
            k_r = ttnn.experimental.rotary_embedding_hf(k, cos_dec, sin_dec, is_decode_mode=True)
            ttnn.deallocate(k)
            k = k_r

        self.kv.update(k, v, cur_pos_i32, 1)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        a = self.kv.attend(q, cur_pos_i32, self.scale, ops.compute_config("hifi4", matmul=True, device=self.dev), 1, self.window)
        ttnn.deallocate(q)

        if fast:
            gated = self.gated_join(
                a, raw, heads=self.H_loc, head_dim=self.D, gate_mode="vector", gate_offset=qkv_width // TILE,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(a)
            ttnn.deallocate(raw)
            packed = tp4.local_linear_packed(ops.rows(gated, 1), self.w_o_fast, fid, cpb=13)
            ttnn.deallocate(gated)
            path_in_use("STRATA_GLIM_ATTN_FAST")
            if defer_reduce:
                return packed
            gathered = sm.all_gather_mesh(packed, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            y = fa.reduce4(gathered, cores=24, memory_config=ttnn.DRAM_MEMORY_CONFIG, packed_width=self.H)
            ttnn.deallocate(gathered)
            return y

        a_sh = _to_mc_consume(a, mcs["sdpa_out"])
        o_sh = ttnn.experimental.nlp_concat_heads_decode(a_sh, num_heads=self.H_loc)
        ttnn.deallocate(a_sh)
        o_l1 = _to_mc_consume(o_sh, ttnn.L1_MEMORY_CONFIG)
        o = ops.rows(o_l1, 1)
        g_l1 = _to_mc_consume(g_flat, ttnn.L1_MEMORY_CONFIG)
        g = ops.rows(g_l1, 1)

        gated = ttnn.multiply(g, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(g)
        ttnn.deallocate(o)

        y_part = tp4.local_linear(gated, self.w_o, fid, mc=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gated)
        if defer_reduce:
            packed = fa.pack_decode_row(ops.rows(y_part, 1))
            ttnn.deallocate(y_part)
            return packed
        y = tp4.reduce_sum_mesh(
            y_part, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG, pack_row=_glim("PACK", self.chips)
        ) if self.chips > 1 else y_part
        return ops.rows(y, 1)


class BlackholeGlimmerStrataMLP:
    """On-chip Glimmer SwiGLU with 16 virtual experts and a width of 1280 per expert."""

    def __init__(self, dev, chips: int, store: GlimmerStore, lid: int, h128, ids_const, w_const, *, prefill_mode: str = "batch"):
        from tt_strata.kernels import strata_moe as sm

        self.dev = dev
        self.chips = chips
        self.h128 = h128
        self.ids_const = ids_const
        self.w_const = w_const
        self.prefill_mode = prefill_mode
        self._prompt_buckets = {}
        self.E = int(store.meta["E_virtual"])
        self.H = int(store.meta["H"])
        self.I_v = int(store.meta["I_virtual"])
        calibrated = store.calibrated_experts(lid)
        if calibrated is not None:
            from tt_strata.kernels.glimmer_calibrated import pack_layer

            if (self.E, self.H, self.I_v) != (16, 6656, 1280):
                raise ValueError("unexpected virtual-expert dimensions for calibrated Glimmer")
            self.P = pack_layer(dev, calibrated, chips)
            return
        want_local = _glim("LOCAL_EXPERTS", chips)
        local_strict = _explicit_glim("LOCAL_EXPERTS")
        self.P = sm.pack_layer_from_mixed_store(
            dev,
            store.expert_prefix(lid),
            H=self.H,
            I=self.I_v,
            E=self.E,
            chips=chips,
            act_mode="swiglu",
            alloc_inv_sxd=False,
            glimmer_local=want_local,
            glimmer_local_strict=local_strict,
            glimmer_native=tuple(part for part in ("gu", "dn") if _glim(part.upper() + "_NATIVE", chips)),
        )

    def forward_row(self, x_row, *, defer_reduce: bool = False, decode_h128=None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        # One layer can serve prefill, the stock trace and an experimental trace.
        pack = self.P.copy()
        for part in ("gu", "dn"):
            if _glim(part.upper() + "_NATIVE", self.chips):
                for key in (part, part + "_meta"):
                    pack[key] = self.P["native_" + key]
                pack[f"glimmer_{part}_native"] = True
        want_local = _glim("LOCAL_EXPERTS", self.chips)
        local_only = want_local and self.chips == 4 and "local_ids" in pack and bool(pack.get("inv_sxd_unit"))
        if want_local and not local_only and _explicit_glim("LOCAL_EXPERTS"):
            raise ValueError("STRATA_GLIM_LOCAL_EXPERTS requires the unit-scale Glimmer EP4 pack at load time")
        k_run = 4 if local_only else self.E
        if _glim("GU_STREAM", self.chips):
            grid = self.dev.compute_with_storage_grid_size()
            gu_stream_ok = (
                bool(pack.get("glimmer_gu_native"))
                and (self.H, pack.get("I", getattr(self, "I_v", None)), pack.get("banks"),
                     int(pack.get("gt", 2)), self.chips) == (6656, 1280, 8, 2, 4)
                and k_run in (4, 16)
                and int(grid.x) * int(grid.y) >= 80
                and int(pack.get("gu_ps", 0)) >= 2
            )
            if gu_stream_ok:
                pack["glimmer_gu_stream"] = True
            elif _explicit_glim("GU_STREAM"):
                raise ValueError("STRATA_GLIM_GU_STREAM needs native Glimmer EP4 G64, >=80 workers and >=2 GU splits")
        if _glim("GU_PAIR", self.chips) and pack.get("glimmer_gu_native") and not pack.get("glimmer_gu_stream"):
            pack["glimmer_gu_pair"] = True
        if _glim("SPREAD", self.chips):
            pack["gu_spread"] = True
        if _glim("DOWN13", self.chips):
            grid = self.dev.compute_with_storage_grid_size()
            if (self.H != 6656 or pack["banks"] != 8 or grid.x * grid.y < 104
                    or not (pack.get("calibrated_glimmer") or
                            set(pack["routed_codecs"]) <= {sm.CODEC_S2K, sm.CODEC_S3K})):
                raise ValueError("DOWN13 needs 104 workers and 8 banks of Glimmer weights")
            pack.update(dn_cpb=13, core_slices=sm._dn_core_slices(pack["bank_cols"], 13))
        if _glim("PREFETCH", self.chips):
            pack["glimmer_prefetch"] = True
        packed = self.chips == 4 and _glim("PACK", self.chips)
        if _glim("DOWN_PACK", self.chips):
            if not defer_reduce:
                if _explicit_glim("DOWN_PACK"):
                    raise ValueError("STRATA_GLIM_DOWN_PACK requires TP4_POST_PRE")
            else:
                down_pack_ok = (
                    bool(pack.get("glimmer_dn_native"))
                    and not sm._uses_trits(pack, "dn")
                    and int(pack.get("gt", 2)) == 2
                    and k_run in (4, 16)
                    and (self.H, pack.get("I", getattr(self, "I_v", None)), pack.get("banks"), self.chips)
                    == (6656, 1280, 8, 4)
                )
                if down_pack_ok:
                    pack["glimmer_down_pack"] = True
                elif _explicit_glim("DOWN_PACK"):
                    raise ValueError("STRATA_GLIM_DOWN_PACK requires native Glimmer EP4 G64 down")
        out = sm.moe_layer_ep(
            x_row,
            pack,
            pack["local_ids"] if local_only else self.ids_const,
            self.w_const,
            k_run,
            self.h128 if decode_h128 is None else decode_h128,
            act_mode="swiglu",
            reduce=not (packed or defer_reduce),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if local_only:
            path_in_use("STRATA_GLIM_LOCAL_EXPERTS")
        if pack.get("glimmer_down_pack"):
            return out
        if defer_reduce:
            from tt_strata.kernels import bh_fast_aux as fa

            local = fa.pack_decode_row(out)
            ttnn.deallocate(out)
            return local
        if packed:
            return sm.reduce_sum_mesh(out, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG, pack_row=True)
        return out

    def constant_routes(self, rows):
        from tt_strata.kernels import glimmer_prefill

        return (self.prefill_mode == "batch" and self.E == 16
                and glimmer_prefill.eligible(self.P, rows, self.dev.compute_with_storage_grid_size()))

    def forward_seq(self, x, real_n: int, ids_rm=None, w_rm=None, *, unit_routes=False):
        import ttnn
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels import strata_moe_prefill as smp

        t_pad = int(x.shape[-2])
        if unit_routes and real_n == t_pad and self.constant_routes(t_pad):
            from tt_strata.kernels import glimmer_prefill

            return glimmer_prefill.forward(x, self.P, self._prompt_buckets, self.h128)
        if (not self.P.get("calibrated_glimmer") and self.prefill_mode == "batch"
                and real_n <= 512 and ids_rm is not None and w_rm is not None):
            return smp.moe_prefill_mckp_ep(
                x,
                self.P,
                ids_rm,
                w_rm,
                T=real_n,
                k=self.E,
                h128=self.h128,
                gu_exp_cpb=4,
                act_mode="swiglu",
                reduce=True,
            )

        # Safe row-major sliced fallback (also handles arbitrary real_n > 512)
        x_rot_rm = smp._fwht128_batched_tile(x, self.h128, rows_pad=t_pad, dim=self.H)
        yr_rows_rm = []
        for r in range(real_n):
            xr_rm = ttnn.slice(x_rot_rm, [0, 0, r, 0], [1, 1, r + 1, self.H])
            xr_t = ttnn.to_layout(xr_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(xr_rm)
            xr_l1 = ttnn.to_memory_config(xr_t, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(xr_t)
            yr_loc = sm.moe_layer_ep(
                None,
                self.P,
                self.ids_const,
                self.w_const,
                self.E,
                self.h128,
                act_mode="swiglu",
                x_rot=xr_l1,
                reduce=False,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(xr_l1)
            yr_rows_rm.append(ttnn.to_layout(yr_loc, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(yr_loc)
        ttnn.deallocate(x_rot_rm)
        yr_cat = _concat_chunked(yr_rows_rm, dim=2, chunk=16)
        if real_n < t_pad:
            yr_pad = ttnn.pad(yr_cat, [(0, 0), (0, 0), (0, t_pad - real_n), (0, 0)], 0.0)
            ttnn.deallocate(yr_cat)
            yr_cat = yr_pad
        yr_loc_tile = ttnn.to_layout(yr_cat, ttnn.TILE_LAYOUT)
        ttnn.deallocate(yr_cat)
        return sm.reduce_sum_mesh(yr_loc_tile, self.chips, memory_config=ttnn.DRAM_MEMORY_CONFIG) if self.chips > 1 else yr_loc_tile


class GlimmerStrataHost:
    fused_norm = False  # set from STRATA_GLIM_* in __init__
    norm_tiles = False  # set from STRATA_GLIM_* in __init__
    h128_l1 = None
    ones_slot = None

    @checks_uploads
    def __init__(
        self,
        store: GlimmerStore,
        dev,
        *,
        chips: int = 4,
        max_seq: int = 4096,
        attn_fmt: str = "bfp8",
        lm_head_fmt: str = "bfp8",
        prefill_mode: str = "batch",
        max_layers: int | None = None,
        use_trace: bool = False,
    ):
        import ttnn
        from tensix_runner import ops
        from tensix_runner.rope import HfRope
        from tt_strata.kernels import strata_moe as sm
        from . import bh_tp4_ops as tp4

        self.store = store
        self.dev = dev
        self.chips = chips
        self.max_seq = max_seq
        self.cfg = store.cfg
        self.H = int(self.cfg["hidden_size"])
        self.D = int(self.cfg.get("head_dim", 128))
        self.H_loc = int(self.cfg["num_attention_heads"]) // chips
        self.vocab = int(self.cfg["vocab_size"])
        self.n_layers = min(int(self.cfg["num_hidden_layers"]), max_layers) if max_layers else int(self.cfg["num_hidden_layers"])
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-5))
        self.post_eps = float(self.cfg.get("post_norm_eps", 1e-8))
        self.out_mult = float(self.cfg.get("output_multiplier", 0.19611613513818404))
        self.softcap = float(self.cfg.get("final_logit_softcapping", 20.0))
        self.prefill_mode = prefill_mode
        self.use_trace = use_trace
        self._trace = self._trace_out = None
        self._trace_ready = False
        self._trace_in = ()
        self._trace_failed = False
        self._trace_replays = 0

        fused_norm = self.fused_norm = _glim("TP4_POST_PRE", chips)
        if fused_norm and (chips != 4 or self.H != 6656 or self.n_layers == 0):
            raise ValueError("STRATA_GLIM_TP4_POST_PRE requires a Glimmer TP4 mesh with hidden size 6656")
        from tt_strata.kernels import bh_fast_aux as fa
        norm_tiles = self.norm_tiles = fused_norm and _glim("NORM_TILES", chips) and fa.can_use_norm_tiles(dev, self.H)
        if not norm_tiles and any(_explicit_glim(name) for name in ("NORM_DMA", "NORM_ONES")):
            raise ValueError("STRATA_GLIM_NORM_DMA and STRATA_GLIM_NORM_ONES require the seven-core NORM_TILES path")
        norm_cpu_parts: list[torch.Tensor] = []

        t0 = time.perf_counter()
        self.embed_w = ttnn.as_tensor(
            store.get_global("embed_tokens.weight").to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **tp4.rep_kw(dev, chips),
        )
        final_norm = store.get_global("norm.weight")
        self.final_norm_w = ops.norm_weight(dev, final_norm, offset=0.0)
        if norm_tiles:
            self.final_norm_slot = len(norm_cpu_parts)
            norm_cpu_parts.append(_pack_norm_weight_cpu(final_norm, offset=0.0))
        elif fused_norm:
            self.final_norm_packed = _pack_norm_weight(dev, final_norm, chips, offset=0.0)
        lm_w = store.get_global("lm_head.weight")
        align_v = TILE * max(chips, 1)
        v_pad = ((self.vocab + align_v - 1) // align_v) * align_v
        if v_pad > self.vocab:
            pad_rows = torch.zeros((v_pad - self.vocab, lm_w.shape[1]), dtype=lm_w.dtype)
            lm_w = torch.cat([lm_w, pad_rows], dim=0).contiguous()
        self.lm_head = tp4.sharded_col_lm_head(dev, lm_w, lm_head_fmt, chips)
        self.lm_head_fmt = lm_head_fmt
        self.v_loc = v_pad // max(chips, 1)

        rope_theta = float((self.cfg.get("rope_parameters") or {}).get("rope_theta", self.cfg.get("rope_theta", 500000.0)))
        self.rope = HfRope(dev, self.D, max_seq, rope_theta)

        grid1 = ops.user_grid(dev, 1)
        heads_mc = ttnn.create_sharded_memory_config(
            shape=(TILE, self.D),
            core_grid=grid1,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        sdpa_out_mc = ttnn.create_sharded_memory_config(
            shape=(math.ceil(self.H_loc / TILE) * TILE, self.D),
            core_grid=grid1,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.mcs = {"heads": heads_mc, "sdpa_out": sdpa_out_mc, "rope": heads_mc}

        self.h128 = sm.fwht128_matrix(dev)
        if _glim("H128_L1", chips):
            self.h128_l1 = ttnn.to_memory_config(self.h128, ttnn.L1_MEMORY_CONFIG)
        self.E_v = int(store.meta["E_virtual"])
        ids_pad = torch.full((1, 1, 1, 32), 0xFFFF, dtype=torch.int32)
        ids_pad[0, 0, 0, : self.E_v] = torch.arange(self.E_v, dtype=torch.int32)
        w_pad = torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16)
        w_pad[0, 0, 0, : self.E_v] = 1.0
        self.ids_const = _to_dev_rep(
            dev, ids_pad.to(torch.uint16), chips, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.L1_MEMORY_CONFIG
        )
        self.w_const = _to_dev_rep(
            dev, w_pad, chips, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mc=ttnn.L1_MEMORY_CONFIG
        )

        from tt_strata.kernels import glimmer_norm

        prompt_tiles = (self.H == 6656 and prefill_mode == "batch" and max_seq >= 512
                        and glimmer_norm.enabled(dev, chips))
        self.layers = []
        for l in range(self.n_layers):
            layer = {}
            for name, key in (
                ("in_norm", "input_layernorm.weight"),
                ("post_attn_norm", "post_attention_layernorm.weight"),
                ("pre_ffn_norm", "pre_feedforward_layernorm.weight"),
                ("post_ffn_norm", "post_feedforward_layernorm.weight"),
            ):
                gamma = store.get_layer(l, key)
                layer[name] = ops.norm_weight(dev, gamma, offset=1.0)
                if prompt_tiles:
                    scale = (gamma.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, self.H)
                    layer[name + "_prompt"] = _to_dev_rep(dev, scale.expand(1, 1, TILE, self.H).contiguous(), chips)
                if fused_norm and (name != "in_norm" or l > 0):
                    if norm_tiles:
                        layer[name + "_slot"] = len(norm_cpu_parts)
                        norm_cpu_parts.append(_pack_norm_weight_cpu(gamma, offset=1.0))
                    else:
                        layer[name + "_packed"] = _pack_norm_weight(dev, gamma, chips, offset=1.0)
            layer.update({
                "attn": BlackholeGlimmerAttention(
                    dev, chips, store, l, max_seq=max_seq, attn_fmt=attn_fmt,
                ),
                "mlp": BlackholeGlimmerStrataMLP(
                    dev, chips, store, l, self.h128, self.ids_const, self.w_const, prefill_mode=prefill_mode,
                ),
            })
            self.layers.append(layer)
            if (l + 1) % 13 == 0 or l == self.n_layers - 1:
                print(f"[glimmer_strata] Loaded L{l+1:02d}/{self.n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if norm_tiles:
            if _glim("NORM_ONES", chips):
                self.ones_slot = len(norm_cpu_parts)
                norm_cpu_parts.append(torch.ones_like(norm_cpu_parts[0]))
            self.norm_bank = _to_dev_rep(
                dev, torch.cat(norm_cpu_parts, dim=-1).contiguous(), chips, mc=ttnn.L1_MEMORY_CONFIG
            )

    def reset_states(self) -> None:
        # Reset and prefill overwrite the KV caches at the addresses used by the trace.
        for lay in self.layers:
            lay["attn"].reset()

    def _embed_normed(self, ids: list[int], *, pad_to_tile: bool = True, rows: int = TILE):
        import ttnn

        real_n = len(ids)
        raw_ids = list(ids)
        t_pad = ((max(rows, real_n) + TILE - 1) // TILE) * TILE
        if t_pad > real_n:
            raw_ids.extend([0] * (t_pad - real_n))
        t_ids = _to_dev_rep(
            self.dev,
            torch.tensor([raw_ids], dtype=torch.int32).to(torch.uint32),
            self.chips,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        e = ttnn.embedding(t_ids, self.embed_w, layout=ttnn.TILE_LAYOUT)
        ttnn.deallocate(t_ids)
        return self._norm_embedding(e, t_pad, t_pad if pad_to_tile else real_n)

    def _norm_embedding(self, e, t_pad: int, rows: int):
        import ttnn
        from tensix_runner import ops

        if rows == t_pad:
            e4 = ttnn.reshape(e, (1, 1, t_pad, self.H))
        else:
            e4 = ttnn.reshape(e, (1, 1, rows, self.H), (1, 1, t_pad, self.H))
        if rows == 1 and t_pad == TILE and _glim("EMB_RMS", self.chips):
            if self.chips == 4 and self.H == 6656:
                from tt_strata.kernels import bh_glimmer_decode

                out = bh_glimmer_decode.embedding_rms(e4, self.eps, strict=_explicit_glim("EMB_RMS"))
            elif _explicit_glim("EMB_RMS"):
                raise ValueError("STRATA_GLIM_EMB_RMS requires Glimmer TP4")
            else:
                out = ops.rms_norm(e4, None, self.eps)
        else:
            out = ops.rms_norm(e4, None, self.eps)
        ttnn.deallocate(e4)
        return out

    def _lm_head_output(self, h_row, *, return_logits: bool = False, normalized: bool = False):
        import ttnn
        from . import bh_tp4_ops as tp4

        hn = h_row if normalized else tp4.fast_rms_norm(h_row, self.final_norm_w, self.eps)
        try:
            if not return_logits and os.environ.get("STRATA_FAST_HEAD", "1") != "0":
                max16, _ = tp4.lm_head_fast_top1(hn, self.lm_head, self.chips, fidelity="hifi4")
                if max16 is not None:
                    return max16, True
            return tp4.lm_head_linear(hn, self.lm_head, self.chips, fidelity="hifi4"), False
        finally:
            if not normalized:
                ttnn.deallocate(hn)

    def _read_lm_head(self, h_row, lg_dev, picked: bool, *, return_logits: bool = False,
                      normalized: bool = False) -> tuple[int, torch.Tensor | None]:
        import ttnn
        from . import bh_tp4_ops as tp4

        if picked:
            tok_id = tp4.read_picked_token(lg_dev, self.chips)
            if 0 <= tok_id < self.vocab:
                return tok_id, None
            return self._lm_head_next(h_row, return_logits=True, normalized=normalized)[0], None
        c0 = ttnn.get_device_tensors(lg_dev)[0] if self.chips > 1 else lg_dev
        lg = ttnn.to_torch(c0).float()[0, 0, 0, : self.vocab]
        lg = self.softcap * torch.tanh((lg * self.out_mult) / self.softcap)
        return int(lg.argmax().item()), (lg if return_logits else None)

    def _lm_head_next(self, h_row, *, return_logits: bool = False, normalized: bool = False) -> tuple[int, torch.Tensor | None]:
        import ttnn

        out, picked = self._lm_head_output(h_row, return_logits=return_logits, normalized=normalized)
        try:
            return self._read_lm_head(h_row, out, picked, return_logits=return_logits, normalized=normalized)
        finally:
            ttnn.deallocate(out)

    def warm_up_steps(self):
        if self._trace is not None:
            yield "releasing the previous decode trace", self.release_trace
        self._trace_ready = False  # the steps below build the kernels of the step without a trace
        yield from warm_up_steps(
            reset=self.reset_states, prefill=lambda ids: self.prefill(ids)[0],
            decode=lambda tok, pos: self.decode_step(tok, pos)[0], limit=self.max_seq - 1, vocab=self.vocab,
        )
        if self.use_trace and not self._trace_failed:
            yield "recording the decode trace", self._try_trace

    def _try_trace(self) -> None:
        """Decode twice without and twice with a trace. From here on every answer records its own."""
        token, _ = self.prefill([1])
        first, _ = self._decode_eager(token, 1)
        second, _ = self._decode_eager(first, 2)
        self._decode_eager(second, 3, return_logits=True)  # The padded-vocabulary fallback uses the full head.
        self._trace_ready = True
        token, _ = self.prefill([1])
        try:
            got = self.decode_step(token, 1)[0]
            if not self._trace_failed and (got, self.decode_step(got, 2)[0]) != (first, second):
                raise RuntimeError("decode trace disagrees with eager warm-up")
        except _DecodeTraceError:
            raise
        except Exception as exc:
            self._give_up_trace(exc)
        self.release_trace()
        self._trace_replays = 0
        self.reset_states()

    def _record_step(self, tok_id: int, pos_int: int) -> tuple[int, None]:
        """One decode step on the trace's own inputs, then its recording, which computes nothing."""
        import ttnn

        self._trace_in = self._decode_inputs(tok_id, pos_int, device=True)
        h, out, picked = self._decode_body(*self._trace_in)
        try:
            token, _ = self._read_lm_head(h, out, picked, normalized=self.fused_norm)
        finally:
            ttnn.deallocate(out)
            ttnn.deallocate(h)
        try:
            ttnn.synchronize_device(self.dev, cq_id=0)
            self.dev.set_program_cache_misses_allowed(False)
            try:
                with server_stop.finish_capture_on_sigterm():
                    self._trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    try:
                        self._trace_out = self._decode_body(*self._trace_in)
                    finally:
                        ttnn.end_trace_capture(self.dev, self._trace, cq_id=0)
            finally:
                self.dev.set_program_cache_misses_allowed(True)
        except Exception as exc:
            self._give_up_trace(exc)
        return token, None

    def _give_up_trace(self, exc: Exception) -> None:
        import ttnn

        self._trace_failed = True
        message = str(exc).split("\n", 1)[0] or type(exc).__name__
        print(f"[glimmer_strata] TRACE FALLBACK -> EAGER: {message}", flush=True)
        # Recording can fail before Metal leaves capture mode. Such a queue needs to be reopened.
        if ttnn.is_trace_capture_active(self.dev):
            raise _DecodeTraceError from exc
        try:
            self.release_trace()
        except Exception as cleanup_error:
            raise _DecodeTraceError from cleanup_error

    def release_trace(self) -> None:
        import ttnn

        if self._trace is not None:
            try:
                ttnn.synchronize_device(self.dev, cq_id=0)
                ttnn.release_trace(self.dev, self._trace)
            except Exception as exc:
                raise _DecodeTraceError("failed to release the decode trace") from exc
            self._trace = None
        for t in self._trace_in:
            ttnn.deallocate(t)
        self._trace_in = ()
        if self._trace_out is not None:
            ttnn.deallocate(self._trace_out[0])
            ttnn.deallocate(self._trace_out[1])
            self._trace_out = None

    def _prefill_piece(self, ids: list[int], start: int, t_pad: int):
        """Run one piece of a prompt through the layers. The caches carry over to the next piece."""
        import ttnn
        from tt_strata.kernels import glimmer_norm
        from . import bh_tp4_ops as tp4

        h = self._embed_normed(ids, pad_to_tile=True, rows=t_pad)
        cos_p, sin_p = prefill_rope(self.rope, start, t_pad)

        ids_rm = w_rm = None
        constant = self.E_v == 16 and all(lay["mlp"].constant_routes(t_pad) for lay in self.layers)
        if self.prefill_mode == "batch" and not constant:
            # Every row uses all of the virtual experts, the padded ones too, so that no shape depends on the prompt.
            ids_t = torch.full((1, 1, t_pad, 32), 0xFFFF, dtype=torch.int32)
            ids_t[0, 0, :, : self.E_v] = torch.arange(self.E_v, dtype=torch.int32)
            w_t = torch.zeros((1, 1, t_pad, 32), dtype=torch.bfloat16)
            w_t[0, 0, :, : self.E_v] = 1.0
            ids_rm = _to_dev_rep(self.dev, ids_t.to(torch.uint16), self.chips, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
            w_rm = _to_dev_rep(self.dev, w_t, self.chips, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        prompt_tiles = bool(self.layers and "in_norm_prompt" in self.layers[0]) and glimmer_norm.can_use(h, self.chips)
        norm = glimmer_norm.rms_norm if prompt_tiles else tp4.fast_rms_norm
        suffix = "_prompt" if prompt_tiles else ""
        for lay in self.layers:
            xn = norm(h, lay["in_norm" + suffix], self.eps)
            ao = lay["attn"].prefill(xn, cos_p, sin_p, start)
            ttnn.deallocate(xn)
            an = norm(ao, lay["post_attn_norm" + suffix], self.post_eps)
            ttnn.deallocate(ao)
            h2 = ttnn.add(h, an)
            ttnn.deallocate(h)
            ttnn.deallocate(an)
            h = h2

            xm = norm(h, lay["pre_ffn_norm" + suffix], self.eps)
            mo = lay["mlp"].forward_seq(xm, t_pad, ids_rm=ids_rm, w_rm=w_rm, unit_routes=constant)
            ttnn.deallocate(xm)
            mn = norm(mo, lay["post_ffn_norm" + suffix], self.post_eps)
            ttnn.deallocate(mo)
            h2 = ttnn.add(h, mn)
            ttnn.deallocate(h)
            ttnn.deallocate(mn)
            h = h2

        ttnn.deallocate(cos_p)
        ttnn.deallocate(sin_p)
        if ids_rm is not None:
            ttnn.deallocate(ids_rm)
            ttnn.deallocate(w_rm)
        return h

    def prefill(self, ids: list[int], *, return_logits: bool = False) -> tuple[int, torch.Tensor | None]:
        import ttnn

        self.release_trace()  # A replay writes to addresses that the prompt may use.
        self.reset_states()
        *earlier, (start, n, t_pad) = prompt_pieces(len(ids), self.max_seq)
        for first, count, rows in earlier:
            ttnn.deallocate(self._prefill_piece(ids[first:first + count], first, rows))
        last = one_row(self._prefill_piece(ids[start:], start, t_pad), n - 1)
        nxt, logits = self._lm_head_next(last, return_logits=return_logits)
        ttnn.deallocate(last)
        return nxt, logits

    def _decode_tensor(self, data, dtype, *, device: bool):
        import ttnn
        from . import bh_tp4_ops as tp4

        kw = {"device": self.dev, "memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}
        return ttnn.from_torch(data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, **tp4.rep_kw(self.dev, self.chips), **kw)

    def _decode_positions(self, pos_int: int, *, device: bool):
        import ttnn

        pos = torch.tensor([pos_int], dtype=torch.int32)
        return (
            self._decode_tensor(pos, ttnn.int32, device=device),
            self._decode_tensor(pos.reshape(1, 1).to(torch.uint32), ttnn.uint32, device=device),
        )

    def _decode_inputs(self, tok_id: int, pos_int: int, *, device: bool):
        import ttnn

        ids = torch.zeros((1, TILE), dtype=torch.uint32)
        ids[0, 0] = tok_id
        return (self._decode_tensor(ids, ttnn.uint32, device=device), *self._decode_positions(pos_int, device=device))

    def _decode_body(self, ids, cur_pos_i32, pos_u32, *, return_logits: bool = False):
        import ttnn

        e = ttnn.embedding(ids, self.embed_w, layout=ttnn.TILE_LAYOUT)
        h = self._norm_embedding(e, TILE, 1)
        h = self._decode_layers(h, cur_pos_i32, pos_u32)
        out, picked = self._lm_head_output(h, return_logits=return_logits, normalized=self.fused_norm)
        return h, out, picked

    def _decode_layers(self, h, cur_pos_i32, pos_u32, *, consume_pos: bool = False):
        import ttnn
        from . import bh_tp4_ops as tp4

        cos_dec, sin_dec = self.rope.decode(pos_u32, self.mcs["rope"])
        if consume_pos:
            ttnn.deallocate(pos_u32)

        def post(branch, weight, residual):
            if _glim("POST", self.chips):
                # The fused kernel rounds the normalized branch before adding.
                result = tp4.fast_rms_norm(
                    branch, weight, self.post_eps, residual=residual, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(branch)
                ttnn.deallocate(residual)
                return result
            norm = tp4.fast_rms_norm(branch, weight, self.post_eps)
            ttnn.deallocate(branch)
            result = ttnn.add(residual, norm)
            ttnn.deallocate(residual)
            ttnn.deallocate(norm)
            return result

        want_h128_l1 = _glim("H128_L1", self.chips)
        use_h128_l1 = want_h128_l1 and getattr(self, "h128_l1", None) is not None
        if want_h128_l1 and not use_h128_l1 and _explicit_glim("H128_L1"):
            raise ValueError("STRATA_GLIM_H128_L1 requires loading with STRATA_GLIM_H128_L1 enabled")
        decode_h128 = self.h128_l1 if use_h128_l1 else self.h128
        if self.fused_norm:
            h = self._decode_fused_norm(h, cur_pos_i32, cos_dec, sin_dec, decode_h128)
        else:
            for lay in self.layers:
                xn = tp4.fast_rms_norm(h, lay["in_norm"], self.eps)
                ao = lay["attn"].decode(xn, cur_pos_i32, cos_dec, sin_dec, self.mcs)
                ttnn.deallocate(xn)
                h = post(ao, lay["post_attn_norm"], h)

                xm = tp4.fast_rms_norm(h, lay["pre_ffn_norm"], self.eps)
                mo = lay["mlp"].forward_row(xm, decode_h128=decode_h128)
                ttnn.deallocate(xm)
                h = post(mo, lay["post_ffn_norm"], h)

        if use_h128_l1:
            path_in_use("STRATA_GLIM_H128_L1")
        if consume_pos:
            ttnn.deallocate(cur_pos_i32)
        ttnn.deallocate(cos_dec)
        ttnn.deallocate(sin_dec)
        return h

    def _decode_fused_norm(self, h, pos, cos, sin, decode_h128=None):
        import ttnn
        from tt_strata.kernels import bh_fast_aux as fa, strata_moe as sm
        from . import bh_tp4_ops as tp4

        if decode_h128 is None:
            decode_h128 = self.h128
        residual = fa.pack_decode_row(h)
        x = tp4.fast_rms_norm(h, self.layers[0]["in_norm"], self.eps)
        ttnn.deallocate(h)

        want_dma = _glim("NORM_DMA", self.chips)
        want_ones = _glim("NORM_ONES", self.chips)
        if not self.norm_tiles:
            if want_dma and _explicit_glim("NORM_DMA"):
                raise ValueError("STRATA_GLIM_NORM_DMA requires the seven-core NORM_TILES path")
            if want_ones and _explicit_glim("NORM_ONES"):
                raise ValueError("STRATA_GLIM_NORM_ONES requires the seven-core NORM_TILES path")
            dma = False
            ones = None
        else:
            dma = want_dma
            ones_slot = getattr(self, "ones_slot", None)
            if want_ones and ones_slot is None and _explicit_glim("NORM_ONES"):
                raise ValueError("STRATA_GLIM_NORM_ONES requires loading with STRATA_GLIM_NORM_ONES enabled")
            ones = ones_slot if (want_ones and ones_slot is not None) else None

        want_fabric_norm = (
            self.norm_tiles
            and self.chips == 4
            and os.environ.get("STRATA_FABRIC_FUSED_NORM", "1") == "1"
        )

        def finish_half(partial, residual, post_w, next_w):
            if want_fabric_norm:
                from tt_strata.kernels import bh_fabric_reduce4 as fab

                result = fab.fabric_reduce4_post_pre_rmsnorm_tiles(
                    partial, residual, self.norm_bank, post_w, next_w, self.H, self.post_eps, self.eps,
                    dma=dma, ones_slot=ones,
                )
                ttnn.deallocate(partial)
                ttnn.deallocate(residual)
                path_in_use("STRATA_FABRIC_FUSED_NORM")
                return result
            gathered = sm.all_gather_mesh(partial, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            if self.norm_tiles:
                result = fa.reduce4_post_pre_rmsnorm_tiles(
                    gathered, residual, self.norm_bank, post_w, next_w, self.H, self.post_eps, self.eps,
                    dma=dma, ones_slot=ones,
                )
                if dma:
                    path_in_use("STRATA_GLIM_NORM_DMA")
                if ones is not None:
                    path_in_use("STRATA_GLIM_NORM_ONES")
                path_in_use("STRATA_GLIM_NORM_TILES")
            else:
                result = fa.reduce4_post_pre_rmsnorm(gathered, residual, post_w, next_w, self.H, self.post_eps, self.eps)
            ttnn.deallocate(gathered)
            ttnn.deallocate(residual)
            path_in_use("STRATA_GLIM_TP4_POST_PRE")
            return result

        sfx = "_slot" if self.norm_tiles else "_packed"
        final_w = self.final_norm_slot if self.norm_tiles else self.final_norm_packed
        for index, layer in enumerate(self.layers):
            partial = layer["attn"].decode(x, pos, cos, sin, self.mcs, defer_reduce=True)
            ttnn.deallocate(x)
            residual, x = finish_half(partial, residual, layer["post_attn_norm" + sfx], layer["pre_ffn_norm" + sfx])
            partial = layer["mlp"].forward_row(x, defer_reduce=True, decode_h128=decode_h128)
            ttnn.deallocate(x)
            next_w = (self.layers[index + 1]["in_norm" + sfx] if index + 1 < len(self.layers) else final_w)
            residual, x = finish_half(partial, residual, layer["post_ffn_norm" + sfx], next_w)
        ttnn.deallocate(residual)
        return x

    def _replay_decode(self, tok_id: int, pos_int: int) -> tuple[int, torch.Tensor | None]:
        import ttnn

        for src, dst in zip(self._decode_inputs(tok_id, pos_int, device=False), self._trace_in):
            ttnn.copy_host_to_device_tensor(src, dst, cq_id=0)
        ttnn.execute_trace(self.dev, self._trace, cq_id=0, blocking=False)
        if self.fused_norm:
            return self._read_lm_head(*self._trace_out, normalized=True)
        return self._read_lm_head(*self._trace_out)

    def decode_step(self, tok_id: int, pos_int: int, *, return_logits: bool = False) -> tuple[int, torch.Tensor | None]:
        if return_logits:
            if self._trace is not None:
                self.release_trace()
        elif self._trace_ready and not self._trace_failed:
            if self._trace is None:
                return self._record_step(tok_id, pos_int)
            try:
                result = self._replay_decode(tok_id, pos_int)
            except Exception as exc:
                raise _DecodeTraceError("failed to replay the decode trace") from exc
            self._trace_replays += 1
            return result
        return self._decode_eager(tok_id, pos_int, return_logits=return_logits)

    def _decode_eager(self, tok_id: int, pos_int: int, *, return_logits: bool = False) -> tuple[int, torch.Tensor | None]:
        import ttnn

        h = self._embed_normed([tok_id], pad_to_tile=False)
        cur_pos_i32, pos_u32 = self._decode_positions(pos_int, device=True)
        h = self._decode_layers(h, cur_pos_i32, pos_u32, consume_pos=True)
        nxt, logits = self._lm_head_next(h, return_logits=return_logits, normalized=self.fused_norm)
        ttnn.deallocate(h)
        return nxt, logits

    def generate(self, prompt_ids: list[int], max_new_tokens: int = 128, eos_ids: set[int] | None = None) -> tuple[list[int], dict]:
        max_new_tokens = completion_budget(len(prompt_ids), self.max_seq, max_new_tokens)
        eos = eos_ids or set()
        t0 = time.perf_counter()
        nxt, _ = self.prefill(prompt_ids)
        t_pp = time.perf_counter() - t0
        gen = [nxt]
        pos = len(prompt_ids)
        replays_before = self._trace_replays
        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if nxt in eos or pos >= self.max_seq or server_stop.requested():
                break
            nxt, _ = self.decode_step(nxt, pos)
            gen.append(nxt)
            pos += 1
        t_dec = time.perf_counter() - t_dec0
        trace = trace_stats(self, self.use_trace)
        trace["trace_replays"] -= replays_before
        trace["trace"] = trace["trace_replays"] > 0
        return gen, {
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": len(gen),
            "ttft_s": round(t_pp, 3),
            "pp_tok_s": round(len(prompt_ids) / max(t_pp, 1e-6), 2),
            "tg_tok_s": round(max(len(gen) - 1, 0) / max(t_dec, 1e-6), 2),
            "dec_s": round(t_dec, 3),
            **trace,
        }


def run_server(host: GlimmerStrataHost, tok, eos: set[int], model_name: str, bind_host: str, port: int) -> None:
    from jinja2 import TemplateError

    lock = threading.Lock()
    request_errors = (*REQUEST_ERRORS, AttributeError, IndexError, TemplateError)
    reply = GlimmerReply(tok)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": model_name})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            try:
                body = read_request(self.rfile, self.headers.get("Content-Length"))
                msgs = request_messages(body)
                max_toks = request_max_tokens(body, 128)
                tools = body.get("tools")
                functions = validate_tools(tools, namespaces=True)
                check_tool_names(functions)
                effort = request_effort(body, template_options(body), ("low", "medium", "high", "xhigh"))
                options = {} if effort is None else {"reasoning_effort": effort}
                pids = _chat_ids(tok, msgs, tools=tools, **options)
                max_toks = completion_budget(len(pids), host.max_seq, max_toks)
            except request_errors as exc:
                return self._send(400, {"error": str(exc)})
            with self.server.trace_request(lock, _DecodeTraceError, release=host.release_trace) as ready:
                if ready:
                    gids, stats = host.generate(pids, max_new_tokens=max_toks, eos_ids=eos)
            if not ready:
                return self._send(503, {"error": "decoder unavailable"})
            message, finish = reply.parse(gids, eos, functions)
            self._send(
                200,
                {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": stats["prompt_tokens"], "completion_tokens": stats["gen_tokens"], "total_tokens": stats["prompt_tokens"] + stats["gen_tokens"]},
                    "timings": stats,
                },
            )

    srv = server_stop.TraceThreadingHTTPServer((bind_host, port), Handler)
    print(f"[glimmer_strata] Listening on http://{bind_host}:{port} ({model_name})", flush=True)
    server_stop.serve(srv, lock)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--upstream-dir", type=Path, default=None)
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--attn-fmt", default="bfp8")
    ap.add_argument("--lm-head-fmt", default="bfp8")
    ap.add_argument("--prefill-mode", choices=("batch", "row"), default="batch")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--mode", choices=("bench", "generate", "serve"), default="bench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model-name", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--prompt", default="Say hello in one sentence.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    os.environ.setdefault("STRATA_FAST_LINEAR", "1")
    os.environ.setdefault("STRATA_FAST_RMSNORM", "1")
    os.environ.setdefault("STRATA_FAST_HEAD", "1")
    os.environ.setdefault("STRATA_CCL_MODE", "ag_r4")
    os.environ.setdefault("STRATA_CCL_L1", "1")

    from transformers import AutoTokenizer

    store = GlimmerStore(args.store, upstream_dir=args.upstream_dir)
    tok_src = args.upstream_dir if (args.upstream_dir and (args.upstream_dir / "tokenizer.json").is_file()) else args.store
    tok = AutoTokenizer.from_pretrained(str(tok_src))
    eos_src = args.store if (args.store / "generation_config.json").is_file() else tok_src
    try:
        eos = load_stop_ids(eos_src, tok, required=(200001, 200008))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    server_stop.exit_on_sigterm()
    if not args.no_trace and _run(args, store, tok, eos, trace=True):
        return
    _run(args, store, tok, eos, trace=False)


def _run(args, store, tok, eos, *, trace: bool) -> bool:
    import ttnn
    from . import bh_tp4_ops as tp4
    from .ling32_runner import PowerSampler, dram_usage_summary

    dev = host = None
    try:
        try:
            dev = tp4.open_mesh(chips=args.chips, trace_region_size=TRACE_REGION_SIZE if trace else 0)
            if trace:
                dev.enable_program_cache()
            host = GlimmerStrataHost(
                store,
                dev,
                chips=args.chips,
                max_seq=args.max_seq,
                attn_fmt=args.attn_fmt,
                lm_head_fmt=args.lm_head_fmt,
                prefill_mode=args.prefill_mode,
                max_layers=args.max_layers,
                use_trace=not args.no_trace,
            )
            host._trace_failed = host.use_trace and not trace
            if args.mode == "serve" or host.use_trace:
                server_warmup.warm_up(host.warm_up_steps())
        except RuntimeError as exc:
            if not trace or not (isinstance(exc, _DecodeTraceError) or out_of_dram(exc)):
                raise
            if dev is not None:
                failed_device, dev = dev, None
                if not tp4.close_device(failed_device, args.chips):
                    raise
            if server_stop.requested():
                raise
            if not isinstance(exc, _DecodeTraceError):
                print(f"[glimmer_strata] TRACE FALLBACK -> EAGER: {str(exc).splitlines()[0]}", flush=True)
            return False
        if args.mode == "serve":
            run_server(host, tok, eos, args.model_name, args.host, args.port)
        elif args.mode == "generate":
            ids = _chat_ids(tok, [{"role": "user", "content": args.prompt}])
            gids, st = host.generate(ids, max_new_tokens=args.max_new_tokens, eos_ids=eos)
            print("=== OUTPUT ===\n" + tok.decode(gids, skip_special_tokens=True))
            print("=== STATS ===\n" + json.dumps(st, indent=2))
        else:
            # Warmup BOTH pp512 and decode so zero JIT compiles fall inside timed pp512/tg128
            pp_ids = ([1] + list(range(100, 611)))[:512]
            _ = host.generate(pp_ids, max_new_tokens=4, eos_ids=set())
            # Measured pp512 + tg128 with 4 Hz hwmon PowerSampler
            pwr = PowerSampler(4.0)
            pwr.start()
            t_b0 = time.perf_counter()
            _, st_bench = host.generate(pp_ids, max_new_tokens=128, eos_ids=set())
            t_b1 = time.perf_counter()
            p_res = pwr.stop_and_summarize(t_b0, t_b1, st_bench["gen_tokens"])

            checks = []
            passed = 0
            for name, q, needles in ANS7:
                ids = _chat_ids(tok, [{"role": "user", "content": q}])
                gids, _ = host.generate(ids, max_new_tokens=64, eos_ids=eos)
                txt = tok.decode(gids, skip_special_tokens=True)
                ok = any(n in txt.lower() for n in needles)
                passed += int(ok)
                checks.append({"name": name, "pass": ok, "reply": txt[:160]})
            out = {
                "model": store.meta["model"],
                "codec": store.meta["codec"],
                "chips": args.chips,
                "prefill_mode": args.prefill_mode,
                "bench_pp512_tg128": st_bench,
                "power": p_res,
                "dram": dram_usage_summary(dev),
                "ans7": f"{passed}/{len(ANS7)}",
                "checks": checks,
            }
            print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    except _DecodeTraceError:
        host = None  # Closing the unusable queue also discards its trace.
        raise
    finally:
        if dev is not None:
            def release():
                if host is not None and not ttnn.is_trace_capture_active(dev):
                    host.release_trace()

            tp4.close_device(dev, args.chips, release)
    return True


if __name__ == "__main__":
    main()
