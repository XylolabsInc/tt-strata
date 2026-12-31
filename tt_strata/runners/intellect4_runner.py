#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% on-NPU Blackhole 4-chip `P300x2` `tt-strata` runner for `PrimeIntellect/INTELLECT-4`
(`deepseek_v4`, 284.3B, 43L, H=4096, I=2048, E=256 top-6, 1 shared expert).

ZERO host compute: embedding, 4-stream Sinkhorn-20 mHC (`BlackholeSinkhornMHC`), shared-KV single-KV-head
attention (16Q/chip TP4, `D=512`, trailing-64 interleaved RoPE via `J_64` + inverse output RoPE, exact
`attn_sink` softmax, sliding_window=128 + CSA/HCA compressor, 8-group `wo_a` + `wo_b`), `L0..2` hash router
& `L3..42` `sqrtsoftplus` top-6 router, stock `strata_moe` EP4 or TP4_I (`MCKP_2.95`, `swiglu_limit=10.0`,
optional fused decode), TP4 Megatron `BlackholeSwiGLUClamped` shared expert, HyperHead collapse, final
RMSNorm, and TP4 `lm_head_fast_top1` argmax ALL run on Blackhole silicon (~26.6 GiB/chip resident).
"""
from __future__ import annotations

import argparse
from copy import copy
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import threading
import time

from .decode_options import head_rms

import torch

from tt_strata.kernels.upload_check import checks_uploads
from tt_strata.kernels._source import path_in_use
from ..kernels.host_memory import WeightsFile
from . import paths as _paths, server_stop
from .chat_requests import REQUEST_ERRORS, completion_budget, read_request, request_max_tokens, request_messages
from . import v4_decode as v4
from .v4_decode import apply_trailing_rope as _apply_trailing_rope_npu
from .compressed_decode import (
    CompressedDecode, CompressedTail, DecodeTraceError, free_head, head_output, pool_group, prepare_tables,
    read_head, read_window, rope_rows, warmed_model, window_pages, write_row,
)
from .expert_sharding import mckp_tp4i_shape, pack_tp4i, resolve_expert_sharding, tp4i_source
from .intellect4_format import Intellect4Format, request_depth
from .prompt_pieces import (
    groups_capacity, groups_mask, groups_starts, one_row, pages_from, prompt_lengths, prompt_pieces,
    warm_up_steps, window_mask, window_span,
)

_paths.ensure_kernels_on_path()

TILE = 32
ANS7 = [
    ("capital_france", "What is the capital of France? Answer with the city name only.", ("paris",)),
    ("mul_17_23", "What is 17 * 23? Answer with the integer only.", ("391",)),
    ("element_au", "What chemical element has the symbol Au? Answer with the element name only.", ("gold",)),
    ("planet_red", "Which planet is known as the Red Planet? Answer with the planet name only.", ("mars",)),
    ("korean_hello", "Translate 'thank you' into polite Korean (one word/phrase).", ("감사합니다", "고맙습니다")),
    ("python_sq", "Write a one-line Python expression for the sum of squares from 1 to 10 (no explanation).", ("sum(", "range(", "385")),
    ("bool_logic", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer Yes or No.", ("yes",)),
]


def _fast_decode_enabled():
    return os.environ.get("STRATA_I4_FAST", "1") != "0"


def _fast_decode_path(name):
    return _fast_decode_enabled() and os.environ.get("STRATA_I4_" + name, "1") != "0"


def _to_dev_rep(dev, t: torch.Tensor, chips: int, *, dtype=None, layout=None, mc=None):
    import ttnn
    from . import bh_tp4_ops as tp4

    dt = dtype or ttnn.bfloat16
    lo = layout or ttnn.TILE_LAYOUT
    m = mc or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(t, dtype=dt, layout=lo, device=dev, memory_config=m, **tp4.rep_kw(dev, chips))


def _unpack_q8_g32(q: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    sh = q.shape
    return (q.float().reshape(*sh[:-1], sh[-1] // 32, 32) * sc.float().unsqueeze(-1)).reshape(sh).to(torch.bfloat16).contiguous()


def _deq_mxfp8(wf8: torch.Tensor, su8: torch.Tensor) -> torch.Tensor:
    sh = wf8.shape
    wf = wf8.float().reshape(*sh[:-1], sh[-1] // 32, 32)
    su = su8.view(torch.uint8).reshape(*sh[:-1], sh[-1] // 32)
    s = torch.where(su == 0, torch.tensor(2.0 ** -127), (su.to(torch.int32) << 23).view(torch.float32))
    return (wf * s.unsqueeze(-1)).reshape(sh).to(torch.bfloat16).contiguous()


class Intellect4Store:
    """Loads Strata MCKP experts from `store_dir/experts/` and non-expert trunk from `dense_dir`
    (quantized `dense_q8/`, `dense/`, or upstream MXFP8 HF snapshot)."""

    def __init__(self, store_dir: str | Path, dense_dir: str | Path | None = None):
        self.root = Path(store_dir)
        self.cfg = json.loads((self.root / "config.json").read_text())
        self.meta = json.loads((self.root / "pack_meta.json").read_text()) if (self.root / "pack_meta.json").is_file() else {}
        self._handles: dict[str, object] = {}
        self._dense_dir: Path | None = None
        self._upstream_dir: Path | None = None
        self._wm: dict[str, str] | None = None

        cands = []
        if dense_dir is not None:
            cands.append(Path(dense_dir))
        cands.extend([self.root / "dense", self.root / "dense_q8"])
        for c in cands:
            if (c / "global.safetensors").is_file():
                self._dense_dir = c
                break
            if (c / "model.safetensors.index.json").is_file():
                self._upstream_dir = c
                self._wm = json.loads((c / "model.safetensors.index.json").read_text())["weight_map"]
                break
        if self._dense_dir is None and self._upstream_dir is None:
            raise FileNotFoundError(f"No dense/global.safetensors or upstream index found under {cands}")

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def _get_from_st(self, path: Path, key: str) -> torch.Tensor:
        h = self._open(path)
        ks = h.keys()
        if key in ks:
            return h.get_tensor(key)
        if (key + ".q8") in ks:
            return _unpack_q8_g32(h.get_tensor(key + ".q8"), h.get_tensor(key + ".q8_s"))
        raise KeyError(f"{key!r} not in {path}")

    def get_global(self, key: str) -> torch.Tensor:
        if self._dense_dir is not None:
            return self._get_from_st(self._dense_dir / "global.safetensors", key)
        assert self._upstream_dir is not None and self._wm is not None
        return self._open(self._upstream_dir / self._wm[key]).get_tensor(key)

    def get_layer(self, lid: int, key: str) -> torch.Tensor:
        if self._dense_dir is not None:
            return self._get_from_st(self._dense_dir / f"layer_{lid:02d}.safetensors", key)
        assert self._upstream_dir is not None and self._wm is not None
        fk = f"layers.{lid}.{key}"
        t = self._open(self._upstream_dir / self._wm[fk]).get_tensor(fk)
        sk = fk[:-len(".weight")] + ".weight_scale" if fk.endswith(".weight") else ""
        if sk and sk in self._wm and t.dtype == torch.float8_e4m3fn:
            return _deq_mxfp8(t, self._open(self._upstream_dir / self._wm[sk]).get_tensor(sk))
        return t

    def expert_prefix(self, lid: int) -> Path:
        return self.root / "experts" / f"layer_{lid:02d}.mckp"


def _make_j64_dev(dev, chips: int, rdim: int = 64):
    """Constant skew-symmetric matrix J [1, 1, 64, 64] so `x @ J == rotate_half_interleaved(x)` on Tensix."""
    j = torch.zeros((rdim, rdim), dtype=torch.bfloat16)
    for p in range(0, rdim, 2):
        # row p (even): output col p+1 gets +x[p]
        # row p+1 (odd): output col p gets -x[p+1]
        j[p, p + 1] = 1.0
        j[p + 1, p] = -1.0
    return _to_dev_rep(dev, j.reshape(1, 1, rdim, rdim).contiguous(), chips)


def _build_dsv4_rope_dev(dev, chips: int, cfg: dict, max_seq: int) -> dict[str, tuple]:
    """One-time init precompute of exact HF `DeepseekV4RotaryEmbedding` tables -> uploaded to Blackhole DRAM."""
    import ttnn
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding

    c = DeepseekV4Config(**cfg)
    rot = DeepseekV4RotaryEmbedding(c)
    padded = (max_seq + TILE - 1) // TILE * TILE + TILE
    pos = torch.arange(padded, dtype=torch.long).unsqueeze(0)
    dummy = torch.zeros((1, padded, 1), dtype=torch.float32)
    out = {}
    for lt in ("main", "compress"):
        cos, sin = rot(dummy, position_ids=pos, layer_type=lt)
        cos_bf = cos[0].to(torch.bfloat16).contiguous()
        sin_bf = sin[0].to(torch.bfloat16).contiguous()
        out[lt] = (
            _to_dev_rep(dev, cos_bf.reshape(1, 1, padded, 64), chips, layout=ttnn.TILE_LAYOUT),
            _to_dev_rep(dev, sin_bf.reshape(1, 1, padded, 64), chips, layout=ttnn.TILE_LAYOUT),
            _to_dev_rep(dev, cos_bf, chips, layout=ttnn.ROW_MAJOR_LAYOUT),
            _to_dev_rep(dev, sin_bf, chips, layout=ttnn.ROW_MAJOR_LAYOUT),
        )
        if lt == "compress":
            for rate in sorted({int(v) for v in cfg.get("compress_rates", {}).values() if int(v) > 0}):
                n_g = max(TILE, ((max_seq // rate + TILE - 1) // TILE) * TILE) + TILE
                idx = (torch.arange(n_g) * rate).clamp_max(max_seq - 1)
                out[f"compress_g{rate}"] = (
                    _to_dev_rep(dev, cos_bf[idx].reshape(1, 1, n_g, 64).contiguous(), chips, layout=ttnn.TILE_LAYOUT),
                    _to_dev_rep(dev, sin_bf[idx].reshape(1, 1, n_g, 64).contiguous(), chips, layout=ttnn.TILE_LAYOUT),
                )
    return out


class BlackholeDeepseekV4Attention:
    """100% on-NPU TP4 DeepseekV4Attention (16Q/chip, 1KV replicated, D=512, trailing-64 RoPE, exact attn_sink)."""

    def __init__(self, dev, chips: int, store: Intellect4Store, lid: int, *, max_seq: int, rope_dev: dict, j64, attn_fmt: str = "bfp8", trace_decode: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        c = store.cfg
        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(c["hidden_size"])
        self.n_q = int(c["num_attention_heads"])
        self.H_loc = self.n_q // chips  # 16
        self.D = int(c["head_dim"])      # 512
        self.R = int(c["qk_rope_head_dim"])  # 64
        self.o_rank = int(c["o_lora_rank"])  # 1024
        self.o_groups = int(c["o_groups"])   # 8
        self.o_groups_loc = self.o_groups // chips  # 2
        self.window = int(c["sliding_window"])      # 128
        self.eps = float(c["rms_norm_eps"])
        self.scale = self.D ** -0.5
        self.layer_type = c["layer_types"][lid]
        self.rope_type = "main" if self.layer_type == "sliding_attention" else "compress"
        self.cos_tile, self.sin_tile, self.cos_rm, self.sin_rm = rope_dev[self.rope_type]
        self.cos_c_rm, self.sin_c_rm = rope_dev["compress"][2], rope_dev["compress"][3]
        self.j64 = j64
        self.fmt = attn_fmt
        self.max_seq = max_seq

        v4.load_attention_weights(self, store, lid, fast_dense=False)

        # Per-chip attn_sink [1, H_loc, 1, 1] sharded on dim=1 across chips
        sinks_full = store.get_layer(lid, "attn.attn_sink").to(torch.bfloat16).reshape(1, self.n_q, 1, 1).contiguous()
        if chips > 1:
            self.sinks_dev = ttnn.from_torch(
                sinks_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=1),
            )
        else:
            self.sinks_dev = ttnn.from_torch(
                sinks_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # O(1) Paged LatentCache in TILE_LAYOUT (+1 spare page so slice never aliases pages!)
        prefill_limit = int(self.cos_tile.shape[-2])
        self.n_kv_pages = window_pages(prefill_limit, self.window, trace_decode)
        self.kv_table = _to_dev_rep(
            dev, torch.arange(self.n_kv_pages, dtype=torch.int32)[None], chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.cache_shard = ttnn.create_sharded_memory_config(
            shape=(TILE, self.D),
            core_grid=ops.user_grid(dev, 1),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.kv_pages = _to_dev_rep(dev, torch.zeros((self.n_kv_pages, 1, TILE, self.D), dtype=torch.bfloat16), chips, layout=ttnn.TILE_LAYOUT)
        self.has_comp = (self.layer_type != "sliding_attention")
        if self.has_comp:
            self.comp_rate = int(c["compress_rates"][self.layer_type])
            self.overlap = int(self.layer_type == "compressed_sparse_attention")
            self.cos_cg_tile, self.sin_cg_tile = rope_dev[f"compress_g{self.comp_rate}"]
            self.comp_wkv = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.compressor.wkv.weight"), attn_fmt, chips)
            self.comp_wgate = tp4.replicated_matrix(dev, store.get_layer(lid, "attn.compressor.wgate.weight"), attn_fmt, chips)
            ape_t = store.get_layer(lid, "attn.compressor.ape").to(torch.bfloat16)  # [rate, (1+ov)*512]
            self.comp_ape_dev = _to_dev_rep(dev, ape_t.reshape(1, 1, self.comp_rate, -1).contiguous(), chips)
            self.comp_norm_w = ops.norm_weight(dev, store.get_layer(lid, "attn.compressor.norm.weight"), offset=0.0)
            self.max_comp = max(TILE, ((max_seq // self.comp_rate) + TILE - 1) // TILE * TILE)
            # The last prompt piece can write padded groups beyond the decode limit.
            cache_groups = max(self.max_comp, prefill_limit // self.comp_rate)
            self.n_comp_pages = (cache_groups + TILE - 1) // TILE + 1
            self.comp_table = _to_dev_rep(
                dev, torch.arange(self.n_comp_pages, dtype=torch.int32)[None], chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            self.comp_pages = _to_dev_rep(dev, torch.zeros((self.n_comp_pages, 1, TILE, self.D), dtype=torch.bfloat16), chips, layout=ttnn.TILE_LAYOUT)
            if self.overlap:
                self._zero_grp_rm = _to_dev_rep(dev, torch.zeros((1, 1, self.comp_rate, self.D), dtype=torch.bfloat16), chips, layout=ttnn.ROW_MAJOR_LAYOUT)
                self._neg_grp_rm = _to_dev_rep(dev, torch.full((1, 1, self.comp_rate, self.D), -1e9, dtype=torch.bfloat16), chips, layout=ttnn.ROW_MAJOR_LAYOUT)
                ape_32 = torch.cat([ape_t[:, : self.D], ape_t[:, self.D :]], dim=0).reshape(1, 1, 2 * self.comp_rate, self.D).contiguous()
                self.comp_ape_32_dev = _to_dev_rep(dev, ape_32, chips, layout=ttnn.TILE_LAYOUT)
                self.comp_ape_b_dev = _to_dev_rep(dev, ape_t[:, self.D :].reshape(1, 1, self.comp_rate, self.D).contiguous(), chips, layout=ttnn.TILE_LAYOUT)
            self._tail_kv_rows: list = []
            self._tail_g_rows: list = []
            self._n_comp = 0
        self._seen = 0
        self.decode_tail = None

    def reset(self) -> None:
        import ttnn
        self._seen = 0
        if self.has_comp:
            for t in self._tail_kv_rows:
                ttnn.deallocate(t)
            for t in self._tail_g_rows:
                ttnn.deallocate(t)
            self._tail_kv_rows = []
            self._tail_g_rows = []
            self._n_comp = 0

    def _sink_attn_npu(self, q_1htd, kv_11sd, mask_11ts):
        """100% on-NPU exact `attn_sink` softmax attention: `Q [1, 16, T, 512]`, `KV [1, 1, S, 512]`."""
        import ttnn

        kt = ttnn.transpose(kv_11sd, 2, 3)  # [1, 1, 512, S]
        logits = ttnn.matmul(q_1htd, kt)
        ttnn.deallocate(kt)
        logits_s = ttnn.multiply(logits, self.scale)
        ttnn.deallocate(logits)
        if mask_11ts is not None:
            l_m = ttnn.add(logits_s, mask_11ts)
            ttnn.deallocate(logits_s)
            logits_s = l_m

        # Exact sink softmax without non-tile-aligned concat: m = max(max(L), sink)
        m_l = ttnn.max(logits_s, dim=3, keepdim=True)
        m = ttnn.maximum(m_l, self.sinks_dev)
        ttnn.deallocate(m_l)
        diff_l = ttnn.subtract(logits_s, m)
        ttnn.deallocate(logits_s)
        e_l = ttnn.exp(diff_l)
        ttnn.deallocate(diff_l)
        diff_s = ttnn.subtract(self.sinks_dev, m)
        ttnn.deallocate(m)
        e_s = ttnn.exp(diff_s)
        ttnn.deallocate(diff_s)
        s_l = ttnn.sum(e_l, dim=3, keepdim=True)
        denom = ttnn.add(s_l, e_s)
        ttnn.deallocate(s_l)
        ttnn.deallocate(e_s)
        inv_d = ttnn.reciprocal(denom)
        ttnn.deallocate(denom)
        probs = ttnn.multiply(e_l, inv_d)
        ttnn.deallocate(e_l)
        ttnn.deallocate(inv_d)

        out = ttnn.matmul(probs, kv_11sd)  # [1, 16, T, 512]
        ttnn.deallocate(probs)
        return out

    def _finish_output_npu(self, ao_1htd, cos_q, sin_q, t_pad: int, real_n: int):
        oa_outs, fid = v4.output_groups(self, ao_1htd, cos_q, sin_q, t_pad)
        return v4.project_output(self, self.chips, oa_outs, fid, t_pad, reduce=True, packed=False, retile=False)

    def _update_paged_one(self, pages, table, row_tile, idx: int) -> None:
        import ttnn
        pos_i32 = _to_dev_rep(self.dev, torch.tensor([idx], dtype=torch.int32), self.chips, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        write_row(pages, table, self.cache_shard, row_tile, pos_i32)
        ttnn.deallocate(pos_i32)

    def _compress_piece(self, ckv_rm, cg_rm, real_n: int, start_pos: int, t_pad: int, pdim: int) -> None:
        """Pool all groups of a piece of a prompt at once, the padded rows too, so that no shape depends on real_n.

        Groups that end behind the prompt hold nothing useful: the mask hides them, and decoding writes them again.
        """
        import ttnn
        from tensix_runner import ops

        rate, n_grp, first_grp = self.comp_rate, t_pad // self.comp_rate, start_pos // self.comp_rate
        assert start_pos % rate == 0, (start_pos, rate)
        if n_grp:
            k_4d = ttnn.reshape(ckv_rm, (1, n_grp, rate, pdim))
            g_4d = ttnn.reshape(cg_rm, (1, n_grp, rate, pdim))
            if self.overlap:
                # Each group sees the first half of the group before it, the first one that of the piece before.
                halves = []
                for whole, rows, empty in ((k_4d, self._tail_kv_rows, self._zero_grp_rm), (g_4d, self._tail_g_rows, self._neg_grp_rm)):
                    own = ttnn.slice(whole, [0, 0, 0, self.D], [1, n_grp, rate, 2 * self.D])
                    before = empty
                    if start_pos:
                        last = ttnn.concat(rows[-rate:], dim=2)
                        before = ttnn.slice(last, [0, 0, 0, 0], [1, 1, rate, self.D]); ttnn.deallocate(last)
                    rest = ttnn.slice(whole, [0, 0, 0, 0], [1, n_grp - 1, rate, self.D])
                    shifted = ttnn.concat([before, rest], dim=1); ttnn.deallocate(rest)
                    if start_pos:
                        ttnn.deallocate(before)
                    both = ttnn.concat([shifted, own], dim=2); ttnn.deallocate(shifted); ttnn.deallocate(own)
                    halves.append(ttnn.to_layout(both, ttnn.TILE_LAYOUT)); ttnn.deallocate(both)
                kv_cat, g_t = halves
                g_cat = ttnn.add(g_t, self.comp_ape_32_dev); ttnn.deallocate(g_t)
            else:
                kv_cat = ttnn.to_layout(k_4d, ttnn.TILE_LAYOUT)
                g_t = ttnn.to_layout(g_4d, ttnn.TILE_LAYOUT)
                g_cat = ttnn.add(g_t, self.comp_ape_dev); ttnn.deallocate(g_t)
            del k_4d, g_4d
            gt = ttnn.transpose(g_cat, 2, 3); ttnn.deallocate(g_cat)
            wt = ttnn.softmax(gt, dim=3); ttnn.deallocate(gt)
            w = ttnn.transpose(wt, 2, 3); ttnn.deallocate(wt)
            prod = ttnn.multiply(kv_cat, w); ttnn.deallocate(kv_cat); ttnn.deallocate(w)
            pooled = ttnn.sum(prod, dim=2, keepdim=True); ttnn.deallocate(prod)  # [1, n_grp, 1, D]
            p_rm = ttnn.to_layout(pooled, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(pooled)
            c_pad = (n_grp + TILE - 1) // TILE * TILE
            p_1n = ttnn.reshape(p_rm, (1, 1, n_grp, self.D))
            if c_pad > n_grp:
                p_all = ttnn.pad(p_1n, [(0, 0), (0, 0), (0, c_pad - n_grp), (0, 0)], 0.0)
                del p_1n; ttnn.deallocate(p_rm)
            else:
                p_all = p_1n
            p_tile = ttnn.to_layout(p_all, ttnn.TILE_LAYOUT); ttnn.deallocate(p_all)
            p_norm = ops.rms_norm(p_tile, self.comp_norm_w, self.eps); ttnn.deallocate(p_tile)
            pos = _to_dev_rep(
                self.dev, (torch.arange(first_grp, first_grp + c_pad) * rate).clamp(max=int(self.cos_c_rm.shape[-2]) - 1).to(torch.int32).to(torch.uint32).reshape(1, -1),
                self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            c_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos, self.cos_c_rm, layout=ttnn.TILE_LAYOUT))
            s_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos, self.sin_c_rm, layout=ttnn.TILE_LAYOUT))
            ttnn.deallocate(pos)
            p_rot = _apply_trailing_rope_npu(p_norm, c_g, s_g, self.j64)
            ttnn.deallocate(p_norm); ttnn.deallocate(c_g); ttnn.deallocate(s_g)
            if rate <= TILE // 2:
                table = pages_from(self, "groups", self.n_comp_pages, first_grp, self.dev, self.chips)
                ttnn.experimental.paged_fill_cache(self.comp_pages, p_rot, table, batch_idx=0)
            else:  # a few groups that need not start at a tile
                rot_rm = ttnn.to_layout(p_rot, ttnn.ROW_MAJOR_LAYOUT)
                for g in range(real_n // rate):
                    row_rm = ttnn.slice(rot_rm, [0, 0, g, 0], [1, 1, g + 1, self.D])
                    row = ttnn.to_layout(row_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(row_rm)
                    self._update_paged_one(self.comp_pages, self.comp_table, row, first_grp + g)
                    ttnn.deallocate(row)
                ttnn.deallocate(rot_rm)
            ttnn.deallocate(p_rot)
        done = real_n // rate
        self._n_comp = min(first_grp + done, self.max_comp)

        # The rows that the next groups still need, one tensor per row.
        keep_from = done * rate - (rate if self.overlap and done else 0)
        if done:
            for t in self._tail_kv_rows + self._tail_g_rows:
                ttnn.deallocate(t)
            self._tail_kv_rows, self._tail_g_rows = [], []
        for i in range(keep_from, real_n):
            self._tail_kv_rows.append(ttnn.slice(ckv_rm, [0, 0, i, 0], [1, 1, i + 1, pdim]))
            self._tail_g_rows.append(ttnn.slice(cg_rm, [0, 0, i, 0], [1, 1, i + 1, pdim]))

    def _compress_update_npu(self, x_dev, real_n: int, start_pos: int):
        """100% on-NPU vectorized prefill + O(1) decode compressor -> writes directly to paged `self.comp_pages`."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        ckv = tp4.local_linear(x_dev, self.comp_wkv, fid)
        cg = tp4.local_linear(x_dev, self.comp_wgate, fid)
        ckv_rm = ttnn.to_layout(ckv, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ckv)
        cg_rm = ttnn.to_layout(cg, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(cg)
        pdim = int(ckv_rm.shape[-1])

        t_pad = int(ckv_rm.shape[2])
        if t_pad > 1:
            self._compress_piece(ckv_rm, cg_rm, real_n, start_pos, t_pad, pdim)
            ttnn.deallocate(ckv_rm); ttnn.deallocate(cg_rm)
            return

        owned_ckv = True
        for i in range(real_n):
            if int(ckv_rm.shape[2]) == 1:
                r_kv, r_g = ckv_rm, cg_rm
                owned_ckv = False
            else:
                r_kv = ttnn.slice(ckv_rm, [0, 0, i, 0], [1, 1, i + 1, pdim])
                r_g = ttnn.slice(cg_rm, [0, 0, i, 0], [1, 1, i + 1, pdim])
            self._tail_kv_rows.append(r_kv)
            self._tail_g_rows.append(r_g)
            pos_after = start_pos + i + 1
            if pos_after % self.comp_rate == 0:
                g_idx = pos_after // self.comp_rate - 1
                grp_pos = g_idx * self.comp_rate
                cur_kv_rm = ttnn.concat(self._tail_kv_rows[-self.comp_rate :], dim=2)
                cur_g_rm = ttnn.concat(self._tail_g_rows[-self.comp_rate :], dim=2)
                if self.overlap:
                    kv_b_rm = ttnn.slice(cur_kv_rm, [0, 0, 0, self.D], [1, 1, self.comp_rate, 2 * self.D])
                    g_b_rm = ttnn.slice(cur_g_rm, [0, 0, 0, self.D], [1, 1, self.comp_rate, 2 * self.D])
                    ttnn.deallocate(cur_kv_rm); ttnn.deallocate(cur_g_rm)
                    if g_idx == 0:
                        kv_cat = ttnn.to_layout(kv_b_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(kv_b_rm)
                        g_b_t = ttnn.to_layout(g_b_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(g_b_rm)
                        g_cat = ttnn.add(g_b_t, self.comp_ape_b_dev); ttnn.deallocate(g_b_t)
                    else:
                        pkv_rm = ttnn.concat(self._tail_kv_rows[-2 * self.comp_rate : -self.comp_rate], dim=2)
                        pg_rm = ttnn.concat(self._tail_g_rows[-2 * self.comp_rate : -self.comp_rate], dim=2)
                        kv_a_rm = ttnn.slice(pkv_rm, [0, 0, 0, 0], [1, 1, self.comp_rate, self.D])
                        g_a_rm = ttnn.slice(pg_rm, [0, 0, 0, 0], [1, 1, self.comp_rate, self.D])
                        ttnn.deallocate(pkv_rm); ttnn.deallocate(pg_rm)
                        kv_cat_rm = ttnn.concat([kv_a_rm, kv_b_rm], dim=2); ttnn.deallocate(kv_a_rm); ttnn.deallocate(kv_b_rm)
                        g_cat_rm = ttnn.concat([g_a_rm, g_b_rm], dim=2); ttnn.deallocate(g_a_rm); ttnn.deallocate(g_b_rm)
                        kv_cat = ttnn.to_layout(kv_cat_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(kv_cat_rm)
                        g_cat_t = ttnn.to_layout(g_cat_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(g_cat_rm)
                        g_cat = ttnn.add(g_cat_t, self.comp_ape_32_dev); ttnn.deallocate(g_cat_t)
                    while len(self._tail_kv_rows) > self.comp_rate:
                        ttnn.deallocate(self._tail_kv_rows.pop(0))
                        ttnn.deallocate(self._tail_g_rows.pop(0))
                else:
                    kv_cat = ttnn.to_layout(cur_kv_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(cur_kv_rm)
                    g_t = ttnn.to_layout(cur_g_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(cur_g_rm)
                    g_cat = ttnn.add(g_t, self.comp_ape_dev); ttnn.deallocate(g_t)
                    for t in self._tail_kv_rows:
                        ttnn.deallocate(t)
                    for t in self._tail_g_rows:
                        ttnn.deallocate(t)
                    self._tail_kv_rows = []
                    self._tail_g_rows = []
                pooled = pool_group(kv_cat, g_cat)
                p_norm = ops.rms_norm(pooled, self.comp_norm_w, self.eps); ttnn.deallocate(pooled)
                pos_u = _to_dev_rep(self.dev, torch.tensor([[grp_pos]], dtype=torch.int32).to(torch.uint32), self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                c_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.cos_c_rm, layout=ttnn.TILE_LAYOUT))
                s_g = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u, self.sin_c_rm, layout=ttnn.TILE_LAYOUT))
                ttnn.deallocate(pos_u)
                p_rot = _apply_trailing_rope_npu(p_norm, c_g, s_g, self.j64); ttnn.deallocate(p_norm); ttnn.deallocate(c_g); ttnn.deallocate(s_g)
                if self._n_comp < self.max_comp:
                    self._update_paged_one(self.comp_pages, self.comp_table, p_rot, self._n_comp)
                    self._n_comp += 1
                ttnn.deallocate(p_rot)
        if owned_ckv:
            ttnn.deallocate(ckv_rm)
            ttnn.deallocate(cg_rm)

    def prepare_fast_weights(self, store, lid):
        self.fast = v4.load_attention_weights(self, store, lid, fast_dense=True, decode_only=True)
        if self.has_comp:
            from . import bh_tp4_ops as tp4

            for name in ("wkv", "wgate"):
                weight = store.get_layer(lid, f"attn.compressor.{name}.weight")
                setattr(self.fast, "comp_" + name, tp4.replicated_matrix(
                    self.dev, weight, self.fmt, self.chips, force_fl=True,
                ))

    def prepare_joined_weights(self, store):
        """Extra layouts only for enabled switches. Retain them across prompts."""
        from . import bh_tp4_ops as tp4

        def join(first, second):
            weight = torch.cat([store.get_layer(self.lid, f"attn.{k}.weight") for k in (first, second)])
            return tp4.replicated_matrix(self.dev, weight, self.fmt, self.chips, force_fl=True)

        if _fast_decode_path("PROJ") and not hasattr(self.fast, "qa_kv"):
            self.fast.qa_kv = join("wq_a", "wkv")
        if self.has_comp and _fast_decode_path("COMP") and not hasattr(self.fast, "comp_joined"):
            self.fast.comp_joined = join("compressor.wkv", "compressor.wgate")

    def _compress_decode(self, x_dev, group, *, fast=False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        w = self.fast if fast else self
        row_io = fast and self.chips == 4 and os.environ.get("STRATA_I4_COMP_ROWS") == "1"
        if fast and _fast_decode_path("COMP"):
            from ..kernels.bh_compressed import compress_joined

            path_in_use("STRATA_I4_COMP")
            joined = tp4.local_linear(x_dev, w.comp_joined, fid, mc=ttnn.L1_MEMORY_CONFIG)
            compress_joined(self, group, joined, row_io=row_io)
            return
        key = tp4.local_linear(x_dev, w.comp_wkv, fid)
        gate = tp4.local_linear(x_dev, w.comp_wgate, fid)
        if fast:
            pooled = self.decode_tail.update_pool(key, gate, group, self.comp_ape_dev,
                                                  **({"row_io": True} if row_io else {}))
        else:
            pooled = self._pool_stock(key, gate, group)
        normed = ops.rms_norm(pooled, self.comp_norm_w, self.eps); ttnn.deallocate(pooled)
        if fast:
            from ..kernels.bh_compressed import rotate_write
            rotate_write(self, group, normed, self.comp_pages, **({"row_io": True} if row_io else {}))
            return
        cos, sin = rope_rows(self.cos_c_rm, self.sin_c_rm, group.rope)
        rot = _apply_trailing_rope_npu(normed, cos, sin, self.j64)
        ttnn.deallocate(normed); ttnn.deallocate(cos); ttnn.deallocate(sin)
        write_row(self.comp_pages, self.comp_table, self.cache_shard, rot, group.row)
        ttnn.deallocate(rot)

    def _pool_stock(self, key, gate, group):
        import ttnn

        keys, gates = self.decode_tail.update(key, gate, group)
        if self.overlap:
            rate, d = self.comp_rate, self.D
            parts, current = [], []
            for source in (keys, gates):
                rows = ttnn.embedding(group.order, source, layout=ttnn.ROW_MAJOR_LAYOUT)
                rows4 = ttnn.unsqueeze_to_4D(rows)
                a = ttnn.slice(rows4, [0, 0, 0, 0], [1, 1, rate, d])
                b = ttnn.slice(rows4, [0, 0, rate, d], [1, 1, 2 * rate, 2 * d])
                del rows4
                ttnn.deallocate(rows)
                both = ttnn.concat([a, b], dim=2); ttnn.deallocate(a)
                parts.append(ttnn.to_layout(both, ttnn.TILE_LAYOUT)); ttnn.deallocate(both)
                current.append(ttnn.to_layout(b, ttnn.TILE_LAYOUT)); ttnn.deallocate(b)
            k, g = parts
            k_first, g_first = current
            g_with_ape = ttnn.add(g, self.comp_ape_32_dev); ttnn.deallocate(g)
            both = pool_group(k, g_with_ape)
            g_first_ape = ttnn.add(g_first, self.comp_ape_b_dev); ttnn.deallocate(g_first)
            first = pool_group(k_first, g_first_ape)
            pooled = ttnn.where(group.previous, both, first)
            ttnn.deallocate(both); ttnn.deallocate(first)
        else:
            g = ttnn.add(gates, self.comp_ape_dev)
            pooled = pool_group(ttnn.clone(keys), g)
        return pooled

    def _with_compressed_rows(self, window, capacity):
        import ttnn

        cache = ttnn.reshape(self.comp_pages, (1, 1, self.n_comp_pages * TILE, self.D))
        rows = ttnn.slice(cache, [0, 0, 0, 0], [1, 1, capacity, self.D])
        del cache
        out = ttnn.concat([window, rows], dim=2)
        ttnn.deallocate(window); ttnn.deallocate(rows)
        return out

    def _query_norm(self, qb_flat, t_pad, fast):
        import ttnn
        from tensix_runner import ops

        if (fast and (self.chips, self.H_loc, self.D, t_pad) == (4, 16, 512, 1)
                and head_rms("intellect4")):
            from tt_strata.kernels.bh_head_rms import head_rms as fused_norm
            result = fused_norm(qb_flat, self.eps)
            if result is not None:
                ttnn.deallocate(qb_flat)
                return result

        qb_rm = ttnn.to_layout(qb_flat, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qb_flat)
        qb_4 = ttnn.permute(ttnn.reshape(qb_rm, (1, t_pad, self.H_loc, self.D)), (0, 2, 1, 3)); ttnn.deallocate(qb_rm)
        q_t = ttnn.to_layout(qb_4, ttnn.TILE_LAYOUT); ttnn.deallocate(qb_4)
        q_n = ops.rms_norm(q_t, None, self.eps); ttnn.deallocate(q_t)
        return q_n

    def forward(self, x_dev, real_n: int, start_pos: int, *, decode=None, fast=False, reduce=True):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        fid = ops.fidelity_for(self.fmt)
        t_pad = int(x_dev.shape[-2])
        w = self.fast if fast else self
        joined = fast and _fast_decode_path("PROJ")
        if joined:
            from ..kernels.bh_fast_aux import decode_norms

            path_in_use("STRATA_I4_PROJ")
            raw = tp4.local_linear(x_dev, w.qa_kv, fid, mc=ttnn.L1_MEMORY_CONFIG)
            rank = w.w_qa.n
            if tp4._use_frms():
                qa, kv = decode_norms(raw, [(rank, self.q_norm_w), (self.D, self.kv_norm_w)], self.eps)
            else:
                qa_raw = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, 1, rank])
                kv_raw = ttnn.slice(raw, [0, 0, 0, rank], [1, 1, 1, rank + self.D])
                qa = ops.rms_norm(qa_raw, self.q_norm_w, self.eps)
                kv = ops.rms_norm(kv_raw, self.kv_norm_w, self.eps)
                ttnn.deallocate(qa_raw)
                ttnn.deallocate(kv_raw)
            ttnn.deallocate(raw)
            qb_flat = tp4.local_linear(qa, w.w_qb, fid); ttnn.deallocate(qa)
        else:
            qa_raw = tp4.local_linear(x_dev, w.w_qa, fid)
            qa = tp4.fast_rms_norm(qa_raw, self.q_norm_w, self.eps); ttnn.deallocate(qa_raw)
            qb_flat = tp4.local_linear(qa, w.w_qb, fid); ttnn.deallocate(qa)
            kv_raw = tp4.local_linear(x_dev, w.w_kv, fid)
            kv = tp4.fast_rms_norm(kv_raw, self.kv_norm_w, self.eps); ttnn.deallocate(kv_raw)

        q_n = self._query_norm(qb_flat, t_pad, fast)

        if fast:
            group = decode.groups[self.comp_rate] if self.has_comp else None
            if group is not None:
                self._compress_decode(x_dev, group, fast=True)
            return v4.fused_attention(
                self, w, q_n, kv, decode, fid, self.comp_pages if group else None,
                group.mask if group else None, group.capacity if group else 0, reduce=reduce, packed=True,
                **({"single_head_io": True} if self.chips == 4 and os.environ.get("STRATA_I4_ATTN_IO", "1") == "1" else {}),
                split_rate=(self.comp_rate if group else 0) if _fast_decode_path("SINK") else None, pack_output=joined,
            )

        # Fetch cos/sin [1, 1, t_pad, 64] on NPU
        if decode is not None:
            cos_q, sin_q = rope_rows(self.cos_rm, self.sin_rm, decode.pos)
        elif t_pad == 1:
            pos_u = _to_dev_rep(self.dev, torch.tensor([[start_pos]], dtype=torch.int32).to(torch.uint32), self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            cos_q, sin_q = rope_rows(self.cos_rm, self.sin_rm, pos_u)
            ttnn.deallocate(pos_u)
        else:
            cos_q = ttnn.slice(self.cos_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])
            sin_q = ttnn.slice(self.sin_tile, [0, 0, start_pos, 0], [1, 1, start_pos + t_pad, self.R])

        q_rot = _apply_trailing_rope_npu(q_n, cos_q, sin_q, self.j64); ttnn.deallocate(q_n)
        kv_rot = _apply_trailing_rope_npu(kv, cos_q, sin_q, self.j64); ttnn.deallocate(kv)

        if decode is not None:
            write_row(self.kv_pages, self.kv_table, self.cache_shard, kv_rot, decode.kv_row)
            ttnn.deallocate(kv_rot)
            if self.has_comp:
                group = decode.groups[self.comp_rate]
                self._compress_decode(x_dev, group)
            kv_all_tile = read_window(self, decode)
            mask_dev = decode.window_mask
            if self.has_comp:
                kv_all_tile = self._with_compressed_rows(kv_all_tile, group.capacity)
                mask_dev = ttnn.concat([mask_dev, group.mask], dim=3)
        else:
            # The cache holds position p in row p + lead; see window_span.
            first, span, lead = window_span(start_pos, t_pad, self.window)
            if t_pad == 1:
                self._update_paged_one(self.kv_pages, self.kv_table, kv_rot, start_pos + lead)
            else:
                table = pages_from(self, "window", self.n_kv_pages, start_pos + lead, self.dev, self.chips)
                ttnn.experimental.paged_fill_cache(self.kv_pages, kv_rot, table, batch_idx=0)
            ttnn.deallocate(kv_rot)
            self._seen = start_pos + real_n

            if self.has_comp:
                self._compress_update_npu(x_dev, real_n, start_pos)

            # The window and a fixed step of compressed rows, whatever is filled: the mask hides the rest.
            kv_seq_t = ttnn.reshape(self.kv_pages, (1, 1, self.n_kv_pages * TILE, self.D))
            kv_all_tile = ttnn.slice(kv_seq_t, [0, 0, first, 0], [1, 1, first + span, self.D])
            del kv_seq_t
            mask = window_mask(start_pos, real_n, t_pad, self.window)
            if self.has_comp:
                capacity = groups_capacity(start_pos + t_pad, self.comp_rate, self.max_comp)
                kv_all_tile = self._with_compressed_rows(kv_all_tile, capacity)
                mask = torch.cat([mask, groups_mask(start_pos, real_n, t_pad, self.comp_rate, self._n_comp, capacity)], dim=3)
            mask_dev = _to_dev_rep(self.dev, mask.contiguous(), self.chips)

        ao = self._sink_attn_npu(q_rot, kv_all_tile, mask_dev)
        ttnn.deallocate(q_rot); ttnn.deallocate(kv_all_tile)
        if decode is None or self.has_comp:
            ttnn.deallocate(mask_dev)
        out = self._finish_output_npu(ao, cos_q, sin_q, t_pad, real_n)
        ttnn.deallocate(cos_q); ttnn.deallocate(sin_q)
        return out


class BlackholeDeepseekV4MoE:
    """On-NPU routing, EP or TP4_I routed experts, and a TP shared expert."""

    def __init__(self, dev, chips: int, store: Intellect4Store, lid: int, h128, *, expert_sharding: str = "ep", mckp_selector=None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm
        from . import bh_tp4_ops as tp4

        c = store.cfg
        self.dev = dev
        self.chips = chips
        self.lid = lid
        self.H = int(c["hidden_size"])
        self.I = int(c["moe_intermediate_size"])
        self.E = int(c["n_routed_experts"])
        self.k = int(c["num_experts_per_tok"])
        self.tp4i = expert_sharding == "tp4_i"
        self.scale = float(c["routed_scaling_factor"])
        self.limit = float(c.get("swiglu_limit", 10.0))
        self.is_hash = lid < int(c.get("num_hash_layers", 3))
        self.h128 = h128

        self.w_gate = tp4.replicated_matrix(dev, store.get_layer(lid, "ffn.gate.weight"), "bf16", chips)
        if self.is_hash:
            t2e = store.get_layer(lid, "ffn.gate.tid2eid").to(torch.int32)  # [V, 6], values in [0, 255] (bit-exact in bf16!)
            pad_t2e = torch.zeros((t2e.shape[0], 32), dtype=torch.bfloat16)
            pad_t2e[:, : self.k] = t2e.to(torch.bfloat16)
            self.tid2eid_dev = _to_dev_rep(dev, pad_t2e, chips, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            self.bias_dev = None
        else:
            self.tid2eid_dev = None
            b = store.get_layer(lid, "ffn.gate.bias").to(torch.bfloat16).reshape(1, 1, 1, self.E).contiguous()
            self.bias_dev = _to_dev_rep(dev, b, chips)

        m_k = torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16)
        m_k[0, 0, 0, : self.k] = 1.0
        self.mask_k6 = _to_dev_rep(dev, m_k, chips)

        self.shared_mlp = v4.shared_expert(dev, store, lid, chips, self.limit, fast_dense=False)
        prefix = store.expert_prefix(lid)
        if self.tp4i:
            from tt_strata.kernels.strata_moe_tp4i import upload_packed_layer

            shape = mckp_tp4i_shape(c)
            self.P = upload_packed_layer(dev, pack_tp4i(prefix, shape), dn_cpb_override=shape["dn_cpb"])
        else:
            self.P = sm.pack_layer_from_mixed_store(
                dev, prefix, H=self.H, I=self.I, E=self.E, chips=chips,
                act_mode="swiglu", alloc_inv_sxd=False,
            )
        if chips == 4 and (self.H, self.I, self.E, self.k) == (4096, 2048, 256, 6):
            from tt_strata.kernels import mckp_dispatch

            mckp_dispatch.configure(self.P, "intellect4", selector=mckp_selector)

    def _route_npu(self, x_dev, real_n: int, tok_ids_dev):
        """100% on-NPU `sqrtsoftplus` + `tid2eid` / `noaux_tc` top-6 router -> `(ids_rm [1,1,real_n,32] u16, w_rm bf16)`."""
        import ttnn
        from . import bh_tp4_ops as tp4

        logits = tp4.local_linear(x_dev, self.w_gate, "hifi4")  # [1, 1, t_pad, 256]
        sp = ttnn.softplus(logits); ttnn.deallocate(logits)
        scores = ttnn.sqrt(sp); ttnn.deallocate(sp)

        if self.is_hash:
            idx_e = ttnn.embedding(tok_ids_dev, self.tid2eid_dev, layout=ttnn.TILE_LAYOUT)
            t_in = int(idx_e.shape[1])
            idx_bf = ttnn.reshape(idx_e, (1, 1, t_in, 32))
            if t_in > int(scores.shape[2]):
                idx_sl = ttnn.slice(idx_bf, [0, 0, 0, 0], [1, 1, int(scores.shape[2]), 32])
                del idx_bf
                ttnn.deallocate(idx_e)
                idx_bf = idx_sl
            idx32 = ttnn.typecast(idx_bf, ttnn.uint32)
            idx_u16 = ttnn.typecast(idx_bf, ttnn.uint16)
            ttnn.deallocate(idx_bf)
        else:
            biased = ttnn.add(scores, self.bias_dev)
            _, idx_u16 = ttnn.topk(biased, k=32, dim=3, largest=True, sorted=True)
            ttnn.deallocate(biased)
            idx32 = ttnn.typecast(idx_u16, ttnn.uint32)

        w_raw = ttnn.gather(scores, dim=3, index=idx32)
        ttnn.deallocate(scores); ttnn.deallocate(idx32)
        w_m = ttnn.multiply(w_raw, self.mask_k6); ttnn.deallocate(w_raw)
        w_sum = ttnn.sum(w_m, dim=3, keepdim=True)
        w_inv = ttnn.multiply(ttnn.reciprocal(ttnn.add(w_sum, 1e-20)), self.scale)
        ttnn.deallocate(w_sum)
        w_norm = ttnn.multiply(w_m, w_inv); ttnn.deallocate(w_m); ttnn.deallocate(w_inv)

        mc = ttnn.L1_MEMORY_CONFIG if real_n == 1 else ttnn.DRAM_MEMORY_CONFIG
        ids_rm_all = ttnn.to_layout(idx_u16, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(idx_u16)
        w_rm_all = ttnn.to_layout(w_norm, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(w_norm)
        if int(ids_rm_all.shape[2]) > real_n:
            ids_sl = ttnn.slice(ids_rm_all, [0, 0, 0, 0], [1, 1, real_n, 32]); ttnn.deallocate(ids_rm_all)
            w_sl = ttnn.slice(w_rm_all, [0, 0, 0, 0], [1, 1, real_n, 32]); ttnn.deallocate(w_rm_all)
            ids_rm_all, w_rm_all = ids_sl, w_sl
        if real_n == 1:
            if ids_rm_all.memory_config() != mc:
                ids_out = ttnn.to_memory_config(ids_rm_all, mc)
                ttnn.deallocate(ids_rm_all)
            else:
                ids_out = ids_rm_all
            if w_rm_all.memory_config() != mc:
                w_out = ttnn.to_memory_config(w_rm_all, mc)
                ttnn.deallocate(w_rm_all)
            else:
                w_out = w_rm_all
            return ids_out, w_out
        return ids_rm_all, w_rm_all

    def prepare_fast_weights(self, store, lid):
        if not self.is_hash:
            # Preserve the rounding of the bias in the stock top-k path.
            bias = store.get_layer(lid, "ffn.gate.bias").to(torch.bfloat16)
            self.fast_router = v4.router_weights(self.dev, store, lid, self.chips, bias)
        self.fast_shared = v4.shared_expert(self.dev, store, lid, self.chips, self.limit, fast_dense=True)

    def decode(self, x_row, tok_ids_dev, *, fast=False, reduce=True):
        if fast and not self.is_hash:
            ids, weights = v4.learned_route(self, x_row, *self.fast_router)
        else:
            ids, weights = self._route_npu(x_row, 1, tok_ids_dev)
        pack = None
        if fast and _fast_decode_path("EXPERT"):
            pack = self.fast_pack
            if "fast_mckp_selector" in pack:
                path_in_use("STRATA_I4_EXPERT")
        return v4.experts(
            self, x_row, ids, weights, self.fast_shared if fast else self.shared_mlp,
            reduce=reduce, packed=fast, spread=fast, gu_exp_cpb=self.k if self.tp4i else 10, retile=fast,
            **({"expert_pair": True} if fast and not self.tp4i and self.chips == 4
               and os.environ.get("STRATA_I4_EXPERT_PAIR") == "1" else {}),
            expert_pack=pack,
        )

    def prefill(self, x_tile, real_n: int, tok_ids_dev):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.kernels import strata_moe_prefill as smp

        t_pad = int(x_tile.shape[-2])
        ids_rm, w_rm = self._route_npu(x_tile, t_pad, tok_ids_dev)
        yr_loc = smp.moe_prefill_mckp_ep(
            x_tile, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.h128,
            gu_exp_cpb=8 if self.tp4i else 3, swiglu_limit=self.limit, act_mode="swiglu", reduce=False,
        )
        ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
        ys_loc = self.shared_mlp.forward_partial(x_tile, rows=t_pad)
        y_loc = ttnn.add(yr_loc, ys_loc); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
        y = sm.reduce_sum_mesh(y_loc, self.chips) if self.chips > 1 else y_loc
        return ops.rows(y, t_pad)


def validate_expert_sharding(store: Intellect4Store, chips: int, sharding: str, n_layers: int) -> None:
    if sharding == "ep":
        return
    if sharding != "tp4_i":
        raise ValueError(f"Unknown --expert-sharding {sharding!r}. Use ep or tp4_i.")
    if chips != 4:
        raise ValueError("--expert-sharding tp4_i requires --chips 4")
    shape = mckp_tp4i_shape(store.cfg)
    for lid in range(n_layers):
        tp4i_source(store.expert_prefix(lid), shape)


class Intellect4StrataHost:
    TRACE_NAME = "intellect4_strata"

    @checks_uploads
    def __init__(
        self, store: Intellect4Store, dev, *, chips: int = 4, max_seq: int = 4096, attn_fmt: str = "bfp8",
        max_layers: int | None = None, use_trace: bool = False, expert_sharding: str | None = None,
    ):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from .bh_kda_mla import BlackholeSinkhornMHC
        from . import bh_tp4_ops as tp4

        self.store = store
        self.dev = dev
        self.chips = chips
        self.max_seq = max_seq
        self.cfg = store.cfg
        self.use_trace = use_trace
        self.H = int(self.cfg["hidden_size"])
        self.hc_mult = int(self.cfg["hc_mult"])
        self.hc_eps = float(self.cfg["hc_eps"])
        self.eps = float(self.cfg["rms_norm_eps"])
        self.vocab = int(self.cfg["vocab_size"])
        self.n_layers = min(int(self.cfg["num_hidden_layers"]), max_layers) if max_layers else int(self.cfg["num_hidden_layers"])
        self.expert_sharding = resolve_expert_sharding(expert_sharding)
        validate_expert_sharding(store, chips, self.expert_sharding, self.n_layers)
        from tt_strata.kernels import mckp_dispatch

        mckp_selector = mckp_dispatch.ModeSelector("intellect4", self.expert_sharding, chips)

        t0 = time.perf_counter()
        self.embed_w = ttnn.as_tensor(
            store.get_global("embed.weight").to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, **tp4.rep_kw(dev, chips),
        )
        self.final_norm_w = ops.norm_weight(dev, store.get_global("norm.weight"), offset=0.0)
        hw = store.get_global("head.weight").to(torch.bfloat16)
        v_pad = max(((self.vocab + chips * TILE - 1) // (chips * TILE)) * (chips * TILE), chips * 32768)
        if hw.shape[0] < v_pad:
            pad_w = torch.zeros((v_pad - hw.shape[0], hw.shape[1]), dtype=hw.dtype)
            hw = torch.cat([hw, pad_w], dim=0).contiguous()
        self.lm_head = tp4.sharded_col_lm_head(dev, hw, "bfp8", chips)
        self.v_loc = v_pad // chips

        # 100% on-NPU HyperHead collapse parameters
        hh_fn = torch.zeros((TILE, self.hc_mult * self.H), dtype=torch.bfloat16)
        hh_fn[: self.hc_mult] = store.get_global("hc_head_fn").to(torch.bfloat16)
        self.hc_head_fn_t = _to_dev_rep(dev, hh_fn.T.reshape(1, 1, self.hc_mult * self.H, TILE).contiguous(), chips)
        hh_b = torch.zeros((1, 1, 1, TILE), dtype=torch.bfloat16)
        hh_b[0, 0, 0, : self.hc_mult] = store.get_global("hc_head_base").to(torch.bfloat16)
        self.hc_head_base_dev = _to_dev_rep(dev, hh_b, chips)
        self.hc_head_scale = float(store.get_global("hc_head_scale").float().item())
        hh_mask = torch.zeros((1, 1, 1, TILE), dtype=torch.bfloat16)
        hh_mask[0, 0, 0, : self.hc_mult] = 1.0
        self.hc_head_mask = _to_dev_rep(dev, hh_mask, chips)

        start, _, rows = prompt_pieces(max_seq, max_seq, trim_to_limit=False)[-1]
        rope_dev = _build_dsv4_rope_dev(dev, chips, self.cfg, start + rows)
        j64 = _make_j64_dev(dev, chips, int(self.cfg["qk_rope_head_dim"]))
        self.h128 = sm.fwht128_matrix(dev)

        # Keep prefill and the baseline on the original weights. A single loaded
        # mesh can change modes between prompts without duplicating the experts.
        self.fast_available = use_trace and chips == 4 and _fast_decode_enabled()
        self.fast_decode = self.fast_available
        self.layers = []
        for l in range(self.n_layers):
            self.layers.append({
                "attn_hc": BlackholeSinkhornMHC(
                    dev, chips,
                    store.get_layer(l, "hc_attn_fn"),
                    store.get_layer(l, "hc_attn_base"),
                    store.get_layer(l, "hc_attn_scale"),
                    hc_mult=self.hc_mult, iters=int(self.cfg["hc_sinkhorn_iters"]),
                    hc_eps=self.hc_eps, rms_eps=self.eps,
                ),
                "ffn_hc": BlackholeSinkhornMHC(
                    dev, chips,
                    store.get_layer(l, "hc_ffn_fn"),
                    store.get_layer(l, "hc_ffn_base"),
                    store.get_layer(l, "hc_ffn_scale"),
                    hc_mult=self.hc_mult, iters=int(self.cfg["hc_sinkhorn_iters"]),
                    hc_eps=self.hc_eps, rms_eps=self.eps,
                ),
                "attn_norm": ops.norm_weight(dev, store.get_layer(l, "attn_norm.weight"), offset=0.0),
                "ffn_norm": ops.norm_weight(dev, store.get_layer(l, "ffn_norm.weight"), offset=0.0),
                "attn": BlackholeDeepseekV4Attention(
                    dev, chips, store, l, max_seq=max_seq, rope_dev=rope_dev, j64=j64,
                    attn_fmt=attn_fmt, trace_decode=use_trace,
                ),
                "moe": BlackholeDeepseekV4MoE(
                    dev, chips, store, l, self.h128,
                    expert_sharding=self.expert_sharding, mckp_selector=mckp_selector,
                ),
            })
            if self.fast_available:
                lay = self.layers[-1]
                for name in ("attn", "ffn"):
                    hc = copy(lay[name + "_hc"])
                    if hc.fn_t is None or hc.fn_t.dtype != ttnn.bfloat16 or (self.hc_mult, self.H) != (4, 4096):
                        raise ValueError("STRATA_I4_FAST needs the standard BF16 4x4096 stream weights")
                    hc.use_fast_aux = True
                    hc.use_fpu = False
                    lay[name + "_fast_hc"] = hc
                lay["attn"].prepare_fast_weights(store, l)
                lay["moe"].prepare_fast_weights(store, l)
            if (l + 1) % 8 == 0 or l == self.n_layers - 1:
                print(f"[intellect4_strata] Loaded L{l+1:02d}/{self.n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

        rates = {lay["attn"].comp_rate: lay["attn"].max_comp for lay in self.layers if lay["attn"].has_comp}
        overlap = next((lay["attn"].comp_rate for lay in self.layers if lay["attn"].has_comp and lay["attn"].overlap), 0)
        self._decode_trace = CompressedDecode(
            self, window=int(self.cfg["sliding_window"]), width=int(self.cfg["head_dim"]), rates=rates, overlap=overlap,
        )
        self._prepare_decode_paths()  # Include enabled layouts in the weight upload checks.

    def _prepare_decode_paths(self):
        # Warm-up can run an eager step before the first prefill. Later prompts
        # can switch paths after begin_prompt releases the preceding traces.
        if not self.fast_decode:
            return
        if _fast_decode_path("PROJ") or _fast_decode_path("COMP"):
            for layer in self.layers:
                layer["attn"].prepare_joined_weights(self.store)
        if _fast_decode_path("EXPERT") and not hasattr(self, "_decode_selector"):
            from ..kernels import mckp_dispatch

            selector = mckp_dispatch.ModeSelector("intellect4", self.expert_sharding, self.chips, enabled=True)
            for layer in self.layers:
                # Share the image. Keep prefill's selector and fallback history separate.
                moe = layer["moe"]
                moe.fast_pack = dict(moe.P)
                if ((moe.P["H"], moe.P["I"], moe.P.get("gt", 2)) == (4096, 2048, 2)
                        and os.environ.get("STRATA_GU_ROW_SPLIT", "0").strip() != "1"  # the pair readers take whole rows
                        and os.environ.get("STRATA_I4_EXPERT_PAIR") == "1"):  # slower on the chips, so opt-in
                    moe.fast_pack["i4_expert_pair"] = True
                mckp_dispatch.configure(moe.fast_pack, "intellect4", selector=selector)
            self._decode_selector = selector

    def _prepare_decode(self):
        self._prepare_decode_paths()
        for lay in self.layers:
            attn = lay["attn"]
            prepare_tables(attn, attn.comp_rate if attn.has_comp else 0)
            if attn.has_comp:
                attn.decode_tail = CompressedTail(attn, attn.comp_rate, attn.D * (1 + attn.overlap), overlap=attn.overlap)

    def _release_decode(self):
        for lay in self.layers:
            attn = lay["attn"]
            if attn.decode_tail is not None:
                attn.decode_tail.release()
                attn.decode_tail = None

    def _write_decode_token(self, inputs, tok, pos):
        ids = torch.zeros(1, TILE, dtype=torch.uint32)
        ids[0, 0] = tok
        inputs.ids = inputs.put("token", ids)

    def reset_states(self) -> None:
        for lay in self.layers:
            lay["attn"].reset()

    def _ids_and_embed(self, ids: list[int], *, pad_to_tile: bool = True, rows: int = TILE):
        import ttnn

        real_n = len(ids)
        raw_ids = list(ids)
        t_pad = ((max(rows, real_n) + TILE - 1) // TILE) * TILE
        if t_pad > real_n:
            raw_ids.extend([0] * (t_pad - real_n))
        t_ids = _to_dev_rep(
            self.dev, torch.tensor([raw_ids], dtype=torch.int32).to(torch.uint32),
            self.chips, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        e = ttnn.embedding(t_ids, self.embed_w, layout=ttnn.TILE_LAYOUT)
        if pad_to_tile:
            return t_ids, ttnn.reshape(e, (1, 1, t_pad, self.H))
        return t_ids, ttnn.reshape(e, (1, 1, real_n, self.H), (1, 1, t_pad, self.H))

    def _hyper_head(self, hyper_4xh):
        """HyperHead collapse and final RMSNorm."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        h_rm = ttnn.to_layout(hyper_4xh, ttnn.ROW_MAJOR_LAYOUT)
        if int(h_rm.shape[2]) > self.hc_mult:
            h_4 = ttnn.slice(h_rm, [0, 0, 0, 0], [1, 1, self.hc_mult, self.H])
            ttnn.deallocate(h_rm)
        else:
            h_4 = h_rm
        h_32_rm = ttnn.pad(h_4, [(0, 0), (0, 0), (0, TILE - self.hc_mult), (0, 0)], 0.0)
        h_32_t = ttnn.to_layout(h_32_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(h_32_rm)
        flat_rm = ttnn.reshape(h_4, (1, 1, 1, self.hc_mult * self.H))
        flat_t = ttnn.to_layout(flat_rm, ttnn.TILE_LAYOUT)
        del flat_rm
        ttnn.deallocate(h_4)
        flat_n = ops.rms_norm(flat_t, None, self.eps); ttnn.deallocate(flat_t)
        mix = ttnn.matmul(flat_n, self.hc_head_fn_t); ttnn.deallocate(flat_n)  # [1, 1, 1, 32]
        scaled = ttnn.add(ttnn.multiply(mix, self.hc_head_scale), self.hc_head_base_dev); ttnn.deallocate(mix)
        pre_all = ttnn.add(ttnn.sigmoid(scaled), self.hc_eps); ttnn.deallocate(scaled)
        pre_m = ttnn.multiply(pre_all, self.hc_head_mask); ttnn.deallocate(pre_all)  # [1, 1, 1, 32]
        h_last = ttnn.matmul(pre_m, h_32_t); ttnn.deallocate(pre_m); ttnn.deallocate(h_32_t)  # [1, 1, 1, H]

        hn = tp4.fast_rms_norm(h_last, self.final_norm_w, self.eps); ttnn.deallocate(h_last)
        return hn

    def _hyper_head_and_lm_npu(self, hyper):
        output = head_output(self, self._hyper_head(hyper))
        try:
            return read_head(self, *output)
        finally:
            free_head(output)

    def warm_up_steps(self, *, record=True):
        if self._decode_trace.inputs:
            yield "releasing the previous decode traces", self._decode_trace.release
        rates = {lay["attn"].comp_rate for lay in self.layers if lay["attn"].has_comp}
        steps = {start for rate in rates for start in groups_starts(rate, self.max_seq)}
        steps = warm_up_steps(
            reset=self.reset_states, prefill=self.prefill, decode=self._decode_eager, limit=self.max_seq,
            starts=sorted(steps | {prompt_lengths()[-1]}), vocab=self.vocab,
        )
        yield from self._decode_trace.warm_eager(steps)
        if self.use_trace and not self._decode_trace._trace_failed:
            yield "preparing the decode traces", lambda: self._decode_trace.warm(
                prefill=self.prefill, reset=self.reset_states, eager=self._decode_trace.run if self.fast_decode else self._decode_eager, record=record,
            )

    def _prefill_piece(self, ids: list[int], start: int, t_pad: int) -> tuple:
        """Run one piece of a prompt through the layers. The caches carry over to the next piece."""
        import ttnn
        from . import bh_tp4_ops as tp4

        real_n = len(ids)
        t_ids, e = self._ids_and_embed(ids, pad_to_tile=True, rows=t_pad)
        streams = tuple(ttnn.clone(e) if s > 0 else e for s in range(self.hc_mult))
        for lay in self.layers:
            mhc_a, col_a = lay["attn_hc"].collapse_batch(streams)
            xn = tp4.fast_rms_norm(col_a, lay["attn_norm"], self.eps); ttnn.deallocate(col_a)
            ao = lay["attn"].forward(xn, real_n, start); ttnn.deallocate(xn)
            streams = lay["attn_hc"].inject_batch(streams, ao, mhc_a)

            mhc_f, col_f = lay["ffn_hc"].collapse_batch(streams)
            xm = tp4.fast_rms_norm(col_f, lay["ffn_norm"], self.eps); ttnn.deallocate(col_f)
            mo = lay["moe"].prefill(xm, real_n, t_ids); ttnn.deallocate(xm)
            streams = lay["ffn_hc"].inject_batch(streams, mo, mhc_f)
        ttnn.deallocate(t_ids)
        return streams

    def prefill(self, ids: list[int]) -> int:
        import ttnn

        self._decode_trace.begin_prompt()
        self.fast_decode = self.fast_available and _fast_decode_enabled()
        self._prepare_decode_paths()
        self.reset_states()
        *earlier, (start, real_n, t_pad) = prompt_pieces(len(ids), self.max_seq, trim_to_limit=False)
        for first, count, rows in earlier:
            for s in self._prefill_piece(ids[first:first + count], first, rows):
                ttnn.deallocate(s)
        streams = self._prefill_piece(ids[start:], start, t_pad)

        last_rows = [one_row(s, real_n - 1, layout=ttnn.ROW_MAJOR_LAYOUT) for s in streams]
        st4_rm = ttnn.concat(last_rows, dim=2)
        for r_rm in last_rows:
            ttnn.deallocate(r_rm)
        st4 = ttnn.to_layout(st4_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(st4_rm)
        tok = self._hyper_head_and_lm_npu(st4)
        ttnn.deallocate(st4)
        for lay in self.layers:
            attn = lay["attn"]
            if attn.decode_tail is not None:
                attn.decode_tail.seed(attn._tail_kv_rows, attn._tail_g_rows, len(ids))
        return tok

    def _decode_layers(self, t_ids, e, pos_int, *, decode=None):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        e_rm = ttnn.to_layout(e, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(e)
        if int(e_rm.shape[2]) > 1:
            e1_rm = ttnn.slice(e_rm, [0, 0, 0, 0], [1, 1, 1, self.H]); ttnn.deallocate(e_rm)
        else:
            e1_rm = e_rm
        st4_rm = ttnn.concat([e1_rm] * self.hc_mult, dim=2); ttnn.deallocate(e1_rm)
        hyper = ttnn.to_layout(st4_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(st4_rm)

        for lay in self.layers:
            if decode is not None and self.fast_decode:
                hyper = self._fast_layer(lay, hyper, t_ids, decode)
                continue
            post_a, comb_a, col_a = lay["attn_hc"].collapse(hyper)
            xn = tp4.fast_rms_norm(col_a, lay["attn_norm"], self.eps); ttnn.deallocate(col_a)
            ao = lay["attn"].forward(ops.rows(xn, 1), 1, pos_int, decode=decode); ttnn.deallocate(xn)
            hyper = lay["attn_hc"].inject(hyper, ao, post_a, comb_a)

            post_f, comb_f, col_f = lay["ffn_hc"].collapse(hyper)
            xm = tp4.fast_rms_norm(col_f, lay["ffn_norm"], self.eps); ttnn.deallocate(col_f)
            mo = lay["moe"].decode(xm, t_ids); ttnn.deallocate(xm)
            hyper = lay["ffn_hc"].inject(hyper, mo, post_f, comb_f)
        hn = self._hyper_head(hyper)
        ttnn.deallocate(hyper)
        return hn

    def _fast_layer(self, lay, hyper, t_ids, decode):
        import ttnn
        from ..kernels.mckp_dispatch import RetryMckpTrace

        # INTELLECT-4 uses this branch's stream projection before each norm.
        # Each branch returns a local partial for the fused reduce + injection.
        fold = os.environ.get("STRATA_CCL_MODE", "ag_r4").lower() == "ag_r4"
        for name in ("attn", "ffn"):
            hc = lay[name + "_fast_hc"]
            post, comb, x = hc.prepare_decode(
                hyper, lay[name + "_norm"], self.eps, fuse=True, bf16_fn=True,
                stream_split_default=self.chips == 4,
            )
            try:
                if name == "attn":
                    y = lay["attn"].forward(x, 1, 0, decode=decode, fast=True, reduce=not fold)
                else:
                    y = lay["moe"].decode(x, t_ids, fast=True, reduce=not fold)
            except RetryMckpTrace:
                # No injection will consume this branch's inputs.
                for tensor in (hyper, post, comb):
                    ttnn.deallocate(tensor)
                raise
            finally:
                ttnn.deallocate(x)
            if fold:
                hyper = hc.gather_inject_reduce4(
                    hyper, y, post, comb, pack_row=True, already_packed=name == "attn" and _fast_decode_path("PROJ"),
                )
            else:
                hyper = hc.inject(hyper, y, post, comb)
        return hyper

    def _decode_eager(self, tok_id, pos_int):
        import ttnn

        ids, e = self._ids_and_embed([tok_id], pad_to_tile=False)
        hn = self._decode_layers(ids, e, pos_int)
        ttnn.deallocate(ids)
        output = head_output(self, hn)
        try:
            return read_head(self, *output)
        finally:
            free_head(output)

    def _decode_body(self, inputs):
        import ttnn

        if self.fast_decode:
            from ..kernels.bh_compressed import position_inputs

            path_in_use("STRATA_I4_FAST")
            position_inputs(inputs)
        e = ttnn.embedding(inputs.ids, self.embed_w, layout=ttnn.TILE_LAYOUT)
        e = ttnn.reshape(e, (1, 1, 1, self.H), (1, 1, TILE, self.H))
        return head_output(self, self._decode_layers(inputs.ids, e, 0, decode=inputs))

    def decode_step(self, tok_id: int, pos_int: int) -> int:
        return self._decode_trace.step(tok_id, pos_int, self._decode_eager)

    def generate(self, prompt_ids: list[int], max_new_tokens: int = 128, eos_ids: set[int] | None = None) -> tuple[list[int], dict]:
        max_new_tokens = completion_budget(len(prompt_ids), self.max_seq, max_new_tokens)
        eos = eos_ids or set()
        t0 = time.perf_counter()
        nxt = self.prefill(prompt_ids)
        t_pp = time.perf_counter() - t0
        gen = [nxt]
        pos = len(prompt_ids)
        before = self._decode_trace._trace_replays
        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if nxt in eos or pos >= self.max_seq or server_stop.requested():
                break
            nxt = self.decode_step(nxt, pos)
            gen.append(nxt)
            pos += 1
        t_dec = time.perf_counter() - t_dec0
        return gen, {
            "prompt_tokens": len(prompt_ids),
            "gen_tokens": len(gen),
            "ttft_s": round(t_pp, 3),
            "pp_tok_s": round(len(prompt_ids) / max(t_pp, 1e-6), 2),
            "tg_tok_s": round(max(len(gen) - 1, 0) / max(t_dec, 1e-6), 2),
            "dec_s": round(t_dec, 3),
            **self._decode_trace.stats(before),
        }


def run_server(host: Intellect4StrataHost, chat: Intellect4Format, eos: set[int], args) -> None:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": args.model_id})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": args.model_id, "object": "model"}]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found"})
            try:
                req = read_request(self.rfile, self.headers.get("Content-Length"))
                msgs = request_messages(req, default_prompt="")
                max_tok = request_max_tokens(req, args.max_new_tokens)
                tools = req.get("tools")
                ids = chat.render(msgs, tools=tools, depth=request_depth(req))
                max_tok = completion_budget(len(ids), host.max_seq, max_tok)
            except REQUEST_ERRORS as exc:
                return self._json(400, {"error": str(exc)})
            with self.server.trace_request(lock, DecodeTraceError, release=host._decode_trace.forget) as ready:
                if ready:
                    gids, st = host.generate(ids, max_new_tokens=max_tok, eos_ids=eos)
            if not ready:
                return self._json(503, {"error": "decoder unavailable"})
            message, finish = chat.parse(gids, stop_ids=eos, tools=tools)
            now = int(time.time())
            return self._json(200, {
                "id": f"chatcmpl-{now}",
                "object": "chat.completion",
                "created": now,
                "model": req.get("model") or args.model_id,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": st["prompt_tokens"],
                    "completion_tokens": st["gen_tokens"],
                    "total_tokens": st["prompt_tokens"] + st["gen_tokens"],
                },
                "x_tt_stats": st,
            })

    srv = server_stop.TraceHTTPServer((args.host, args.port), Handler)
    print(f"[intellect4-strata] Listening on http://{args.host}:{args.port} ({args.model_id})", flush=True)
    server_stop.serve(srv, lock)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--dense-dir", type=Path, default=None)
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--expert-sharding", choices=("ep", "tp4_i"),
                    help="Routed expert layout (default: STRATA_MOE_SHARDING or ep)")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--mode", choices=("bench", "generate", "serve"), default="bench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model-id", default="PrimeIntellect/INTELLECT-4")
    ap.add_argument("--prompt", default="Say hello in one sentence.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.expert_sharding = resolve_expert_sharding(args.expert_sharding)
    if args.expert_sharding not in ("ep", "tp4_i"):
        ap.error(f"Unknown --expert-sharding {args.expert_sharding!r}. Use ep or tp4_i.")
    if args.expert_sharding == "tp4_i" and args.chips != 4:
        ap.error("--expert-sharding tp4_i requires --chips 4")

    os.environ.setdefault("STRATA_FAST_LINEAR", "1")
    os.environ.setdefault("STRATA_FAST_RMSNORM", "1")
    os.environ.setdefault("STRATA_FAST_HEAD", "1")
    os.environ.setdefault("STRATA_CCL_MODE", "ag_r4")
    os.environ.setdefault("STRATA_CCL_L1", "1")

    from transformers import AutoTokenizer
    from . import bh_tp4_ops as tp4
    from .ling32_runner import PowerSampler, dram_usage_summary

    store = Intellect4Store(args.store, dense_dir=args.dense_dir)
    if args.expert_sharding == "tp4_i":
        n_layers = int(store.cfg["num_hidden_layers"])
        try:
            validate_expert_sharding(store, args.chips, args.expert_sharding, min(n_layers, args.max_layers or n_layers))
        except ValueError as exc:
            ap.error(str(exc))
    chat = Intellect4Format(AutoTokenizer.from_pretrained(str(args.store)))
    try:
        eos = chat.stop_ids(args.store)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    server_stop.exit_on_sigterm()

    def load(dev, trace):
        return Intellect4StrataHost(
            store, dev, chips=args.chips, max_seq=args.max_seq, max_layers=args.max_layers, use_trace=trace,
            expert_sharding=args.expert_sharding,
        )

    def open_device(region):
        return tp4.open_mesh(chips=args.chips, trace_region_size=region)

    with warmed_model(
        load, open_device, chips=args.chips, trace_region=192 << 20, requested=not args.no_trace, warm=args.mode == "serve",
    ) as host:
        if args.mode == "generate":
            ids = chat.render([{"role": "user", "content": args.prompt}])
            gids, st = host.generate(ids, max_new_tokens=args.max_new_tokens, eos_ids=eos)
            message, _ = chat.parse(gids, stop_ids=eos)
            print("=== OUTPUT ===\n" + message["content"])
            print("=== STATS ===\n" + json.dumps(st, indent=2))
        elif args.mode == "serve":
            run_server(host, chat, eos, args)
        else:
            pp_ids = ([1] + list(range(100, 611)))[:512]
            t_w0 = time.perf_counter()
            _ = host.generate([1, 2, 3, 4], max_new_tokens=4, eos_ids=set())
            print(f"[intellect4_strata] Warmup 4-tok done ({time.perf_counter()-t_w0:.1f}s)", flush=True)
            t_w1 = time.perf_counter()
            _ = host.generate(pp_ids, max_new_tokens=2, eos_ids=set())
            print(f"[intellect4_strata] Warmup pp512 done ({time.perf_counter()-t_w1:.1f}s)", flush=True)
            pwr = PowerSampler(4.0)
            pwr.start()
            t0 = time.perf_counter()
            bench_ids, st_bench = host.generate(pp_ids, max_new_tokens=128, eos_ids=set())
            t1 = time.perf_counter()
            p_res = pwr.stop_and_summarize(t0, t1, st_bench["gen_tokens"])
            print(f"[intellect4_strata] Bench pp512+tg128 done: {st_bench} | {p_res}", flush=True)

            checks = []
            passed = 0
            for name, q, needles in ANS7:
                ids = chat.render([{"role": "user", "content": q}])
                gids, _ = host.generate(ids, max_new_tokens=64, eos_ids=eos)
                message, _ = chat.parse(gids, stop_ids=eos)
                txt = message["content"]
                ok = any(n in txt.lower() for n in needles)
                passed += int(ok)
                checks.append({"name": name, "pass": ok, "reply": txt[:160]})
                print(f"[intellect4_strata] ans7 {name}: {'PASS' if ok else 'FAIL'} -> {txt[:80]!r}", flush=True)
            out = {
                "model": "PrimeIntellect/INTELLECT-4",
                "revision": "05bf9276cb6d",
                "codec": "MCKP_2.95",
                "expert_sharding": args.expert_sharding,
                "chips": args.chips,
                "bench_pp512_tg128": st_bench,
                "bench_token_ids": bench_ids,
                "power": p_res,
                "dram": dram_usage_summary(host.dev),
                "ans7": f"{passed}/{len(ANS7)}",
                "checks": checks,
            }
            print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
