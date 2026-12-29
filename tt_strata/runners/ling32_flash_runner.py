#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 72-Layer 4-Chip Blackhole Strata Runner for inclusionAI/Ling-3.2-flash
(`bailing_moe_v3_vl` / `bailing_hybrid`, 72L = 4 dense + 68 MoE, H=4096, I_dense=10240,
I_moe=1280, E=512 top-8, 63 KDA + 9 Absorbed MLA with q_lora=1536 & head-wise sigmoid gate).

100% on-NPU compute across 4-chip QuietBox 2 Blackhole (`MeshShape(1, 4)` TP4+EP4):
  - TP4 column-sharded `word_embeddings` (Q8_G32 when available)
  - 63x KDA (`STRATA_KDA_FUSE_ALL=1`, `STRATA_KDA_FMT=bfp4`, `1.661 GiB/chip`)
  - 9x Absorbed MLA (`q_lora=1536`, `kv_lora=512`, `qk_nope=128`, `qk_rope=64`, `v=128`,
    interleaved RoPE folded at load time, head-wise sigmoid `g_proj`)
  - 4x dense SwiGLU + 68x EP4 mixed `CODEC_S2K` / `CODEC_S15_5TRIT` (`G=128`) Strata MoE
    (`swiglu_limit=10.0` on L64..L71) + Megatron shared SwiGLU, final RMSNorm, TP4 `lm_head`, argmax.
"""
from __future__ import annotations

import argparse
from functools import cached_property
import glob
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import statistics
import threading
import time

import torch

from tt_strata.kernels.upload_check import checks_uploads
from ..kernels import ccl
from ..kernels.host_memory import WeightsFile
from ..kernels.q8_embedding import PackedEmbedding, packed_embedding_pair, read_embedding, unpack_embedding, unpack_q8_g32
from . import kept_trace, paths as _paths, server_stop, server_warmup
from .chat_requests import (
    REQUEST_ERRORS, completion_budget, read_request, request_effort, request_max_tokens,
    request_messages, request_thinking, template_ids, template_options, validate_tools,
)
from .compressed_decode import DecodeTraceError
from .openai_chat import NativeChatReply
from .prompt_pieces import configured_prompt_piece, later_piece_mask, one_row, prompt_pieces, warm_up_steps
from .trace_stats import out_of_dram, trace_stats

_paths.ensure_kernels_on_path()

from .bh_kda_mla import (
    BlackholeAbsorbedMLA,
    BlackholeKDA,
    BlackholeSigmoidGroupRouter,
    BlackholeSwiGLUClamped,
    TILE,
    _concat_chunked,
    _make_causal_mask_tile,
    _rep_kw,
)

TRACE_REGION_SIZE = 24 << 20  # per chip; the recorded step takes 15 MiB
PIECES = (32, 128, 512)
BF16_PIECES = (32, 128, 256)  # the wider table leaves too little for the experts' buffers of 512 rows


def _check_prompt_piece() -> int:
    piece = configured_prompt_piece()
    if piece > PIECES[-1]:
        raise ValueError(
            f"Ling-3.2-flash stays at {PIECES[-1]}-token prompt pieces (STRATA_PROMPT_PIECE={piece}): "
            "free DRAM after 72 layers is tight (~144 MiB Q8-embedding savings was required for 512 over 256), "
            "and Absorbed MLA prefill materializes three [1, 8, T, max_seq] score tensors "
            "(227 MiB peak at 1,024; 449 MiB at 2,048). Set STRATA_PROMPT_PIECE=512."
        )
    return piece


def chip_sensors() -> dict[int, str]:
    out = {}
    for d in glob.glob("/sys/class/tenstorrent/tenstorrent!*"):
        try:
            n = int(d.rsplit("!", 1)[1])
            pci = os.path.realpath(d + "/device")
            for h in glob.glob("/sys/class/hwmon/hwmon*"):
                if os.path.realpath(h + "/device") == pci and os.path.exists(h + "/power1_input"):
                    out[n] = h + "/power1_input"
        except Exception:
            pass
    return out


class PowerSampler(threading.Thread):
    def __init__(self, hz: float = 4.0):
        super().__init__(daemon=True)
        self.hz = hz
        self.sensors = chip_sensors()
        self.samples: list[tuple[float, dict[int, float]]] = []
        self._stop_ev = threading.Event()

    def run(self):
        while not self._stop_ev.is_set():
            t = time.perf_counter()
            row = {}
            for n, p in self.sensors.items():
                try:
                    row[n] = int(Path(p).read_text().strip()) / 1e6
                except Exception:
                    pass
            if row:
                self.samples.append((t, row))
            self._stop_ev.wait(1.0 / self.hz)

    def stop_and_summarize(self, t0: float, t1: float, tokens: int) -> dict:
        self._stop_ev.set()
        self.join(timeout=2.0)
        win = [r for ts, r in self.samples if t0 <= ts <= t1] or ([self.samples[-1][1]] if self.samples else [])
        per_chip = {
            c: round(sum(r[c] for r in win if c in r) / max(len([r[c] for r in win if c in r]), 1), 2)
            for c in sorted(self.sensors)
        }
        total_w = round(sum(per_chip.values()), 2)
        return {
            "samples": len(win),
            "per_chip_w": per_chip,
            "total_w": total_w,
            "energy_j_per_tok": round((total_w * max(t1 - t0, 1e-6)) / max(tokens, 1), 3),
        }


def dram_usage_summary(dev) -> dict:
    import ttnn
    try:
        view = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        banks = int(dev.dram_grid_size().x * dev.dram_grid_size().y)
        return {
            "banks": banks,
            "allocated_gib": round((view.total_bytes_allocated_per_bank * banks) / (1024**3), 3),
            "free_gib": round((view.total_bytes_free_per_bank * banks) / (1024**3), 3),
        }
    except Exception as e:
        return {"error": str(e)}


class Ling32FlashStore:
    """Reader for `dense_q8/` (`*.q8` + `*.q8_s` G=32 or exact BF16/F32) + `experts/layer_XX.mckp.bh_ep4.*`."""

    def __init__(self, store_dir: str | Path):
        self.root = Path(store_dir)
        cfg_raw = json.loads((self.root / "config.json").read_text())
        self.cfg = cfg_raw.get("text_config", cfg_raw)
        self._handles: dict[str, tuple[object, set[str]]] = {}

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            h = WeightsFile(sp)
            self._handles[sp] = (h, set(h.keys()))
        return self._handles[sp]

    def get(self, key: str) -> torch.Tensor:
        if key == "model.word_embeddings.weight":
            return unpack_embedding(self._embedding_data)
        if ".layers." in key:
            lay = int(key.split(".layers.", 1)[1].split(".", 1)[0])
            h, keys = self._open(self.root / f"dense_q8/layer_{lay:02d}.safetensors")
        else:
            h, keys = self._open(self.root / "dense_q8/global.safetensors")
        qkey = key + ".q8"
        if qkey in keys:
            q = h.get_tensor(qkey)
            sc = h.get_tensor(key + ".q8_s")
            return unpack_q8_g32(q, sc)
        return h.get_tensor(key)

    @cached_property
    def _embedding_data(self):
        h, keys = self._open(self.root / "dense_q8/global.safetensors")
        return read_embedding(
            h, keys, "model.word_embeddings.weight", (int(self.cfg["vocab_size"]), int(self.cfg["hidden_size"])),
        )

    @cached_property
    def packed_embedding(self):
        return packed_embedding_pair(self._embedding_data)

    def expert_prefix(self, layer: int) -> Path:
        return self.root / f"experts/layer_{layer:02d}.mckp"


class Ling32FlashStrataMoELayer:
    def __init__(self, host, layer_id: int):
        from tt_strata.kernels import strata_moe as sm

        st, dev, c = host.store, host.device, host.cfg
        self.host = host
        self.dim = int(c["hidden_size"])
        self.k = int(c["num_experts_per_tok"])
        self.chips = host.chips
        exp_limits = c.get("expert_swiglu_limit_list") or []
        sh_limits = c.get("share_expert_swiglu_limit_list") or []
        self.exp_limit = float(exp_limits[layer_id]) if layer_id < len(exp_limits) and exp_limits[layer_id] else 0.0
        sh_limit = float(sh_limits[layer_id]) if layer_id < len(sh_limits) and sh_limits[layer_id] else None

        p = f"model.layers.{layer_id}.mlp."
        E_base = int(c["num_experts"])
        I_exp = int(c["moe_intermediate_size"])
        self.router = BlackholeSigmoidGroupRouter(
            dev,
            self.chips,
            st.get(p + "gate.weight"),
            st.get(p + "gate.expert_bias"),
            top_k=self.k,
            n_group=int(c.get("n_group", 8)),
            topk_group=int(c.get("topk_group", 4)),
            routed_scaling_factor=float(c.get("routed_scaling_factor", 2.5)),
        )
        self.shared_mlp = BlackholeSwiGLUClamped(
            dev,
            st.get(p + "shared_experts.gate_proj.weight"),
            st.get(p + "shared_experts.up_proj.weight"),
            st.get(p + "shared_experts.down_proj.weight"),
            fmt="bfp8",
            swiglu_limit=sh_limit,
        )
        self.P = sm.pack_layer_from_mixed_store(
            dev,
            st.expert_prefix(layer_id),
            H=self.dim,
            I=I_exp,
            E=E_base,
            chips=self.chips,
            gu_ps=2,
            dn_cpb=8,
            alloc_inv_sxd=False,
        )

    def _run_routed_row(self, x_row, *, reduce: bool = True, out_mc=None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        ids_l1, w_l1 = self.router.route_row(x_row)
        _x_own_l1 = (x_row.memory_config().buffer_type != ttnn.BufferType.L1)
        x_l1 = ttnn.to_memory_config(x_row, ttnn.L1_MEMORY_CONFIG) if _x_own_l1 else x_row
        kw = {"gu_exp_cpb": 8, "memory_config": out_mc or ttnn.DRAM_MEMORY_CONFIG}
        if self.exp_limit > 0.0:
            kw["swiglu_limit"] = self.exp_limit
        if self.chips > 1:
            y = sm.moe_layer_ep(x_l1, self.P, ids_l1, w_l1, self.k, self.host.h128, reduce=reduce, **kw)
        else:
            y = sm.moe_layer(x_l1, self.P, ids_l1, w_l1, self.k, self.host.h128, **kw)
        if _x_own_l1:
            ttnn.deallocate(x_l1)
        ttnn.deallocate(ids_l1)
        ttnn.deallocate(w_l1)
        return y

    def decode(self, x_row, *, reduce: bool = True):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        x1 = ops.rows(x_row, 1)
        if self.chips > 1 and self.shared_mlp.megatron:
            ccl_mc = ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_CCL_L1", "0") == "1" else ttnn.DRAM_MEMORY_CONFIG
            yr_loc = self._run_routed_row(x1, reduce=False, out_mc=ttnn.L1_MEMORY_CONFIG)
            ys_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=ttnn.L1_MEMORY_CONFIG)
            y_loc = ttnn.add(yr_loc, ys_loc, memory_config=ccl_mc)
            ttnn.deallocate(yr_loc)
            ttnn.deallocate(ys_loc)
            if not reduce:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        yr = self._run_routed_row(x1, reduce=True)
        ys = self.shared_mlp(x1, rows=1)
        out = ttnn.add(yr, ys)
        ttnn.deallocate(yr)
        ttnn.deallocate(ys)
        return out

    def prefill(self, x, real_n: int):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        t = int(x.shape[-2])
        real_n = max(real_n, 4)  # fewer rows would need kernels of their own
        if real_n <= self.host.pieces[-1] and os.environ.get("STRATA_BATCHED_PREFILL", "1") == "1":
            from tt_strata.kernels import strata_moe_prefill as smp
            ids_rm, w_rm = self.router.route_batch(x, real_n)
            lim = self.exp_limit if self.exp_limit > 0.0 else None
            if self.chips > 1 and self.shared_mlp.megatron:
                yr_loc = smp.moe_prefill_mckp_ep(
                    x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                    gu_exp_cpb=4, swiglu_limit=lim, reduce=False,
                )
                ttnn.deallocate(ids_rm)
                ttnn.deallocate(w_rm)
                ys_loc = self.shared_mlp.forward_partial(x, rows=t)
                y_loc = ttnn.add(yr_loc, ys_loc)
                ttnn.deallocate(yr_loc)
                ttnn.deallocate(ys_loc)
                return ops.rows(sm.reduce_sum_mesh(y_loc, self.chips), t)
            yr = smp.moe_prefill_mckp_ep(
                x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                gu_exp_cpb=4, swiglu_limit=lim, reduce=True,
            )
            ttnn.deallocate(ids_rm)
            ttnn.deallocate(w_rm)
            ys = self.shared_mlp(x, rows=t)
            out = ttnn.add(yr, ys)
            ttnn.deallocate(yr)
            ttnn.deallocate(ys)
            return ops.rows(out, t)

        rows = []
        for r in range(real_n):
            xr = ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, self.dim])
            rows.append(self.decode(xr, reduce=True))
            ttnn.deallocate(xr)
        out = _concat_chunked(rows, dim=2, chunk=16)
        if real_n < t:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, t - real_n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm)
        return ops.rows(out, t)


class Ling32FlashDecoderLayer:
    def __init__(self, host, layer_id: int):
        from tensix_runner import ops

        st, dev, c = host.store, host.device, host.cfg
        self.layer_id = layer_id
        self.chips = int(host.chips)
        self.eps = float(c["rms_norm_eps"])
        p = f"model.layers.{layer_id}."
        self.in_norm = ops.norm_weight(dev, st.get(p + "input_layernorm.weight"), offset=0.0)
        self.post_norm = ops.norm_weight(dev, st.get(p + "post_attention_layernorm.weight"), offset=0.0)

        grp = int(c.get("layer_group_size", 8))
        self.is_mla = ((layer_id + 1) % grp == 0)
        ap = p + "attention."
        if self.is_mla:
            self.attn = BlackholeAbsorbedMLA(
                dev, host.chips,
                n_heads=int(c["num_attention_heads"]),
                kv_lora_rank=int(c["kv_lora_rank"]),
                qk_nope_dim=int(c["qk_nope_head_dim"]),
                qk_rope_dim=int(c["qk_rope_head_dim"]),
                v_dim=int(c["v_head_dim"]),
                max_seq=host.max_seq,
                eps=self.eps,
                w_qa=st.get(ap + "q_a_proj.weight"),
                qa_norm_w=st.get(ap + "q_a_layernorm.weight"),
                w_qb=st.get(ap + "q_b_proj.weight"),
                w_kv_a=st.get(ap + "kv_a_proj_with_mqa.weight"),
                kv_a_norm_w=st.get(ap + "kv_a_layernorm.weight"),
                w_kv_b=st.get(ap + "kv_b_proj.weight"),
                w_g_head=st.get(ap + "g_proj.weight"),
                w_o=st.get(ap + "dense.weight"),
                rope_theta=float(c.get("rope_theta", 6000000.0)),
                rope_interleave=bool(c.get("rope_interleave", True)),
                fmt="bfp8",
            )
        else:
            self.attn = BlackholeKDA(
                dev, host.chips,
                num_heads=int(c["num_attention_heads"]),
                head_dim=int(c["head_dim"]),
                conv_k=int(c.get("short_conv_kernel_size", 4)),
                lower_bound=c.get("kda_lower_bound", -5.0),
                eps=self.eps,
                w_q=st.get(ap + "q_proj.weight"),
                w_k=st.get(ap + "k_proj.weight"),
                w_v=st.get(ap + "v_proj.weight"),
                q_conv_w=st.get(ap + "q_conv1d.weight"),
                k_conv_w=st.get(ap + "k_conv1d.weight"),
                v_conv_w=st.get(ap + "v_conv1d.weight"),
                w_f=st.get(ap + "f_proj.weight"),
                w_g=st.get(ap + "g_proj.weight"),
                w_b=st.get(ap + "b_proj.weight"),
                a_log=st.get(ap + "A_log"),
                dt_bias=st.get(ap + "dt_bias"),
                o_norm_w=st.get(ap + "o_norm.weight"),
                w_o=st.get(ap + "o_proj.weight"),
                fmt="bfp8",
            )

        self.is_moe = layer_id >= int(c.get("first_k_dense_replace", 4))
        if self.is_moe:
            self.mlp = Ling32FlashStrataMoELayer(host, layer_id)
        else:
            mp_p = p + "mlp."
            self.mlp = BlackholeSwiGLUClamped(
                dev,
                st.get(mp_p + "gate_proj.weight"),
                st.get(mp_p + "up_proj.weight"),
                st.get(mp_p + "down_proj.weight"),
                fmt="bfp8",
            )

    def reset(self):
        if hasattr(self.attn, "reset"):
            self.attn.reset()

    def prefill(self, x, real_n: int, mask_tab, *, pos_start: int = 0, mask=None):
        import ttnn
        from tensix_runner import ops
        h = ops.rms_norm(x, self.in_norm, self.eps)
        ya = self.attn.prefill(h, real_n, mask_tab, pos_start=pos_start, mask=mask) if self.is_mla else self.attn.prefill(h, real_n, pos_start=pos_start)
        ttnn.deallocate(h)
        x2 = ttnn.add(x, ya)
        ttnn.deallocate(x)
        ttnn.deallocate(ya)
        h2 = ops.rms_norm(x2, self.post_norm, self.eps)
        ym = self.mlp.prefill(h2, real_n) if self.is_moe else self.mlp(h2, rows=x2.shape[-2])
        ttnn.deallocate(h2)
        out = ttnn.add(x2, ym)
        ttnn.deallocate(x2)
        ttnn.deallocate(ym)
        return out

    def decode(self, x, cur_pos, idx_pos, mask_row, *, cos_row=None, sin_row=None):
        import ttnn
        from . import bh_tp4_ops as tp4

        fuse_ra = (self.chips == 4 and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4")
        h = tp4.fast_rms_norm(x, self.in_norm, self.eps)
        if fuse_ra:
            ya_loc = self.attn.decode(h, cur_pos, idx_pos, mask_row, cos_row=cos_row, sin_row=sin_row, reduce=False) if self.is_mla else self.attn.decode(h, reduce=False)
            ttnn.deallocate(h)
            x2 = tp4.reduce_add_mesh(ya_loc, x, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x)
            h2 = tp4.fast_rms_norm(x2, self.post_norm, self.eps)
            if self.is_moe:
                ym_loc = self.mlp.decode(h2, reduce=False)
            else:
                ccl_mc = ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_CCL_L1", "0") == "1" else ttnn.DRAM_MEMORY_CONFIG
                ym_loc = self.mlp.forward_partial(h2, rows=1, out_mc=ccl_mc)
            ttnn.deallocate(h2)
            out = tp4.reduce_add_mesh(ym_loc, x2, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x2)
            return out
        ya = self.attn.decode(h, cur_pos, idx_pos, mask_row, cos_row=cos_row, sin_row=sin_row) if self.is_mla else self.attn.decode(h)
        ttnn.deallocate(h)
        x2 = ttnn.add(x, ya, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x)
        ttnn.deallocate(ya)
        h2 = tp4.fast_rms_norm(x2, self.post_norm, self.eps)
        ym = self.mlp.decode(h2) if self.is_moe else self.mlp(h2, rows=1)
        ttnn.deallocate(h2)
        out = ttnn.add(x2, ym, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x2)
        ttnn.deallocate(ym)
        return out


class Ling32FlashHost:
    @checks_uploads
    def __init__(
        self,
        store: Ling32FlashStore,
        dev,
        *,
        chips: int = 4,
        max_layers: int | None = None,
        max_seq: int = 4224,
        use_trace: bool = False,
        use_packed_embedding: bool = True,
    ):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from . import bh_tp4_ops as tp4

        os.environ.setdefault("STRATA_KDA_FUSE_ALL", "1")
        os.environ.setdefault("STRATA_KDA_FMT", "bfp4")
        os.environ.setdefault("STRATA_FL_MODE", "all")  # 6 % faster decode for 3 % slower prompts; "opt" for long prompts with short answers
        _check_prompt_piece()

        self.store = store
        self.device = dev
        self.chips = chips
        self.cfg = c = store.cfg
        self.dim = int(c["hidden_size"])
        self.vocab = int(c["vocab_size"])
        self.eps = float(c["rms_norm_eps"])
        self.max_seq = max_seq
        self.use_trace = bool(use_trace)
        self._trace = self._trace_in = self._trace_out = None
        self._trace_failed = False
        self._trace_replays = 0

        n_tot = int(c["num_hidden_layers"])
        self.layer_ids = list(range(min(n_tot, max_layers) if max_layers else n_tot))
        self.h128 = sm.fwht128_matrix(dev)
        self.mask_tab = _make_causal_mask_tile(dev, chips, max_seq)

        t0 = time.perf_counter()
        pair = getattr(store, "packed_embedding", None) if use_packed_embedding and self.dim % (128 * chips) == 0 else None
        self.packed_embedding = PackedEmbedding(dev, pair, chips=chips, shard_dim=1) if pair is not None else None
        self.pieces = PIECES if self.packed_embedding is not None else BF16_PIECES
        if self.packed_embedding is None:
            self.embedding = ttnn.as_tensor(
                store.get("model.word_embeddings.weight").to(torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **({"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if chips > 1 else {}),
            )

        self.layers: dict[int, Ling32FlashDecoderLayer] = {}
        for idx_l, lid in enumerate(self.layer_ids):
            self.layers[lid] = Ling32FlashDecoderLayer(self, lid)
            ttnn.synchronize_device(dev)
            if (idx_l + 1) % 8 == 0 or (idx_l + 1) == len(self.layer_ids):
                print(f"    [LING32-FLASH L{lid:02d}] {idx_l+1}/{len(self.layer_ids)} ({time.perf_counter()-t0:.1f}s) dram={dram_usage_summary(dev)}", flush=True)

        from tt_strata.kernels.v2.trit import report_model

        packs = (layer.mlp.P for layer in self.layers.values()
                 if isinstance(layer.mlp, Ling32FlashStrataMoELayer))
        report_model("Ling-3.2-flash", packs)

        self.final_norm = ops.norm_weight(dev, store.get("model.norm.weight"), offset=0.0)
        self.lm_head = tp4.sharded_col_lm_head(dev, store.get("lm_head.weight"), "bfp8", chips)
        self._mla_rope_layer = next(
            (self.layers[lid].attn for lid in self.layer_ids if self.layers[lid].is_mla and getattr(self.layers[lid].attn, "cos_tab", None) is not None),
            None,
        )
        print(f"  [LING32-FLASH READY {len(self.layer_ids)}L in {time.perf_counter()-t0:.1f}s] dram={dram_usage_summary(dev)}", flush=True)

    def reset(self):
        kept_trace.before_prompt(self)
        for lid in self.layer_ids:
            self.layers[lid].reset()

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

    def _embed(self, tok_t, rows: int):
        import ttnn
        from tensix_runner import ops
        if self.packed_embedding is not None:
            e4 = self.packed_embedding.lookup(tok_t, decode=rows == 1)
        else:
            e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            e4 = ttnn.reshape(e, (1, 1, e.shape[-2], e.shape[-1]))
        if self.chips > 1:
            ef = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4)
            e4 = ef
        return ops.rows(e4, rows)

    def release_trace(self):
        import ttnn
        try:
            if self._trace is not None:
                ttnn.synchronize_device(self.device, cq_id=0)
                ttnn.release_trace(self.device, self._trace)
                self._trace = None
            for t in self._trace_in or ():
                ttnn.deallocate(t)
            self._trace_in = None
            if self._trace_out is not None:
                ttnn.deallocate(self._trace_out)
                self._trace_out = None
        except Exception as exc:
            raise DecodeTraceError("failed to release the decode trace") from exc

    def warm_up_steps(self):
        return warm_up_steps(reset=self.reset, prefill=lambda ids: self.prefill(ids)[0], decode=self.decode, limit=self.max_seq - 1, lengths=self.pieces)

    def _prefill_layers(self, x, n: int, start: int, t_pad: int, dump_layers=None, dumps=None):
        """Run one piece of a prompt through the layers. States and caches carry over to the next piece."""
        import ttnn

        mask = later_piece_mask(self.device, self.chips, start, t_pad, self.max_seq, hidden_value=-1e4) if start else None
        for lid in self.layer_ids:
            x = self.layers[lid].prefill(x, n, self.mask_tab, pos_start=start, mask=mask)
            if dump_layers and lid in dump_layers:
                xt = ttnn.get_device_tensors(x)[0] if self.chips > 1 else x
                dumps[f"L{lid:02d}"] = ttnn.to_torch(xt).reshape(t_pad, self.dim)[:n].to(torch.bfloat16).contiguous()
        if mask is not None:
            ttnn.deallocate(mask)
        return x

    def _embed_piece(self, tokens: list[int], t_pad: int):
        import ttnn

        tok_t = self._make_ids(tokens, device=True, rows=t_pad)
        x = self._embed(tok_t, t_pad)
        ttnn.deallocate(tok_t)
        return x

    def prefill(self, tokens: list[int], dump_layers: set[int] | None = None, return_logits: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        kept_trace.before_prompt(self)
        *earlier, (start, n, t_pad) = prompt_pieces(len(tokens), self.max_seq, self.pieces)
        for first, count, rows in earlier:
            ttnn.deallocate(self._prefill_layers(self._embed_piece(tokens[first:first + count], rows), count, first, rows))
        dumps: dict[str, torch.Tensor] = {}
        x = self._prefill_layers(self._embed_piece(tokens[start:], t_pad), n, start, t_pad, dump_layers, dumps)
        row = one_row(x, n - 1)
        h = ops.rms_norm(row, self.final_norm, self.eps)
        ttnn.deallocate(row)
        logits = tp4.lm_head_linear(h, self.lm_head, self.chips, "hifi2")
        ttnn.deallocate(h)
        if return_logits:
            lt = ttnn.get_device_tensors(logits)[0] if self.chips > 1 else logits
            dumps["logits"] = ttnn.to_torch(lt).reshape(-1)[: self.vocab].float().contiguous()
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        tt_top = ttnn.get_device_tensors(top)[0] if self.chips > 1 else top
        tok_id = int(ttnn.to_torch(tt_top).reshape(-1)[0].item())
        ttnn.deallocate(top)
        return tok_id, dumps

    def _decode_body(self, primary, cur, idx):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        x = self._embed(primary, 1)
        cos_row = sin_row = None
        if self._mla_rope_layer is not None:
            cos_row = ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self._mla_rope_layer.cos_tab, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG))
            sin_row = ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self._mla_rope_layer.sin_tab, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG))
        mrow = None if self.mask_tab is None else ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self.mask_tab, layout=ttnn.TILE_LAYOUT))
        for lid in self.layer_ids:
            x = self.layers[lid].decode(x, cur, idx, mrow, cos_row=cos_row, sin_row=sin_row)
        if mrow is not None:
            ttnn.deallocate(mrow)
        if cos_row is not None:
            ttnn.deallocate(cos_row)
            ttnn.deallocate(sin_row)
        h = tp4.fast_rms_norm(ops.rows(x, 1), self.final_norm, self.eps)
        ttnn.deallocate(x)
        if os.environ.get("STRATA_FAST_HEAD", "0") == "1":
            m16, v_loc = tp4.lm_head_fast_top1(h, self.lm_head, self.chips, "hifi2")
            if m16 is not None:
                ttnn.deallocate(h)
                self._fast_head_vloc = v_loc
                return m16
        self._fast_head_vloc = 0
        logits = tp4.lm_head_linear(h, self.lm_head, self.chips, "hifi2")
        ttnn.deallocate(h)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def _read_out(self, out_dev) -> int:
        import ttnn
        if getattr(self, "_fast_head_vloc", 0) > 0:
            from . import bh_tp4_ops as tp4
            return tp4.read_picked_token(out_dev, self.chips)
        t = ttnn.get_device_tensors(out_dev)[0] if self.chips > 1 else out_dev
        return int(ttnn.to_torch(t).reshape(-1)[0].item())

    def decode(self, token: int, pos: int) -> int:
        import ttnn
        if self.use_trace and not self._trace_failed:
            kept_trace.before_step(self)
            if self._trace is None:
                try:
                    self._trace_in = [self._make_ids([token], device=True), *self._position(pos, device=True)]
                    oe = self._decode_body(*self._trace_in)
                    try:
                        res = self._read_out(oe)
                    finally:
                        ttnn.deallocate(oe)
                except Exception as exc:
                    self._trace_failed = True
                    try:
                        self.release_trace()
                    except Exception as cleanup_error:
                        exc.add_note(f"Trace input cleanup failed: {cleanup_error!r}")
                    raise
                try:
                    with server_stop.finish_capture_on_sigterm():
                        self._trace = ttnn.begin_trace_capture(self.device, cq_id=0)
                        try:
                            self._trace_out = self._decode_body(*self._trace_in)
                        finally:
                            ttnn.end_trace_capture(self.device, self._trace, cq_id=0)
                    kept_trace.recorded(self)
                except Exception as exc:
                    if ttnn.is_trace_capture_active(self.device):
                        raise DecodeTraceError("decode trace did not finish recording") from exc
                    self.release_trace()
                    self._trace_failed = True
                    print(f"  [LING32-FLASH TRACE FALLBACK -> EAGER] {exc}", flush=True)
                return res
            try:
                h_in = [self._make_ids([token], device=False), *self._position(pos, device=False)]
                for h, d in zip(h_in, self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
                ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
                res = self._read_out(self._trace_out)
            except Exception as exc:
                raise DecodeTraceError("failed to replay the decode trace") from exc
            self._trace_replays += 1
            return res
        ins = [self._make_ids([token], device=True), *self._position(pos, device=True)]
        od = self._decode_body(*ins)
        res = self._read_out(od)
        ttnn.deallocate(od)
        for t in ins:
            ttnn.deallocate(t)
        return res


ANS7_PROMPTS = [
    ("capital", "What is the capital of France? Answer in one short sentence.", ["paris"]),
    ("math", "What is 17 * 23? Show only the final integer.", ["391"]),
    ("korean", "대한민국의 수도는 어디입니까? 한 문장으로 답하세요.", ["서울"]),
    ("code", "Write a one-line Python function `square(x)` that returns x squared.", ["def square", "x * x", "x**2", "x ** 2"]),
    ("science", "What is the chemical symbol for gold? Answer with the symbol only.", ["au"]),
    ("logic", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer yes or no.", ["yes"]),
    ("history", "In what year did humans first land on the Moon? Answer with the year.", ["1969"]),
]


def _encode_chat(tok, messages: list[dict], *, enable_thinking: bool = False, tools: list[dict] | None = None) -> list[int]:
    return template_ids(tok, messages, tools=tools, enable_thinking=enable_thinking)


def _generate(host, prompt_ids: list[int], max_new: int, eos_ids: set[int]) -> tuple[list[int], list[float], float]:
    max_new = completion_budget(len(prompt_ids), host.max_seq, max_new)
    host.reset()
    t0 = time.perf_counter()
    nxt, _ = host.prefill(prompt_ids)
    prefill_s = time.perf_counter() - t0
    generated = [nxt]
    times_ms = []
    for pos in range(len(prompt_ids), len(prompt_ids) + max_new - 1):
        if nxt in eos_ids or server_stop.requested():
            break
        start = time.perf_counter()
        nxt = host.decode(nxt, pos)
        times_ms.append((time.perf_counter() - start) * 1000.0)
        generated.append(nxt)
    return generated, times_ms, prefill_s


def _serve_openai(host: Ling32FlashHost, tok, eos_ids: set[int], model_name: str, bind_host: str, port: int) -> None:
    from jinja2 import TemplateError

    lock = threading.Lock()
    reply = NativeChatReply(tok, ling=True)
    request_errors = (*REQUEST_ERRORS, AttributeError, IndexError, TemplateError)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok", "model": model_name})
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            try:
                req = read_request(self.rfile, self.headers.get("Content-Length"))
                messages = request_messages(req, default_prompt="Hello")
                max_new = request_max_tokens(req, 128)
                tools = req.get("tools")
                functions = validate_tools(tools)
                options = template_options(req)
                effort = request_effort(req, options, ("none", "low", "medium", "high", "max"))
                thinking = request_thinking(req, options, default=effort not in (None, "none"))
                pids = _encode_chat(tok, messages, enable_thinking=thinking, tools=tools)
                max_new = completion_budget(len(pids), host.max_seq, max_new)
            except request_errors as exc:
                return self._send(400, {"error": str(exc)})
            with self.server.trace_request(lock, DecodeTraceError, release=lambda: kept_trace.after_request(host)) as ready:
                if ready:
                    generated, times_ms, prefill_s = _generate(host, pids, max_new, eos_ids)
            if not ready:
                return self._send(503, {"error": "decoder unavailable"})
            message, finish = reply.parse(generated, eos_ids, functions, thinking_open=pids[-1] == reply.think_start)
            elapsed_ms = sum(times_ms)
            decode_rate = 1000.0 * len(times_ms) / elapsed_ms if elapsed_ms else 0.0
            return self._send(200, {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(pids), "completion_tokens": len(generated),
                          "total_tokens": len(pids) + len(generated)},
                "x_tt_stats": {"prefill_s": round(prefill_s, 3), "decode_tok_s": round(decode_rate, 2)},
            })

    srv = server_stop.TraceThreadingHTTPServer((bind_host, port), Handler)
    print(f"[ling32_flash_strata] Serving {model_name} on http://{bind_host}:{port}", flush=True)
    server_stop.serve(srv, lock)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--mgd", default="")
    ap.add_argument("--fabric", default=os.environ.get("STRATA_FABRIC", "FABRIC_1D"))
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=4224)
    ap.add_argument("--prompt", default="Explain what a mixture-of-experts transformer is in two sentences.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True, help="Decode by replaying a recorded trace")
    ap.add_argument("--bf16-embedding", action="store_true", help="Keep the embedding table in BF16; prompts then run in pieces of 256")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ans7", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model-name", default="inclusionAI/Ling-3.2-flash")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    try:
        _check_prompt_piece()
    except ValueError as exc:
        ap.error(str(exc))

    os.environ.setdefault("TT_VISIBLE_DEVICES", "0,1,2,3")
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = args.mgd or os.environ.get("TT_MESH_GRAPH_DESC_PATH") or _paths.default_1x4_mgd()
    cache = os.environ.get("TT_METAL_CACHE") if not args.cache_dir else None
    cache = cache or _paths.default_cache_dir("ling32_flash_tp4ep4", args.cache_dir or None)
    os.environ["TT_METAL_CACHE"] = cache
    os.environ.setdefault("TENSIX_DECODE_PROGRAM", "fast")
    os.environ["STRATA_FABRIC"] = args.fabric
    Path(cache).mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    store = Path(args.store)
    tok = AutoTokenizer.from_pretrained(str(store), trust_remote_code=True)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    gcfg_p = store / "generation_config.json"
    if gcfg_p.is_file():
        ge = json.loads(gcfg_p.read_text()).get("eos_token_id")
        if isinstance(ge, list):
            eos_ids.update(int(x) for x in ge)
        elif isinstance(ge, int):
            eos_ids.add(ge)

    import ttnn
    from . import bh_tp4_ops as tp4

    t_load0 = time.perf_counter()
    server_stop.exit_on_sigterm()
    model_store = Ling32FlashStore(store)
    if not args.bf16_embedding:
        _ = model_store.packed_embedding
    dev = host = None
    try:
        for region in (TRACE_REGION_SIZE, 0) if args.trace else (0,):
            try:
                dev = tp4.open_mesh(chips=4, trace_region_size=region, fabric=args.fabric)
                host = Ling32FlashHost(
                    model_store,
                    dev,
                    chips=4,
                    max_layers=(args.max_layers or None),
                    max_seq=args.max_seq,
                    use_trace=args.trace,
                    use_packed_embedding=not args.bf16_embedding,
                )
                host._trace_failed = args.trace and not region
                if args.serve:
                    server_warmup.warm_up(host.warm_up_steps())
                break
            except RuntimeError as exc:
                if not region or not (isinstance(exc, DecodeTraceError) or out_of_dram(exc)):
                    raise
                if dev is not None:
                    failed_device, dev = dev, None
                    if not tp4.close_device(failed_device, 4):
                        raise
                host = None
                print(f"[ling32_flash_strata] TRACE FALLBACK -> EAGER: {str(exc).splitlines()[0]}", flush=True)
        load_s = time.perf_counter() - t_load0
        dram_info = dram_usage_summary(dev)

        if args.serve:
            _serve_openai(host, tok, eos_ids, args.model_name, args.host, args.port)
            return

        prompt_ids = _encode_chat(tok, [{"role": "user", "content": args.prompt}])
        ps = PowerSampler(4.0)
        ps.start()
        t_g0 = time.perf_counter()
        gen, step_ms, dt_pf = _generate(host, prompt_ids, args.max_new_tokens, eos_ids)
        t_g1 = time.perf_counter()
        pwr_gen = ps.stop_and_summarize(t_g0, t_g1, max(len(gen) - 1, 1))
        steady = step_ms[1:] if len(step_ms) > 1 else step_ms
        text = tok.decode(gen, skip_special_tokens=True)
        print(f"[LING32-FLASH] steady={1000.0/(sum(steady)/max(len(steady),1)):.2f} tok/s (med={statistics.median(steady) if steady else 0.0:.2f} ms) | pwr={pwr_gen}\n{text}", flush=True)

        ans7_res = []
        if args.ans7:
            print("\n=== RUNNING LING-3.2-FLASH ANS7 GREEDY CHAT CHECKS ===", flush=True)
            passed = 0
            for name, q, needles in ANS7_PROMPTS:
                pids = _encode_chat(tok, [{"role": "user", "content": q}])
                g_ids, _, _ = _generate(host, pids, 64, eos_ids)
                out_txt = tok.decode(g_ids, skip_special_tokens=True).strip()
                ans_tail = out_txt.split("</think>")[-1].strip() if "</think>" in out_txt else out_txt
                ok = any(n.lower() in ans_tail.lower() for n in needles)
                passed += int(ok)
                ans7_res.append({"name": name, "ok": ok, "reply": ans_tail[:240]})
                print(f"  [{name}] {'PASS' if ok else 'FAIL'} -> {ans_tail[:140]!r}", flush=True)
            print(f"=== ANS7: {passed}/{len(ANS7_PROMPTS)} ===", flush=True)

        bench = {}
        if args.bench:
            print("\n=== RUNNING LING-3.2-FLASH PLAIN-DECODE (MTP OFF) BENCHMARK SUITE ===", flush=True)
            fox_ids = tok.encode(" ".join(["The quick brown fox jumps over the lazy dog."] * 100), add_special_tokens=False)
            host.reset(); host.prefill(fox_ids[:32])
            host.reset(); t0 = time.perf_counter(); host.prefill(fox_ids[:32]); bench["pp32_tok_s"] = round(32.0 / (time.perf_counter() - t0), 2)
            print(f"| pp32 | depth=0 | {bench['pp32_tok_s']:.2f} tok/s |", flush=True)
            host.reset(); t_tok, _ = host.prefill(fox_ids[:1]); t_tok = host.decode(t_tok, 1)
            ps0 = PowerSampler(4.0); ps0.start(); t0 = time.perf_counter()
            for k in range(128):
                t_tok = host.decode(t_tok, 2 + k)
            t1 = time.perf_counter()
            bench["tg128_d0_tok_s"] = round(128.0 / (t1 - t0), 2)
            bench["tg128_d0_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
            bench["tg128_d0_power"] = ps0.stop_and_summarize(t0, t1, 128)
            print(f"| tg128 | depth=0 | {bench['tg128_d0_tok_s']:.2f} tok/s ({bench['tg128_d0_ms_tok']:.2f} ms/tok) | {bench['tg128_d0_power']['total_w']:.1f} W | {bench['tg128_d0_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            if args.max_seq >= 4224:
                host.reset(); t_tok, _ = host.prefill(fox_ids[:32]); t_tok = host.decode(t_tok, 4095)
                ps4 = PowerSampler(4.0); ps4.start(); t0 = time.perf_counter()
                for k in range(128):
                    t_tok = host.decode(t_tok, 4096 + k)
                t1 = time.perf_counter()
                bench["tg128_d4096_tok_s"] = round(128.0 / (t1 - t0), 2)
                bench["tg128_d4096_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
                bench["tg128_d4096_power"] = ps4.stop_and_summarize(t0, t1, 128)
                print(f"| tg128 | depth=4096 | {bench['tg128_d4096_tok_s']:.2f} tok/s ({bench['tg128_d4096_ms_tok']:.2f} ms/tok) | {bench['tg128_d4096_power']['total_w']:.1f} W | {bench['tg128_d4096_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            if args.max_seq >= 512:
                host.reset(); host.prefill(fox_ids[:512])
                host.reset()
                ps512 = PowerSampler(4.0); ps512.start()
                t0 = time.perf_counter(); host.prefill(fox_ids[:512]); t1 = time.perf_counter()
                dt512 = t1 - t0
                bench["pp512_tok_s"] = round(512.0 / dt512, 2)
                bench["pp512_s"] = round(dt512, 3)
                bench["pp512_power"] = ps512.stop_and_summarize(t0, t1, 512)
                print(f"| pp512 | depth=0 | {bench['pp512_tok_s']:.2f} tok/s ({dt512:.2f}s) | {bench['pp512_power']['total_w']:.1f} W | {bench['pp512_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)

        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps({
                "model": "inclusionAI/Ling-3.2-flash",
                "layers": len(host.layer_ids),
                **trace_stats(host, args.trace),
                "load_s": round(load_s, 2),
                "dram": dram_info,
                "prompt_tokens": len(prompt_ids),
                "generated_ids": gen,
                "generated_text": text,
                "prefill_ms": round(dt_pf * 1000.0, 2),
                "decode_median_ms": round(statistics.median(steady), 2) if steady else 0.0,
                "decode_steady_tok_s": round(1000.0 / (sum(steady) / len(steady)), 2) if steady else 0.0,
                "power_gen": pwr_gen,
                "ans7": ans7_res,
                "bench": bench,
            }, indent=2) + "\n")
    except DecodeTraceError:
        host = None
        raise
    finally:
        if dev is not None:
            def release():
                if host is not None and not ttnn.is_trace_capture_active(dev):
                    host.release_trace()

            tp4.close_device(dev, 4, release)


if __name__ == "__main__":
    main()
