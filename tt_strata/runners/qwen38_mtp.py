# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.8-Flash-Next MTP layer (layer 48) drafter for 4-chip Blackhole TP4+EP4 and 1-chip tests.

Loads dense/mtp.safetensors and experts/layer_48.bfp4.bin through the existing Qwen3.8 layer
classes, runs draft(hidden, token, position) returning one draft token on device picked by the
full LM head, and rolls back its own PagedKV cache after rejected drafts inside one trace.

Gated behind STRATA_Q38_MTP_DRAFT=1 (off by default).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import torch

from ..format.qwen38_store import mtp_hidden_norm
from ..kernels import ccl
from ..kernels.host_memory import WeightsFile
from ..kernels.kv_rollback import (
    MTP_DRAFT_ENV,
    extract_token_id_32,
    kv_rollback,
    make_kv_ctrl,
    write_kv_ctrl,
)
from .prompt_pieces import one_row, prefill_rope

MTP_LAYER = 48  # pack_qwen38_full.MTP_LAYER
TILE = 32

MTP_DENSE_NAMES = (
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
)


def mtp_draft_enabled() -> bool:
    return os.environ.get(MTP_DRAFT_ENV, "0") == "1"


def require_mtp_draft_enabled(caller: str) -> None:
    if not mtp_draft_enabled():
        raise RuntimeError(f"{caller} requires {MTP_DRAFT_ENV}=1")


class MtpStoreView:
    """Export view over Qwen38Store mapping prefix='mtp.' to dense/mtp.safetensors and layer 0 -> layer_48."""

    def __init__(self, store):
        require_mtp_draft_enabled("MtpStoreView")
        self._store = store
        self.root = store.root
        self.cfg_raw = store.cfg_raw
        self.text_config = store.text_config
        self.prefix = "mtp."
        self.embed_name = store.embed_name
        self.head_name = store.head_name
        self.head_format = store.head_format
        self.formats = store.formats
        self.mtp_path = self.root / "dense/mtp.safetensors"
        if not self.mtp_path.is_file():
            raise FileNotFoundError(f"MTP dense weights missing: {self.mtp_path}")
        self._mtp_file = WeightsFile(str(self.mtp_path))
        self._keys = set(self._mtp_file.keys())
        dense_keys = {key for key in self._keys if "experts." not in key}
        missing = set(MTP_DENSE_NAMES) - dense_keys
        unexpected = dense_keys - set(MTP_DENSE_NAMES)
        if missing or unexpected:
            raise ValueError(f"MTP dense names: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    def keys(self) -> set[str]:
        return set(self._keys)

    def has(self, key: str) -> bool:
        return key in self._keys

    def get(self, key: str) -> torch.Tensor:
        if key.startswith("mtp."):
            return self._mtp_file.get_tensor(key)
        return self._store.get(key)

    def expert_path(self, layer: int) -> Path:
        if layer in (0, MTP_LAYER):
            return self._store.expert_path(MTP_LAYER)
        return self._store.expert_path(layer)

    def ple_dir(self) -> Path:
        return self._store.ple_dir()


class _MtpModelView:
    """Stage proxy so existing Qwen3.8 layer classes load mtp.layers.0 as a full-attention layer."""

    def __init__(self, stage, mtp_store: MtpStoreView):
        self._stage = stage
        self.export = mtp_store
        cfg_copy = copy.copy(stage.cfg)
        cfg_copy.types = ["full_attention"]
        cfg_copy.ple_layers = ()
        self.cfg = cfg_copy

    def __getattr__(self, name: str):
        return getattr(self._stage, name)


class Qwen38MTPDrafter:
    """Layer-48 drafter with its own PagedKV cache and the stage LM head.

    Hidden at position t, after the last layer's injection and before its mixer,
    pairs with the token at t+1 to predict t+2. For a second draft, use
    self.last_hidden as the hidden input.
    """

    def __init__(self, stage, *, use_trace: bool | None = None):
        require_mtp_draft_enabled("Qwen38MTPDrafter.__init__")
        from tensix_runner import ops
        from tensix_runner.models import qwen4_moe
        from . import bh_tp4_ops as tp4
        from .qwen38_runner import Qwen38DecoderLayer

        self.stage = stage
        self.device = stage.device
        self.chips = int(stage.chips)
        self.cfg = stage.cfg
        if self.cfg.eps != 1e-6:
            raise ValueError(f"Qwen38MTPDrafter requires eps=1e-6, got {self.cfg.eps}")
        self.max_seq = int(stage.max_seq)
        self.use_trace = bool(stage.use_trace if use_trace is None else use_trace)

        self.mtp_store = MtpStoreView(stage.export)
        self.mtp_model = _MtpModelView(stage, self.mtp_store)
        self.layer = Qwen38DecoderLayer(self.mtp_model, 0, is_int4_ple=False)
        self.attn = self.layer.mixer
        self.embedding = stage.embedding
        self.enorm = ops.norm_weight(
            self.device, self.mtp_store.get("mtp.pre_fc_norm_embedding.weight"), offset=1.0
        )
        self._load_hidden_norm(self.mtp_store.get("mtp.pre_fc_norm_hidden.weight"), mtp_hidden_norm(self.mtp_store.root))
        self.fc_embedding = tp4.replicated_matrix(
            self.device, self.mtp_store.get("mtp.fc_embedding.weight"), "bf16", self.chips
        )
        self.fc_hidden = tp4.replicated_matrix(
            self.device, self.mtp_store.get("mtp.fc_hidden.weight"), "bf16", self.chips
        )
        self.hc_mixer = qwen4_moe.HyperConnection(
            self.mtp_model, "mtp.hyper_connection_mixer.", lambda _n: "bf16", use_combine=False
        )
        self.head_format = stage.export.head_format
        self.lm_head = stage.lm_head

        # Dedicated trace-safe KV rollback control buffer [scrub_start, scrub_end, ...].
        self.kv_ctrl = make_kv_ctrl(self.device, 0, 0, chips=self.chips)
        self._committed_pos = 0
        self._written_end = 0
        self._pending_scrub = (0, 0)
        self._fast_head_vloc = 0
        self.last_hidden = None
        self._own_last_hidden = False

        self._trace = None
        self._trace_in = None
        self._trace_out = None
        self._trace_failed = False
        self._trace_replays = 0

    def _load_hidden_norm(self, weight, kind: str) -> None:
        import ttnn
        from tensix_runner import ops

        self.hidden_norm = kind
        if kind == "one":
            self.hnorm = ops.norm_weight(self.device, weight, offset=1.0)
            return
        scale = (weight.float() + 1).to(torch.bfloat16).reshape(1, 1, self.cfg.hc_count, self.cfg.dim)

        def upload(x):
            return ttnn.as_tensor(x.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)

        self.hnorm = upload(scale)  # one row per stream, for the decode step
        self.hnorm_rows = [upload(scale[:, :, i:i + 1]) for i in range(self.cfg.hc_count)]  # for the rows of a prompt

    def _norm_each(self, x, scale):
        """RMS norm of every row on its own, then its stream's weight."""
        import ttnn
        from tensix_runner import ops

        normed = ops.rms_norm(x, None, self.cfg.eps)
        out = ttnn.multiply(normed, scale, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        return out

    def _embed_from_ids(self, tok_ids_dev):
        import ttnn
        from tensix_runner import ops

        e = ttnn.embedding(
            tok_ids_dev, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        n, local_d = e.shape[-2], e.shape[-1]
        e4 = ttnn.reshape(e, (1, 1, n, local_d))
        if self.chips > 1:
            e_full = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4)
            e4 = e_full
        return ops.rows(e4, 1)

    def _to_4streams(self, row_1xh):
        import ttnn

        e_rm = ttnn.to_layout(row_1xh, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(row_1xh)
        h_rm = ttnn.concat([e_rm] * self.cfg.hc_count, dim=2)
        ttnn.deallocate(e_rm)
        hyper = ttnn.to_layout(h_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(h_rm)
        return hyper

    def _collapse_4streams(self, hyper, *, pending=None):
        import ttnn
        from tensix_runner import ops
        from .qwen38_runner import _decode_mega_l1

        if self.hc_mixer.mega_k is not None:
            if pending is not None:
                _prev_hc, prev_y, prev_inj = pending
                mixed, _, h_new = _decode_mega_l1(
                    self.hc_mixer, hyper, branch_out=ops.rows(prev_y, 1), inject_col=prev_inj, next_is_mega=False
                )
                ttnn.deallocate(hyper)
                ttnn.deallocate(prev_y)
                ttnn.deallocate(prev_inj)
                return mixed, h_new
            mixed, _, _ = _decode_mega_l1(self.hc_mixer, hyper, next_is_mega=False)
            return mixed, hyper

        if pending is not None:
            prev_hc, prev_y, prev_inj = pending
            hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
        normed = self.hc_mixer.decode_pre(hyper)
        mixed = self.hc_mixer.decode_mix(normed)
        ttnn.deallocate(normed)
        return mixed, hyper

    def _join(self, hidden, emb):
        import ttnn
        from tensix_runner import ops
        from tensix_runner.models.qwen4_moe import _4h_to_flat_decode, _flat_decode_to_4h
        from . import bh_tp4_ops as tp4

        en = tp4.fast_rms_norm(emb, self.enorm, self.cfg.eps, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(emb)
        if self.hidden_norm == "each":
            hn4 = self._norm_each(hidden, self.hnorm)
        else:
            flat = _4h_to_flat_decode(hidden, self.cfg.hc_count, self.cfg.dim)
            hn = ops.rms_norm(flat, self.hnorm, self.cfg.eps)
            ttnn.deallocate(flat)
            hn4 = _flat_decode_to_4h(hn, self.cfg.hc_count, self.cfg.dim)
            ttnn.deallocate(hn)
        e = ops.rows(tp4.local_linear(en, self.fc_embedding, "hifi4"), 1)
        ttnn.deallocate(en)
        h = ops.rows(tp4.local_linear(hn4, self.fc_hidden, "hifi4"), self.cfg.hc_count)
        ttnn.deallocate(hn4)
        e4 = self._to_4streams(e)
        out = ttnn.add(h, e4)
        ttnn.deallocate(h)
        ttnn.deallocate(e4)
        return out

    def _join_prompt(self, streams, emb):
        """The join of _join for all rows of a prompt piece. Frees emb, keeps the four streams."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        t, dim = int(emb.shape[-2]), self.cfg.dim
        en = ops.rms_norm(emb, self.enorm, self.cfg.eps)
        ttnn.deallocate(emb)
        e = ops.rows(tp4.local_linear(en, self.fc_embedding, "hifi4"), t)
        ttnn.deallocate(en)
        hn = None
        if self.hidden_norm == "one":
            flat = ttnn.concat(list(streams), dim=3)
            hn = ops.rms_norm(flat, self.hnorm, self.cfg.eps)  # one RMS over all four streams of a row
            ttnn.deallocate(flat)
        out = []
        for s in range(self.cfg.hc_count):
            if hn is None:
                part = self._norm_each(streams[s], self.hnorm_rows[s])
            else:
                part = ttnn.slice(hn, [0, 0, 0, s * dim], [1, 1, t, (s + 1) * dim])
            h = ops.rows(tp4.local_linear(part, self.fc_hidden, "hifi4"), t)
            ttnn.deallocate(part)
            out.append(ttnn.add(h, e))
            ttnn.deallocate(h)
        if hn is not None:
            ttnn.deallocate(hn)
        ttnn.deallocate(e)
        return tuple(out)

    def _pick_token_device(self, mixed):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4

        row1 = ops.rows(mixed, 1)
        if isinstance(self.lm_head, (tp4._FLWeight, tp4._DRWeight)):
            top_m16, v_loc = tp4.lm_head_fast_top1(
                row1, self.lm_head, self.chips, ops.fidelity_for(self.head_format)
            )
            if top_m16 is not None:
                ttnn.deallocate(mixed)
                self._fast_head_vloc = v_loc
                return top_m16
        self._fast_head_vloc = 0
        logits = tp4.lm_head_linear(row1, self.lm_head, self.chips, ops.fidelity_for(self.head_format))
        ttnn.deallocate(mixed)
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        top = ttnn.argmax(rm, dim=3)
        ttnn.deallocate(rm)
        return top

    def _draft_body(self, hidden_in, tok_ids_in, cur, idx, kv_ctrl):
        import ttnn

        # 1. Scrub any rejected MTP KV rows inside the same trace (no-op when scrub_start >= scrub_end).
        kv_rollback(self.attn.kv.k, self.attn.kv.v, kv_ctrl, self.attn.kv.table(1))

        # 2. Embed token and join with hidden state.
        emb = self._embed_from_ids(tok_ids_in)
        layer_in = self._join(hidden_in, emb)

        # 3. Run layer 48 (full attention with its own PagedKV + 512-expert BFP4 MoE).
        cos, sin = self.stage.rope.decode(idx, self.stage.mcs["rope"])
        can_defer = self.hc_mixer.mega_k is not None
        if can_defer:
            hyper, pending = self.layer.decode(
                layer_in, cos, sin, cur, self.stage.mcs, None, pending_inject=None, defer_inject=True
            )
        else:
            hyper = self.layer.decode(
                layer_in, cos, sin, cur, self.stage.mcs, None, pending_inject=None, defer_inject=False
            )
            pending = None
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        mixed, next_hidden = self._collapse_4streams(hyper, pending=pending)

        # 4. Pick draft token on device using the full NPU LM head.
        tok_dev = self._pick_token_device(mixed)
        return tok_dev, next_hidden

    def _prepare_token_ids(self, token, dst_buf=None):
        import ttnn

        if isinstance(token, int):
            if dst_buf is None:
                return self.stage._make_ids_tensor([token], device=True)
            host_ids = self.stage._make_ids_tensor([token], device=False)
            ttnn.copy_host_to_device_tensor(host_ids, dst_buf)
            return dst_buf
        # Device token tensor (e.g. [1, 1, 1, 16] uint32 RM from lm_head_fast_top1).
        return extract_token_id_32(token, out=dst_buf)

    def _consume_pending_scrub(self) -> tuple[int, int]:
        start, end = self._pending_scrub
        self._pending_scrub = (0, 0)
        return start, end

    def prefill(self, streams, next_tokens: list[int], start: int, *, last: bool) -> None:
        """Take over one prompt piece: `streams` are the backbone's four streams before its mixer, `next_tokens` the
        token after each row. The last piece has one token less than rows, because its last row waits for the first
        generated token: that row goes to `last_hidden`, for draft(last_hidden, token, position of the row).

        Only the keys and values of the prompt matter here. Nobody reads the layer's output for these rows, so its
        experts don't run."""
        require_mtp_draft_enabled("Qwen38MTPDrafter.prefill")
        import ttnn

        if start == 0:
            self._committed_pos = self._written_end = 0
            self._pending_scrub = (0, 0)
        n, t = len(next_tokens), int(streams[0].shape[-2])
        if n + int(last) > t:
            raise ValueError(f"Qwen38MTPDrafter.prefill: {n + int(last)} rows in a piece of {t}")
        if start != self._written_end:
            raise ValueError(f"Qwen38MTPDrafter.prefill: piece at {start}, but {self._written_end} rows are written")
        if n:
            tok = self.stage._make_ids_tensor(list(next_tokens) + [0] * (t - n), device=True)
            emb = self.stage._embed_from_ids(tok, t)
            ttnn.deallocate(tok)
            joined = self._join_prompt(streams, emb)
            mixed, inject = self.layer.attn_hc.prefill(joined)
            for x in (*joined, *inject):
                ttnn.deallocate(x)
            cos, sin = prefill_rope(self.stage.rope, start, t)
            out = self.attn.prefill(mixed, cos, sin, n, **({"pos_start": start} if start else {}))
            for x in (mixed, cos, sin, out):
                ttnn.deallocate(x)
        self._written_end = self._committed_pos = start + n
        if last:
            rows = [one_row(ttnn.clone(s), n, layout=ttnn.ROW_MAJOR_LAYOUT) for s in streams]
            hyper = ttnn.concat(rows, dim=2)
            for x in rows:
                ttnn.deallocate(x)
            if self._own_last_hidden and self.last_hidden is not None:
                ttnn.deallocate(self.last_hidden)
            self.last_hidden = ttnn.to_layout(hyper, ttnn.TILE_LAYOUT)
            self._own_last_hidden = True
            ttnn.deallocate(hyper)

    def draft(self, hidden, token, position: int):
        """Draft one token on device at `position` given `hidden` and accepted/prior `token`.

        Returns a device uint32 tensor holding the picked draft token ID in word 0 and updates
        `self.last_hidden` on device for optional autoregressive second-draft chaining (R = 3).
        """
        require_mtp_draft_enabled("Qwen38MTPDrafter.draft")
        import ttnn

        pos_int = int(position)
        if not (0 <= pos_int < self.max_seq):
            raise ValueError(f"Qwen38MTPDrafter.draft: position {pos_int} outside 0..{self.max_seq - 1}")
        scrub_start, scrub_end = self._consume_pending_scrub()

        if self.use_trace and not self._trace_failed:
            if self._trace is None:
                try:
                    hidden_buf = ttnn.clone(hidden)
                    tok_buf = self._prepare_token_ids(token)
                    cur_buf, idx_buf = self.stage.position(pos_int, device=True)
                    write_kv_ctrl(self.kv_ctrl, scrub_start, scrub_end, chips=self.chips)
                    self._trace_in = [hidden_buf, tok_buf, cur_buf, idx_buf, self.kv_ctrl]

                    # 1st step eager: warms all kernels and executes step at position.
                    tok_eager, h_eager = self._draft_body(*self._trace_in)
                    self._written_end = max(self._written_end, pos_int + 1)
                    self.last_hidden = h_eager
                    self._own_last_hidden = True

                    # Capture one fixed trace (does not advance device state).
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._trace = tid
                    try:
                        self._trace_out = self._draft_body(*self._trace_in)
                    finally:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    return tok_eager
                except Exception as exc:
                    print(f"  [MTP TRACE FALLBACK -> EAGER] {exc}", flush=True)
                    self.release_trace()
                    self._trace_failed = True
                    if "tok_eager" in locals():
                        return tok_eager
                    raise
            else:
                hidden_buf, tok_buf, cur_buf, idx_buf, kv_ctrl_buf = self._trace_in
                if hidden is not hidden_buf:
                    ttnn.copy(hidden, hidden_buf)
                self._prepare_token_ids(token, dst_buf=tok_buf)
                cur_h, idx_h = self.stage.position(pos_int, device=False)
                ttnn.copy_host_to_device_tensor(cur_h, cur_buf)
                ttnn.copy_host_to_device_tensor(idx_h, idx_buf)
                write_kv_ctrl(kv_ctrl_buf, scrub_start, scrub_end, chips=self.chips)
                ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
                self._trace_replays += 1
                self._written_end = max(self._written_end, pos_int + 1)
                tok_out, h_out = self._trace_out
                if self._own_last_hidden and self.last_hidden is not None and self.last_hidden is not hidden:
                    ttnn.deallocate(self.last_hidden)
                self.last_hidden = h_out
                self._own_last_hidden = False
                return tok_out

        # Eager path (used when use_trace=False or TT_METAL_SLOW_DISPATCH_MODE / ttsim).
        tok_ids = self._prepare_token_ids(token)
        cur, idx = self.stage.position(pos_int, device=True)
        write_kv_ctrl(self.kv_ctrl, scrub_start, scrub_end, chips=self.chips)
        tok_dev, h_next = self._draft_body(hidden, tok_ids, cur, idx, self.kv_ctrl)
        ttnn.deallocate(tok_ids)
        ttnn.deallocate(cur)
        ttnn.deallocate(idx)
        self._written_end = max(self._written_end, pos_int + 1)
        if self._own_last_hidden and self.last_hidden is not None and self.last_hidden is not hidden:
            ttnn.deallocate(self.last_hidden)
        self.last_hidden = h_next
        self._own_last_hidden = True
        return tok_dev

    def rollback(self, to_pos: int, *, immediate: bool = False) -> tuple[int, int]:
        """Roll back MTP's own KV cache to `to_pos` after rejected draft(s).

        By default queues [to_pos, prev_written_end) into the next traced draft() call so zero
        extra programs are launched. Set immediate=True to scrub the KV cache right away.
        """
        require_mtp_draft_enabled("Qwen38MTPDrafter.rollback")
        pos_int = int(to_pos)
        if not (0 <= pos_int <= self.max_seq):
            raise ValueError(f"Qwen38MTPDrafter.rollback: to_pos {pos_int} outside 0..{self.max_seq}")
        prev_end = self._written_end
        self._committed_pos = pos_int
        self._written_end = pos_int
        if pos_int >= prev_end:
            return (pos_int, pos_int)

        if immediate:
            write_kv_ctrl(self.kv_ctrl, pos_int, prev_end, chips=self.chips)
            kv_rollback(self.attn.kv.k, self.attn.kv.v, self.kv_ctrl, self.attn.kv.table(1))
            self._pending_scrub = (0, 0)
            return (pos_int, prev_end)

        cur_s, cur_e = self._pending_scrub
        if cur_s < cur_e:
            self._pending_scrub = (min(cur_s, pos_int), max(cur_e, prev_end))
        else:
            self._pending_scrub = (pos_int, prev_end)
        return self._pending_scrub

    def commit(self, new_pos: int) -> None:
        """Advance committed KV watermark after accepted draft(s)."""
        require_mtp_draft_enabled("Qwen38MTPDrafter.commit")
        pos_int = int(new_pos)
        self._committed_pos = pos_int
        self._written_end = max(self._written_end, pos_int)

    def read_token(self, tok_dev) -> int:
        """Read the draft token ID picked on device (4 bytes from chip 0)."""
        import ttnn
        from . import bh_tp4_ops as tp4

        if self._fast_head_vloc > 0:
            return tp4.read_picked_token(tok_dev, self.chips)
        t = ttnn.get_device_tensors(tok_dev)[0] if self.chips > 1 else tok_dev
        return int(ttnn.to_torch(t).reshape(-1)[0].item()) & 0xFFFFFFFF

    def reset_kv(self) -> None:
        """Zero MTP's dedicated PagedKV cache and reset watermarks (for a new request)."""
        require_mtp_draft_enabled("Qwen38MTPDrafter.reset_kv")
        import ttnn

        for buf in (self.attn.kv.k, self.attn.kv.v):
            z = ttnn.zeros_like(buf)
            ttnn.copy(z, buf)
            ttnn.deallocate(z)
        self._committed_pos = 0
        self._written_end = 0
        self._pending_scrub = (0, 0)

    def release_trace(self) -> None:
        import ttnn

        if self._trace is not None:
            try:
                ttnn.release_trace(self.device, self._trace)
            except Exception:
                pass
            self._trace = None
        if self._trace_in is not None:
            for t in self._trace_in:
                if t is self.kv_ctrl:
                    continue
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            self._trace_in = None
        if self._trace_out is not None:
            for t in self._trace_out:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            self._trace_out = None
            if not self._own_last_hidden:
                self.last_hidden = None
