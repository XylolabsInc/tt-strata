#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 48-Layer 4-Chip Blackhole Strata Runner for Qwen/Qwen3.8-Flash-Next (qwen4_exp).

Supports BOTH:
  - --mode tp2pp2 : 2 x MeshShape(1, 2) (Board A [0,1]: L0..14 + embed + INT4-b32 PLE 8+8;
                    Board B [2,3]: L15..47 + hc_mixer + lm_head) + 1 x 20 KiB SHM hop (~26.1 / 26.4 GiB/chip).
  - --mode pp4    : 4 x single-chip p150 (Chip 0: L0..5 + embed + INT2-b32 PLE; Chips 1..3: 14L each + head)
                    + 3 x 20 KiB SHM hops (max 25.4 GiB/chip).

100% on-NPU compute: embed, PLE hash+gather+conv, mHC, GDN, FullAttn, router top-10, Strata BFP4_R MoE (EP2/EP1),
shared SwiGLU, hc_mixer, lm_head, and argmax all run on Blackhole silicon. Host only relays token IDs & 20 KiB stage tensors.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import threading
import time

import numpy as np
import torch

from tt_strata.kernels.upload_check import checks_uploads
from ..kernels import ccl
from ..kernels._source import path_in_use
from ..kernels.host_memory import WeightsFile
from . import kept_trace, paths as _paths, server_stop
from .decode_options import enable_measured
from .prompt_pieces import attend_paged, one_row, prefill_rope, prompt_lengths, prompt_pieces, warm_up_steps
from .trace_inputs import cached_decode_inputs
from .trace_stats import trace_stats

_paths.ensure_kernels_on_path()
TILE = 32
PREFIX = "model.language_model."
MD_DIR = _paths.mesh_graph_descriptor_dir()


def chip_sensors() -> dict[int, str]:
    """{chip_id: hwmon power1_input path}, matched through PCI device of /dev/tenstorrent/N."""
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


def read_board_power_w() -> dict[int, float]:
    out = {}
    for n, p in sorted(chip_sensors().items()):
        try:
            out[n] = round(int(Path(p).read_text().strip()) / 1e6, 1)
        except Exception:
            pass
    return out


class PowerSampler(threading.Thread):
    """4 Hz hwmon power/temp/voltage sampler matching QuietBox telemetry."""

    def __init__(self, hz: float = 4.0):
        super().__init__(daemon=True)
        self.hz = hz
        self.sensors = chip_sensors()
        self.samples: list[tuple[float, dict[int, float]]] = []
        self.temps: list[tuple[float, dict[int, float]]] = []
        self._stop_ev = threading.Event()

    def run(self):
        while not self._stop_ev.is_set():
            t = time.perf_counter()
            row_w, row_c = {}, {}
            for n, p in self.sensors.items():
                try:
                    row_w[n] = int(Path(p).read_text().strip()) / 1e6
                    tp = Path(p).parent / "temp1_input"
                    if tp.exists():
                        row_c[n] = int(tp.read_text().strip()) / 1e3
                except Exception:
                    pass
            if row_w:
                self.samples.append((t, row_w))
            if row_c:
                self.temps.append((t, row_c))
            self._stop_ev.wait(1.0 / self.hz)

    def stop_and_summarize(self, t0: float, t1: float, tokens: int) -> dict:
        self._stop_ev.set()
        self.join(timeout=2.0)
        win = [r for ts, r in self.samples if t0 <= ts <= t1]
        if not win and self.samples:
            win = [self.samples[-1][1]]
        per_chip = {}
        for c in sorted(self.sensors):
            vals = [r[c] for r in win if c in r]
            if vals:
                per_chip[c] = round(sum(vals) / len(vals), 2)
        total_w = round(sum(per_chip.values()), 2)
        dt = max(t1 - t0, 1e-6)
        energy_j_per_tok = round((total_w * dt) / max(tokens, 1), 3)
        temps_c = {}
        t_win = [r for ts, r in self.temps if t0 <= ts <= t1]
        if t_win:
            for c in sorted(self.sensors):
                vals = [r[c] for r in t_win if c in r]
                if vals:
                    temps_c[c] = round(max(vals), 1)
        return {
            "samples": len(win),
            "per_chip_w": per_chip,
            "total_w": total_w,
            "energy_j_per_tok": energy_j_per_tok,
            "max_temp_c": temps_c,
        }


def _concat_chunked(tensors: list, dim: int = 2, chunk: int = 16):
    """Concatenate arbitrarily many tensors along dim in safe chunks (avoids TT-NN input limits)."""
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
                merged = ttnn.concat(grp, dim=dim)
                for g in grp:
                    ttnn.deallocate(g)
                nxt.append(merged)
        cur = nxt
    return cur[0]


def dram_usage_summary(dev) -> dict:
    import ttnn

    try:
        view = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        banks = int(dev.dram_grid_size().x * dev.dram_grid_size().y)
        alloc_gb = (view.total_bytes_allocated_per_bank * banks) / (1024**3)
        free_gb = (view.total_bytes_free_per_bank * banks) / (1024**3)
        largest_gb = (view.largest_contiguous_bytes_free_per_bank * banks) / (1024**3)
        return {
            "banks": banks,
            "allocated_gib": round(alloc_gb, 3),
            "free_gib": round(free_gb, 3),
            "largest_free_gib": round(largest_gb, 3),
        }
    except Exception as e:
        return {"error": str(e)}


class Qwen38Store:
    """Export interface over a packed Qwen3.8 store directory compatible with qwen4_moe.py."""

    def __init__(self, store_dir: str | Path, fmt: str = "bfp8", head_fmt: str = "bfp8"):
        self.root = Path(store_dir)
        self.cfg_raw = json.loads((self.root / "config.json").read_text())
        self.text_config = self.cfg_raw["text_config"]
        self.prefix = PREFIX
        self.embed_name = PREFIX + "embed_tokens.weight"
        self.head_name = "lm_head.weight"
        self.head_format = head_fmt
        self._handles: dict[str, object] = {}

        _mhc_fmt = os.environ.get("STRATA_MHC_FMT", "").strip().lower()
        _dense_fmt = os.environ.get("STRATA_DENSE_FMT", "").strip().lower()
        class _DefaultFormats(dict):
            def __missing__(self_d, key):
                nm = key[1] if isinstance(key, tuple) and len(key) > 1 else str(key)
                if _mhc_fmt and ("input_mix_weight_down" in nm or "input_mix_weight_up" in nm):
                    return _mhc_fmt
                if _dense_fmt and (
                    nm.startswith("linear_attn.") or nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
                ):
                    return _dense_fmt
                return fmt

        self.formats = _DefaultFormats()

    def _open_file(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = WeightsFile(sp)
        return self._handles[sp]

    def get(self, key: str) -> torch.Tensor:
        if ".layers." in key:
            after = key.split(".layers.", 1)[1]
            lay = int(after.split(".", 1)[0])
            f = self._open_file(self.root / f"dense/layer_{lay:02d}.safetensors")
            return f.get_tensor(key)
        f = self._open_file(self.root / "dense/global.safetensors")
        return f.get_tensor(key)

    def expert_path(self, layer: int) -> Path:
        return self.root / f"experts/layer_{layer:02d}.bfp4.bin"

    def ple_dir(self) -> Path:
        return self.root / "ple"


def make_qwen38_config(ex: Qwen38Store):
    _maybe_override_mega_cpb()
    from tensix_runner.models import qwen4_moe

    tc = dict(ex.text_config)
    real_k = int(tc["num_experts_per_tok"])
    tc["num_experts_per_tok"] = min(real_k, 8)
    if tc.get("eos_token_id") is None:
        tc["eos_token_id"] = ex.cfg_raw.get("eos_token_id", 248044)
    c = qwen4_moe.Config(tc)
    c.moe.k = real_k
    return c


class PleLayer160:
    """Layer-1 PLE (ple_head_dim=160) using PleTable160 (INT4-b32 8+8 TP2 or INT2-b32 16H PP4) + exact conv ring."""

    def __init__(self, model, layer_id: int, is_int4: bool):
        import ttnn
        from tensix_runner import ops
        from tensix_runner.models import qwen4_moe
        from tt_strata.kernels.ple_gather_160 import PleTable160

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.dim = c.dim
        self.hc_count = c.hc_count
        self.eps = c.eps
        self.ngram_size = c.ngram_size
        self.heads_per_ngram = c.heads_per_ngram
        self.eos_token_id = c.eos_token_id
        self.dilation = c.ple_dilation
        self.conv_k = c.ple_conv_kernel_size
        self.state_len = c.ple_conv_state_len
        self.prev_context = None
        self.ple_fused_k = model.opt_kernels.ple_fused

        p = f"{ex.prefix}layers.{layer_id}.ple."
        ep = p + "ple_embedding."
        self.multipliers = ex.get(ep + "layer_multipliers").to(torch.int64)
        self.vocab_sizes = ex.get(ep + "ngram_heads_vocab_sizes").to(torch.int64)
        self.offsets = ex.get(ep + "ngram_heads_offsets").to(torch.int64)

        self.table = PleTable160.from_store(
            dev, ex.ple_dir(), self.multipliers, self.vocab_sizes, self.offsets, self.eos_token_id,
            is_int4=is_int4, chips=model.chips,
        )

        self.key_fmt = ex.formats[(layer_id, "ple.key_proj")]
        self.val_fmt = ex.formats[(layer_id, "ple.value_proj")]
        from . import bh_tp4_ops as tp4
        self.key_proj = tp4.replicated_matrix(dev, ex.get(p + "key_proj.weight"), self.key_fmt, model.chips)
        self.value_proj = tp4.replicated_matrix(dev, ex.get(p + "value_proj.weight"), self.val_fmt, model.chips)

        nk = ex.get(p + "norm_key.weight")
        nq = ex.get(p + "norm_query.weight")
        nc = ex.get(p + "norm_conv.weight")
        self.norm_k_streams = [ops.norm_weight(dev, nk[s * self.dim : (s + 1) * self.dim], offset=1.0) for s in range(self.hc_count)]
        self.norm_q_streams = [ops.norm_weight(dev, nq[s * self.dim : (s + 1) * self.dim], offset=1.0) for s in range(self.hc_count)]
        self.norm_c_streams = [ops.norm_weight(dev, nc[s * self.dim : (s + 1) * self.dim], offset=1.0) for s in range(self.hc_count)]

        self.gamma_key = qwen4_moe._as_tile_4h(dev, nk, 1.0)
        self.gamma_query = qwen4_moe._as_tile_4h(dev, nq, 1.0)
        self.gamma_conv = qwen4_moe._as_tile_4h(dev, nc, 1.0)

        cw = ex.get(p + "conv1d.weight").float().reshape(self.hc_count, self.dim, self.conv_k)
        self.conv_taps_streams = [
            [
                ttnn.as_tensor(
                    cw[s, :, j].to(torch.bfloat16).reshape(1, 1, 1, self.dim).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for j in range(self.conv_k)
            ]
            for s in range(self.hc_count)
        ]
        self.conv_taps_4h = [
            ttnn.as_tensor(
                cw[:, :, j].to(torch.bfloat16).reshape(1, 1, self.hc_count, self.dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for j in range(self.conv_k)
        ]
        self.conv_ring = [
            ttnn.zeros([1, 1, self.hc_count, self.dim], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(self.state_len)
        ]

    def _conv_prefill_stream(self, history_rm, s: int, t: int):
        """Dilated causal convolution of t rows; history_rm holds the state_len rows before them first."""
        import ttnn
        acc = None
        for j in range(self.conv_k):
            shift = (self.conv_k - 1 - j) * self.dilation
            first = self.state_len - shift
            part = ttnn.slice(history_rm, [0, 0, first, 0], [1, 1, first + t, self.dim])
            shifted = ttnn.to_layout(part, ttnn.TILE_LAYOUT)
            ttnn.deallocate(part)
            term = ttnn.multiply(shifted, self.conv_taps_streams[s][j])
            ttnn.deallocate(shifted)
            if acc is None:
                acc = term
            else:
                nxt = ttnn.add(acc, term)
                ttnn.deallocate(acc); ttnn.deallocate(term)
                acc = nxt
        return ttnn.silu(acc)

    def prefill(self, streams, tokens: list[int], real_n: int, *, pos_start: int = 0):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tensix_runner.models import qwen4_moe

        dev = self.model.device
        t = streams[0].shape[-2]
        row_ids, next_prev = qwen4_moe.ngram_row_ids(
            tokens[:real_n], self.multipliers, self.vocab_sizes, self.offsets,
            eos_token_id=self.eos_token_id, ngram_size=self.ngram_size, heads_per_ngram=self.heads_per_ngram,
            prev_context=self.prev_context if pos_start else None,
        )
        self.prev_context = next_prev
        self.table.reset_history(next_prev)

        if t > real_n:
            row_ids = torch.cat([row_ids, torch.zeros((t - real_n, 16), dtype=torch.int64)], dim=0)
        is_mesh = self.model.chips > 1
        ids_dev = ttnn.from_torch(
            row_ids.to(torch.int32).reshape(1, 1, t, 16).contiguous(),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **({"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if is_mesh else {}),
        )
        emb = self.table.gather_prefill(ids_dev, t)
        ttnn.deallocate(ids_dev)

        key_all = tp4.local_linear(emb, self.key_proj, ops.fidelity_for(self.key_fmt))
        val = tp4.local_linear(emb, self.value_proj, ops.fidelity_for(self.val_fmt))
        ttnn.deallocate(emb)

        inv_sqrt_h = 1.0 / math.sqrt(self.dim)
        # The rows before this piece, oldest first: what the previous piece left, or zeros.
        rings_rm = [ttnn.to_layout(r, ttnn.ROW_MAJOR_LAYOUT) if pos_start else None for r in self.conv_ring]
        history_streams, out_streams = [], []
        for s in range(self.hc_count):
            k_s = ttnn.slice(key_all, [0, 0, 0, s * self.dim], [1, 1, t, (s + 1) * self.dim])
            kn = ops.rms_norm(k_s, self.norm_k_streams[s], self.eps)
            ttnn.deallocate(k_s)
            qn = ops.rms_norm(streams[s], self.norm_q_streams[s], self.eps)
            prod = ttnn.multiply(kn, qn)
            ttnn.deallocate(kn); ttnn.deallocate(qn)
            dot = ttnn.sum(prod, dim=3, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
            ttnn.deallocate(prod)
            raw_g = ttnn.multiply(dot, inv_sqrt_h)
            ttnn.deallocate(dot)
            mag = ttnn.sqrt(ttnn.clamp(ttnn.abs(raw_g), min=1e-6))
            sig_g = ttnn.sigmoid(ttnn.multiply(mag, ttnn.sign(raw_g)))
            ttnn.deallocate(raw_g); ttnn.deallocate(mag)
            gated = ttnn.multiply(val, sig_g)
            ttnn.deallocate(sig_g)

            gn = ops.rms_norm(gated, self.norm_c_streams[s], self.eps)
            gn_rm = ttnn.to_layout(gn, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(gn)
            if pos_start:
                olds = [ttnn.slice(r, [0, 0, s, 0], [1, 1, s + 1, self.dim]) for r in rings_rm]
                before = ttnn.concat(olds, dim=2)
                for r in olds:
                    ttnn.deallocate(r)
            else:
                before = ttnn.zeros(
                    [1, 1, self.state_len, self.dim], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            history = ttnn.concat([before, gn_rm], dim=2)
            ttnn.deallocate(before); ttnn.deallocate(gn_rm)
            history_streams.append(history)

            conv_s = self._conv_prefill_stream(history, s, t)
            delta = ttnn.add(gated, conv_s)
            ttnn.deallocate(gated); ttnn.deallocate(conv_s)
            updated = ttnn.add(streams[s], delta)
            ttnn.deallocate(delta); ttnn.deallocate(streams[s])
            out_streams.append(updated)

        ttnn.deallocate(key_all); ttnn.deallocate(val)

        for r in rings_rm:
            if r is not None:
                ttnn.deallocate(r)
        for slot in range(self.state_len):
            r = real_n + slot  # the last state_len rows up to the last real one, counted in the history
            rows_4 = [ttnn.slice(history_streams[s], [0, 0, r, 0], [1, 1, r + 1, self.dim]) for s in range(self.hc_count)]
            ring_rm = ttnn.concat(rows_4, dim=2)
            for rt in rows_4:
                ttnn.deallocate(rt)
            ring_tile = ttnn.to_layout(ring_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(ring_rm)
            ttnn.copy(ring_tile, self.conv_ring[slot])
            ttnn.deallocate(ring_tile)
        for history in history_streams:
            ttnn.deallocate(history)
        return tuple(out_streams)

    def decode(self, hyper, tok_u32_dev):
        import ttnn
        from tensix_runner import ops
        from tensix_runner.models import qwen4_moe

        emb = ops.rows(self.table.gather_decode(tok_u32_dev), 1)
        from . import bh_tp4_ops as tp4
        key_flat = ops.rows(tp4.local_linear(emb, self.key_proj, ops.fidelity_for(self.key_fmt)), 1)
        val_row = ops.rows(tp4.local_linear(emb, self.value_proj, ops.fidelity_for(self.val_fmt)), 1)
        ttnn.deallocate(emb)

        if self.ple_fused_k is not None:
            sig_g = self.ple_fused_k.ple_gate_fused(key_flat, hyper, self.gamma_key, self.gamma_query, eps=self.eps)
            ttnn.deallocate(key_flat)
            out = self.ple_fused_k.ple_conv_ring_add_fused(
                hyper, val_row, sig_g, self.gamma_conv, self.conv_taps_4h, self.conv_ring, eps=self.eps, out_mem=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(val_row); ttnn.deallocate(sig_g); ttnn.deallocate(hyper)
            return out

        key_4h = qwen4_moe._flat_decode_to_4h(key_flat, self.hc_count, self.dim)
        ttnn.deallocate(key_flat)
        kn_u = ops.rms_norm(key_4h, None, self.eps); ttnn.deallocate(key_4h)
        kn = ttnn.multiply(kn_u, self.gamma_key); ttnn.deallocate(kn_u)
        qn_u = ops.rms_norm(hyper, None, self.eps)
        qn = ttnn.multiply(qn_u, self.gamma_query); ttnn.deallocate(qn_u)
        prod = ttnn.multiply(kn, qn); ttnn.deallocate(kn); ttnn.deallocate(qn)
        dot = ttnn.sum(prod, dim=3, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
        ttnn.deallocate(prod)
        raw_g = ttnn.multiply(dot, 1.0 / math.sqrt(self.dim)); ttnn.deallocate(dot)
        mag = ttnn.sqrt(ttnn.clamp(ttnn.abs(raw_g), min=1e-6))
        sig_g = ttnn.sigmoid(ttnn.multiply(mag, ttnn.sign(raw_g)))
        ttnn.deallocate(raw_g); ttnn.deallocate(mag)

        gated = qwen4_moe._outer_4x1_1xh(sig_g, val_row)
        ttnn.deallocate(sig_g); ttnn.deallocate(val_row)
        gn_u = ops.rms_norm(gated, None, self.eps)
        gn = ttnn.multiply(gn_u, self.gamma_conv); ttnn.deallocate(gn_u)

        acc = ttnn.multiply(gn, self.conv_taps_4h[3])
        for tap_idx, ring_idx in ((0, 0), (1, 3), (2, 6)):
            term = ttnn.multiply(self.conv_ring[ring_idx], self.conv_taps_4h[tap_idx])
            nxt = ttnn.add(acc, term)
            ttnn.deallocate(acc); ttnn.deallocate(term)
            acc = nxt
        conv_act = ttnn.silu(acc); ttnn.deallocate(acc)
        for s in range(self.state_len - 1):
            ttnn.copy(self.conv_ring[s + 1], self.conv_ring[s])
        ttnn.copy(gn, self.conv_ring[self.state_len - 1])
        ttnn.deallocate(gn)

        delta = ttnn.add(gated, conv_act); ttnn.deallocate(gated); ttnn.deallocate(conv_act)
        out = ttnn.add(hyper, delta); ttnn.deallocate(delta); ttnn.deallocate(hyper)
        return out


class BlackholeQwen38GDN:
    """Head-Parallel TP2/TP4 Qwen3.8 GatedDeltaNet (sigmoid output gate) with folded-conv gdn_verify fast path!

    Cuts 3 CCLs/layer -> 1 single reduce_sum_mesh at out_proj, fuses [q|k|v|z] into 1 local matmul,
    fuses [a_pad|b_pad] into 1 tiny local matmul, folds conv+L2+GDN+sigmoid-RMSNorm into 1 single
    fast-path kernel on H_loc=4 k-heads / HV_loc=12 v-heads per chip, and supports chunked R=28 prefill!
    """

    def __init__(self, model, i: int):
        import ttnn
        from . import bh_tp4_ops as tp4

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.dev = dev
        self.chips = int(model.chips)
        assert c.k_heads % self.chips == 0 and c.v_heads % self.chips == 0
        self.kh_loc = c.k_heads // self.chips
        self.vh_loc = c.v_heads // self.chips
        self.kd_loc = self.kh_loc * c.k_dim
        self.vd_loc = self.vh_loc * c.v_dim
        self.conv_loc = 2 * self.kd_loc + self.vd_loc
        self.eps = c.eps

        p = f"{ex.prefix}layers.{i}.linear_attn."
        f = ex.formats
        self.qkv_fmt = f[(i, "linear_attn.in_proj_qkv")]
        self.ab_fmt = f[(i, "linear_attn.in_proj_a")]
        self.out_fmt = f[(i, "linear_attn.out_proj")]
        g = ex.get

        kd_full = c.k_heads * c.k_dim
        vd_full = c.v_heads * c.v_dim
        wqkv_raw = g(p + "in_proj_qkv.weight")  # [2*kd_full + vd_full, H]
        w_q = wqkv_raw[:kd_full]
        w_k = wqkv_raw[kd_full : 2 * kd_full]
        w_v = wqkv_raw[2 * kd_full :]
        w_z = g(p + "in_proj_z.weight")  # [vd_full, H]
        # Per-chip padded [a_r_32 | b_r_32]
        wa_full = g(p + "in_proj_a.weight")  # [v_heads, H]
        wb_full = g(p + "in_proj_b.weight")  # [v_heads, H]
        pad_v = ((self.vh_loc + TILE - 1) // TILE) * TILE
        self.pad_v = pad_v
        ab_chunks = []
        a_neg_full = -g(p + "A_log").float().exp()
        dt_bias_full = g(p + "dt_bias").float()
        a_neg_pad = []
        dt_bias_pad = []
        for r in range(self.chips):
            a0, a1 = r * self.vh_loc, (r + 1) * self.vh_loc
            ap = torch.zeros((pad_v, c.dim), dtype=wa_full.dtype); ap[: self.vh_loc] = wa_full[a0:a1]
            bp = torch.zeros((pad_v, c.dim), dtype=wb_full.dtype); bp[: self.vh_loc] = wb_full[a0:a1]
            ab_chunks.append(torch.cat([ap, bp], dim=0).T.contiguous())
            anp = torch.zeros(pad_v, dtype=torch.float32); anp[: self.vh_loc] = a_neg_full[a0:a1]
            dbp = torch.zeros(pad_v, dtype=torch.float32); dbp[: self.vh_loc] = dt_bias_full[a0:a1]
            a_neg_pad.append(anp)
            dt_bias_pad.append(dbp)
        from tensix_runner import weights as tr_weights
        ab_ranks_nk = [x.T.contiguous() for x in ab_chunks]
        self.fuse_ab = (os.environ.get("STRATA_GDN_FUSE_AB", "0") == "1" and self.pad_v == 32 and self.qkv_fmt == self.ab_fmt)
        if self.fuse_ab:
            self.ab_tile_off = (self.conv_loc + self.vd_loc) // TILE
            w_ranks_all = []
            for r in range(self.chips):
                k0, k1 = r * self.kd_loc, (r + 1) * self.kd_loc
                v0, v1 = r * self.vd_loc, (r + 1) * self.vd_loc
                w_ranks_all.append(torch.cat([w_q[k0:k1], w_k[k0:k1], w_v[v0:v1], w_z[v0:v1], ab_ranks_nk[r]], dim=0).contiguous())
            self.w_qkvz = tp4.sharded_col_ranks(dev, w_ranks_all, self.qkv_fmt, self.chips, force_stock=True)
            self.w_ab = None
        else:
            self.ab_tile_off = 0
            # Chip r holds [q_r | k_r | v_r | z_r] -> 1 single local linear (2560 -> 4096 on TP4), 0 CCLs!
            self.w_qkvz, _ = tp4.sharded_col_fused_matrix(dev, [w_q, w_k, w_v, w_z], self.qkv_fmt, self.chips)
            fl_ab = tp4._pack_fl_ranks(dev, ab_ranks_nk, self.ab_fmt, self.chips, replicated=False, sharded_col=True)
            if fl_ab is not None:
                self.w_ab = fl_ab
            else:
                self.w_ab = ttnn.as_tensor(
                    torch.cat(ab_chunks, dim=-1).contiguous(),
                    dtype=tr_weights.dtype(self.ab_fmt), layout=ttnn.TILE_LAYOUT,
                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
                )
        self.a_neg_loc = ttnn.as_tensor(
            torch.cat(a_neg_pad, dim=0).reshape(1, 1, 1, self.chips * pad_v).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
        )
        self.dt_bias_loc = ttnn.as_tensor(
            torch.cat(dt_bias_pad, dim=0).reshape(1, 1, 1, self.chips * pad_v).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
        )
        self.a_neg_rm = ttnn.as_tensor(
            torch.stack(a_neg_pad, dim=0).reshape(1, 1, self.chips, pad_v).contiguous(),
            dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=2),
        )
        self.dt_bias_rm = ttnn.as_tensor(
            torch.stack(dt_bias_pad, dim=0).reshape(1, 1, self.chips, pad_v).contiguous(),
            dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=2),
        )

        # Row-parallel out_proj [vd_loc, H] per chip -> 1 single reduce_sum_mesh!
        self.w_out = tp4.sharded_row_matrix(dev, g(p + "out_proj.weight"), self.out_fmt, self.chips)

        # Per-rank conv taps [conv_loc, 4] + registered sharded fold taps for single-dispatch gdn_verify!
        cw_full = g(p + "conv1d.weight").float().reshape(2 * kd_full + vd_full, c.conv)
        qc = cw_full[:kd_full]
        kc = cw_full[kd_full : 2 * kd_full]
        vc = cw_full[2 * kd_full :]
        cw_ranks = []
        for r in range(self.chips):
            k0, k1 = r * self.kd_loc, (r + 1) * self.kd_loc
            v0, v1 = r * self.vd_loc, (r + 1) * self.vd_loc
            cw_ranks.append(torch.cat([qc[k0:k1], kc[k0:k1], vc[v0:v1]], dim=0).contiguous())
        rep_kw = tp4.rep_kw(dev, self.chips)
        self.conv_state_3d = ttnn.from_torch(
            torch.zeros((1, 3, self.conv_loc), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, **rep_kw,
        )
        self.conv_taps_3d = [
            ttnn.as_tensor(
                torch.cat([cwr[:, j] for cwr in cw_ranks], dim=0).to(torch.bfloat16).reshape(1, 1, self.chips * self.conv_loc).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
            for j in range(c.conv)
        ]
        tp4.register_sharded_gdn_fold_taps(dev, self.conv_taps_3d, cw_ranks, self.kh_loc, self.vh_loc, c.k_dim, c.v_dim)

        self.norm_3d = ttnn.as_tensor(
            g(p + "norm.weight").float().to(torch.bfloat16).reshape(1, 1, c.v_dim).expand(1, TILE, c.v_dim).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, **rep_kw,
        )
        self.state = ttnn.from_torch(
            torch.zeros((1, self.vh_loc, c.k_dim, c.v_dim), dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, **rep_kw,
        )

    def _gates_local(self, h, rows: int):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        if rows == 1 and self.pad_v == 32 and os.environ.get("STRATA_FAST_AUX", "0") == "1":
            from tt_strata.kernels import bh_fast_aux
            ab = tp4.local_linear(h, self.w_ab, ops.fidelity_for(self.ab_fmt), mc=ttnn.L1_MEMORY_CONFIG)
            gdec, beta = bh_fast_aux.gdn_gates_fused_sfpu(ab, self.dt_bias_loc, self.a_neg_loc)
            ttnn.deallocate(ab)
            return ttnn.reshape(gdec, (1, 1, 32)), ttnn.reshape(beta, (1, 1, 32))
        ab = tp4.local_linear(h, self.w_ab, ops.fidelity_for(self.ab_fmt))
        a = ttnn.slice(ab, [0, 0, 0, 0], [1, 1, rows, self.pad_v])
        b = ttnn.slice(ab, [0, 0, 0, self.pad_v], [1, 1, rows, 2 * self.pad_v])
        ttnn.deallocate(ab)
        af = ttnn.typecast(a, ttnn.float32); ttnn.deallocate(a)
        sp = ttnn.softplus(ttnn.add(af, self.dt_bias_loc)); ttnn.deallocate(af)
        gdec = ttnn.multiply(sp, self.a_neg_loc); ttnn.deallocate(sp)
        beta = ttnn.sigmoid(ttnn.typecast(b, ttnn.float32)); ttnn.deallocate(b)
        return ttnn.reshape(gdec, (1, rows, self.pad_v)), ttnn.reshape(beta, (1, rows, self.pad_v))

    def _run_verify_chunk(self, qkvz_c, gdec_c, beta_c, R: int, *, is_prefill: bool):
        import ttnn
        _paths.ensure_kernels_on_path("gated_delta")
        import gdn_verify

        c = self.model.cfg
        qkvz_3d = ttnn.reshape(qkvz_c, (1, R, int(qkvz_c.shape[-1])))
        extra_kw = {}
        if (not is_prefill) and R == 1 and os.environ.get("STRATA_GDN_FAST", "0") == "1":
            extra_kw = {"fast": True, "state_ring": 2}
        return gdn_verify.gated_delta_verify(
            qkvz_3d, gdec_c, beta_c, self.state, None if is_prefill else [],
            num_heads=self.kh_loc, num_v_heads=self.vh_loc,
            head_k_dim=c.k_dim, head_v_dim=c.v_dim,
            cols=(0, self.kd_loc // TILE, (2 * self.kd_loc) // TILE),
            a_col=0, b_col=0,
            raw_gates=None,
            gate=qkvz_3d, gate_col=self.conv_loc // TILE,
            norm_weight=self.norm_3d, norm_eps=self.eps,
            out_dtype=ttnn.bfloat16,
            conv=(self.conv_state_3d, self.conv_taps_3d, None, None),
            output_gate_type="sigmoid",
            **extra_kw,
        )

    def init_state_ring(self, R: int, *, ctrl=None):
        """Allocate an (R + 1)-slot state and conv ring for traced multi-row verify (off unless STRATA_GDN_RING_VERIFY=1)."""
        if os.environ.get("STRATA_GDN_RING_VERIFY", "0") != "1":
            raise RuntimeError("init_state_ring requires STRATA_GDN_RING_VERIFY=1")
        import ttnn
        from tt_strata.kernels.gdn_ring_verify import GDNStateRing

        old = getattr(self, "_state_ring", None)
        if old is not None:
            old.deallocate_extra()
            if getattr(old, "_owns_ctrl", False) and old.ctrl is not ctrl:
                ttnn.deallocate(old.ctrl)
        ring = GDNStateRing(
            self.model.device, R, self.state, self.conv_state_3d, chips=self.chips, ctrl=ctrl
        )
        self._state_ring = ring
        return ring

    def _run_verify_ring(self, qkvz_c, gdec_c, beta_c, R: int, ctrl=None):
        """Run R-row GDN verify with rollback ring (only active when STRATA_GDN_RING_VERIFY=1)."""
        if os.environ.get("STRATA_GDN_RING_VERIFY", "0") != "1":
            raise RuntimeError("_run_verify_ring requires STRATA_GDN_RING_VERIFY=1")
        import ttnn
        from tt_strata.kernels.gdn_ring_verify import gated_delta_ring_verify

        ring = getattr(self, "_state_ring", None)
        if ring is None or ring.R != R:
            ring = self.init_state_ring(R, ctrl=ctrl)
        c = self.model.cfg
        qkvz_3d = ttnn.reshape(qkvz_c, (1, R, int(qkvz_c.shape[-1])))
        return gated_delta_ring_verify(
            qkvz_3d, gdec_c, beta_c, ring.states, ctrl if ctrl is not None else ring.ctrl,
            num_heads=self.kh_loc, num_v_heads=self.vh_loc,
            head_k_dim=c.k_dim, head_v_dim=c.v_dim,
            cols=(0, self.kd_loc // TILE, (2 * self.kd_loc) // TILE),
            a_col=0, b_col=0,
            raw_gates=None,
            gate=qkvz_3d, gate_col=self.conv_loc // TILE,
            norm_weight=self.norm_3d, norm_eps=self.eps,
            out_dtype=ttnn.bfloat16,
            conv_ring=(ring.conv_states, self.conv_taps_3d, None),
            state_prefetch=2,
            output_gate_type="sigmoid",
        )

    def decode_verify_ring(self, h, R: int, ctrl=None):
        """Multi-row traced verify path for GDN (off by default; requires STRATA_GDN_RING_VERIFY=1)."""
        if os.environ.get("STRATA_GDN_RING_VERIFY", "0") != "1":
            raise RuntimeError("decode_verify_ring requires STRATA_GDN_RING_VERIFY=1")
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        hr = ops.rows(h, R)
        if self.fuse_ab:
            w_qkvz_tot = self.conv_loc + self.vd_loc
            qkvzab = ops.rows(tp4.local_linear(hr, self.w_qkvz, ops.fidelity_for(self.qkv_fmt)), R)
            qkvz = ttnn.slice(qkvzab, [0, 0, 0, 0], [1, 1, R, w_qkvz_tot])
            a = ttnn.slice(qkvzab, [0, 0, 0, w_qkvz_tot], [1, 1, R, w_qkvz_tot + self.pad_v])
            b = ttnn.slice(qkvzab, [0, 0, 0, w_qkvz_tot + self.pad_v], [1, 1, R, w_qkvz_tot + 2 * self.pad_v])
            ttnn.deallocate(qkvzab)
            af = ttnn.typecast(a, ttnn.float32); ttnn.deallocate(a)
            a_plus = ttnn.add(af, self.dt_bias_loc); ttnn.deallocate(af)
            sp = ttnn.softplus(a_plus); ttnn.deallocate(a_plus)
            gdec = ttnn.reshape(ttnn.multiply(sp, self.a_neg_loc), (1, R, self.pad_v)); ttnn.deallocate(sp)
            bf = ttnn.typecast(b, ttnn.float32); ttnn.deallocate(b)
            beta = ttnn.reshape(ttnn.sigmoid(bf), (1, R, self.pad_v)); ttnn.deallocate(bf)
        else:
            qkvz = ops.rows(tp4.local_linear(hr, self.w_qkvz, ops.fidelity_for(self.qkv_fmt)), R)
            gdec, beta = self._gates_local(hr, R)
        o_3d = self._run_verify_ring(qkvz, gdec, beta, R, ctrl=ctrl)
        ttnn.deallocate(qkvz); ttnn.deallocate(gdec); ttnn.deallocate(beta)
        y_part = tp4.local_linear(ttnn.reshape(o_3d, (1, 1, R, self.vd_loc)), self.w_out, ops.fidelity_for(self.out_fmt), mc=sm.ccl_mem_cfg())
        ttnn.deallocate(o_3d)
        return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), R)

    def decode(self, h, cos, sin, pos, mcs, *, defer_reduce: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        h1 = ops.rows(h, 1)
        if self.fuse_ab:
            from tt_strata.kernels import bh_fast_aux
            qkvz = ops.rows(tp4.local_linear(h1, self.w_qkvz, ops.fidelity_for(self.qkv_fmt), mc=ttnn.L1_MEMORY_CONFIG), 1)
            gdec0, beta0 = bh_fast_aux.gdn_gates_fused_sfpu(qkvz, self.dt_bias_loc, self.a_neg_loc, ab_tile_off=self.ab_tile_off)
            gdec = ttnn.reshape(gdec0, (1, 1, 32))
            beta = ttnn.reshape(beta0, (1, 1, 32))
        else:
            qkvz = ops.rows(tp4.local_linear(h1, self.w_qkvz, ops.fidelity_for(self.qkv_fmt)), 1)
            gdec, beta = self._gates_local(h1, 1)
        o_3d = self._run_verify_chunk(qkvz, gdec, beta, 1, is_prefill=False)
        ttnn.deallocate(qkvz); ttnn.deallocate(gdec); ttnn.deallocate(beta)
        if defer_reduce:
            y_pack = tp4.local_linear_packed(ttnn.reshape(o_3d, (1, 1, 1, self.vd_loc)), self.w_out, ops.fidelity_for(self.out_fmt))
            ttnn.deallocate(o_3d)
            return sm.gather_packed_for_mhc(y_pack, self.chips, already_packed=True)
        y_part = tp4.local_linear(ttnn.reshape(o_3d, (1, 1, 1, self.vd_loc)), self.w_out, ops.fidelity_for(self.out_fmt), mc=sm.ccl_mem_cfg())
        ttnn.deallocate(o_3d)
        return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), 1)

    def prefill(self, h, cos, sin, real_n: int, *, pos_start: int = 0):
        """All padded rows run, because the kernels are compiled for the number of rows; they leave the state alone."""
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from .prompt_pieces import set_padded_rows

        if pos_start == 0:
            z_st = ttnn.zeros_like(self.state); ttnn.copy(z_st, self.state); ttnn.deallocate(z_st)
            z_cs = ttnn.zeros_like(self.conv_state_3d); ttnn.copy(z_cs, self.conv_state_3d); ttnn.deallocate(z_cs)
            ring = getattr(self, "_state_ring", None)
            if ring is not None:
                ring.set_active_slot(0)

        t_pad = int(h.shape[-2])
        if self.fuse_ab:
            w_qkvz_tot = self.conv_loc + self.vd_loc
            qkvzab = tp4.local_linear(h, self.w_qkvz, ops.fidelity_for(self.qkv_fmt))
            qkvz_all = ttnn.slice(qkvzab, [0, 0, 0, 0], [1, 1, t_pad, w_qkvz_tot])
            a = ttnn.slice(qkvzab, [0, 0, 0, w_qkvz_tot], [1, 1, t_pad, w_qkvz_tot + self.pad_v])
            b = ttnn.slice(qkvzab, [0, 0, 0, w_qkvz_tot + self.pad_v], [1, 1, t_pad, w_qkvz_tot + 2 * self.pad_v])
            ttnn.deallocate(qkvzab)
            af = ttnn.typecast(a, ttnn.float32); ttnn.deallocate(a)
            sp = ttnn.softplus(ttnn.add(af, self.dt_bias_loc)); ttnn.deallocate(af)
            gdec_all = ttnn.reshape(ttnn.multiply(sp, self.a_neg_loc), (1, t_pad, self.pad_v)); ttnn.deallocate(sp)
            beta_all = ttnn.reshape(ttnn.sigmoid(ttnn.typecast(b, ttnn.float32)), (1, t_pad, self.pad_v)); ttnn.deallocate(b)
        else:
            qkvz_all = tp4.local_linear(h, self.w_qkvz, ops.fidelity_for(self.qkv_fmt))
            gdec_all, beta_all = self._gates_local(h, t_pad)

        w_tot = self.conv_loc + self.vd_loc
        # Log decay 0 and step 0: a padded row neither decays nor updates the state.
        gdec_4d, beta_4d = set_padded_rows(
            [ttnn.reshape(gdec_all, (1, 1, t_pad, self.pad_v)), ttnn.reshape(beta_all, (1, 1, t_pad, self.pad_v))],
            real_n, 0.0, self.model.device, self.chips,
        )
        direct_rows = (
            os.environ.get("STRATA_Q38_PP_GDN", "1" if self.chips == 4 else "0") == "1" and t_pad == real_n == 512
            and (w_tot, self.pad_v) == (4096, 32)
            and (qkvz_all.dtype, gdec_4d.dtype, beta_4d.dtype) == (ttnn.bfloat16, ttnn.float32, ttnn.float32)
            and all(t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
                    for t in (qkvz_all, gdec_4d, beta_4d))
        )
        conv_after = None
        if direct_rows:
            from tt_strata.kernels.bh_fast_aux import q38_gdn_rows
            path_in_use("STRATA_Q38_PP_GDN")
        else:
            qkvz_rm = ttnn.to_layout(qkvz_all, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(qkvz_all)
            if real_n < t_pad:
                # The convolution's memory: the last three real rows, which may reach back into the piece before.
                before = ttnn.to_layout(ttnn.reshape(self.conv_state_3d, (1, 1, 3, self.conv_loc)), ttnn.ROW_MAJOR_LAYOUT)
                conv_rows = ttnn.slice(qkvz_rm, [0, 0, 0, 0], [1, 1, t_pad, self.conv_loc])
                rows_rm = ttnn.concat([before, conv_rows], dim=2); ttnn.deallocate(before); ttnn.deallocate(conv_rows)
                last_rm = ttnn.slice(rows_rm, [0, 0, real_n, 0], [1, 1, real_n + 3, self.conv_loc]); ttnn.deallocate(rows_rm)
                conv_after = ttnn.reshape(ttnn.to_layout(last_rm, ttnn.TILE_LAYOUT), (1, 3, self.conv_loc)); ttnn.deallocate(last_rm)
            gdec_rm = ttnn.to_layout(gdec_4d, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(gdec_4d)
            beta_rm = ttnn.to_layout(beta_4d, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(beta_4d)

        o_rm_chunks = []
        CHUNK = 28
        for s0 in range(0, t_pad, CHUNK):
            s1 = min(t_pad, s0 + CHUNK)
            R = s1 - s0
            if direct_rows:
                qc, gc, bc = q38_gdn_rows(qkvz_all, gdec_4d, beta_4d, s0, R)
            else:
                qc = ttnn.to_layout(ttnn.slice(qkvz_rm, [0, 0, s0, 0], [1, 1, s1, w_tot]), ttnn.TILE_LAYOUT)
                gc = ttnn.reshape(ttnn.to_layout(ttnn.slice(gdec_rm, [0, 0, s0, 0], [1, 1, s1, self.pad_v]), ttnn.TILE_LAYOUT), (1, R, self.pad_v))
                bc = ttnn.reshape(ttnn.to_layout(ttnn.slice(beta_rm, [0, 0, s0, 0], [1, 1, s1, self.pad_v]), ttnn.TILE_LAYOUT), (1, R, self.pad_v))
            o_3d = self._run_verify_chunk(qc, gc, bc, R, is_prefill=True)
            ttnn.deallocate(qc); ttnn.deallocate(gc); ttnn.deallocate(bc)
            o_rm_chunks.append(ttnn.to_layout(ttnn.reshape(o_3d, (1, 1, R, self.vd_loc)), ttnn.ROW_MAJOR_LAYOUT))
            ttnn.deallocate(o_3d)
        for t in ((qkvz_all, gdec_4d, beta_4d) if direct_rows else (qkvz_rm, gdec_rm, beta_rm)):
            ttnn.deallocate(t)

        if conv_after is not None:
            ttnn.copy(conv_after, self.conv_state_3d); ttnn.deallocate(conv_after)
        o_rm = _concat_chunked(o_rm_chunks, dim=2, chunk=16)
        o_tile = ttnn.to_layout(o_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(o_rm)
        y_part = tp4.local_linear(o_tile, self.w_out, ops.fidelity_for(self.out_fmt)); ttnn.deallocate(o_tile)
        return ops.rows(tp4.reduce_sum_mesh(y_part, self.chips), t_pad)



def _maybe_override_mega_cpb():
    ov = os.environ.get("STRATA_MEGA_CPB", "").strip()
    if not ov:
        return
    cpb_ov = int(ov)
    from tensix_runner.models import qwen4_moe as _qm
    _orig_pick = _qm._pick_mega_grid
    def _patched_pick(dram_banks, wt, lr_t, *, use_combine=True):
        if dram_banks >= 8 and wt == 80 and cpb_ov in (2, 3, 4):
            return (8, cpb_ov)
        return _orig_pick(dram_banks, wt, lr_t, use_combine=use_combine)
    _qm._pick_mega_grid = _patched_pick


def _fused_ccl_mhc_enabled(chips: int, *, fast_kernels: bool = False) -> bool:
    """Fuse packed all-gather directly into mhc_mega_op(branch_ranks=chips)."""
    default = chips == 4 and fast_kernels and os.environ.get("STRATA_PACK_DECODE_CCL") != "0"
    return (
        chips in (1, 2, 4)
        and os.environ.get("STRATA_QWEN38_FUSED_CCL_MHC", "1" if default else "0") == "1"
        and os.environ.get("STRATA_MHC_L1", "1") == "1"
    )


def _decode_mega_l1(hc, hyper, *, branch_out=None, inject_col=None, next_is_mega: bool = False, branch_ranks: int = 0):
    """Wave-4 L1-chained mhc_mega_op (zero DRAM round-trips for mixed/inject/hyper across mega->mega layers)."""
    import ttnn
    if os.environ.get("STRATA_MHC_L1", "1") != "1":
        if branch_ranks:
            raise ValueError(f"_decode_mega_l1: branch_ranks={branch_ranks} requires STRATA_MHC_L1=1")
        return hc.decode_mega(hyper, branch_out=branch_out, inject_col=inject_col)
    m = hc.model.cfg.moe
    l1_hyper = bool(next_is_mega)
    live_out = bool(hc.use_combine and next_is_mega)
    return hc.mega_k.mhc_mega_op(
        hyper,
        hc.mega_gamma,
        hc.mega_w_down,
        hc.mega_w_up,
        branch_out=branch_out,
        inject_col=inject_col,
        use_combine=hc.use_combine,
        eps=hc.eps,
        lowrank=hc.lowrank,
        out_mem=ttnn.L1_MEMORY_CONFIG,
        hyper_mem=ttnn.L1_MEMORY_CONFIG if l1_hyper else ttnn.DRAM_MEMORY_CONFIG,
        inject_mem=ttnn.L1_MEMORY_CONFIG if next_is_mega else ttnn.DRAM_MEMORY_CONFIG,
        router_sk=None,
        ids_out=None,
        w_out=None,
        router_e=m.experts,
        router_k=m.k,
        router_slot_id=m.experts,
        banks=hc.mega_banks,
        cores_per_bank=hc.mega_cpb,
        pack128=True,
        dual_noc_comm=True,
        fast_topk=2,
        live_face=True,
        local_const=True,
        live_out=live_out,
        **({"branch_ranks": int(branch_ranks)} if branch_ranks else {}),
    )


class BlackholeQwen38GatedAttnTP4:
    """TP4-sharded Gated Full Attention for Qwen3.8-Flash-Next (24Q/2KV -> 6Q/1KV per chip, 1 CCL, gated_join L1)."""

    def __init__(self, model, i: int):
        import ttnn
        from tensix_runner import ops, weights as tr_weights
        from tensix_runner.models import qwen35
        from . import bh_tp4_ops as tp4

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.chips = int(model.chips)
        assert c.heads % self.chips == 0
        self.heads_loc = c.heads // self.chips
        if c.kv_heads % self.chips == 0:
            self.kv_heads_loc = c.kv_heads // self.chips
            kv_map = [r * self.kv_heads_loc for r in range(self.chips)]
        else:
            assert self.chips % c.kv_heads == 0
            self.kv_heads_loc = 1
            kv_map = [(r * c.kv_heads) // self.chips for r in range(self.chips)]

        p = f"{ex.prefix}layers.{i}.self_attn."
        self.qkv_fmt = ex.formats[(i, "self_attn.q_proj")]
        self.o_fmt = ex.formats[(i, "self_attn.o_proj")]
        d, perm = c.head_dim, model.perm
        qg = ex.get(p + "q_proj.weight").reshape(c.heads, 2, d, -1)
        q_full = qwen35.permute_heads(qg[:, 0].reshape(c.heads * d, -1), d, perm)
        gate_full = qg[:, 1].reshape(c.heads * d, -1).contiguous()
        k_full = qwen35.permute_heads(ex.get(p + "k_proj.weight"), d, perm)
        v_full = ex.get(p + "v_proj.weight")

        qd_loc = self.heads_loc * d
        kvd_loc = self.kv_heads_loc * d
        per_rank_nk = []
        for r in range(self.chips):
            q_r = q_full[r * qd_loc : (r + 1) * qd_loc]
            g_r = gate_full[r * qd_loc : (r + 1) * qd_loc]
            kv0 = kv_map[r] * d
            k_r = k_full[kv0 : kv0 + kvd_loc]
            v_r = v_full[kv0 : kv0 + kvd_loc]
            per_rank_nk.append(torch.cat([q_r, g_r, k_r, v_r], dim=0).contiguous())
        flw = tp4._pack_fl_ranks(dev, per_rank_nk, self.qkv_fmt, self.chips, replicated=False, sharded_col=True)
        if flw is not None:
            self.wqkv_fused = flw
        else:
            wt = torch.cat([x.T.contiguous() for x in per_rank_nk], dim=-1).contiguous()
            mesh_kw = (
                {}
                if (self.chips <= 1 and os.environ.get("STRATA_Q38_MTP_DRAFT", "0") == "1")
                else {"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)}
            )
            self.wqkv_fused = ttnn.as_tensor(
                wt,
                dtype=tr_weights.dtype(self.qkv_fmt),
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **mesh_kw,
            )
        self.wo = tp4.sharded_row_matrix(dev, ex.get(p + "o_proj.weight"), self.o_fmt, self.chips)

        qn_raw = ex.get(p + "q_norm.weight")[perm]
        kn_raw = ex.get(p + "k_norm.weight")[perm]
        self.q_norm = model.offset_norm(qn_raw)
        self.k_norm = model.offset_norm(kn_raw)
        self.q_norm_tile = ttnn.as_tensor(
            (qn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.k_norm_tile = ttnn.as_tensor(
            (kn_raw.float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, d).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kv = qwen35.PagedKV(dev, self.kv_heads_loc, d, model.max_seq)
        k_shape = list(self.kv.k.shape)
        ttnn.deallocate(self.kv.k); ttnn.deallocate(self.kv.v)
        self.kv.k = ttnn.zeros(k_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.kv.v = ttnn.zeros(k_shape, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.prep_kv = model.opt_kernels.attn_prep_kv
        self.attn_prep_mod = None
        if os.environ.get("STRATA_WAVE4_KERNELS", "0") == "1":
            _paths.ensure_kernels_on_path("attention")
            try:
                import prep as _attn_prep
                self.attn_prep_mod = _attn_prep
            except Exception:
                self.attn_prep_mod = None

    def prefill(self, h, cos, sin, n, *, pos_start: int = 0):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        c = self.model.cfg
        t = int(h.shape[-2])
        qd = self.heads_loc * c.head_dim
        kvd = self.kv_heads_loc * c.head_dim
        raw = tp4.local_linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt))
        q_part = ttnn.slice(raw, [0, 0, 0, 0], [1, 1, t, qd])
        gate = ttnn.slice(raw, [0, 0, 0, qd], [1, 1, t, 2 * qd])
        kv_part = ttnn.slice(raw, [0, 0, 0, 2 * qd], [1, 1, t, 2 * qd + 2 * kvd])
        ttnn.deallocate(raw)
        qkv = ttnn.concat([q_part, kv_part], dim=3)
        ttnn.deallocate(q_part); ttnn.deallocate(kv_part)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=self.heads_loc, num_kv_heads=self.kv_heads_loc,
            transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(qkv)
        qn = ops.rms_norm(q, self.q_norm, c.eps); ttnn.deallocate(q)
        kn = ops.rms_norm(k, self.k_norm, c.eps); ttnn.deallocate(k)
        q = ttnn.experimental.rotary_embedding_hf(qn, cos, sin, is_decode_mode=False); ttnn.deallocate(qn)
        k = ttnn.experimental.rotary_embedding_hf(kn, cos, sin, is_decode_mode=False); ttnn.deallocate(kn)
        k8 = ttnn.typecast(k, ttnn.bfloat8_b)
        v8 = ttnn.typecast(v, ttnn.bfloat8_b)
        a = attend_paged(
            self.kv, q, k, v, pos_start, fill=(k8, v8), scale=1.0 / math.sqrt(c.head_dim),
            compute_kernel_config=ops.compute_config("hifi4"),
            program_config=ops.sdpa_config(self.model.device),
        )
        ttnn.deallocate(k8); ttnn.deallocate(v8)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        o = ttnn.experimental.nlp_concat_heads(a, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        y = ttnn.multiply(gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
        ttnn.deallocate(gate); ttnn.deallocate(o)
        out_loc = tp4.local_linear(y, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(y)
        return ops.rows(sm.reduce_sum_mesh(out_loc, self.chips), t)

    def decode(self, h, cos, sin, pos, mcs, *, defer_reduce: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        c = self.model.cfg
        raw = tp4.local_linear(h, self.wqkv_fused, ops.fidelity_for(self.qkv_fmt), ttnn.L1_MEMORY_CONFIG)
        q_dram, gate_l1 = self.prep_kv.attn_prep_kv(
            raw, self.q_norm_tile, self.k_norm_tile, cos, sin,
            self.kv.k, self.kv.v, pos, self.kv.table(1),
            kv_src=None, eps=c.eps, heads=self.heads_loc, kv_heads=self.kv_heads_loc,
            head_dim=c.head_dim, rotary_dim=c.head_dim, q_then_gate=True, batch4=True,
        )
        ttnn.deallocate(raw)
        a = self.kv.attend(q_dram, pos, 1.0 / math.sqrt(c.head_dim), ops.compute_config("hifi4"), 1)
        ttnn.deallocate(q_dram)
        if self.attn_prep_mod is not None:
            y = self.attn_prep_mod.gated_join(
                a, gate_l1, heads=self.heads_loc, head_dim=c.head_dim,
                gate_mode="vector", memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(a); ttnn.deallocate(gate_l1)
        else:
            a = ttnn.to_memory_config(a, mcs["sdpa_out"])
            o = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=self.heads_loc)
            ttnn.deallocate(a)
            o = ops.rows(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG), 1)
            gate = ttnn.to_memory_config(gate_l1, ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(gate_l1)
            y = ttnn.multiply(gate, o, input_tensor_a_activations=[ttnn.UnaryOpType.SIGMOID])
            ttnn.deallocate(gate); ttnn.deallocate(o)
        if defer_reduce:
            y_pack = tp4.local_linear_packed(y, self.wo, ops.fidelity_for(self.o_fmt))
            ttnn.deallocate(y)
            return sm.gather_packed_for_mhc(y_pack, self.chips, already_packed=True)
        out_loc = tp4.local_linear(y, self.wo, ops.fidelity_for(self.o_fmt), mc=sm.ccl_mem_cfg())
        ttnn.deallocate(y)
        return ops.rows(sm.reduce_sum_mesh(out_loc, self.chips), 1)


class StrataBFP4MoELayer:
    """100% on-NPU router (top-10) + Strata BFP4_R MoE (EP2 on chips=2, EP1 on chips=1) + BFP8 shared SwiGLU."""

    def __init__(self, model, layer_id: int):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

        ex, dev, c = model.export, model.device, model.cfg
        self.model = model
        self.dim = c.dim
        self.k = c.moe.k
        self.chips = model.chips
        p = f"{ex.prefix}layers.{layer_id}.mlp."

        rw_eh = ex.get(p + "gate.weight")
        sg_w = ex.get(p + "shared_expert_gate.weight")
        rw = rw_eh.T.contiguous()
        is_mesh = self.chips > 1
        from . import bh_tp4_ops as tp4
        self.router_sg_fl = None
        self.router_fl = None
        self.router = None
        self.router_fused_k = None
        self.router_sk = None
        if os.environ.get("STRATA_FAST_ROUTER", "0") == "1" and os.environ.get("STRATA_FAST_AUX", "0") == "1":
            sg_pad = torch.zeros((TILE, int(rw_eh.shape[1])), dtype=torch.float32)
            sg_pad[0] = sg_w.float().reshape(-1)
            w_rsg = torch.cat([rw_eh.float(), sg_pad], dim=0).contiguous()
            self.router_sg_fl = tp4.replicated_fl_router_matrix(dev, w_rsg, self.chips, fmt="bf16")
            self.sg_tile_off = int(rw_eh.shape[0]) // TILE
        else:
            self.sg_tile_off = 0
            self.router_fl = tp4.replicated_matrix(dev, rw_eh.float(), "bf16", self.chips) if os.environ.get("STRATA_FAST_AUX", "0") == "1" else None
            self.router = None if self.router_fl is not None else ttnn.as_tensor(
                rw, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **({"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if is_mesh else {}),
            )
            rf = model.opt_kernels.router_fused
            if rf is not None:
                try:
                    self.router_sk = rf.pack_router_splitk(dev, rw_eh, shared_gate=None, cores_per_bank=2)
                    self.router_fused_k = rf
                except (ValueError, RuntimeError):
                    self.router_sk = None
                    self.router_fused_k = None
        self.shared_gate = tp4.replicated_matrix(dev, sg_w, "bf16", self.chips)
        w_sh_g = ex.get(p + "shared_expert.gate_proj.weight")
        w_sh_u = ex.get(p + "shared_expert.up_proj.weight")
        w_sh_d = ex.get(p + "shared_expert.down_proj.weight")
        self.megatron_shared = (self.chips > 1 and int(w_sh_g.shape[0]) % (TILE * self.chips) == 0)
        if self.megatron_shared:
            self.shared_mlp = tp4.MegatronSwiGLU(
                dev, w_sh_g, w_sh_u, w_sh_d, fmt="bfp8", chips=self.chips,
            )
        else:
            self.shared_mlp = ops.SwiGLU(
                dev, w_sh_g, w_sh_u, w_sh_d, ["bfp8", "bfp8", "bfp8"],
            )
        self.fuse_shared = (
            os.environ.get("STRATA_FUSED_SHARED", "0") == "1"
            and self.router_sg_fl is not None
            and int(w_sh_g.shape[0]) == c.moe.width
            and (self.k + 1) <= 16
        )
        extra_exps = [(w_sh_g, w_sh_u, w_sh_d, layer_id % max(self.chips, 1))] if self.fuse_shared else None
        self.P = sm.pack_layer_from_bfp4_store(
            dev, ex.expert_path(layer_id), H=c.dim, I=c.moe.width, E=c.moe.experts,
            chips=self.chips, dn_cpb=int(os.environ.get("STRATA_DN_CPB", "10")),
            extra_bfp4_experts=extra_exps,
        )

    def _route_row(self, x_row):
        """100% on-NPU router for a single [1, 1, 1, H] token row -> (ids_rm [1,1,1,32] u16 L1, w_rm [1,1,1,32] bf16 L1)."""
        import ttnn
        from tensix_runner import ops

        dev = self.model.device
        if self.router_fused_k is not None:
            ids_l1 = ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, 1, TILE)), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
            )
            w_l1 = ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, 1, TILE)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
            )
            self.router_fused_k.moe_router_fused(
                x_row, self.router_sk, ids_l1, w_l1, e=self.model.cfg.moe.experts, k=self.k, slot_id=None, cores_per_bank=2
            )
            return ids_l1, w_l1
        if getattr(self, "router_sg_fl", None) is not None and os.environ.get("STRATA_FAST_AUX", "0") == "1":
            from . import bh_tp4_ops as tp4
            from tt_strata.kernels import bh_fast_aux
            logits_sg = tp4.local_linear(x_row, self.router_sg_fl, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
            ids_l1, w_l1 = bh_fast_aux.softmax_topk_router(logits_sg, E=self.model.cfg.moe.experts, top_k=self.k, real_n=1)
            ttnn.deallocate(logits_sg)
            return ids_l1, w_l1
        if getattr(self, "router_fl", None) is not None and os.environ.get("STRATA_FAST_AUX", "0") == "1":
            from . import bh_tp4_ops as tp4
            from tt_strata.kernels import bh_fast_aux
            logits = tp4.local_linear(x_row, self.router_fl, "hifi4", out32=True)
            ids_l1, w_l1 = bh_fast_aux.softmax_topk_router(logits, E=self.model.cfg.moe.experts, top_k=self.k, real_n=1)
            ttnn.deallocate(logits)
            return ids_l1, w_l1

        logits = ttnn.linear(
            x_row, self.router, dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=dev),
        )
        probs = ttnn.softmax(logits, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4"))
        ttnn.deallocate(logits)
        top_p, top_ids = ttnn.topk(probs, k=self.k, dim=-1, largest=True, sorted=True, stable=True)
        ttnn.deallocate(probs)
        top_p = ttnn.fill_implicit_tile_padding(top_p, 0.0)
        denom = ttnn.sum(top_p, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
        norm_p = ttnn.typecast(ttnn.div(top_p, denom), ttnn.bfloat16)
        ttnn.deallocate(top_p); ttnn.deallocate(denom)
        ids_u16 = ttnn.typecast(top_ids, ttnn.uint16)
        ttnn.deallocate(top_ids)

        ids_rm_raw = ttnn.to_layout(ids_u16, ttnn.ROW_MAJOR_LAYOUT)
        w_rm_raw = ttnn.to_layout(norm_p, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(ids_u16); ttnn.deallocate(norm_p)
        if ids_rm_raw.shape[-1] < 32:
            pad_w = 32 - ids_rm_raw.shape[-1]
            ids_pad = ttnn.pad(ids_rm_raw, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0)
            w_pad = ttnn.pad(w_rm_raw, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0.0)
            ttnn.deallocate(ids_rm_raw); ttnn.deallocate(w_rm_raw)
        else:
            ids_pad, w_pad = ids_rm_raw, w_rm_raw
        ids_l1 = ttnn.to_memory_config(ids_pad, ttnn.L1_MEMORY_CONFIG)
        w_l1 = ttnn.to_memory_config(w_pad, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(ids_pad); ttnn.deallocate(w_pad)
        return ids_l1, w_l1

    def _run_routed_row(self, x_row, *, reduce: bool = True, out_mc=None, ids_w=None, k_override: int | None = None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        ids_l1, w_l1 = ids_w if ids_w is not None else self._route_row(x_row)
        _x_own_l1 = (x_row.memory_config().buffer_type != ttnn.BufferType.L1)
        x_l1 = ttnn.to_memory_config(x_row, ttnn.L1_MEMORY_CONFIG) if _x_own_l1 else x_row
        mc = out_mc or ttnn.DRAM_MEMORY_CONFIG
        gu_ecpb = 5 if int(os.environ.get("STRATA_GU_PS", "1")) >= 3 else 10
        k_use = int(k_override) if k_override is not None else self.k
        if self.chips > 1:
            y = sm.moe_layer_ep(x_l1, self.P, ids_l1, w_l1, k_use, self.model.h128, gu_exp_cpb=gu_ecpb, reduce=reduce, memory_config=mc)
        else:
            y = sm.moe_layer(x_l1, self.P, ids_l1, w_l1, k_use, self.model.h128, gu_exp_cpb=gu_ecpb, memory_config=mc)
        if _x_own_l1: ttnn.deallocate(x_l1)
        ttnn.deallocate(ids_l1); ttnn.deallocate(w_l1)
        return y

    def decode(self, x_row, *, defer_reduce: bool = False):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        x1 = ops.rows(x_row, 1)
        if self.fuse_shared:
            from tt_strata.kernels import bh_fast_aux
            E_base = self.model.cfg.moe.experts
            logits_sg = tp4.local_linear(x1, self.router_sg_fl, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
            ids_l1, w_l1 = bh_fast_aux.softmax_topk_router(
                logits_sg, E=E_base, top_k=self.k, sg_slot_id=E_base, real_n=1,
                split_search=os.environ.get("STRATA_Q38_ROUTER_SPLIT") == "1",
            )
            ttnn.deallocate(logits_sg)
            if defer_reduce:
                y_loc = self._run_routed_row(
                    x1, reduce=False, out_mc=ttnn.L1_MEMORY_CONFIG,
                    ids_w=(ids_l1, w_l1), k_override=self.k + 1,
                )
                return sm.gather_packed_for_mhc(y_loc, self.chips, already_packed=False)
            y_loc = self._run_routed_row(
                x1, reduce=(self.chips <= 1), out_mc=sm.ccl_mem_cfg(),
                ids_w=(ids_l1, w_l1), k_override=self.k + 1,
            )
            if self.chips <= 1:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        if self.chips > 1 and self.megatron_shared:
            # Fuse local EP4 MoE partial + local sigmoid-gated Megatron shared MLP partial BEFORE 1 single CCL!
            l1 = ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_MHC_L1", "1") == "1" else ttnn.DRAM_MEMORY_CONFIG
            if self.router_sg_fl is not None:
                from tt_strata.kernels import bh_fast_aux
                logits_sg = tp4.local_linear(x1, self.router_sg_fl, "hifi4", mc=ttnn.L1_MEMORY_CONFIG, out32=True)
                ids_l1, w_l1 = bh_fast_aux.softmax_topk_router(
                    logits_sg, E=self.model.cfg.moe.experts, top_k=self.k, real_n=1,
                    split_search=os.environ.get("STRATA_Q38_ROUTER_SPLIT") == "1",
                )
                yr_loc = self._run_routed_row(x1, reduce=False, out_mc=l1, ids_w=(ids_l1, w_l1))
                sh_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=l1)
                if defer_reduce:
                    y_pack = bh_fast_aux.gated_add_pack(yr_loc, sh_loc, logits_sg, sg_tile_off=self.sg_tile_off)
                    ttnn.deallocate(logits_sg); ttnn.deallocate(yr_loc); ttnn.deallocate(sh_loc)
                    return sm.gather_packed_for_mhc(y_pack, self.chips, already_packed=True)
                y_loc = bh_fast_aux.gated_add(yr_loc, sh_loc, logits_sg, sg_tile_off=self.sg_tile_off, memory_config=sm.ccl_mem_cfg())
                ttnn.deallocate(logits_sg); ttnn.deallocate(yr_loc); ttnn.deallocate(sh_loc)
                return sm.reduce_sum_mesh(y_loc, self.chips)
            yr_loc = self._run_routed_row(x1, reduce=False, out_mc=l1)
            sh_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=l1)
            sg_raw = tp4.local_linear(x1, self.shared_gate, "hifi4", mc=l1)
            if defer_reduce:
                from tt_strata.kernels import bh_fast_aux
                y_pack = bh_fast_aux.gated_add_pack(yr_loc, sh_loc, sg_raw, sg_tile_off=0)
                ttnn.deallocate(sg_raw); ttnn.deallocate(yr_loc); ttnn.deallocate(sh_loc)
                return sm.gather_packed_for_mhc(y_pack, self.chips, already_packed=True)
            sg = ttnn.sigmoid(ops.rows(sg_raw, 1), memory_config=l1); ttnn.deallocate(sg_raw)
            ys_loc = ttnn.multiply(sh_loc, sg, memory_config=l1); ttnn.deallocate(sh_loc); ttnn.deallocate(sg)
            y_loc = ttnn.add(yr_loc, ys_loc, memory_config=sm.ccl_mem_cfg()); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            return sm.reduce_sum_mesh(y_loc, self.chips)
        if defer_reduce and self.chips == 1:
            from tt_strata.kernels import bh_fast_aux
            yr_loc = self._run_routed_row(x1, reduce=False, out_mc=ttnn.L1_MEMORY_CONFIG)
            sh_raw = self.shared_mlp(x1)
            sh_loc = ops.rows(sh_raw, 1)
            sg_raw = tp4.local_linear(x1, self.shared_gate, "hifi4", mc=ttnn.L1_MEMORY_CONFIG)
            y_pack = bh_fast_aux.gated_add_pack(yr_loc, sh_loc, sg_raw, sg_tile_off=0)
            ttnn.deallocate(yr_loc); ttnn.deallocate(sg_raw)
            if sh_loc is not sh_raw and sh_loc.buffer_address() != sh_raw.buffer_address():
                ttnn.deallocate(sh_loc)
            ttnn.deallocate(sh_raw)
            return y_pack
        y_routed = self._run_routed_row(x1, reduce=True)
        sh = self.shared_mlp(x1)
        sg_raw = tp4.local_linear(x1, self.shared_gate, "hifi4")
        sg = ttnn.sigmoid(ops.rows(sg_raw, 1)); ttnn.deallocate(sg_raw)
        y_shared = ttnn.multiply(ops.rows(sh, 1), sg); ttnn.deallocate(sh); ttnn.deallocate(sg)
        out = ttnn.add(y_routed, y_shared)
        ttnn.deallocate(y_routed); ttnn.deallocate(y_shared)
        return out

    def _route_batch(self, x_tile):
        """100% on-NPU batched softmax top-10 router for T tokens -> (ids_rm [1,1,T,32] u16, w_rm [1,1,T,32] bf16)."""
        import ttnn
        from tensix_runner import ops

        dev = self.model.device
        rows = int(x_tile.shape[-2])
        if getattr(self, "router_sg_fl", None) is not None:
            from . import bh_tp4_ops as tp4
            from tt_strata.kernels import bh_fast_aux
            lsg = tp4.local_linear(x_tile, self.router_sg_fl, "hifi4", out32=True)
            logits = ttnn.slice(lsg, [0, 0, 0, 0], [1, 1, rows, self.model.cfg.moe.experts])
            ttnn.deallocate(lsg)
            ids_rm, w_rm = bh_fast_aux.softmax_topk_router(logits, E=self.model.cfg.moe.experts, top_k=self.k, real_n=rows)
            ttnn.deallocate(logits)
            return ids_rm, w_rm
        if getattr(self, "router_fl", None) is not None:
            from . import bh_tp4_ops as tp4
            from tt_strata.kernels import bh_fast_aux
            logits = tp4.local_linear(x_tile, self.router_fl, "hifi4", out32=True)
            ids_rm, w_rm = bh_fast_aux.softmax_topk_router(
                logits, E=self.model.cfg.moe.experts, top_k=self.k, real_n=rows, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(logits)
            return ids_rm, w_rm
        logits = ttnn.linear(
            x_tile, self.router, dtype=ttnn.float32,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=dev),
        )
        probs = ttnn.softmax(logits, dim=-1, numeric_stable=True, compute_kernel_config=ops.compute_config("hifi4"))
        ttnn.deallocate(logits)
        top_p, top_ids = ttnn.topk(probs, k=self.k, dim=-1, largest=True, sorted=True, stable=True)
        ttnn.deallocate(probs)
        top_p = ttnn.fill_implicit_tile_padding(top_p, 0.0)
        denom = ttnn.sum(top_p, dim=-1, keepdim=True, compute_kernel_config=ops.compute_config("hifi4"), fast_and_approximate_mode=False)
        norm_p = ttnn.typecast(ttnn.div(top_p, denom), ttnn.bfloat16)
        ttnn.deallocate(top_p); ttnn.deallocate(denom)
        ids_u16 = ttnn.typecast(top_ids, ttnn.uint16); ttnn.deallocate(top_ids)

        ids_rm_raw = ttnn.to_layout(ids_u16, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(ids_u16)
        w_rm_raw = ttnn.to_layout(norm_p, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(norm_p)
        if int(ids_rm_raw.shape[-2]) > rows:
            ids_r2 = ttnn.slice(ids_rm_raw, [0, 0, 0, 0], [1, 1, rows, int(ids_rm_raw.shape[-1])])
            w_r2 = ttnn.slice(w_rm_raw, [0, 0, 0, 0], [1, 1, rows, int(w_rm_raw.shape[-1])])
            ttnn.deallocate(ids_rm_raw); ttnn.deallocate(w_rm_raw)
            ids_rm_raw, w_rm_raw = ids_r2, w_r2
        if int(ids_rm_raw.shape[-1]) < 32:
            pad_w = 32 - int(ids_rm_raw.shape[-1])
            ids_pad = ttnn.pad(ids_rm_raw, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0)
            w_pad = ttnn.pad(w_rm_raw, [(0, 0), (0, 0), (0, 0), (0, pad_w)], 0.0)
            ttnn.deallocate(ids_rm_raw); ttnn.deallocate(w_rm_raw)
            return ids_pad, w_pad
        return ids_rm_raw, w_rm_raw

    def prefill(self, x, real_n: int):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        from tt_strata.kernels import strata_moe as sm

        t = int(x.shape[-2])
        real_n = max(real_n, 4)  # fewer rows would need kernels of their own
        if real_n <= prompt_lengths()[-1] and os.environ.get("STRATA_BATCHED_PREFILL", "1") == "1":
            from tt_strata.kernels import strata_moe_prefill as smp
            ids_rm, w_rm = self._route_batch(x)
            if self.chips > 1 and self.megatron_shared:
                yr_loc = smp.moe_prefill_bfp4_ep(
                    x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.model.h128,
                    gu_exp_cpb=10, reduce=False, qwen38_defaults=self.chips == 4,
                )
                ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
                sh_loc = self.shared_mlp.forward_partial(x, rows=t)
                sg_raw = tp4.local_linear(x, self.shared_gate, "hifi4")
                sg = ttnn.sigmoid(ops.rows(sg_raw, t)); ttnn.deallocate(sg_raw)
                ys_loc = ttnn.multiply(sh_loc, sg); ttnn.deallocate(sh_loc); ttnn.deallocate(sg)
                y_loc = ttnn.add(yr_loc, ys_loc); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
                return ops.rows(sm.reduce_sum_mesh(y_loc, self.chips), t)
            routed = smp.moe_prefill_bfp4_ep(
                x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.model.h128,
                gu_exp_cpb=10, reduce=True, qwen38_defaults=self.chips == 4,
            )
            ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
            sh = self.shared_mlp(x)
            sg_raw = tp4.local_linear(x, self.shared_gate, "hifi4")
            sg = ttnn.sigmoid(ops.rows(sg_raw, t)); ttnn.deallocate(sg_raw)
            ys = ttnn.multiply(ops.rows(sh, t), sg); ttnn.deallocate(sh); ttnn.deallocate(sg)
            out = ttnn.add(routed, ys); ttnn.deallocate(routed); ttnn.deallocate(ys)
            return ops.rows(out, t)

        routed_rows = []
        for r in range(real_n):
            xr = ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, self.dim])
            routed_rows.append(self._run_routed_row(xr, reduce=True))
            ttnn.deallocate(xr)
        routed = _concat_chunked(routed_rows, dim=2, chunk=16)

        x_real = ops.rows(x, real_n)
        sh = self.shared_mlp(x_real)
        sg_raw = tp4.local_linear(x_real, self.shared_gate, "hifi4")
        sg = ttnn.sigmoid(ops.rows(sg_raw, real_n)); ttnn.deallocate(sg_raw)
        y_shared = ttnn.multiply(ops.rows(sh, real_n), sg); ttnn.deallocate(sh); ttnn.deallocate(sg)
        out = ttnn.add(routed, y_shared)
        ttnn.deallocate(routed); ttnn.deallocate(y_shared)
        if real_n < t:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, t - real_n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT); ttnn.deallocate(rm)
        return ops.rows(out, t)


class Qwen38DecoderLayer:
    def __init__(self, model, i: int, is_int4_ple: bool):
        from tensix_runner.models import qwen4_moe

        c = model.cfg
        p = f"{model.export.prefix}layers.{i}."
        self.ple = PleLayer160(model, i, is_int4=is_int4_ple) if i in c.ple_layers else None
        self.attn_hc = qwen4_moe.HyperConnection(model, p + "attn_hyper_connection.", lambda _n: "bfp8", use_combine=True)
        if c.types[i] == "linear_attention":
            if model.chips > 1 and model.fast_kernels and c.k_heads % model.chips == 0 and c.v_heads % model.chips == 0:
                self.mixer = BlackholeQwen38GDN(model, i)
            else:
                self.mixer = qwen4_moe.SigmoidGatedDeltaNet(model, i)
        else:
            if (
                model.chips > 1
                and model.fast_kernels
                and model.opt_kernels.attn_prep_kv is not None
                and os.environ.get("STRATA_TP4_ATTN", "1") == "1"
                and c.heads % model.chips == 0
                and (c.kv_heads % model.chips == 0 or model.chips % c.kv_heads == 0)
            ):
                self.mixer = BlackholeQwen38GatedAttnTP4(model, i)
            else:
                self.mixer = qwen4_moe.Qwen4GatedAttention(model, i)
        self.mlp_hc = qwen4_moe.HyperConnection(model, p + "mlp_hyper_connection.", lambda _n: "bfp8", use_combine=True)
        self.mlp = StrataBFP4MoELayer(model, i)

    def prefill(self, streams, cos, sin, real_n: int, tokens: list[int], *, pos_start: int = 0):
        import ttnn

        if self.ple is not None:
            streams = self.ple.prefill(streams, tokens, real_n, pos_start=pos_start)
        mixed_a, inj_a = self.attn_hc.prefill(streams)
        y_a = self.mixer.prefill(mixed_a, cos, sin, real_n, **({"pos_start": pos_start} if pos_start else {}))
        ttnn.deallocate(mixed_a)
        streams = self.attn_hc.inject_prefill(streams, y_a, inj_a)

        mixed_m, inj_m = self.mlp_hc.prefill(streams)
        y_m = self.mlp.prefill(mixed_m, real_n)
        ttnn.deallocate(mixed_m)
        streams = self.mlp_hc.inject_prefill(streams, y_m, inj_m)
        return streams

    def decode(self, hyper, cos, sin, cur, mcs, tok_u32_dev, *, pending_inject=None, defer_inject: bool = False):
        import ttnn
        from tensix_runner import ops

        if self.ple is not None:
            if pending_inject is not None:
                prev_hc, prev_y, prev_inj = pending_inject[:3]
                hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
                pending_inject = None
            hyper = self.ple.decode(hyper, tok_u32_dev)

        model = self.attn_hc.model
        fuse_ccl = model.ccl_mhc_compatible and _fused_ccl_mhc_enabled(
            model.chips, fast_kernels=model.fast_kernels,
        )
        if fuse_ccl:
            path_in_use("STRATA_QWEN38_FUSED_CCL_MHC")
        if self.attn_hc.mega_k is not None:
            _next_a = (self.mlp_hc.mega_k is not None)
            if pending_inject is not None:
                _prev_hc, prev_y, prev_inj = pending_inject[:3]
                prev_ranks = pending_inject[3] if len(pending_inject) > 3 else 0
                prev_b = prev_y if prev_ranks else ops.rows(prev_y, 1)
                mixed_a, inj_a, h_new = _decode_mega_l1(
                    self.attn_hc, hyper, branch_out=prev_b, inject_col=prev_inj,
                    next_is_mega=_next_a, branch_ranks=prev_ranks,
                )
                ttnn.deallocate(hyper); ttnn.deallocate(prev_y); ttnn.deallocate(prev_inj)
                hyper = h_new
            else:
                mixed_a, inj_a, _ = _decode_mega_l1(self.attn_hc, hyper, next_is_mega=_next_a)
        else:
            if pending_inject is not None:
                prev_hc, prev_y, prev_inj = pending_inject[:3]
                hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
            na = self.attn_hc.decode_pre(hyper)
            mixed_a, inj_a = self.attn_hc.decode_mix(na)
            ttnn.deallocate(na)

        mixer_defer = (
            fuse_ccl
            and self.mlp_hc.mega_k is not None
            and isinstance(self.mixer, (BlackholeQwen38GDN, BlackholeQwen38GatedAttnTP4))
        )
        if mixer_defer:
            y_a = self.mixer.decode(mixed_a, cos, sin, cur, mcs, defer_reduce=True)
        else:
            y_a = self.mixer.decode(mixed_a, cos, sin, cur, mcs)
        ttnn.deallocate(mixed_a)

        if self.mlp_hc.mega_k is not None:
            a_ranks = self.mixer.chips if mixer_defer else 0
            a_b = y_a if a_ranks else ops.rows(y_a, 1)
            mixed_m, inj_m, h_new = _decode_mega_l1(
                self.mlp_hc, hyper, branch_out=a_b, inject_col=inj_a,
                next_is_mega=bool(defer_inject), branch_ranks=a_ranks,
            )
            ttnn.deallocate(hyper); ttnn.deallocate(y_a); ttnn.deallocate(inj_a)
            hyper = h_new
        else:
            hyper = self.attn_hc.inject_decode(hyper, y_a, inj_a)
            nm = self.mlp_hc.decode_pre(hyper)
            mixed_m, inj_m = self.mlp_hc.decode_mix(nm)
            ttnn.deallocate(nm)

        mlp_defer = bool(defer_inject) and fuse_ccl and (self.mlp.chips == 1 or self.mlp.megatron_shared or self.mlp.fuse_shared)
        if mlp_defer:
            y_m = self.mlp.decode(mixed_m, defer_reduce=True)
        else:
            y_m = self.mlp.decode(mixed_m)
        ttnn.deallocate(mixed_m)
        if defer_inject:
            return hyper, (self.mlp_hc, y_m, inj_m, self.mlp.chips if mlp_defer else 0)
        hyper = self.mlp_hc.inject_decode(hyper, y_m, inj_m)
        return hyper


class Qwen38StageHost:
    """Runs one pipeline stage (L_start..L_end) on 1 chip (PP4) or 2-chip MeshShape(1,2) (TP2xPP2)."""

    @checks_uploads
    def __init__(
        self,
        store: Qwen38Store,
        dev,
        layer_ids: list[int],
        *,
        chips: int,
        has_embed: bool,
        has_head: bool,
        is_int4_ple: bool,
        max_seq: int = 1024,
        use_trace: bool = False,
        fast_kernels: bool = False,
    ):
        import ttnn
        from tensix_runner import kernels, ops
        from tensix_runner.device import info as device_info
        from tensix_runner.models import qwen35, qwen4_moe
        from tt_strata.kernels import strata_moe as sm

        self.export = store
        self.device = dev
        self.chips = chips
        self.max_seq = max_seq
        self.use_trace = bool(use_trace)
        self.fast_kernels = bool(fast_kernels)
        self._trace = None
        self._trace_in = None
        self._trace_out = None
        self._trace_failed = False
        self._trace_replays = 0

        if self.fast_kernels:
            kernels.enable(_paths.kernels_root())
        self.cfg = c = make_qwen38_config(store)
        self.device_info = device_info(dev)
        self.opt_kernels = qwen4_moe.probe_optional_kernels() if (self.fast_kernels or chips == 1) else qwen4_moe.OptionalKernels()
        self.matrix = ops.matrix
        self.perm = qwen35.head_perm(c.head_dim, c.rotary)
        self.rope = qwen35.Qwen35Rope(dev, c, max_seq)
        self._mcs = {}
        self.mcs = qwen4_moe.Qwen4Moe.decode_configs(self, 1)
        self.h128 = sm.fwht128_matrix(dev)
        self.layer_ids = sorted(layer_ids)

        self.has_embed = has_embed
        self.has_head = has_head
        self.embedding = None
        if has_embed:
            ew = store.get(store.embed_name).to(torch.bfloat16)
            if chips > 1:
                self.embedding = ttnn.as_tensor(
                    ew, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
                )
            else:
                self.embedding = ttnn.as_tensor(
                    ew, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

        t0 = time.time()
        self.layers = {}
        for idx_l, lid in enumerate(self.layer_ids):
            self.layers[lid] = Qwen38DecoderLayer(self, lid, is_int4_ple=is_int4_ple)
            ttnn.synchronize_device(dev)
            if (idx_l + 1) % 8 == 0 or idx_l == len(self.layer_ids) - 1:
                print(f"    [QWEN38 chips={chips} L{lid:02d}] {idx_l+1}/{len(self.layer_ids)} ({time.time()-t0:.1f}s)", flush=True)
        print(
            f"  [STAGE chips={chips} L{self.layer_ids[0]}..{self.layer_ids[-1]}] "
            f"loaded {len(self.layer_ids)} layers in {time.time()-t0:.1f}s | dram={dram_usage_summary(dev)}",
            flush=True,
        )

        self.hc_mixer = None
        self.lm_head = None
        if has_head:
            from . import bh_tp4_ops as tp4
            self.hc_mixer = qwen4_moe.HyperConnection(self, f"{store.prefix}hyper_connection_mixer.", lambda _n: "bf16", use_combine=False)
            self.lm_head = tp4.sharded_col_lm_head(dev, store.get(store.head_name), store.head_format, chips)
            print(f"  [STAGE head loaded] dram={dram_usage_summary(dev)}", flush=True)

        requested = os.environ.get("STRATA_QWEN38_FUSED_CCL_MHC") == "1"
        ours = (BlackholeQwen38GDN, BlackholeQwen38GatedAttnTP4)
        old = [lid for lid, layer in self.layers.items()
               if layer.attn_hc.mega_k is None or layer.mlp_hc.mega_k is None
               or (chips > 1 and not isinstance(layer.mixer, ours))]
        self.ccl_mhc_compatible = not old and (not has_head or self.hc_mixer.mega_k is not None)
        if requested and not (self.ccl_mhc_compatible and _fused_ccl_mhc_enabled(chips)):
            raise RuntimeError(f"STRATA_QWEN38_FUSED_CCL_MHC=1 can't take effect here (layers {old})")

    def offset_norm(self, w):
        import ttnn
        rows = ttnn.as_tensor(
            w.reshape(1, 1, -1, TILE), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return ttnn.to_layout(ttnn.typecast(ttnn.add(rows, 1.0), ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)

    def _mesh_kw(self, device: bool):
        import ttnn
        if self.chips > 1:
            return {"mesh_mapper": ttnn.ReplicateTensorToMesh(self.device)}
        return {}

    def _make_ids_tensor(self, tokens: list[int], *, device: bool = True):
        """Tile-padded 2D uint32 token IDs [1, pad_to] matching qwen3.py:ids."""
        import ttnn
        pad_to = ((len(tokens) + TILE - 1) // TILE) * TILE
        t = torch.zeros((1, pad_to), dtype=torch.int32)
        t[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        return ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **self._mesh_kw(device),
        )

    def _make_ple_tok_tensor(self, token: int, *, device: bool = True):
        import ttnn
        t = torch.tensor([token] + [0] * 7, dtype=torch.int32).reshape(1, 8)
        return ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **self._mesh_kw(device),
        )

    def position(self, pos: int, *, device: bool = True):
        import ttnn
        p = torch.tensor([pos], dtype=torch.int32)
        kw = self._mesh_kw(device)
        cur = ttnn.from_torch(
            p, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **kw,
        )
        idx = ttnn.from_torch(
            p.reshape(1, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device if device else None,
            **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
            **kw,
        )
        return cur, idx

    def _embed_from_ids(self, tok_t, rows: int):
        import ttnn
        from tensix_runner import ops
        e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        n, local_d = e.shape[-2], e.shape[-1]
        e4 = ttnn.reshape(e, (1, 1, n, local_d))
        if self.chips > 1:
            e_full = ccl.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4)
            e4 = e_full
        return ops.rows(e4, rows)

    def release_trace(self):
        import ttnn
        if self._trace is not None:
            try:
                ttnn.release_trace(self.device, self._trace)
            except Exception:
                pass
            self._trace = None
        if self._trace_in is not None:
            for t in self._trace_in:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            self._trace_in = None
        if self._trace_out is not None:
            try:
                ttnn.deallocate(self._trace_out)
            except Exception:
                pass
            self._trace_out = None
        if getattr(self, "_mtp_drafter", None) is not None:
            self._mtp_drafter.release_trace()

    def warm_up_steps(self):
        return warm_up_steps(
            reset=lambda: None, prefill=lambda ids: self.prefill_stage(ids, None)[0],
            decode=lambda tok, pos: self.decode_stage(tok, pos, None), limit=self.max_seq - 1,
        )

    def _embed_piece(self, tokens: list[int], t_pad: int) -> tuple:
        import ttnn

        tok_t = self._make_ids_tensor(tokens + [0] * (t_pad - len(tokens)), device=True)
        e = self._embed_from_ids(tok_t, t_pad)
        ttnn.deallocate(tok_t)
        return tuple([e] + [ttnn.clone(e) for _ in range(self.cfg.hc_count - 1)])

    def _prefill_layers(self, streams: tuple, tokens: list[int], start: int, t_pad: int, dump_layers=None, dumps=None) -> tuple:
        """Run one piece of a prompt through the layers. States and caches carry over to the next piece."""
        import ttnn

        n = len(tokens)
        cos, sin = prefill_rope(self.rope, start, t_pad)
        for lid in self.layer_ids:
            streams = self.layers[lid].prefill(streams, cos, sin, n, tokens, pos_start=start)
            if dump_layers and lid in dump_layers:
                dumps[f"L{lid:02d}"] = torch.stack(
                    [ttnn.to_torch(s).reshape(t_pad, self.cfg.dim)[:n].to(torch.bfloat16).contiguous() for s in streams],
                    dim=0,
                )
        ttnn.deallocate(cos); ttnn.deallocate(sin)
        return streams

    def prefill_stage(
        self,
        tokens: list[int],
        streams_host_bf16: torch.Tensor | None,
        dump_layers: set[int] | None = None,
        return_logits: bool = False,
    ):
        import ttnn
        from tensix_runner import ops

        kept_trace.before_prompt(self)
        *earlier, (start, n, t_pad) = prompt_pieces(len(tokens), self.max_seq)
        if earlier and (not (self.has_embed and self.has_head) or any(
            not isinstance(layer.mixer, (BlackholeQwen38GDN, BlackholeQwen38GatedAttnTP4))
            for layer in self.layers.values()
        )):
            start, n = 0, len(tokens)
            t_pad = (n + TILE - 1) // TILE * TILE
            earlier = []
        drafter = getattr(self, "_mtp_drafter", None)
        for first, count, rows in earlier:
            piece = tokens[first:first + count]
            done = self._prefill_layers(self._embed_piece(piece, rows), piece, first, rows)
            if drafter is not None:
                drafter.prefill(done, tokens[first + 1:first + count + 1], first, last=False)
            for s in done:
                ttnn.deallocate(s)
        kw = self._mesh_kw(True)
        dumps: dict[str, torch.Tensor] = {}

        if self.has_embed:
            streams = self._embed_piece(tokens[start:], t_pad)
        else:
            assert streams_host_bf16 is not None
            streams = tuple(
                ttnn.from_torch(
                    streams_host_bf16[s].reshape(1, 1, t_pad, self.cfg.dim).contiguous(),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
                )
                for s in range(self.cfg.hc_count)
            )

        streams = self._prefill_layers(streams, tokens[start:], start, t_pad, dump_layers, dumps)

        if self.has_head:
            if drafter is not None:
                drafter.prefill(streams, tokens[start + 1:], start, last=True)
            mixed = self.hc_mixer.prefill(streams)
            for s in streams:
                ttnn.deallocate(s)
            row = one_row(mixed, n - 1)
            from . import bh_tp4_ops as tp4
            logits = tp4.lm_head_linear(row, self.lm_head, self.chips, ops.fidelity_for(self.export.head_format))
            ttnn.deallocate(row)
            if return_logits:
                dumps["logits"] = ttnn.to_torch(logits).reshape(-1)[: self.cfg.vocab].float().contiguous()
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            tok_id = int(ttnn.to_torch(top).reshape(-1)[0].item())
            ttnn.deallocate(top)
            return tok_id, dumps

        out_host = torch.stack(
            [ttnn.to_torch(s).reshape(t_pad, self.cfg.dim).to(torch.bfloat16) for s in streams], dim=0
        ).contiguous()
        for s in streams:
            ttnn.deallocate(s)
        return out_host, dumps

    def _decode_body(self, primary_in, tok_u32_dev, cur, idx):
        import ttnn
        from tensix_runner import ops

        if self.has_embed:
            e = self._embed_from_ids(primary_in, 1)
            e_rm = ttnn.to_layout(e, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(e)
            h_rm = ttnn.concat([e_rm] * self.cfg.hc_count, dim=2); ttnn.deallocate(e_rm)
            hyper = ttnn.to_layout(h_rm, ttnn.TILE_LAYOUT); ttnn.deallocate(h_rm)
        else:
            hyper = ttnn.clone(primary_in)

        cos, sin = self.rope.decode(idx, self.mcs["rope"])
        pending = None
        for idx_l, lid in enumerate(self.layer_ids):
            has_next = idx_l + 1 < len(self.layer_ids)
            next_can_fuse = (
                (self.layers[self.layer_ids[idx_l + 1]].ple is None and self.layers[self.layer_ids[idx_l + 1]].attn_hc.mega_k is not None)
                if has_next
                else (self.has_head and self.hc_mixer is not None and self.hc_mixer.mega_k is not None)
            )
            if next_can_fuse:
                hyper, pending = self.layers[lid].decode(
                    hyper, cos, sin, cur, self.mcs, tok_u32_dev, pending_inject=pending, defer_inject=True
                )
            else:
                hyper = self.layers[lid].decode(
                    hyper, cos, sin, cur, self.mcs, tok_u32_dev, pending_inject=pending, defer_inject=False
                )
                pending = None
        ttnn.deallocate(cos); ttnn.deallocate(sin)

        if self.has_head:
            if self.hc_mixer.mega_k is not None:
                if pending is not None:
                    _prev_hc, prev_y, prev_inj = pending[:3]
                    prev_ranks = pending[3] if len(pending) > 3 else 0
                    prev_b = prev_y if prev_ranks else ops.rows(prev_y, 1)
                    mixed, _, h_new = _decode_mega_l1(
                        self.hc_mixer, hyper, branch_out=prev_b, inject_col=prev_inj,
                        next_is_mega=False, branch_ranks=prev_ranks,
                    )
                    ttnn.deallocate(hyper); ttnn.deallocate(prev_y); ttnn.deallocate(prev_inj); ttnn.deallocate(h_new)
                else:
                    mixed, _, _ = _decode_mega_l1(self.hc_mixer, hyper, next_is_mega=False)
                    ttnn.deallocate(hyper)
            else:
                if pending is not None:
                    prev_hc, prev_y, prev_inj = pending[:3]
                    hyper = prev_hc.inject_decode(hyper, prev_y, prev_inj)
                normed = self.hc_mixer.decode_pre(hyper); ttnn.deallocate(hyper)
                mixed = self.hc_mixer.decode_mix(normed); ttnn.deallocate(normed)
            from . import bh_tp4_ops as tp4
            if os.environ.get("STRATA_FAST_HEAD", "0") == "1" and self.chips > 1:
                top_m16, v_loc = tp4.lm_head_fast_top1(ops.rows(mixed, 1), self.lm_head, self.chips, ops.fidelity_for(self.export.head_format))
                if top_m16 is not None:
                    ttnn.deallocate(mixed)
                    self._fast_head_vloc = v_loc
                    return top_m16
            self._fast_head_vloc = 0
            logits = tp4.lm_head_linear(ops.rows(mixed, 1), self.lm_head, self.chips, ops.fidelity_for(self.export.head_format))
            ttnn.deallocate(mixed)
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            return top

        return hyper

    def _decode_read_out(self, out_dev):
        import ttnn
        if self.has_head:
            if getattr(self, "_fast_head_vloc", 0) > 0:
                from . import bh_tp4_ops as tp4
                return tp4.read_picked_token(out_dev, self.chips)
            return int(ttnn.to_torch(out_dev).reshape(-1)[0].item())
        return ttnn.to_torch(out_dev).reshape(self.cfg.hc_count, self.cfg.dim).to(torch.bfloat16).contiguous()

    def _decode_inputs(self, token: int, pos: int, hyper_host_bf16: torch.Tensor | None, *, device: bool):
        import ttnn
        if not device and self.has_embed:
            host = cached_decode_inputs(self, token, pos, ple=True)
            if host is not None:
                return host
        kw = self._mesh_kw(device)
        if self.has_embed:
            primary = self._make_ids_tensor([token], device=device)
        else:
            assert hyper_host_bf16 is not None
            primary = ttnn.from_torch(
                hyper_host_bf16.reshape(1, 1, self.cfg.hc_count, self.cfg.dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=self.device if device else None,
                **({"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device else {}),
                **kw,
            )
        tok_u32 = self._make_ple_tok_tensor(token, device=device)
        cur, idx = self.position(pos, device=device)
        return (primary, tok_u32, cur, idx)

    def decode_stage(self, token: int, pos: int, hyper_host_bf16: torch.Tensor | None):
        import ttnn

        if self.use_trace and not self._trace_failed:
            kept_trace.before_step(self)
            if self._trace is None:
                try:
                    self._trace_in = list(self._decode_inputs(token, pos, hyper_host_bf16, device=True))
                    # 1st step eager (compiles any remaining decode kernels & executes step at pos)
                    out_eager = self._decode_body(*self._trace_in)
                    res = self._decode_read_out(out_eager)
                    ttnn.deallocate(out_eager)
                    # Capture trace (records commands without advancing device state)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._trace = tid
                    try:
                        self._trace_out = self._decode_body(*self._trace_in)
                    finally:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    kept_trace.recorded(self)
                    print(f"  [TRACE CAPTURED] L{self.layer_ids[0]}..{self.layer_ids[-1]} chips={self.chips}", flush=True)
                    return res
                except Exception as e:
                    print(f"  [TRACE FALLBACK -> EAGER] L{self.layer_ids[0]}..{self.layer_ids[-1]}: {e}", flush=True)
                    self.release_trace()
                    self._trace_failed = True
                    # Note: if out_eager already executed above, caller shouldn't re-run; only capture failed!
                    if "res" in locals():
                        return res
                    raise  # A partial eager step may already have updated the cache.
            else:
                host_in = self._decode_inputs(token, pos, hyper_host_bf16, device=False)
                for h, d in zip(host_in, self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
                ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
                self._trace_replays += 1
                return self._decode_read_out(self._trace_out)

        ins = self._decode_inputs(token, pos, hyper_host_bf16, device=True)
        out_dev = self._decode_body(*ins)
        res = self._decode_read_out(out_dev)
        ttnn.deallocate(out_dev)
        for t in ins:
            ttnn.deallocate(t)
        return res

    def init_mtp_drafter(self, **kw):
        """Load MTP layer 48 drafter (off by default; requires STRATA_Q38_MTP_DRAFT=1)."""
        if os.environ.get("STRATA_Q38_MTP_DRAFT", "0") != "1":
            raise RuntimeError("init_mtp_drafter requires STRATA_Q38_MTP_DRAFT=1")
        from .qwen38_mtp import Qwen38MTPDrafter

        self._mtp_drafter = Qwen38MTPDrafter(self, **kw)
        return self._mtp_drafter

    def draft(self, hidden, token, position: int):
        """Run one MTP layer 48 draft step on device (requires STRATA_Q38_MTP_DRAFT=1)."""
        if os.environ.get("STRATA_Q38_MTP_DRAFT", "0") != "1":
            raise RuntimeError("draft requires STRATA_Q38_MTP_DRAFT=1")
        drafter = getattr(self, "_mtp_drafter", None)
        if drafter is None:
            drafter = self.init_mtp_drafter()
        return drafter.draft(hidden, token, position)

    def rollback_mtp(self, to_pos: int, *, immediate: bool = False):
        """Roll back MTP layer 48's KV cache after rejected draft(s) (requires STRATA_Q38_MTP_DRAFT=1)."""
        if os.environ.get("STRATA_Q38_MTP_DRAFT", "0") != "1":
            raise RuntimeError("rollback_mtp requires STRATA_Q38_MTP_DRAFT=1")
        drafter = getattr(self, "_mtp_drafter", None)
        if drafter is None:
            raise RuntimeError("rollback_mtp: MTP drafter not initialized")
        return drafter.rollback(to_pos, immediate=immediate)


def _stage_worker(stage_id: int, spec: dict, store_dir: str, max_seq: int, use_trace: bool, fast_kernels: bool, in_q, out_q, cmd_q):
    """Isolated process owning 1 chip (PP4) or 1 P300c board MeshShape(1,2) (TP2xPP2)."""
    os.environ["TT_VISIBLE_DEVICES"] = spec["visible"]
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = spec["mgd"]
    os.environ["TT_METAL_CACHE"] = spec["cache"]
    os.environ["OMP_NUM_THREADS"] = "8"
    if fast_kernels:
        os.environ.setdefault("TENSIX_DECODE_PROGRAM", "fast")
    try:
        os.sched_setaffinity(0, set(spec["cpus"]))
    except Exception:
        pass

    from . import bh_tp4_ops as tp4

    chips = len(spec["visible"].split(","))
    trace_bytes = 96 * 1024 * 1024 if use_trace else 0
    server_stop.exit_on_sigterm()
    dev = stage = None
    ready = False
    try:
        dev = tp4.open_mesh(chips=chips, trace_region_size=trace_bytes)
        store = Qwen38Store(store_dir, fmt="bfp8", head_fmt="bfp8")
        stage = Qwen38StageHost(
            store, dev, spec["layers"],
            chips=chips, has_embed=spec["has_embed"], has_head=spec["has_head"],
            is_int4_ple=spec["is_int4_ple"], max_seq=max_seq, use_trace=use_trace,
            fast_kernels=fast_kernels,
        )
        cmd_q.put(("READY", stage_id, dram_usage_summary(dev)))
        ready = True

        while True:
            msg = in_q.get()
            if msg is None:
                break
            kind = msg[0]
            if kind == "PREFILL":
                _, tokens, payload, dump_layers, ret_logits = msg
                res, dumps = stage.prefill_stage(tokens, payload, dump_layers=dump_layers, return_logits=ret_logits)
                out_q.put(("PREFILL_RES", res, dumps))
            elif kind == "DECODE":
                _, tok, pos, payload = msg
                res = stage.decode_stage(tok, pos, payload)
                out_q.put(("DECODE_RES", res))
    except Exception as exc:
        if not ready:
            server_stop.report_worker_error(cmd_q, stage_id, exc)
        raise
    finally:
        if dev is not None:
            tp4.close_stage(dev, chips, stage)


def build_stage_specs(
    mode: str,
    split_a: int = 15,
    *,
    cache_dir: str | None = None,
    mgd_override: str | None = None,
) -> list[dict]:
    md_dir = MD_DIR or _paths.mesh_graph_descriptor_dir()
    if mode == "tp4ep4":
        return [{
            "visible": "0,1,2,3",
            "mgd": _paths.default_1x4_mgd(mgd_override),
            "cache": _paths.default_cache_dir("qwen38_tp4ep4", cache_dir),
            "cpus": list(range(32)),
            "layers": list(range(48)),
            "has_embed": True,
            "has_head": True,
            "is_int4_ple": True,
        }]
    if mode == "tp2pp2":
        mgd = mgd_override or f"{md_dir}/p300_mesh_graph_descriptor.textproto"
        return [
            {
                "visible": "0,1", "mgd": mgd, "cache": _paths.default_cache_dir("tp2_boardA", cache_dir),
                "cpus": list(range(0, 8)) + list(range(16, 24)),
                "layers": list(range(0, split_a)), "has_embed": True, "has_head": False, "is_int4_ple": True,
            },
            {
                "visible": "2,3", "mgd": mgd, "cache": _paths.default_cache_dir("tp2_boardB", cache_dir),
                "cpus": list(range(8, 16)) + list(range(24, 32)),
                "layers": list(range(split_a, 48)), "has_embed": False, "has_head": True, "is_int4_ple": True,
            },
        ]
    assert mode == "pp4"
    mgd = mgd_override or f"{md_dir}/p150_mesh_graph_descriptor.textproto"
    splits = [list(range(0, 6)), list(range(6, 20)), list(range(20, 34)), list(range(34, 48))]
    cpu_sets = [
        [0, 1, 2, 3, 16, 17, 18, 19],
        [4, 5, 6, 7, 20, 21, 22, 23],
        [8, 9, 10, 11, 24, 25, 26, 27],
        [12, 13, 14, 15, 28, 29, 30, 31],
    ]
    return [
        {
            "visible": str(i), "mgd": mgd, "cache": _paths.default_cache_dir(f"chip{i}", cache_dir),
            "cpus": cpu_sets[i], "layers": splits[i],
            "has_embed": (i == 0), "has_head": (i == 3), "is_int4_ple": False,
        }
        for i in range(4)
    ]


def _run_prefill(in_qs, out_qs, tokens: list[int], dump_layers: set[int] | None = None, ret_logits: bool = False):
    payload = None
    all_dumps: dict[str, torch.Tensor] = {}
    for sid in range(len(in_qs)):
        in_qs[sid].put(("PREFILL", tokens, payload, dump_layers, ret_logits))
        _, payload, dumps = out_qs[sid].get(timeout=300)
        all_dumps.update(dumps)
    return int(payload), all_dumps


def _run_decode_step(in_qs, out_qs, tok: int, pos: int) -> int:
    payload = None
    for sid in range(len(in_qs)):
        in_qs[sid].put(("DECODE", tok, pos, payload))
        _, payload = out_qs[sid].get(timeout=120)
    return int(payload)


def run_4chip(args):
    from tokenizers import Tokenizer

    store = Path(args.store)
    tok = Tokenizer.from_file(str(store / "tokenizer.json"))
    prompt_ids = tok.encode(args.prompt).ids
    print(f"[4-CHIP {args.mode.upper()} trace={args.trace} max_seq={args.max_seq}] prompt={args.prompt!r} -> {len(prompt_ids)} tokens: {prompt_ids[:16]}", flush=True)

    specs = build_stage_specs(args.mode, split_a=args.split, cache_dir=getattr(args, "cache_dir", None) or None, mgd_override=getattr(args, "mgd", None) or None)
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
            os.environ["STRATA_FABRIC"] = args.fabric
            if args.fast_kernels:
                os.environ.setdefault("TENSIX_DECODE_PROGRAM", "fast")
                enable_measured("qwen38")
            Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
            from . import bh_tp4_ops as tp4
            direct_dev = tp4.open_mesh(chips=4, trace_region_size=(96 * 1024 * 1024 if args.trace else 0), fabric=args.fabric)
            direct_stage = Qwen38StageHost(
                Qwen38Store(str(store), fmt="bfp8", head_fmt="bfp8"),
                direct_dev, sp["layers"],
                chips=4, has_embed=True, has_head=True, is_int4_ple=True,
                max_seq=args.max_seq, use_trace=args.trace, fast_kernels=args.fast_kernels,
            )
            stage_dram["stage_0"] = dram_usage_summary(direct_dev)
            load_s = time.perf_counter() - t_load0
            print(f"[QWEN38 4-CHIP TP4+EP4 READY in {load_s:.1f}s] dram={stage_dram['stage_0']} | power_w={read_board_power_w()}", flush=True)

            def _pf(tokens, dump_layers=None, ret_logits=False):
                tok_id, dumps = direct_stage.prefill_stage(tokens, None, dump_layers=dump_layers, return_logits=ret_logits)
                return int(tok_id), dumps

            def _dec(tok_id, pos):
                return int(direct_stage.decode_stage(tok_id, pos, None))
        else:
            ctx = mp.get_context("spawn")
            in_qs = [ctx.Queue() for _ in specs]
            out_qs = [ctx.Queue() for _ in specs]
            cmd_q = ctx.Queue()

            for sid, sp in enumerate(specs):
                Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
                p = ctx.Process(target=_stage_worker, args=(sid, sp, str(store), args.max_seq, args.trace, args.fast_kernels, in_qs[sid], out_qs[sid], cmd_q))
                p.start()
                procs.append(p)

            ready = 0
            while ready < len(specs):
                tag, sid, dinfo = cmd_q.get(timeout=600)
                if tag != "READY":
                    raise RuntimeError(f"Stage {sid} failed: {dinfo}")
                stage_dram[f"stage_{sid}"] = dinfo
                ready += 1
                print(f"  Stage {sid} READY ({ready}/{len(specs)}) | dram={dinfo} | power_w={read_board_power_w()}", flush=True)
            load_s = time.perf_counter() - t_load0
            print(f"[ALL 4 CHIPS READY in {load_s:.1f}s]", flush=True)

            def _pf(tokens, dump_layers=None, ret_logits=False):
                return _run_prefill(in_qs, out_qs, tokens, dump_layers=dump_layers, ret_logits=ret_logits)

            def _dec(tok_id, pos):
                return _run_decode_step(in_qs, out_qs, tok_id, pos)
        dump_set = {0, 1, args.split - 1, args.split, 31, 47} if args.dump_checkpoints else None
        t_p0 = time.perf_counter()
        next_tok, dumps = _pf(prompt_ids, dump_layers=dump_set, ret_logits=bool(args.dump_checkpoints))
        dt_prefill = time.perf_counter() - t_p0
        pp_tps = len(prompt_ids) / max(dt_prefill, 1e-6)
        gen = [next_tok]
        print(f"[PREFILL] {len(prompt_ids)} tok in {dt_prefill*1000:.1f} ms ({pp_tps:.2f} tok/s) -> first_tok={next_tok} ({tok.decode([next_tok])!r})", flush=True)

        pos = len(prompt_ids)
        step_ms = []
        ps = PowerSampler(hz=4.0)
        ps.start()
        t_d0 = time.perf_counter()
        for step in range(args.max_new_tokens - 1):
            ts0 = time.perf_counter()
            next_tok = _dec(next_tok, pos)
            gen.append(next_tok)
            pos += 1
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            if step == 0:
                t_steady0 = time.perf_counter()
        t_d1 = time.perf_counter()
        n_dec = max(len(gen) - 1, 1)
        pwr_gen = ps.stop_and_summarize(t_d0, t_d1, n_dec)
        steady_ms = step_ms[1:] if len(step_ms) > 1 else step_ms
        tg_steady_tps = 1000.0 / (sum(steady_ms) / len(steady_ms)) if steady_ms else 0.0
        tg_med_ms = statistics.median(steady_ms) if steady_ms else 0.0
        text = tok.decode(gen)
        print(f"\n[DECODE] {n_dec} tok | steady={tg_steady_tps:.2f} tok/s (median={tg_med_ms:.2f} ms/tok, step0={step_ms[0]:.1f} ms)", flush=True)
        print(f"[POWER GEN] {pwr_gen}", flush=True)
        print(f"[OUTPUT IDS] {gen}", flush=True)
        print(f"[OUTPUT TEXT]\n{text}\n", flush=True)

        if args.dump_checkpoints:
            ckpt = {
                "model": "Qwen/Qwen3.8-Flash-Next",
                "mode": args.mode,
                "prompt": args.prompt,
                "prompt_ids": prompt_ids,
                "generated_ids": gen,
                "generated_text": text,
                "checkpoints": dumps,
            }
            if "logits" in dumps:
                topv, topi = torch.topk(dumps["logits"], k=5)
                print(f"[LOGITS TOP-5] ids={topi.tolist()} vals={[round(v, 3) for v in topv.tolist()]}", flush=True)
            Path(args.dump_checkpoints).parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt, args.dump_checkpoints)
            print(f"[SAVED CHECKPOINTS] {args.dump_checkpoints}", flush=True)

        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps({
                "model": "Qwen/Qwen3.8-Flash-Next", "mode": args.mode, "split_stage0_layers": args.split,
                **trace_stats(direct_stage, args.trace), "fast_kernels": args.fast_kernels, "max_seq": args.max_seq, "load_s": round(load_s, 2),
                "stage_dram": stage_dram, "prompt": args.prompt, "prompt_tokens": len(prompt_ids),
                "generated_ids": gen, "generated_text": text, "prefill_ms": round(dt_prefill * 1000.0, 2),
                "prefill_tok_s": round(pp_tps, 2), "decode_tokens": n_dec,
                "decode_steady_tok_s": round(tg_steady_tps, 2), "decode_median_ms": round(tg_med_ms, 2),
                "power_gen": pwr_gen,
            }, indent=2))
        bench_res = {}
        if args.bench:
            print("\n=== RUNNING PLAIN-DECODE (MTP OFF) BENCHMARK SUITE ===", flush=True)
            fox = " ".join(["The quick brown fox jumps over the lazy dog."] * 100)
            fox_ids = tok.encode(fox, add_special_tokens=False).ids

            _pf(fox_ids[:32])
            pp32_rates = []
            for _ in range(2):
                t0 = time.perf_counter()
                _pf(fox_ids[:32])
                pp32_rates.append(32.0 / (time.perf_counter() - t0))
            bench_res["pp32_tok_s"] = round(statistics.mean(pp32_rates), 2)
            print(f"| pp32 | depth=0 | {bench_res['pp32_tok_s']:.2f} tok/s |", flush=True)

            t_tok, _ = _pf(fox_ids[:1])
            t_tok = _dec(t_tok, 1)
            ps0 = PowerSampler(hz=4.0)
            ps0.start()
            t0 = time.perf_counter()
            for k in range(128):
                t_tok = _dec(t_tok, 2 + k)
            t1 = time.perf_counter()
            pwr_d0 = ps0.stop_and_summarize(t0, t1, 128)
            bench_res["tg128_d0_tok_s"] = round(128.0 / (t1 - t0), 2)
            bench_res["tg128_d0_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
            bench_res["tg128_d0_power"] = pwr_d0
            if args.trace and direct_stage is not None and direct_stage._trace_failed:
                raise RuntimeError("the decode trace fell back to eager steps, so this isn't a traced speed")
            print(
                f"| tg128 | depth=0 | {bench_res['tg128_d0_tok_s']:.2f} tok/s ({bench_res['tg128_d0_ms_tok']:.2f} ms/tok) | "
                f"{pwr_d0['total_w']:.1f} W | {pwr_d0['energy_j_per_tok']:.2f} J/tok |",
                flush=True,
            )

            if args.max_seq >= 4224:
                t_tok, _ = _pf(fox_ids[:32])
                t_tok = _dec(t_tok, 4095)
                ps4 = PowerSampler(hz=4.0)
                ps4.start()
                t0 = time.perf_counter()
                for k in range(128):
                    t_tok = _dec(t_tok, 4096 + k)
                t1 = time.perf_counter()
                pwr_d4k = ps4.stop_and_summarize(t0, t1, 128)
                bench_res["tg128_d4096_tok_s"] = round(128.0 / (t1 - t0), 2)
                bench_res["tg128_d4096_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
                bench_res["tg128_d4096_power"] = pwr_d4k
                bench_res["tg128_d4096_note"] = "Dense full-attention KV read over 4096..4224 (conservative upper bound; exact QSA budget=2048)"
                print(
                    f"| tg128 | depth=4096 | {bench_res['tg128_d4096_tok_s']:.2f} tok/s ({bench_res['tg128_d4096_ms_tok']:.2f} ms/tok) | "
                    f"{pwr_d4k['total_w']:.1f} W | {pwr_d4k['energy_j_per_tok']:.2f} J/tok |",
                    flush=True,
                )

            if args.max_seq >= 512:
                _pf(fox_ids[:512])  # warm JIT for T=512 max_buckets
                ps512 = PowerSampler(hz=4.0); ps512.start()
                t0 = time.perf_counter()
                _pf(fox_ids[:512])
                t1 = time.perf_counter()
                dt512 = t1 - t0
                pwr_512 = ps512.stop_and_summarize(t0, t1, 512)
                bench_res["pp512_tok_s"] = round(512.0 / dt512, 2)
                bench_res["pp512_s"] = round(dt512, 3)
                bench_res["pp512_power"] = pwr_512
                print(f"| pp512 | depth=0 | {bench_res['pp512_tok_s']:.2f} tok/s ({dt512:.2f}s) | {pwr_512['total_w']:.1f} W | {pwr_512['energy_j_per_tok']:.2f} J/tok |", flush=True)

        if args.out_json:
            res = {
                "model": "Qwen/Qwen3.8-Flash-Next",
                "mode": args.mode,
                "fabric": args.fabric,
                "split_stage0_layers": args.split,
                **trace_stats(direct_stage, args.trace),
                "fast_kernels": args.fast_kernels,
                "max_seq": args.max_seq,
                "load_s": round(load_s, 2),
                "stage_dram": stage_dram,
                "prompt": args.prompt,
                "prompt_tokens": len(prompt_ids),
                "generated_ids": gen,
                "generated_text": text,
                "prefill_ms": round(dt_prefill * 1000.0, 2),
                "prefill_tok_s": round(pp_tps, 2),
                "decode_tokens": n_dec,
                "decode_steady_tok_s": round(tg_steady_tps, 2),
                "decode_median_ms": round(tg_med_ms, 2),
                "decode_step0_ms": round(step_ms[0], 2) if step_ms else 0.0,
                "power_gen": pwr_gen,
                "bench": bench_res,
            }
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=2))
            print(f"Wrote {args.out_json}", flush=True)
    finally:
        if direct_dev is not None:
            tp4.close_stage(direct_dev, 4, direct_stage)
        server_stop.stop_workers(in_qs, procs, grace=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("qwen38_store"))
    ap.add_argument("--cache-dir", default="", help="TT-NN compile cache root (or set TENSIX_STRATA_CACHE)")
    ap.add_argument("--mgd", default="", help="Override mesh graph descriptor path (or set TENSIX_1X4_MGD)")
    ap.add_argument("--mode", choices=["tp4ep4", "tp2pp2", "pp4"], default="tp4ep4")
    ap.add_argument("--fabric", default="FABRIC_1D")
    ap.add_argument("--split", type=int, default=15, help="Stage 0 layer count for tp2pp2 (default 15 -> [15, 33])")
    ap.add_argument("--prompt", default="Explain what a mixture-of-experts transformer is in two sentences.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=4224)
    ap.add_argument("--trace", action="store_true", help="Enable TT-NN trace capture on decode")
    ap.add_argument("--fast-kernels", action="store_true", help="Enable tensix-kernels fused decode (mhc_mega + gdn_decode + attn_prep_kv + ple_fused + router_fused + DECODE_PROGRAM=fast)")
    ap.add_argument("--bench", action="store_true", help="Run pp32/pp512/tg128@d0/tg128@d4096 plain-decode suite")
    ap.add_argument("--dump-checkpoints", default="", help="Path to save layer checkpoints + final logits (.pt)")
    ap.add_argument("--out-json", default=_paths.default_results_path("phase3_qwen38_4chip.json"))
    args = ap.parse_args()
    run_4chip(args)


if __name__ == "__main__":
    main()
