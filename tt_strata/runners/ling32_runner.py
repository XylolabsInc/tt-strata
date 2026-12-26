#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 42-Layer 4-Chip Blackhole Strata Runner for inclusionAI/Ling-3.2-air (bailing_moe_v3_vl).

Supports:
  - --mode tp2pp2 : 2 x MeshShape(1, 2) (Board A [0,1]: L0..20 + embed, ~16.6 GiB/chip;
                    Board B [2,3]: L21..41 + norm + lm_head, ~18.0 GiB/chip) + 1 x 5 KiB SHM hop!
  - --mode pp4    : 4 x single-chip p150 ([10, 10, 11, 11], ~19.5 GiB/chip) + 3 x 5 KiB SHM hops.

100% on-NPU compute: embed, 35x KDA (lower_bound=-5.0), 7x Absorbed MLA (kv_lora=512 + head-wise sigmoid gate),
2x dense SwiGLU, 40x sigmoid group-limited top-8 router + Strata BFP4_R MoE (EP2/EP1, swiglu_limit=4.0 on L35..41)
+ shared SwiGLU, final RMSNorm, lm_head, and argmax all run on Blackhole silicon.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import threading
import time

import torch
from safetensors import safe_open

from . import paths as _paths
from .decode_options import enable_measured
from .prompt_pieces import later_piece_mask, one_row, prompt_pieces, warm_up_steps
from .trace_inputs import cached_decode_inputs
from .trace_stats import trace_stats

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

MD_DIR = _paths.mesh_graph_descriptor_dir()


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
        per_chip = {c: round(sum(r[c] for r in win if c in r) / max(len([r[c] for r in win if c in r]), 1), 2) for c in sorted(self.sensors)}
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


class Ling32Store:
    def __init__(self, store_dir: str | Path):
        from tt_strata.packers.ling32_store_state import portable_pack_id

        self.root = Path(store_dir)
        self.pack_id = portable_pack_id(self.root)
        cfg_raw = json.loads((self.root / "config.json").read_text())
        self.cfg = cfg_raw.get("text_config", cfg_raw)
        self._handles: dict[str, object] = {}

    def _open(self, path: Path):
        sp = str(path)
        if sp not in self._handles:
            self._handles[sp] = safe_open(sp, framework="pt", device="cpu")
        return self._handles[sp]

    def get(self, key: str) -> torch.Tensor:
        if ".layers." in key:
            lay = int(key.split(".layers.", 1)[1].split(".", 1)[0])
            return self._open(self.root / f"dense/layer_{lay:02d}.safetensors").get_tensor(key)
        return self._open(self.root / "dense/global.safetensors").get_tensor(key)

    def expert_path(self, layer: int) -> Path:
        return self.root / f"experts/layer_{layer:02d}.bfp4.bin"


class Ling32StrataMoELayer:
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
        w_sh_g = st.get(p + "shared_experts.gate_proj.weight")
        w_sh_u = st.get(p + "shared_experts.up_proj.weight")
        w_sh_d = st.get(p + "shared_experts.down_proj.weight")
        sh_w = int(w_sh_g.shape[0])
        n_sh = sh_w // I_exp if (sh_w % I_exp == 0) else 0
        self.fuse_shared = (
            os.environ.get("STRATA_FUSED_SHARED", "0") == "1"
            and os.environ.get("STRATA_FAST_ROUTER", "0") == "1"
            and n_sh >= 1
            and (self.k + n_sh) <= 16
            and (sh_limit is None or abs(float(sh_limit) - self.exp_limit) < 1e-6)
        )
        self.k_decode = self.k + n_sh if self.fuse_shared else self.k
        extra_exps = None
        if self.fuse_shared:
            c_cnt = max(self.chips, 1)
            extra_exps = [
                (
                    w_sh_g[si * I_exp : (si + 1) * I_exp],
                    w_sh_u[si * I_exp : (si + 1) * I_exp],
                    w_sh_d[:, si * I_exp : (si + 1) * I_exp],
                    (n_sh * layer_id + si) % c_cnt,
                )
                for si in range(n_sh)
            ]
        self.router = BlackholeSigmoidGroupRouter(
            dev,
            self.chips,
            st.get(p + "gate.weight"),
            st.get(p + "gate.expert_bias"),
            top_k=self.k,
            n_group=int(c.get("n_group", 8)),
            topk_group=int(c.get("topk_group", 4)),
            routed_scaling_factor=float(c.get("routed_scaling_factor", 2.5)),
            extra_cnt=(n_sh if self.fuse_shared else 0),
            extra_id0=(E_base if self.fuse_shared else 0),
        )
        self.shared_mlp = BlackholeSwiGLUClamped(
            dev,
            w_sh_g,
            w_sh_u,
            w_sh_d,
            fmt="bfp8",
            swiglu_limit=sh_limit,
            clamp_after_silu=True,
        )
        self.P = sm.pack_layer_from_bfp4_store(
            dev, st.expert_path(layer_id),
            H=self.dim, I=I_exp, E=E_base,
            chips=self.chips, dn_cpb=10,
            extra_bfp4_experts=extra_exps,
            expected_pack_id=getattr(st, "pack_id", None),
        )

    def _run_routed_row(self, x_row, *, reduce: bool = True, out_mc=None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        ids_l1, w_l1 = self.router.route_row(x_row)
        _x_own_l1 = (x_row.memory_config().buffer_type != ttnn.BufferType.L1)
        x_l1 = ttnn.to_memory_config(x_row, ttnn.L1_MEMORY_CONFIG) if _x_own_l1 else x_row
        gu_ecpb = 5 if int(self.P.get("gu_ps", 1)) >= 3 else 8
        kw = {"gu_exp_cpb": gu_ecpb, "memory_config": out_mc or ttnn.DRAM_MEMORY_CONFIG}
        if self.exp_limit > 0.0:
            kw["swiglu_limit"] = self.exp_limit
            kw["clamp_after_silu"] = True
        k_use = self.k_decode
        if self.chips > 1:
            y = sm.moe_layer_ep(x_l1, self.P, ids_l1, w_l1, k_use, self.host.h128, reduce=reduce, **kw)
        else:
            y = sm.moe_layer(x_l1, self.P, ids_l1, w_l1, k_use, self.host.h128, **kw)
        if _x_own_l1: ttnn.deallocate(x_l1)
        ttnn.deallocate(ids_l1); ttnn.deallocate(w_l1)
        return y

    def decode(self, x_row, *, reduce: bool = True):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        x1 = ops.rows(x_row, 1)
        if self.fuse_shared:
            ccl_mc = sm.ccl_mem_cfg()
            y_loc = self._run_routed_row(x1, reduce=(reduce if self.chips <= 1 else False), out_mc=ccl_mc)
            if self.chips <= 1 or not reduce:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        if self.chips > 1 and self.shared_mlp.megatron:
            # Fuse local EP4 MoE partial + local Megatron shared MLP partial BEFORE 1 single CCL!
            ccl_mc = ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_CCL_L1", "0") == "1" else ttnn.DRAM_MEMORY_CONFIG
            yr_loc = self._run_routed_row(x1, reduce=False, out_mc=ttnn.L1_MEMORY_CONFIG)
            if os.environ.get("STRATA_SHARED_FL_DOWN", "0") == "1":
                y_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=ccl_mc, residual=yr_loc)
                ttnn.deallocate(yr_loc)
            else:
                ys_loc = self.shared_mlp.forward_partial(x1, rows=1, out_mc=ttnn.L1_MEMORY_CONFIG)
                y_loc = ttnn.add(yr_loc, ys_loc, memory_config=ccl_mc)
                ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
            if not reduce:
                return y_loc
            return sm.reduce_sum_mesh(y_loc, self.chips)
        yr = self._run_routed_row(x1, reduce=True)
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
        if real_n <= 512 and os.environ.get("STRATA_BATCHED_PREFILL", "1") == "1":
            from tt_strata.kernels import strata_moe_prefill as smp
            ids_rm, w_rm = self.router.route_batch(x, real_n)
            if self.chips > 1 and self.shared_mlp.megatron:
                yr_loc = smp.moe_prefill_bfp4_ep(
                    x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                    gu_exp_cpb=8, swiglu_limit=self.exp_limit, clamp_after_silu=True, reduce=False,
                )
                ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
                ys_loc = self.shared_mlp.forward_partial(x, rows=t)
                y_loc = ttnn.add(yr_loc, ys_loc); ttnn.deallocate(yr_loc); ttnn.deallocate(ys_loc)
                return ops.rows(sm.reduce_sum_mesh(y_loc, self.chips), t)
            yr = smp.moe_prefill_bfp4_ep(
                x, self.P, ids_rm, w_rm, T=real_n, k=self.k, h128=self.host.h128,
                gu_exp_cpb=8, swiglu_limit=self.exp_limit, clamp_after_silu=True, reduce=True,
            )
            ttnn.deallocate(ids_rm); ttnn.deallocate(w_rm)
            ys = self.shared_mlp(x, rows=t)
            out = ttnn.add(yr, ys); ttnn.deallocate(yr); ttnn.deallocate(ys)
            return ops.rows(out, t)

        rows = []
        for r in range(real_n):
            xr = ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, self.dim])
            rows.append(self.decode(xr, reduce=True))
            ttnn.deallocate(xr)
        out = _concat_chunked(rows, dim=2, chunk=16)
        if real_n < t:
            rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(out)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, t - real_n), (0, 0)], 0.0)
            out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT); ttnn.deallocate(rm)
        return ops.rows(out, t)


class Ling32DecoderLayer:
    def __init__(self, host, layer_id: int):
        from tensix_runner import ops

        st, dev, c = host.store, host.device, host.cfg
        self.layer_id = layer_id
        self.chips = int(host.chips)
        self.eps = float(c["rms_norm_eps"])
        p = f"model.layers.{layer_id}."
        self.in_norm = ops.norm_weight(dev, st.get(p + "input_layernorm.weight"), offset=0.0)
        self.post_norm = ops.norm_weight(dev, st.get(p + "post_attention_layernorm.weight"), offset=0.0)

        grp = int(c.get("layer_group_size", 6))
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
                w_q=st.get(ap + "q_proj.weight"),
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

        self.is_moe = layer_id >= int(c.get("first_k_dense_replace", 2))
        if self.is_moe:
            self.mlp = Ling32StrataMoELayer(host, layer_id)
        else:
            mp_p = p + "mlp."
            self.mlp = BlackholeSwiGLUClamped(
                dev,
                st.get(mp_p + "gate_proj.weight"),
                st.get(mp_p + "up_proj.weight"),
                st.get(mp_p + "down_proj.weight"),
                fmt="bfp8",
            )

    def prefill(self, x, real_n: int, mask_tab, *, pos_start: int = 0, mask=None):
        import ttnn
        from tensix_runner import ops
        h = ops.rms_norm(x, self.in_norm, self.eps)
        ya = self.attn.prefill(h, real_n, mask_tab, pos_start=pos_start, mask=mask) if self.is_mla else self.attn.prefill(h, real_n, pos_start=pos_start)
        ttnn.deallocate(h)
        x2 = ttnn.add(x, ya); ttnn.deallocate(x); ttnn.deallocate(ya)
        h2 = ops.rms_norm(x2, self.post_norm, self.eps)
        ym = self.mlp.prefill(h2, real_n) if self.is_moe else self.mlp(h2, rows=x2.shape[-2])
        ttnn.deallocate(h2)
        out = ttnn.add(x2, ym); ttnn.deallocate(x2); ttnn.deallocate(ym)
        return out

    def decode(self, x, cur_pos, idx_pos, mask_row, *, cos_row=None, sin_row=None, h_in=None, next_norm=None, next_eps=None):
        import ttnn
        from tensix_runner import ops
        from . import bh_tp4_ops as tp4
        fuse_ra = (self.chips == 4 and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4")
        fuse_rar = (fuse_ra and os.environ.get("STRATA_FUSED_RAR", "0") == "1")
        h = h_in if h_in is not None else tp4.fast_rms_norm(x, self.in_norm, self.eps)
        if fuse_rar:
            ya_loc = self.attn.decode(h, cur_pos, idx_pos, mask_row, cos_row=cos_row, sin_row=sin_row, reduce=False) if self.is_mla else self.attn.decode(h, reduce=False)
            ttnn.deallocate(h)
            x2, h2 = tp4.reduce_add_rmsnorm_mesh(ya_loc, x, self.post_norm, self.eps, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x)
            if self.is_moe:
                ym_loc = self.mlp.decode(h2, reduce=False)
            else:
                ccl_mc = ttnn.L1_MEMORY_CONFIG if os.environ.get("STRATA_CCL_L1", "0") == "1" else ttnn.DRAM_MEMORY_CONFIG
                ym_loc = self.mlp.forward_partial(h2, rows=1, out_mc=ccl_mc)
            ttnn.deallocate(h2)
            if next_norm is not None:
                out, h_next = tp4.reduce_add_rmsnorm_mesh(ym_loc, x2, next_norm, float(next_eps or self.eps), self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(x2)
                return out, h_next
            out = tp4.reduce_add_mesh(ym_loc, x2, self.chips, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x2)
            return out, None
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
        x2 = ttnn.add(x, ya, memory_config=ttnn.L1_MEMORY_CONFIG); ttnn.deallocate(x); ttnn.deallocate(ya)
        h2 = tp4.fast_rms_norm(x2, self.post_norm, self.eps)
        ym = self.mlp.decode(h2) if self.is_moe else self.mlp(h2, rows=1)
        ttnn.deallocate(h2)
        out = ttnn.add(x2, ym, memory_config=ttnn.L1_MEMORY_CONFIG); ttnn.deallocate(x2); ttnn.deallocate(ym)
        return out


class Ling32StageHost:
    def __init__(self, store: Ling32Store, dev, layer_ids: list[int], *, chips: int, has_embed: bool, has_head: bool, max_seq: int = 4224, use_trace: bool = False):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm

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

        self.h128 = sm.fwht128_matrix(dev)
        self.mask_tab = _make_causal_mask_tile(dev, chips, max_seq)
        self.layer_ids = sorted(layer_ids)
        self.has_embed = has_embed
        self.has_head = has_head

        self.embedding = None
        if has_embed:
            ew = store.get("model.word_embeddings.weight").to(torch.bfloat16)
            self.embedding = ttnn.as_tensor(
                ew, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **({"mesh_mapper": ttnn.ShardTensorToMesh(dev, dim=-1)} if chips > 1 else {}),
            )

        t0 = time.time()
        self.layers = {}
        for idx_l, lid in enumerate(self.layer_ids):
            self.layers[lid] = Ling32DecoderLayer(self, lid)
            ttnn.synchronize_device(dev)
            print(f"    [LING32 chips={chips} L{lid:02d}] {idx_l+1}/{len(self.layer_ids)} ({time.time()-t0:.1f}s)", flush=True)
        self.final_norm = None
        self.lm_head = None
        if has_head:
            from . import bh_tp4_ops as tp4
            self.final_norm = ops.norm_weight(dev, store.get("model.norm.weight"), offset=0.0)
            self.lm_head = tp4.sharded_col_lm_head(dev, store.get("lm_head.weight"), "bfp8", chips)
        print(f"  [LING32 STAGE chips={chips} L{self.layer_ids[0]}..{self.layer_ids[-1]}] loaded in {time.time()-t0:.1f}s | dram={dram_usage_summary(dev)}", flush=True)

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
        e = ttnn.embedding(tok_t, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        e4 = ttnn.reshape(e, (1, 1, e.shape[-2], e.shape[-1]))
        if self.chips > 1:
            ef = ttnn.all_gather(e4, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e4); e4 = ef
        return ops.rows(e4, rows)

    def release_trace(self):
        import ttnn
        if self._trace is not None:
            try: ttnn.release_trace(self.device, self._trace)
            except Exception: pass
            self._trace = None
        for t in (self._trace_in or []):
            try: ttnn.deallocate(t)
            except Exception: pass
        self._trace_in = None
        if self._trace_out is not None:
            try: ttnn.deallocate(self._trace_out)
            except Exception: pass
            self._trace_out = None

    def warm_up_steps(self):
        return warm_up_steps(
            reset=lambda: None, prefill=lambda ids: self.prefill_stage(ids, None)[0],
            decode=lambda tok, pos: self.decode_stage(tok, pos, None), limit=self.max_seq - 1,
        )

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

    def prefill_stage(self, tokens: list[int], x_host_bf16: torch.Tensor | None, dump_layers: set[int] | None = None, return_logits: bool = False):
        import ttnn
        from tensix_runner import ops

        self.release_trace()
        *earlier, (start, n, t_pad) = prompt_pieces(len(tokens), self.max_seq)
        if earlier and not (self.has_embed and self.has_head):
            start, n = 0, len(tokens)
            t_pad = (n + TILE - 1) // TILE * TILE
            earlier = []
        for first, count, rows in earlier:
            ttnn.deallocate(self._prefill_layers(self._embed_piece(tokens[first:first + count], rows), count, first, rows))
        dumps: dict[str, torch.Tensor] = {}
        if self.has_embed:
            x = self._embed_piece(tokens[start:], t_pad)
        else:
            x = ttnn.from_torch(
                x_host_bf16.reshape(1, 1, t_pad, self.dim).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, **_rep_kw(self.device, self.chips),
            )
        x = self._prefill_layers(x, n, start, t_pad, dump_layers, dumps)
        if self.has_head:
            row = one_row(x, n - 1)
            h = ops.rms_norm(row, self.final_norm, self.eps); ttnn.deallocate(row)
            from . import bh_tp4_ops as tp4
            logits = tp4.lm_head_linear(h, self.lm_head, self.chips, "hifi2"); ttnn.deallocate(h)
            if return_logits:
                dumps["logits"] = self._read_logits(logits)
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            tok_id = int(ttnn.to_torch(top).reshape(-1)[0].item()); ttnn.deallocate(top)
            return tok_id, dumps
        out_h = ttnn.to_torch(x).reshape(t_pad, self.dim).to(torch.bfloat16).contiguous()
        ttnn.deallocate(x)
        return out_h, dumps

    def _decode_body(self, primary, cur, idx, *, return_logits: bool = False):
        import ttnn
        from tensix_runner import ops
        x = self._embed(primary, 1) if self.has_embed else ttnn.clone(primary)
        # Hoist MLA RoPE cos/sin ONCE per token across all 12 MLA layers!
        cos_row = sin_row = None
        if not hasattr(self, "_mla_rope_layer"):
            self._mla_rope_layer = next((self.layers[lid].attn for lid in self.layer_ids if self.layers[lid].is_mla and getattr(self.layers[lid].attn, "cos_tab", None) is not None), None)
        if self._mla_rope_layer is not None:
            cos_row = ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self._mla_rope_layer.cos_tab, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG))
            sin_row = ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self._mla_rope_layer.sin_tab, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG))
        mrow = None if self.mask_tab is None else ttnn.unsqueeze_to_4D(ttnn.embedding(idx, self.mask_tab, layout=ttnn.TILE_LAYOUT))
        fuse_rar = (self.chips == 4 and os.environ.get("STRATA_CCL_MODE", "").strip().lower() == "ag_r4" and os.environ.get("STRATA_FUSED_RAR", "0") == "1")
        h_carry = None
        n_lids = len(self.layer_ids)
        for idx_l, lid in enumerate(self.layer_ids):
            if fuse_rar:
                if idx_l + 1 < n_lids:
                    nxt_lay = self.layers[self.layer_ids[idx_l + 1]]
                    nn_w, nn_e = nxt_lay.in_norm, nxt_lay.eps
                elif self.has_head:
                    nn_w, nn_e = self.final_norm, self.eps
                else:
                    nn_w, nn_e = None, None
                x, h_carry = self.layers[lid].decode(x, cur, idx, mrow, cos_row=cos_row, sin_row=sin_row, h_in=h_carry, next_norm=nn_w, next_eps=nn_e)
            else:
                x = self.layers[lid].decode(x, cur, idx, mrow, cos_row=cos_row, sin_row=sin_row)
        if mrow is not None: ttnn.deallocate(mrow)
        if cos_row is not None: ttnn.deallocate(cos_row); ttnn.deallocate(sin_row)
        if self.has_head:
            from . import bh_tp4_ops as tp4
            if h_carry is not None:
                ttnn.deallocate(x)
                h = ops.rows(h_carry, 1)
            else:
                h = tp4.fast_rms_norm(ops.rows(x, 1), self.final_norm, self.eps); ttnn.deallocate(x)
            if not return_logits and os.environ.get("STRATA_FAST_HEAD", "0") == "1":
                m16, v_loc = tp4.lm_head_fast_top1(h, self.lm_head, self.chips, "hifi2")
                if m16 is not None:
                    ttnn.deallocate(h)
                    self._fast_head_vloc = v_loc
                    return m16
            self._fast_head_vloc = 0
            logits = tp4.lm_head_linear(h, self.lm_head, self.chips, "hifi2"); ttnn.deallocate(h)
            if return_logits:
                return logits
            rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(logits)
            top = ttnn.argmax(rm, dim=3); ttnn.deallocate(rm)
            return top
        return x

    def _decode_inputs(self, token: int, pos: int, x_host_bf16: torch.Tensor | None, *, device: bool):
        import ttnn
        if not device and self.has_embed:
            host = cached_decode_inputs(self, token, pos)
            if host is not None:
                return host
        if self.has_embed:
            primary = self._make_ids([token], device=device)
        else:
            primary = ttnn.from_torch(
                x_host_bf16.reshape(1, 1, 1, self.dim).contiguous(),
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
            if getattr(self, "_fast_head_vloc", 0) > 0:
                from . import bh_tp4_ops as tp4
                return tp4.read_picked_token(out_dev, self.chips)
            return int(ttnn.to_torch(out_dev).reshape(-1)[0].item())
        return ttnn.to_torch(out_dev).reshape(1, self.dim).to(torch.bfloat16).contiguous()

    def _read_logits(self, logits) -> torch.Tensor:
        import ttnn

        tensor = ttnn.get_device_tensors(logits)[0] if self.chips > 1 else logits
        return ttnn.to_torch(tensor).reshape(-1)[: self.vocab].float().contiguous()

    def decode_stage(self, token: int, pos: int, x_host_bf16: torch.Tensor | None, *, return_logits: bool = False):
        import ttnn
        if return_logits and not self.has_head:
            raise ValueError("Logit capture needs the LM head")
        if self.use_trace and not self._trace_failed and not return_logits:
            if self._trace is None:
                try:
                    self._trace_in = list(self._decode_inputs(token, pos, x_host_bf16, device=True))
                    oe = self._decode_body(*self._trace_in)
                    res = self._read_out(oe); ttnn.deallocate(oe)
                    tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    self._trace = tid
                    try:
                        self._trace_out = self._decode_body(*self._trace_in)
                    finally:
                        ttnn.end_trace_capture(self.device, tid, cq_id=0)
                    return res
                except Exception as e:
                    print(f"  [LING32 TRACE FALLBACK -> EAGER] L{self.layer_ids[0]}..{self.layer_ids[-1]}: {e}", flush=True)
                    self.release_trace()
                    self._trace_failed = True
                    if "res" in locals():
                        return res
                    raise  # A partial eager step may already have updated the cache.
            else:
                for h, d in zip(self._decode_inputs(token, pos, x_host_bf16, device=False), self._trace_in):
                    ttnn.copy_host_to_device_tensor(h, d)
                ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
                self._trace_replays += 1
                return self._read_out(self._trace_out)
        ins = self._decode_inputs(token, pos, x_host_bf16, device=True)
        od = self._decode_body(*ins, return_logits=True) if return_logits else self._decode_body(*ins)
        res = self._read_logits(od) if return_logits else self._read_out(od)
        ttnn.deallocate(od)
        for t in ins:
            ttnn.deallocate(t)
        return res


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
    dev = stage = None
    try:
        dev = tp4.open_mesh(chips=chips, trace_region_size=(96 * 1024 * 1024 if use_trace else 0))
        stage = Ling32StageHost(
            Ling32Store(store_dir), dev, spec["layers"],
            chips=chips, has_embed=spec["has_embed"], has_head=spec["has_head"],
            max_seq=max_seq, use_trace=use_trace,
        )
        cmd_q.put(("READY", sid, dram_usage_summary(dev)))
        while True:
            msg = in_q.get()
            if msg is None:
                break
            if msg[0] == "PREFILL":
                _, tokens, payload, dump_l, ret_log = msg
                res, dumps = stage.prefill_stage(tokens, payload, dump_layers=dump_l, return_logits=ret_log)
                out_q.put(("PREFILL_RES", res, dumps))
            elif msg[0] == "DECODE":
                _, tok, pos, payload = msg
                out_q.put(("DECODE_RES", stage.decode_stage(tok, pos, payload)))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        cmd_q.put(("ERR", sid, repr(exc)))
        raise
    finally:
        if dev is not None:
            tp4.close_stage(dev, chips, stage)
        ops._COLUMN_SPLIT.clear()


def build_stage_specs(
    mode: str,
    split_a: int = 21,
    *,
    cache_dir: str | None = None,
    mgd_override: str | None = None,
) -> list[dict]:
    md_dir = MD_DIR or _paths.mesh_graph_descriptor_dir()
    if mode == "tp4ep4":
        return [{
            "visible": "0,1,2,3",
            "mgd": _paths.default_1x4_mgd(mgd_override),
            "cache": _paths.default_cache_dir("ling32_tp4ep4", cache_dir),
            "cpus": list(range(32)),
            "layers": list(range(42)),
            "has_embed": True,
            "has_head": True,
        }]
    if mode == "tp2pp2":
        mgd = mgd_override or f"{md_dir}/p300_mesh_graph_descriptor.textproto"
        return [
            {"visible": "0,1", "mgd": mgd, "cache": _paths.default_cache_dir("ling32_boardA", cache_dir), "cpus": list(range(0, 8)) + list(range(16, 24)), "layers": list(range(0, split_a)), "has_embed": True, "has_head": False},
            {"visible": "2,3", "mgd": mgd, "cache": _paths.default_cache_dir("ling32_boardB", cache_dir), "cpus": list(range(8, 16)) + list(range(24, 32)), "layers": list(range(split_a, 42)), "has_embed": False, "has_head": True},
        ]
    mgd = mgd_override or f"{md_dir}/p150_mesh_graph_descriptor.textproto"
    splits = [list(range(0, 10)), list(range(10, 20)), list(range(20, 31)), list(range(31, 42))]
    cpus = [[0,1,2,3,16,17,18,19],[4,5,6,7,20,21,22,23],[8,9,10,11,24,25,26,27],[12,13,14,15,28,29,30,31]]
    return [{"visible": str(i), "mgd": mgd, "cache": _paths.default_cache_dir(f"ling32_chip{i}", cache_dir), "cpus": cpus[i], "layers": splits[i], "has_embed": (i == 0), "has_head": (i == 3)} for i in range(4)]


def kl_runner_settings(args, ttnn) -> dict:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for directory in (root / "runners", root / "kernels", root / "kernels/cpp"):
        for path in sorted(directory.iterdir()):
            if path.suffix in (".py", ".cpp", ".h", ".hpp") and path.is_file():
                digest.update(str(path.relative_to(root)).encode() + b"\0")
                digest.update(path.read_bytes())
    flags = (
        "STRATA_GU_PS", "STRATA_DN_CPB", "STRATA_CCL_MODE", "STRATA_CCL_L1", "STRATA_FUSED_RAR",
        "STRATA_FAST_LINEAR", "STRATA_FAST_ROUTER", "STRATA_FUSED_SHARED", "STRATA_SHARED_FL_DOWN",
        "STRATA_FLASH_MLA", "STRATA_MLA_ALGEBRAIC_FUSE", "STRATA_CLAMPED_SWIGLU", "STRATA_PACK_DECODE_CCL",
    )
    from tensix_runner import ops

    digest.update(Path(ops.__file__).read_bytes())
    try:
        ttnn_version = version("ttnn")
    except PackageNotFoundError:
        ttnn_version = getattr(ttnn, "__version__", None) or hashlib.sha256(Path(ttnn.__file__).read_bytes()).hexdigest()
    return {"fabric": args.fabric, "max_seq": args.max_seq, "implementation": digest.hexdigest(),
            "ttnn": str(ttnn_version), "flags": {key: os.environ.get(key) for key in flags}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("ling32_store"))
    ap.add_argument("--cache-dir", default="", help="TT-NN compile cache root (or set TENSIX_STRATA_CACHE)")
    ap.add_argument("--mgd", default="", help="Override mesh graph descriptor path (or set TENSIX_1X4_MGD)")
    ap.add_argument("--mode", choices=["tp4ep4", "tp2pp2", "pp4"], default="tp4ep4")
    ap.add_argument("--fabric", default="FABRIC_1D")
    ap.add_argument("--split", type=int, default=21)
    ap.add_argument("--prompt", default="Explain what a mixture-of-experts transformer is in two sentences.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-seq", type=int, default=4224)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--dump-checkpoints", default="")
    ap.add_argument("--kl-tokens", type=Path, nargs=3, help="Three JSON arrays of teacher-forced token IDs")
    ap.add_argument("--kl-out", type=Path, help="New directory for full-vocabulary runner logits")
    ap.add_argument("--out-json", default=_paths.default_results_path("phase3_ling32_4chip.json"))
    args = ap.parse_args()

    store = Path(args.store)
    kl_capture = bool(args.kl_tokens or args.kl_out)
    if kl_capture:
        from tt_strata.verify.kl_ling32_air import read_token_files, save_runner_logits

        if not args.kl_tokens or not args.kl_out or args.mode != "tp4ep4" or args.trace or args.bench or args.dump_checkpoints:
            ap.error("Use --kl-tokens and --kl-out together with the eager tp4ep4 mode")
        if args.kl_out.exists():
            ap.error("--kl-out must be a new directory")
        cfg = Ling32Store(store).cfg
        kl_tokens, token_report = read_token_files(args.kl_tokens, int(cfg["vocab_size"]), args.max_seq)
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(store / "tokenizer.json"))
        prompt_ids = tok.encode(args.prompt).ids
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
            os.environ["TENSIX_DECODE_PROGRAM"] = "fast"
            os.environ["STRATA_FABRIC"] = args.fabric
            enable_measured("ling32")
            Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
            import ttnn
            from . import bh_tp4_ops as tp4
            direct_dev = tp4.open_mesh(chips=4, trace_region_size=(96 * 1024 * 1024 if args.trace else 0), fabric=args.fabric)
            direct_stage = Ling32StageHost(
                Ling32Store(str(store)), direct_dev, sp["layers"],
                chips=4, has_embed=True, has_head=True, max_seq=args.max_seq, use_trace=args.trace,
            )
            stage_dram["stage_0"] = dram_usage_summary(direct_dev)
            load_s = time.perf_counter() - t_load0
            print(f"[LING32 4-CHIP TP4+EP4 READY in {load_s:.1f}s] dram={stage_dram['stage_0']}", flush=True)

            def _prefill(toks, dset=None, rlog=False):
                tok_id, dmps = direct_stage.prefill_stage(toks, None, dump_layers=dset, return_logits=rlog)
                return int(tok_id), dmps

            def _decode(t_id, pos):
                return int(direct_stage.decode_stage(t_id, pos, None))
        else:
            ctx = mp.get_context("spawn")
            in_qs = [ctx.Queue() for _ in specs]
            out_qs = [ctx.Queue() for _ in specs]
            cmd_q = ctx.Queue()
            for sid, sp in enumerate(specs):
                Path(sp["cache"]).mkdir(parents=True, exist_ok=True)
                p = ctx.Process(target=_stage_worker, args=(sid, sp, str(store), args.max_seq, args.trace, in_qs[sid], out_qs[sid], cmd_q))
                p.start(); procs.append(p)
                tag, rsid, dinfo = cmd_q.get(timeout=240)
                if tag != "READY":
                    raise RuntimeError(f"Stage {rsid} failed: {dinfo}")
                stage_dram[f"stage_{rsid}"] = dinfo
                print(f"  [LING32 STAGE {rsid} READY] dram={dinfo}", flush=True)
            load_s = time.perf_counter() - t_load0
            print(f"[LING32 ALL 4 CHIPS READY in {load_s:.1f}s]", flush=True)

            def _prefill(toks, dset=None, rlog=False):
                pl, dmps = None, {}
                for sid in range(len(in_qs)):
                    in_qs[sid].put(("PREFILL", toks, pl, dset, rlog))
                    _, pl, d = out_qs[sid].get(timeout=300)
                    dmps.update(d)
                return int(pl), dmps

            def _decode(t_id, pos):
                pl = None
                for sid in range(len(in_qs)):
                    in_qs[sid].put(("DECODE", t_id, pos, pl))
                    _, pl = out_qs[sid].get(timeout=120)
                return int(pl)
        if kl_capture:
            settings = kl_runner_settings(args, ttnn)
            save_runner_logits(direct_stage, kl_tokens, token_report, args.kl_out, settings)
            return
        dump_set = {0, 2, 5, args.split - 1, args.split, 35, 41} if args.dump_checkpoints else None
        t0 = time.perf_counter()
        nxt, dumps = _prefill(prompt_ids, dump_set, bool(args.dump_checkpoints))
        dt_pf = time.perf_counter() - t0
        gen = [nxt]
        ps = PowerSampler(4.0); ps.start()
        t_d0 = time.perf_counter()
        step_ms = []
        for s in range(args.max_new_tokens - 1):
            ts = time.perf_counter()
            nxt = _decode(nxt, len(prompt_ids) + s)
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            gen.append(nxt)
        t_d1 = time.perf_counter()
        pwr_gen = ps.stop_and_summarize(t_d0, t_d1, max(len(gen) - 1, 1))
        steady = step_ms[1:] if len(step_ms) > 1 else step_ms
        text = tok.decode(gen)
        print(f"[LING32 4-CHIP] steady={1000.0/(sum(steady)/len(steady)):.2f} tok/s (med={statistics.median(steady):.2f} ms) | pwr={pwr_gen}\n{text}", flush=True)

        if args.dump_checkpoints:
            Path(args.dump_checkpoints).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": "inclusionAI/Ling-3.2-air",
                "prompt": args.prompt,
                "prompt_ids": prompt_ids,
                "generated_ids": gen,
                "generated_text": text,
                "checkpoints": dumps,
            }, args.dump_checkpoints)
            print(f"[SAVED CHECKPOINTS] {args.dump_checkpoints}", flush=True)

        bench = {}
        if args.bench:
            print("\n=== RUNNING LING-3.2-AIR PLAIN-DECODE (MTP OFF) BENCHMARK SUITE ===", flush=True)
            fox_ids = tok.encode(" ".join(["The quick brown fox jumps over the lazy dog."] * 100), add_special_tokens=False).ids
            _prefill(fox_ids[:32])
            t0 = time.perf_counter(); _prefill(fox_ids[:32]); bench["pp32_tok_s"] = round(32.0 / (time.perf_counter() - t0), 2)
            print(f"| pp32 | depth=0 | {bench['pp32_tok_s']:.2f} tok/s |", flush=True)
            t_tok, _ = _prefill(fox_ids[:1]); t_tok = _decode(t_tok, 1)
            ps0 = PowerSampler(4.0); ps0.start(); t0 = time.perf_counter()
            for k in range(128): t_tok = _decode(t_tok, 2 + k)
            t1 = time.perf_counter()
            bench["tg128_d0_tok_s"] = round(128.0 / (t1 - t0), 2)
            bench["tg128_d0_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
            bench["tg128_d0_power"] = ps0.stop_and_summarize(t0, t1, 128)
            print(f"| tg128 | depth=0 | {bench['tg128_d0_tok_s']:.2f} tok/s ({bench['tg128_d0_ms_tok']:.2f} ms/tok) | {bench['tg128_d0_power']['total_w']:.1f} W | {bench['tg128_d0_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            if args.max_seq >= 4224:
                t_tok, _ = _prefill(fox_ids[:32]); t_tok = _decode(t_tok, 4095)
                ps4 = PowerSampler(4.0); ps4.start(); t0 = time.perf_counter()
                for k in range(128): t_tok = _decode(t_tok, 4096 + k)
                t1 = time.perf_counter()
                bench["tg128_d4096_tok_s"] = round(128.0 / (t1 - t0), 2)
                bench["tg128_d4096_ms_tok"] = round((t1 - t0) * 1000.0 / 128.0, 2)
                bench["tg128_d4096_power"] = ps4.stop_and_summarize(t0, t1, 128)
                print(f"| tg128 | depth=4096 | {bench['tg128_d4096_tok_s']:.2f} tok/s ({bench['tg128_d4096_ms_tok']:.2f} ms/tok) | {bench['tg128_d4096_power']['total_w']:.1f} W | {bench['tg128_d4096_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)
            if args.max_seq >= 512:
                _prefill(fox_ids[:512])  # warm JIT for T=512 max_buckets
                ps512 = PowerSampler(4.0); ps512.start()
                t0 = time.perf_counter(); _prefill(fox_ids[:512]); t1 = time.perf_counter()
                dt512 = t1 - t0
                bench["pp512_tok_s"] = round(512.0 / dt512, 2); bench["pp512_s"] = round(dt512, 3)
                bench["pp512_power"] = ps512.stop_and_summarize(t0, t1, 512)
                print(f"| pp512 | depth=0 | {bench['pp512_tok_s']:.2f} tok/s ({dt512:.2f}s) | {bench['pp512_power']['total_w']:.1f} W | {bench['pp512_power']['energy_j_per_tok']:.2f} J/tok |", flush=True)

        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({
            "model": "inclusionAI/Ling-3.2-air", "mode": args.mode, **trace_stats(direct_stage, args.trace), "load_s": round(load_s, 2),
            "stage_dram": stage_dram, "prompt_tokens": len(prompt_ids), "generated_ids": gen, "generated_text": text,
            "prefill_ms": round(dt_pf * 1000.0, 2), "decode_median_ms": round(statistics.median(steady), 2),
            "decode_steady_tok_s": round(1000.0 / (sum(steady) / len(steady)), 2), "power_gen": pwr_gen, "bench": bench,
        }, indent=2))
    finally:
        if direct_dev is not None:
            tp4.close_stage(direct_dev, 4, direct_stage)
        for q in in_qs:
            try: q.put(None)
            except Exception: pass
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)


if __name__ == "__main__":
    main()
