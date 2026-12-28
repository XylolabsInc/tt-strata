# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""TP4 attention and dense blocks, EP4 Strata experts, and hybrid mixer adapters.

Imports ttnn only when a device model is constructed. All token-time numerical
work stays on the mesh. The host transfers input/output token IDs only.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from tt_strata.generic.layout import round_up
from tt_strata.generic.stream_pack_strata_ep4 import RankStore
from tt_strata.runners.trace_inputs import cached_decode_inputs
from tt_strata.wave2.bh_store import validate_image
from tt_strata.wave2.model_specs import ModelSpec


def down_kw(intermediate):
    """Keep even input chunks, including GLM-Air's 44-tile expert width."""
    tiles = intermediate // 32
    for width in (8, 10, 6, 4, 2):
        if tiles % width == 0 and (tiles // width) % 2 == 0:
            return width
    raise ValueError(f"No even Strata down chunks for I={intermediate}")


def padded_mlp_ranks(up, down, gate=None):
    """Pad each TP rank independently; GLM-Air's dense local width is 2736."""
    import torch.nn.functional as f

    if up.shape[0] % 4 or down.shape[1] != up.shape[0]:
        raise ValueError("MLP dimensions do not support TP4")
    width = up.shape[0] // 4
    pad = (-width) % 32
    ups, downs, gates = [], [], []
    for rank in range(4):
        lo, hi = rank * width, (rank + 1) * width
        ups.append(f.pad(up[lo:hi], (0, 0, 0, pad)).contiguous())
        downs.append(f.pad(down[:, lo:hi], (0, pad)).contiguous())
        if gate is not None:
            gates.append(f.pad(gate[lo:hi], (0, 0, 0, pad)).contiguous())
    return ups, downs, gates


class WaveStore(RankStore):
    def __init__(self, root, slug):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        m = self.manifest
        if (m["format"], m["version"], m["chips"]) != ("quietbox-wave2-ep4", 2, 4):
            raise ValueError("Expected a completed Wave 2 EP4 store")
        state = json.loads((self.root / "pack_state.json").read_text())
        if not state["complete"] or m["source_signature"] != state["signature"]:
            raise ValueError("Packing is incomplete or the manifest has changed")
        self.spec, self.adapter, index = ModelSpec.load(slug)
        if (
            state["signature"]["model"] != slug
            or state["signature"]["index_sha256"] != self.spec.index_sha256
            or m["config"] != self.adapter.config
        ):
            raise ValueError("Packed store does not match the selected model")
        self.spec.validate(self.adapter, index)
        self.records = m["records"]
        for rank, record in enumerate(m["ranks"]):
            if (
                record["name"] != f"rank{rank}.bin"
                or (self.root / record["name"]).stat().st_size != record["bytes"]
            ):
                raise ValueError("Truncated dense rank")
        self.prefix = self.spec.prefix
        self.embed_name, self.head_name = (
            self.adapter.embed_name,
            self.adapter.head_name,
        )
        self.head_format = "bfp8" if self.spec.family != "ministral3" else "bfp4"
        self.text_config = self.adapter.c
        self.formats = {}
        for name, t in self.adapter.inventory(index).items():
            if (
                t.layer is not None
                and name.endswith(".weight")
                and t.precision != "expert"
            ):
                marker = f"layers.{t.layer}."
                if marker in name:
                    self.formats[
                        t.layer, name.split(marker, 1)[1].removesuffix(".weight")
                    ] = t.precision

    def get(self, key):
        import torch

        value = torch.from_numpy(self.tensor(key))
        return (
            value.float()
            if self.records[key][0]["codec"] == "fp32"
            else value.to(torch.bfloat16)
        )

    def get_fp32(self, key):
        import torch

        return torch.from_numpy(self.tensor(key)).float()

    def expert(self, layer):
        item = self.manifest["experts"][f"0:{layer}"]
        header = validate_image(self.root / item["header"])
        s = self.spec
        if (header["H"], header["I"], header["E"]) != (
            s.latent,
            s.expert_hidden,
            s.experts,
        ):
            raise ValueError("Expert header geometry mismatch")
        env = os.environ.get("STRATA_DN_CPB")
        if env and int(env) != header["dn_cpb"]:
            raise ValueError("STRATA_DN_CPB differs from the packed layout")
        return self.root / item["prefix"], header


def rope_scaling_for_layer(spec, layer):
    return spec.rope_scaling if layer.rope_scaled else {}


def rope_parameters(spec, layer):
    """HF inverse frequencies and gain, including partial RoPE and YaRN."""
    import torch

    layer_spec = spec.layers[layer]
    r, theta = layer_spec.rotary_dim, layer_spec.theta
    if not r:
        return None, 1.0
    inv = theta ** (-torch.arange(0, r, 2, dtype=torch.float32) / r)
    scaling = rope_scaling_for_layer(spec, layer_spec)
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    factor = scaling.get("factor", 1.0)
    gain = 1.0
    if kind == "yarn":
        original = scaling["original_max_position_embeddings"]

        def correction(beta):
            return r * math.log(original / (math.tau * beta)) / (2 * math.log(theta))

        lo = max(0, math.floor(correction(scaling.get("beta_fast", 32))))
        hi = min(r - 1, math.ceil(correction(scaling.get("beta_slow", 1))))
        ramp = ((torch.arange(r // 2) - lo) / (hi - lo or 0.001)).clamp(0, 1)
        inv = inv * (1 - ramp) + inv / factor * ramp
        gain = scaling.get("attention_factor", 1 + 0.1 * math.log(factor))
        if "mscale" in scaling:

            def mscale(v):
                return 1 + 0.1 * v * math.log(factor) if factor > 1 else 1

            gain = scaling.get(
                "attention_factor",
                mscale(scaling["mscale"]) / mscale(scaling.get("mscale_all_dim", 0)),
            )
    elif kind == "llama3":
        length = math.tau / inv
        lo, hi = scaling["low_freq_factor"], scaling["high_freq_factor"]
        smooth = (
            (scaling["original_max_position_embeddings"] / length - lo) / (hi - lo)
        ).clamp(0, 1)
        inv = inv / factor * (1 - smooth) + inv * smooth
    elif kind != "default":
        raise ValueError(f"Unsupported rope scaling: {kind}")
    return inv, gain


def sliding_position(position, blocks):
    """The position and page-table phase relative to a circular KV window."""
    first = max(0, position // 32 + 1 - blocks)
    return position - first * 32, first % blocks


def qwen35_gdn(host, layer):
    from tt_strata.runners.qwen38_runner import BlackholeQwen38GDN

    class Qwen35GDN(BlackholeQwen38GDN):
        def _run_verify_chunk(self, qkvz, decay, beta, rows, *, is_prefill):
            import ttnn
            from gdn_verify import gated_delta_verify

            cfg = self.model.cfg
            qkvz = ttnn.reshape(qkvz, (1, rows, qkvz.shape[-1]))
            return gated_delta_verify(
                qkvz,
                decay,
                beta,
                self.state,
                None if is_prefill else [],
                num_heads=self.kh_loc,
                num_v_heads=self.vh_loc,
                head_k_dim=cfg.k_dim,
                head_v_dim=cfg.v_dim,
                cols=(0, self.kd_loc // 32, 2 * self.kd_loc // 32),
                a_col=0,
                b_col=0,
                gate=qkvz,
                gate_col=self.conv_loc // 32,
                norm_weight=self.norm_3d,
                norm_eps=self.eps,
                out_dtype=ttnn.bfloat16,
                conv=(self.conv_state_3d, self.conv_taps_3d, None, None),
                output_gate_type="silu",
            )

    return Qwen35GDN(host, layer)


@contextmanager
def step_clamp_order(enabled):
    """Step clips SiLU(g), whereas the existing GLM kernels clip g first.

    Scope the source/cache changes to this single-threaded runner. Source anchors
    are checked before use so an upstream edit cannot silently change semantics.
    """
    if not enabled:
        yield
        return
    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels import strata_moe_prefill as sp

    originals = [(sm, sm._source, sm._PROGRAMS), (sp, sp._source, sp._PROGRAMS)]

    def transform(text):
        import re

        if "CLAMP_AFTER_SILU = " in text:
            text, count = re.subn(r"CLAMP_AFTER_SILU = get_compile_time_arg_val\(\d+\) != 0;",
                                  "CLAMP_AFTER_SILU = true;", text)
            if count == 0:  # the row-split program in the same file has the constant too
                raise ValueError("Step clamp source anchor changed upstream")
            return text
        # Move the clamp in the mixed prefill kernel.
        pattern = r"(?P<clamp>(?:smoe_c::|smoe_bc::|smoe_mc::)?clamp_gu_(?:rows|full)<[^;]+;)(?P<middle>\s*silu_tile_init\(\);\s*for \(uint32_t p = 0; p < pc; \+\+p\)\s*(?:\{\s*)?(?:sm_ops::silu_rows<2>|silu_tile)\(2u \* p\);\s*(?:\})?)"
        text, count = re.subn(pattern, lambda m: m["middle"] + "\n" + m["clamp"], text)
        if count == 0:
            raise ValueError("Step clamp source anchor changed upstream")
        return text

    caches = getattr(step_clamp_order, "caches", None)
    if caches is None:
        caches = [{}, {}]
        step_clamp_order.caches = caches
    try:
        for j, (module, source, _) in enumerate(originals):

            def wrapped(name, *args, _source=source, **kw):
                text = _source(name, *args, **kw)
                return transform(text) if name.startswith("strata_moe_gu") else text

            module._source = wrapped
            module._PROGRAMS = caches[j]
        yield
    finally:
        for module, source, cache in originals:
            module._source, module._PROGRAMS = source, cache


class DenseMLP:
    def __init__(self, host, prefix, *, limit=0):
        from tt_strata.runners import bh_tp4_ops as tp

        self.host, self.limit = host, limit
        store, dev, s = host.store, host.device, host.spec
        up = store.get(prefix + "up_proj.weight")
        down = store.get(prefix + "down_proj.weight")
        gate = (
            None if s.activation == "relu2" else store.get(prefix + "gate_proj.weight")
        )
        ups, downs, gates = padded_mlp_ranks(up, down, gate)
        self.up = tp.sharded_col_ranks(dev, ups, "bfp4", 4)
        self.down = tp.sharded_row_ranks(dev, downs, "bfp4", 4)
        self.gate = tp.sharded_col_ranks(dev, gates, "bfp4", 4) if gates else None

    def __call__(self, x, *, reduce=True):
        import ttnn
        from tt_strata.runners import bh_tp4_ops as tp

        u = tp.local_linear(x, self.up)
        if self.gate is None:
            a = ttnn.square(ttnn.relu(u))
        else:
            a = ttnn.silu(tp.local_linear(x, self.gate))
            if self.limit > 0:
                a = ttnn.clamp(a, max=self.limit)
                u = ttnn.clamp(u, min=-self.limit, max=self.limit)
            a = ttnn.multiply(a, u)
        y = tp.local_linear(a, self.down)
        return tp.reduce_sum_mesh(y, 4) if reduce else y


class GQAAttention:
    def __init__(self, host, layer):
        import torch
        import ttnn
        from tensix_runner import ops
        from tensix_runner.kv import PagedKV, SlidingKV
        from tt_strata.runners import bh_tp4_ops as tp

        self.host, self.layer = host, host.spec.layers[layer]
        s, layer_spec, st, dev = host.spec, self.layer, host.store, host.device
        p = f"{s.prefix}layers.{layer}." + (
            "mixer." if s.family == "nemotron_h" else "self_attn."
        )
        self.heads = layer_spec.q_heads // 4
        self.kvheads = max(1, layer_spec.kv_heads // 4)
        self.d = layer_spec.head_dim
        self.fmt = "bfp4" if s.family == "ministral3" else "bfp8"
        q = st.get(p + "q_proj.weight")
        gate = None
        if layer_spec.gate == "vector_interleaved":
            q = q.reshape(layer_spec.q_heads, 2, self.d, s.hidden)
            gate, q = (
                q[:, 1].reshape(-1, s.hidden).contiguous(),
                q[:, 0].reshape(-1, s.hidden).contiguous(),
            )
        k, v = st.get(p + "k_proj.weight"), st.get(p + "v_proj.weight")
        qd, kd = self.heads * self.d, self.kvheads * self.d
        ranks = []
        kv_heads = layer_spec.kv_heads
        for rank in range(4):
            kv0 = (
                rank * self.kvheads if kv_heads >= 4 else rank // (4 // kv_heads)
            ) * self.d
            ranks.append(
                torch.cat(
                    (
                        q[rank * qd : (rank + 1) * qd],
                        k[kv0 : kv0 + kd],
                        v[kv0 : kv0 + kd],
                    )
                ).contiguous()
            )
        self.qkv = tp.sharded_col_ranks(dev, ranks, self.fmt, 4)
        self.out = tp.sharded_row_matrix(dev, st.get(p + "o_proj.weight"), self.fmt, 4)
        self.bias = None
        if s.attention_bias:
            qb, kb, vb = [st.get(p + c + "_proj.bias") for c in "qkv"]
            biases = []
            for rank in range(4):
                kv0 = (
                    rank * self.kvheads if kv_heads >= 4 else rank // (4 // kv_heads)
                ) * self.d
                biases.append(
                    torch.cat(
                        (
                            qb[rank * qd : (rank + 1) * qd],
                            kb[kv0 : kv0 + kd],
                            vb[kv0 : kv0 + kd],
                        )
                    )
                )
            self.bias = ttnn.from_torch(
                torch.cat(biases).reshape(1, 1, 1, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
            )
        self.qnorm = (
            ops.norm_weight(dev, st.get(p + "q_norm.weight"), offset=s.norm_offset)
            if layer_spec.qk_norm
            else None
        )
        self.knorm = (
            ops.norm_weight(dev, st.get(p + "k_norm.weight"), offset=s.norm_offset)
            if layer_spec.qk_norm
            else None
        )
        self.gate = None
        if gate is not None:
            self.gate = tp.sharded_col_matrix(dev, gate, self.fmt, 4)
        elif layer_spec.gate != "none":
            self.gate = tp.sharded_col_padded_matrix(
                dev,
                st.get(p + "g_proj.weight"),
                "bf16" if layer_spec.gate == "head" else self.fmt,
                4,
            )
        self.rope = host.rope_for(layer)
        self.window = layer_spec.window
        self.kv = (
            SlidingKV(dev, self.kvheads, self.d, host.max_seq, self.window)
            if self.window
            else PagedKV(dev, self.kvheads, self.d, host.max_seq)
        )
        self.mcs = host.head_configs(self.heads, self.d)

    def _decode_rope(self, idx, rows):
        # rope_for already separates table geometry, scaling and layout. All
        # users of a table use the same single-core row shard for its width.
        if rows is not None and self.rope in rows:
            return rows[self.rope]
        mc = self.host.head_configs(self.heads, self.layer.rotary_dim)["rope"]
        pair = self.rope.decode(idx, mc)
        if rows is not None:
            rows[self.rope] = pair
        return pair

    def _rotate(self, x, cos, sin, *, decode, sharded=False):
        import ttnn

        if self.rope is None:
            return x
        r = self.layer.rotary_dim
        if decode and sharded and r == self.d and not self.layer.rope_interleaved:
            # Q and K already have the decode head sharding. A full-width
            # rotation needs neither an interleaved slice nor a tail.
            return ttnn.experimental.rotary_embedding_hf(
                x, cos, sin, is_decode_mode=True
            )
        x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        leading = list(x.shape)
        leading[-1] = r
        rot = ttnn.slice(x, [0] * len(leading), leading)
        if decode:
            mc = self.host.head_configs(self.heads, r)["heads"]
            rot = ttnn.to_memory_config(rot, mc)
        if self.layer.rope_interleaved:
            rot = self.rope.rotate(rot, cos, sin, decode)
        else:
            rot = ttnn.experimental.rotary_embedding_hf(
                rot, cos, sin, is_decode_mode=decode
            )
        if r != self.d:
            rot = ttnn.to_memory_config(rot, ttnn.DRAM_MEMORY_CONFIG)
            start = [0] * len(leading)
            start[-1] = r
            tail = ttnn.slice(x, start, list(x.shape))
            rot = ttnn.concat([rot, tail], dim=-1)
        return rot

    def __call__(self, x, pos=None, *, n=None, idx=None, window_inputs=None, rope_rows=None):
        import ttnn
        from tensix_runner import ops
        from tt_strata.runners import bh_tp4_ops as tp

        prefill = n is not None
        raw = tp.local_linear(x, self.qkv)
        if self.bias is not None:
            raw = ttnn.add(raw, self.bias)
        if prefill:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                raw,
                num_heads=self.heads,
                num_kv_heads=self.kvheads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            raw = ttnn.to_memory_config(raw, ttnn.L1_MEMORY_CONFIG)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                raw,
                num_heads=self.heads,
                num_kv_heads=self.kvheads,
                memory_config=self.mcs["heads"],
            )
        if self.qnorm is not None:
            if not prefill:
                q_mc, k_mc = q.memory_config(), k.memory_config()
                q = ttnn.sharded_to_interleaved(q, ttnn.L1_MEMORY_CONFIG)
                k = ttnn.sharded_to_interleaved(k, ttnn.L1_MEMORY_CONFIG)
                q = ops.rms_norm(q, self.qnorm, self.host.spec.eps)
                k = ops.rms_norm(k, self.knorm, self.host.spec.eps)
                q = ttnn.interleaved_to_sharded(q, q_mc)
                k = ttnn.interleaved_to_sharded(k, k_mc)
            else:
                q, k = (
                    ops.rms_norm(q, self.qnorm, self.host.spec.eps),
                    ops.rms_norm(k, self.knorm, self.host.spec.eps),
                )
        if self.rope:
            cs = (
                self.rope.prefill(0, x.shape[-2])
                if prefill
                else self._decode_rope(idx, rope_rows)
            )
            q, k = [
                self._rotate(z, *cs, decode=not prefill, sharded=rope_rows is not None)
                for z in (q, k)
            ]
        if prefill:
            if self.window:
                self.kv.fill(k, v, n)
            else:
                self.kv.fill(k, v)
            kw = {"sliding_window_size": self.window} if self.window else {}
            a = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                scale=self.d**-0.5,
                program_config=ops.sdpa_config(self.host.device),
                compute_kernel_config=ops.compute_config(),
                **kw,
            )
            joined = ttnn.experimental.nlp_concat_heads(
                a, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        else:
            page_table = None
            if self.window:
                pos, page_table = window_inputs[self.window]
            q, k, v = [ttnn.to_memory_config(z, self.mcs["heads"]) for z in (q, k, v)]
            self.kv.update(k, v, pos, page_table=page_table)
            a = self.kv.attend(
                q,
                pos,
                self.d**-0.5,
                ops.compute_config(),
                window=self.window or None,
                page_table=page_table,
            )
            a = ttnn.to_memory_config(a, self.mcs["sdpa_out"])
            joined = ttnn.experimental.nlp_concat_heads_decode(a, num_heads=self.heads)
            joined = ops.rows(ttnn.to_memory_config(joined, ttnn.DRAM_MEMORY_CONFIG), 1)
        if self.gate is not None:
            gate = tp.local_linear(x, self.gate)
            if self.layer.gate == "head":
                gate = gate[..., : self.heads]
                gate = ttnn.repeat_interleave(gate, self.d, dim=-1)
            joined = ttnn.multiply(joined, ttnn.sigmoid(gate))
        return tp.reduce_sum_mesh(tp.local_linear(joined, self.out), 4)


class StrataMoE:
    def __init__(self, host, layer):
        import torch
        import ttnn
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.runners import bh_tp4_ops as tp
        from tt_strata.runners.bh_kda_mla import BlackholeSigmoidGroupRouter

        self.host, self.layer = host, layer
        s, st, dev = host.spec, host.store, host.device
        pre = f"{s.prefix}layers.{layer}."
        group = (
            "mixer."
            if s.family == "nemotron_h"
            else "moe."
            if s.family == "step3p7"
            else "mlp."
        )
        p = pre + group
        gate = st.get_fp32(p + "gate.weight")
        self.router = None
        if s.router == "sigmoid":
            bias_name = next(
                (
                    p + leaf
                    for leaf in (
                        "gate.e_score_correction_bias",
                        "e_score_correction_bias",
                        "router_bias",
                    )
                    if p + leaf in st.records
                ),
                None,
            )
            bias = st.get_fp32(bias_name) if bias_name else torch.zeros(s.experts)
            self.router = BlackholeSigmoidGroupRouter(
                dev,
                4,
                gate,
                bias,
                top_k=s.top_k,
                n_group=s.router_groups,
                topk_group=s.topk_groups,
                routed_scaling_factor=s.routed_scale,
            )
            # Step stores FP32 coefficients. Other sources store BF16 router
            # weights, which remain exact with FP32 matmul accumulation.
            if s.family == "step3p7":
                self.router.w_gate = ttnn.as_tensor(
                    gate.T.contiguous(),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
                )
            self.router.w_gate_fl = None
        else:
            self.router_weight = tp.replicated_matrix(dev, gate, "bf16", 4)
        prefix, header = st.expert(layer)
        if header.get("activation", "silu") != s.activation:
            raise ValueError("Expert image activation differs from the model")
        self.P = (
            sm.pack_layer_from_bfp4_store
            if host.mode == "bfp4_r"
            else sm.pack_layer_from_mixed_store
        )(
            dev,
            prefix,
            H=s.latent,
            I=s.expert_hidden,
            E=s.experts,
            chips=4,
            dn_cpb=header["dn_cpb"],
            gu_ps=header["gu_ps"],
            max_banks=header["banks"],
        )
        self.batch_views = [self.P]
        # The stock single-row GU reader accepts up to two 64-tile scale passes.
        self.batch_decode = s.latent // 32 > 128 or s.activation == "relu2"
        if host.mode == "mckp":
            import numpy as np

            self.batch_views = []
            binary = (
                st.root / st.manifest["experts"][f"0:{layer}"]["header"]
            ).with_suffix(".bin")
            for bfp4 in (False, True):
                included = (sm.CODEC_BFP4_R,) if bfp4 else (sm.CODEC_S2K, sm.CODEC_S3K)
                routed_codecs = self.P["routed_codecs"].intersection(included)
                view = dict(self.P, is_bfp4_only=bfp4, routed_codecs=routed_codecs)
                any_local = False
                for part in ("gu_meta", "dn_meta"):
                    descriptor = header["tensors"][part]
                    with binary.open("rb") as file:
                        file.seek(descriptor["off"])
                        raw = (
                            np.frombuffer(file.read(descriptor["nbytes"]), "<u4")
                            .copy()
                            .reshape(4, s.experts * 8, 16)
                        )
                    keep = (raw[..., 0] == included[0]) if bfp4 else np.isin(raw[..., 0], included)
                    any_local |= bool(keep.any())
                    raw[..., 0] = np.where(keep, raw[..., 0], 255)
                    tensor = torch.from_numpy(
                        raw.view(np.uint8).reshape(descriptor["shape"])
                    )
                    view[part] = ttnn.from_torch(
                        tensor,
                        dtype=ttnn.uint8,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
                    )
                if any_local:
                    self.batch_views.append(view)
        self.shared = None
        self.shared_gate = None
        if s.shared:
            shared = (
                pre + "share_expert."
                if s.family == "step3p7"
                else p + ("shared_expert." if s.shared_gate else "shared_experts.")
            )
            self.shared = DenseMLP(host, shared, limit=s.layers[layer].shared_limit)
            if s.shared_gate:
                self.shared_gate = tp.replicated_matrix(
                    dev, st.get(p + "shared_expert_gate.weight"), "bf16", 4
                )
        if s.activation == "relu2":
            self.latent_in = tp.replicated_matrix(
                dev, st.get(p + "fc1_latent_proj.weight"), "bfp8", 4
            )
            self.latent_out = tp.replicated_matrix(
                dev, st.get(p + "fc2_latent_proj.weight"), "bfp8", 4
            )
            self.up_P = dict(
                self.P,
                H=s.expert_hidden,
                I=s.latent,
                dn=self.P["gu"],
                dn_meta=self.P["gu_meta"],
                bank_cols=sm._dn_bank_cols(s.expert_hidden, 8),
                core_slices=sm._dn_core_slices(
                    sm._dn_bank_cols(s.expert_hidden, 8), header["dn_cpb"]
                ),
            )

    def route(self, x, n):
        from tt_strata.kernels.bh_fast_aux import softmax_topk_router
        from tt_strata.runners import bh_tp4_ops as tp

        if self.router:
            return self.router.route_batch(x, n)
        s = self.host.spec
        logits = tp.local_linear(x, self.router_weight, out32=True)
        return softmax_topk_router(logits, E=s.experts, top_k=s.top_k, real_n=n)

    def relu2_batch(self, x, ids, weights, real):
        import ttnn
        from tt_strata.kernels import strata_moe_prefill as sp
        from tt_strata.runners import bh_tp4_ops as tp

        s = self.host.spec
        padded = x.shape[-2]
        assignments = real * s.top_k
        buckets = round_up(min(assignments, self.P["E_loc"] + assignments // 32), 16)
        hdr, desc, bucket_weights = sp.bucket_local_experts(
            ids, weights, self.P, T=real, k=s.top_k, max_buckets=buckets
        )
        latent = tp.local_linear(x, self.latent_in)
        rotated = sp._fwht128_batched_tile(
            latent, self.host.h128, rows_pad=padded, dim=s.latent
        )
        # The shared bucketer stores input-row indices in the second half of
        # each descriptor. Padded indices can read any valid row. The scatter
        # kernel uses each bucket's real count and ignores those rows.
        source_rows = ttnn.typecast(desc[..., 32:], ttnn.float32)
        source_rows = ttnn.typecast(
            ttnn.clamp(source_rows, min=0, max=real - 1), ttnn.uint32
        )
        gathered = ttnn.embedding(
            ttnn.reshape(source_rows, (1, buckets * 32)),
            ttnn.reshape(rotated, (padded, s.latent)),
            layout=ttnn.TILE_LAYOUT,
        )
        gathered = ttnn.reshape(gathered, (1, 1, buckets * 32, s.latent))
        up = sp._down_bfp4_batch(gathered, self.up_P, hdr, desc, max_buckets=buckets)
        act = ttnn.square(ttnn.relu(up))
        rotated_act = sp._fwht128_batched_tile(
            act, self.host.h128, rows_pad=buckets * 32, dim=s.expert_hidden
        )
        down = sp._down_bfp4_batch(
            ttnn.to_layout(rotated_act, ttnn.TILE_LAYOUT),
            self.P,
            hdr,
            desc,
            max_buckets=buckets,
        )
        return sp._scatter_add_buckets(
            down,
            hdr,
            desc,
            bucket_weights,
            T=real,
            t_pad=padded,
            H=s.latent,
            max_buckets=buckets,
        )

    def batched_experts(self, x, real, limit):
        import ttnn
        from tt_strata.kernels import strata_moe_prefill as sp

        from tt_strata.wave2.mixed_prefill import moe_prefill_mixed

        s = self.host.spec
        chunks = []
        for start in range(0, real, 512):
            count = min(512, real - start)
            padded = round_up(count, 32)
            part = x[..., start : start + padded, :]
            if part.shape[-2] < padded:
                part = ttnn.to_layout(
                    ttnn.pad(
                        ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT),
                        [(0, 0), (0, 0), (0, padded - part.shape[-2]), (0, 0)],
                        0,
                    ),
                    ttnn.TILE_LAYOUT,
                )
            ids, weights = self.route(part, count)
            if s.activation == "relu2":
                local = self.relu2_batch(part, ids, weights, count)
            else:
                local = None
                for view in self.batch_views:
                    fn = (
                        sp.moe_prefill_bfp4_ep
                        if view.get("is_bfp4_only")
                        else moe_prefill_mixed
                    )
                    y = fn(
                        part,
                        view,
                        ids,
                        weights,
                        T=count,
                        k=s.top_k,
                        h128=self.host.h128,
                        gu_exp_cpb=3,
                        swiglu_limit=limit,
                        reduce=False,
                    )
                    local = y if local is None else ttnn.add(local, y)
            chunks.append(local)
        routed = ttnn.concat(chunks, dim=2) if len(chunks) > 1 else chunks[0]
        return routed[..., : x.shape[-2], :]

    def __call__(self, x, *, n=None):
        import ttnn
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.runners import bh_tp4_ops as tp

        s = self.host.spec
        real = n if n is not None else 1
        limit = s.layers[self.layer].expert_limit or None
        with step_clamp_order(s.family == "step3p7" and bool(limit)):
            if n is None and not self.batch_decode:
                ids, weights = self.route(x, 1)
                routed = sm.moe_layer_ep(
                    x,
                    self.P,
                    ids,
                    weights,
                    s.top_k,
                    self.host.h128,
                    gu_exp_cpb=3,
                    swiglu_limit=limit,
                    reduce=False,
                )
            else:
                routed = self.batched_experts(x, real, limit)
        if s.activation == "relu2":
            routed = tp.local_linear(sm.reduce_sum_mesh(routed, 4), self.latent_out)
            return ttnn.add(routed, self.shared(x)) if self.shared else routed
        if self.shared:
            shared = self.shared(x, reduce=False)
            if self.shared_gate:
                shared = ttnn.multiply(
                    shared, ttnn.sigmoid(tp.local_linear(x, self.shared_gate))
                )
            routed = ttnn.add(routed, shared)
        return tp.reduce_sum_mesh(routed, 4)


class DecoderLayer:
    def __init__(self, host, i):
        from tensix_runner import ops

        s, st, layer = host.spec, host.store, host.spec.layers[i]
        self.host, self.layer = host, layer
        p = f"{s.prefix}layers.{i}."
        norm = "norm.weight" if s.family == "nemotron_h" else "input_layernorm.weight"
        self.norm = ops.norm_weight(host.device, st.get(p + norm), offset=s.norm_offset)
        self.post = (
            None
            if s.family == "nemotron_h"
            else ops.norm_weight(
                host.device,
                st.get(p + "post_attention_layernorm.weight"),
                offset=s.norm_offset,
            )
        )
        if layer.kind == "attention":
            self.mixer = GQAAttention(host, i)
        elif layer.kind == "gdn":
            self.mixer = qwen35_gdn(host, i)
        elif layer.kind == "mamba":
            from tensix_runner import kernels
            from tensix_runner.models.nemotron_h import LayerWeights, Mamba, _linear

            class Wave2Mamba(Mamba):
                """Return local row-parallel partial so Wave 2 always reduces via Ring all_gather."""

                def _output(self, y, z, *, residual=None, z_col=0, reduce=True, dense_out=False):
                    if z.shape[-2] == 1 and kernels.enabled() and getattr(self, "norm4", None) is not None:
                        return super()._output(
                            y, z, residual=residual, z_col=z_col, reduce=False, dense_out=dense_out
                        )
                    import ttnn

                    c = self.cfg
                    sz = ttnn.silu(z)
                    gated = ttnn.multiply(y, sz, dtype=ttnn.float32)
                    ttnn.deallocate(sz)
                    gw = self.loc_inner // self.loc_groups
                    parts = []
                    for g_idx in range(self.loc_groups):
                        grp = gated[..., g_idx * gw : (g_idx + 1) * gw]
                        sq = ttnn.square(grp)
                        ms = ttnn.mean(sq, dim=-1, keepdim=True)
                        ttnn.deallocate(sq)
                        ms_eps = ttnn.add(ms, c.eps)
                        ttnn.deallocate(ms)
                        inv = ttnn.rsqrt(ms_eps)
                        ttnn.deallocate(ms_eps)
                        parts.append(ttnn.multiply(grp, inv))
                        ttnn.deallocate(grp)
                        ttnn.deallocate(inv)
                    ttnn.deallocate(gated)
                    u_flat = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=-1)
                    for pt in parts:
                        if pt is not u_flat:
                            ttnn.deallocate(pt)
                    normed = ttnn.multiply(u_flat, self.norm, dtype=ttnn.bfloat16)
                    ttnn.deallocate(u_flat)
                    out = _linear(normed, self.out, residual=residual, reduce=False)
                    ttnn.deallocate(normed)
                    return out

            self.mixer = Wave2Mamba(host, LayerWeights(host, i))
        elif layer.kind == "kda":
            from tt_strata.wave2.solar_kda import SolarKDA

            self.mixer = SolarKDA(host, i)
        else:
            self.mixer = None
        self.ffn = (
            StrataMoE(host, i)
            if layer.moe
            else (DenseMLP(host, p + "mlp.") if self.post else None)
        )

    def reset(self):
        import ttnn

        if self.mixer is None or self.layer.kind == "attention":
            # Prefill overwrites the visible KV pages. Future positions are masked.
            return
        if self.layer.kind == "kda":
            self.mixer.reset()
            return
        names = (
            ("state", "conv_state_3d")
            if self.layer.kind == "gdn"
            else ("state", "history")
        )
        for name in names:
            tensor = getattr(self.mixer, name)
            zero = ttnn.zeros_like(tensor)
            ttnn.copy(zero, tensor)
            ttnn.deallocate(zero)

    def __call__(self, x, pos=None, idx=None, *, n=None, window_inputs=None, rope_rows=None):
        import ttnn
        from tensix_runner import ops

        norm = ops.rms_norm(x, self.norm, self.host.spec.eps)
        if self.mixer is None:
            return ttnn.add(x, self.ffn(norm, n=n), dtype=ttnn.bfloat16)
        if self.layer.kind == "attention":
            y = self.mixer(norm, pos, n=n, idx=idx, window_inputs=window_inputs, rope_rows=rope_rows)
        elif self.layer.kind == "gdn":
            y = (
                self.mixer.prefill(norm, None, None, n)
                if n is not None
                else self.mixer.decode(norm, None, None, pos, {})
            )
        elif self.layer.kind == "kda":
            y = self.mixer(norm, n=n)
        else:
            from tt_strata.runners import bh_tp4_ops as tp

            real_norm = ops.rows(norm, n) if n is not None else norm
            y = ttnn.unsqueeze_to_4D(self.mixer(real_norm, pos, reduce=False))
            if n is not None and n < x.shape[-2]:
                y = ttnn.to_layout(
                    ttnn.pad(
                        ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT),
                        [(0, 0), (0, 0), (0, x.shape[-2] - n), (0, 0)],
                        0,
                    ),
                    ttnn.TILE_LAYOUT,
                )
            y = tp.reduce_sum_mesh(y, 4)
        x = ttnn.add(x, y, dtype=ttnn.bfloat16)
        if self.post is not None:
            norm = ops.rms_norm(x, self.post, self.host.spec.eps)
            y = (
                self.ffn(norm, n=n)
                if isinstance(self.ffn, StrataMoE)
                else self.ffn(norm)
            )
            x = ttnn.add(x, y, dtype=ttnn.bfloat16)
        return x


class DeviceModel:
    def __init__(self, store, device, max_seq, *, mode=None):
        import ttnn
        from tensix_runner import ops
        from tt_strata.kernels import strata_moe as sm
        from tt_strata.runners import bh_tp4_ops as tp

        self.store = self.export = store
        self.spec, self.device, self.max_seq = store.spec, device, max_seq
        self.chips = self.tp_chips = 4
        self.mode = mode or store.manifest["mode"]
        if self.mode != store.manifest["mode"]:
            raise ValueError("--mode differs from packed store")
        s, c = self.spec, store.text_config
        if max_seq <= 0 or max_seq % 32 or max_seq > s.max_seq:
            raise ValueError("max_seq must be whole tiles within the checkpoint limit")
        self.h128 = sm.fwht128_matrix(device)
        self.rope_tables = {}
        self.reuse_decode_rope = os.environ.get("STRATA_REUSE_DECODE_ROPE") == "1"
        self.windows = {
            window: min(max_seq, round_up(window + 31, 32)) // 32
            for window in sorted({layer.window for layer in s.layers if layer.window})
        }
        self.cfg = SimpleNamespace(
            head_dim=s.layers[0].head_dim, heads=s.layers[0].q_heads
        )
        if s.family == "qwen3_5_moe":
            from tensix_runner.models.qwen35 import Config

            self.cfg = Config(c, moe=True)
        elif s.family == "nemotron_h":
            inner = c["mamba_num_heads"] * c["mamba_head_dim"]
            groups = c["n_groups"] * c["ssm_state_size"]
            self.cfg = SimpleNamespace(
                dim=s.hidden,
                inner=inner,
                group_state=groups,
                conv=inner + 2 * groups,
                ssm_heads=c["mamba_num_heads"],
                channels=c["mamba_head_dim"],
                groups=c["n_groups"],
                state=c["ssm_state_size"],
                taps=c["conv_kernel"],
                eps=s.eps,
                kernel_scan=lambda enabled: enabled,
            )
        self.layers = [DecoderLayer(self, i) for i in range(len(s.layers))]
        self.embedding = ttnn.from_torch(
            store.get(store.embed_name),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=-1),
        )
        self.final_norm = ops.norm_weight(
            device, store.get(store.adapter.norm_name), offset=s.norm_offset
        )
        self.head = tp.sharded_col_matrix(
            device, store.get(store.head_name), store.head_format, 4
        )
        self.trace = None
        self.trace_inputs = self.trace_output = None
        self.length = 0
        self.original_down_kw = sm.default_dn_kw
        sm.default_dn_kw = down_kw

    def rope_for(self, layer):
        from tensix_runner.rope import HfRope

        layer_spec = self.spec.layers[layer]
        if not layer_spec.rotary_dim:
            return None
        scaling = rope_scaling_for_layer(self.spec, layer_spec)
        key = (
            layer_spec.rotary_dim,
            layer_spec.theta,
            json.dumps(scaling, sort_keys=True),
            layer_spec.rope_interleaved,
        )
        if key not in self.rope_tables:
            if layer_spec.rope_interleaved:
                from tensix_runner.models.glm4v_text import Glm4vRope

                cfg = SimpleNamespace(
                    theta=layer_spec.theta,
                    head_dim=layer_spec.rotary_dim,
                    rotary_dim=layer_spec.rotary_dim,
                )
                self.rope_tables[key] = Glm4vRope(self.device, cfg, self.max_seq)
            else:
                inv, gain = rope_parameters(self.spec, layer)
                self.rope_tables[key] = HfRope(
                    self.device,
                    layer_spec.rotary_dim,
                    self.max_seq,
                    layer_spec.theta,
                    inv,
                    amplitude=gain,
                )
        return self.rope_tables[key]

    def head_configs(self, heads, dim):
        import ttnn
        from tensix_runner import ops

        grid = ops.user_grid(self.device, 1)

        def config(rows, width):
            return ttnn.create_sharded_memory_config(
                shape=(rows, width),
                core_grid=grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

        return {
            "heads": config(32, dim),
            "sdpa_out": config(-(-heads // 32) * 32, dim),
            "rope": config(32, dim),
        }

    def inputs(self, token, position, *, device=True):
        import torch
        import ttnn

        if not device and not self.windows:
            host = cached_decode_inputs(self, token, position, ids_width=1)
            if host is not None:
                return host

        options = {"mesh_mapper": ttnn.ReplicateTensorToMesh(self.device)}
        if device:
            options["device"] = self.device

        def put(value, dtype):
            return ttnn.from_torch(
                torch.tensor(value, dtype=torch.int32),
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                **options,
            )

        ids = put([[token]], ttnn.uint32)
        pos = put([position], ttnn.int32)
        idx = put([[position]], ttnn.uint32)
        sliding = []
        for blocks in self.windows.values():
            relative, phase = sliding_position(position, blocks)
            sliding.extend(
                (
                    put([relative], ttnn.int32),
                    put([[(phase + b) % blocks for b in range(blocks)]], ttnn.int32),
                )
            )
        return ids, pos, idx, *sliding

    def embed(self, ids):
        import ttnn
        from tt_strata.kernels import strata_moe as sm

        local = ttnn.embedding(ids, self.embedding, layout=ttnn.TILE_LAYOUT)
        # A 4096 x 12288 BF16 embedding takes 96 MiB. Keeping it in L1
        # also places the first residual add there, exhausting the banks.
        # Only single-token decode should inherit the L1 collective setting.
        rows = ids.shape[-1]
        return sm.all_gather_mesh(
            ttnn.reshape(local, (1, 1, rows, self.spec.hidden // 4)),
            4,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if rows > 1 else None,
        )

    def top1(self, x):
        import ttnn
        from tensix_runner import ops
        from tt_strata.runners import bh_tp4_ops as tp

        x = ops.rms_norm(x, self.final_norm, self.spec.eps)
        local = tp.local_linear(x, self.head)
        logits = tp.all_gather_mesh(local, 4)
        return ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=3)

    def _body(self, ids, pos, idx, *sliding):
        window_inputs = dict(zip(self.windows, zip(sliding[::2], sliding[1::2])))
        # Scope the device rows to one token. Trace replay must gather from
        # the current index on device, even when its buffer address is stable.
        rope_rows = {} if self.reuse_decode_rope else None
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, pos, idx, window_inputs=window_inputs, rope_rows=rope_rows)
        return self.top1(x)

    def prefill(self, tokens):
        import torch
        import ttnn

        if not tokens or len(tokens) >= self.max_seq:
            raise ValueError("Prompt must be nonempty and leave space for decode")
        self.reset()
        n = len(tokens)
        ids = torch.zeros((1, -(-n // 32) * 32), dtype=torch.int32)
        ids[0, :n] = torch.tensor(tokens, dtype=torch.int32)
        ids = ttnn.from_torch(
            ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.device),
        )
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, n=n)
        self.length = n
        out = self.top1(x[..., n - 1 : n, :])
        ttnn.synchronize_device(self.device)
        return int(ttnn.to_torch(out).reshape(-1)[0])

    def step(self, token, *, traced=False):
        import ttnn

        if self.length >= self.max_seq:
            raise ValueError("KV capacity exhausted")
        if traced:
            if self.trace is None:
                raise ValueError("Capture the trace before traced decode")
            for host, dev in zip(
                self.inputs(token, self.length, device=False), self.trace_inputs
            ):
                ttnn.copy_host_to_device_tensor(host, dev)
            ttnn.execute_trace(self.device, self.trace, cq_id=0, blocking=True)
            out = self.trace_output
        else:
            out = self._body(*self.inputs(token, self.length))
        ttnn.synchronize_device(self.device)
        self.length += 1
        return int(ttnn.to_torch(out).reshape(-1)[0])

    def capture(self, tokens):
        import ttnn

        if self.trace is not None:
            return
        token = self.prefill(tokens)
        self.trace_inputs = self.inputs(token, len(tokens))
        self._body(*self.trace_inputs)
        ttnn.synchronize_device(self.device)
        # Warmup/capture alter recurrent state. Re-prefill restores the same
        # persistent buffers after capture, before any token is measured.
        self.prefill(tokens)
        trace = ttnn.begin_trace_capture(self.device, cq_id=0)
        self.trace_output = self._body(*self.trace_inputs)
        ttnn.end_trace_capture(self.device, trace, cq_id=0)
        self.trace = trace
        self.prefill(tokens)

    def reset(self):
        for layer in self.layers:
            layer.reset()
        self.length = 0

    def close(self):
        from tt_strata.kernels import strata_moe as sm

        sm.default_dn_kw = self.original_down_kw
        if self.trace is not None:
            import ttnn

            ttnn.release_trace(self.device, self.trace)
            self.trace = None
