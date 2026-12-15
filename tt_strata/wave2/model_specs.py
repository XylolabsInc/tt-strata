# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Model contracts derived from the supplied config and safetensors index."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from tt_strata.generic.arch_adapters import MODELS, ROOT, default_meta_dir, load_model


@dataclass(frozen=True)
class Profile:
    meta: str
    mode: str
    bpw: int
    weights_gib: float
    runner: str


PROFILES = {
    "qwen35_122b": Profile("qwen3_5-122b-a10b", "bfp4_r", 450, 17.77, "qwen35"),
    "nemotron3_super_120b": Profile(
        "nvidia-nemotron-3-super-120b-a12b-bf16", "bfp4_r", 450, 17.06, "nemotron"
    ),
    "glm45_air": Profile("glm-4_5-air", "bfp4_r", 450, 14.93, "unified"),
    "solar_open_100b": Profile("solar-open-100b", "bfp4_r", 450, 14.30, "unified"),
    "devstral2_123b": Profile(
        "devstral-2-123b-instruct-2512", "bfp4", 450, 17.04, "dense"
    ),
    "nemotron35_super_vl_120b": Profile(
        "nvidia-nemotron-3_5-super-vl-120b-a12b-bf16", "bfp4_r", 450, 18.63, "nemotron"
    ),
    "qwen3_235b": Profile(
        "qwen3-235b-a22b-instruct-2507", "mckp", 325, 23.72, "unified"
    ),
    "step37_flash": Profile("step-3_7-flash", "mckp", 325, 23.54, "unified"),
    "solar_open2_250b": Profile("solar-open2-250b", "mckp", 310, 24.20, "unified"),
    "k_exaone_236b": Profile("k-exaone-236b-a23b", "mckp", 325, 23.88, "unified"),
}


@dataclass(frozen=True)
class LayerSpec:
    kind: str
    moe: bool
    q_heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    theta: float
    rope_scaled: bool
    rope_interleaved: bool
    window: int
    qk_norm: bool
    gate: str
    expert_limit: float
    shared_limit: float


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    repo: str
    family: str
    prefix: str
    hidden: int
    intermediate: int
    expert_hidden: int
    experts: int
    top_k: int
    shared: int
    latent: int
    activation: str
    router: str
    router_bias: bool
    router_groups: int
    topk_groups: int
    normalize_topk: bool
    routed_scale: float
    norm_offset: float
    eps: float
    attention_bias: bool
    shared_gate: bool
    vocab: int
    max_seq: int
    rope_scaling: dict
    layers: tuple[LayerSpec, ...]
    config_sha256: str
    index_sha256: str
    tensor_count: int

    @classmethod
    def load(cls, slug, meta=None):
        profile = PROFILES[slug]
        directory = Path(meta) if meta is not None else default_meta_dir(profile.meta)
        adapter, index = load_model(directory, MODELS[profile.meta])
        return cls.from_adapter(slug, adapter, index), adapter, index

    @classmethod
    def from_adapter(cls, slug, a, index):
        inventory = a.inventory(index)
        c, f = a.c, a.family
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        scaling_types = c.get("yarn_only_types") or ()
        layer_types = c.get("layer_types") or [None] * a.layers
        step_moe = (
            {int(n) for n in c["moe_layers_enum"].split(",")}
            if f == "step3p7"
            else set()
        )
        kinds = []
        per_layer = defaultdict(dict)
        for name, t in inventory.items():
            if t.layer is not None and not t.auxiliary:
                per_layer[t.layer][name] = t
        for i in range(a.layers):
            names = per_layer[i]
            q, kv = a.heads(i)
            theta = c.get("rope_theta", rope.get("rope_theta", 10000))
            if isinstance(theta, list):
                theta = theta[i]
            fraction = c.get(
                "partial_rotary_factors",
                [c.get("partial_rotary_factor", rope.get("partial_rotary_factor", 1.0))]
                * a.layers,
            )[i]
            kind = a.layer_kind(i)
            use_rope = (
                c.get("use_rope", True) and f != "nemotron_h" and kind == "attention"
            )
            if f == "exaone_moe" and layer_types[i] == "full_attention":
                use_rope = False
            if c.get("use_rope_layers"):
                use_rope = use_rope and c["use_rope_layers"][i]
            gate = "none"
            if f == "qwen3_5_moe" and kind == "attention":
                gate = "vector_interleaved"
            elif any(n.endswith("self_attn.g_proj.weight") for n in names):
                gate = "vector" if f == "solar_open2" else "head"
            qk = (
                c.get(
                    "use_qk_norm",
                    f in {"qwen3_moe", "qwen3_5_moe", "exaone_moe", "step3p7"},
                )
                and kind == "attention"
            )
            if f == "nemotron_h":
                moe = kind == "moe"
            elif f == "step3p7":
                moe = i in step_moe
            elif "is_moe_layer" in c:
                moe = c["is_moe_layer"][i]
            else:
                moe = (
                    bool(a.e)
                    and i >= c.get("first_k_dense_replace", 0)
                    and i not in c.get("mlp_only_layers", [])
                )
            limits = c.get("swiglu_limits", [0] * a.layers)
            shared_limits = c.get("swiglu_limits_shared", [0] * a.layers)
            kinds.append(
                LayerSpec(
                    kind,
                    moe,
                    q,
                    kv,
                    a.head_dim,
                    int(a.head_dim * fraction) if use_rope else 0,
                    float(theta),
                    use_rope
                    and bool(rope)
                    and (not scaling_types or layer_types[i] in scaling_types),
                    use_rope and f == "glm4_moe" and c.get("rope_interleave", False),
                    a.window(i),
                    qk,
                    gate,
                    float(limits[i]),
                    float(shared_limits[i]),
                )
            )
        bias = c.get(
            "use_moe_router_bias",
            f
            in {
                "glm4_moe",
                "solar_open",
                "solar_open2",
                "exaone_moe",
                "step3p7",
                "nemotron_h",
            },
        )
        router = c.get("scoring_func", c.get("moe_router_activation"))
        if router is None:
            router = "sigmoid" if bias else "softmax"
        return cls(
            slug,
            a.model.repo,
            f,
            a.prefix,
            a.h,
            c.get("intermediate_size", 0),
            a.i,
            a.e,
            c.get("num_experts_per_tok", c.get("moe_top_k", 0)),
            a.shared,
            a.latent,
            "relu2" if f == "nemotron_h" else "silu",
            router,
            bias,
            c.get("n_group", 1),
            c.get("topk_group", 1),
            c.get("norm_topk_prob", c.get("norm_expert_weight", True)),
            float(
                c.get("routed_scaling_factor", c.get("moe_router_scaling_factor", 1))
            ),
            1.0 if f in {"qwen3_5_moe", "step3p7"} else 0.0,
            float(c.get("rms_norm_eps", c.get("layer_norm_epsilon", 1e-5))),
            c.get("attention_bias", False),
            f == "qwen3_5_moe",
            a.vocab,
            c["max_position_embeddings"],
            rope,
            tuple(kinds),
            hashlib.sha256(json.dumps(a.config, sort_keys=True).encode()).hexdigest(),
            index["index_sha256"],
            len(index["weight_map"]),
        )

    def validate(self, a, index):
        """Reject missing projections, incorrect schedules, orphan experts, and bad TP splits."""
        from tt_strata.generic.arch_adapters import shard_slices

        inv = a.inventory(index)
        if self != self.from_adapter(self.slug, a, index):
            raise ValueError("ModelSpec does not match the checkpoint metadata")
        if len(self.layers) != a.layers or self.tensor_count != len(inv):
            raise ValueError("Layer or tensor coverage mismatch")
        if self.hidden % 128 or self.vocab % 128:
            raise ValueError("Hidden/vocabulary dimensions must support TP4 tiles")
        if self.experts and (
            self.experts % 4 or self.experts % 32 or not 0 < self.top_k <= self.experts
        ):
            raise ValueError("Invalid expert geometry")
        if self.experts and (self.expert_hidden % 128 or self.latent % 128):
            raise ValueError("Expert dimensions must support FWHT-128")
        if self.experts and (
            self.router not in {"sigmoid", "softmax"}
            or not self.normalize_topk
            or not 1 <= self.topk_groups <= self.router_groups
            or self.experts % self.router_groups
            or self.top_k > self.experts // self.router_groups * self.topk_groups
        ):
            raise ValueError("Unsupported router geometry or scoring")
        if self.shared % 4 or self.intermediate % 4:
            raise ValueError("Feed-forward widths must support TP4")
        for t in inv.values():
            if t.shape is not None and t.placement not in {"replicate", "expert"}:
                for rank in range(4):
                    q, kv = (
                        a.heads(t.layer, t.auxiliary) if t.placement == "kv" else (0, 0)
                    )
                    shard_slices(t, rank, kv, q)
        expert_layers = defaultdict(list)
        for tensor in inv.values():
            if tensor.precision == "expert" and not tensor.auxiliary:
                expert_layers[tensor.layer].append(tensor)
        for i, layer in enumerate(self.layers):
            pre = f"{self.prefix}layers.{i}."

            def require(suffix, shape=None, pre=pre):
                key = pre + suffix
                if key not in inv:
                    raise ValueError(f"Missing required tensor {key}")
                if shape is not None and inv[key].shape != shape:
                    raise ValueError(f"Invalid shape for {key}: expected {shape}")

            if self.family == "nemotron_h":
                require("norm.weight")
            else:
                require("input_layernorm.weight")
                require("post_attention_layernorm.weight")
            if layer.kind == "attention":
                if (
                    layer.q_heads % 4
                    or layer.q_heads % layer.kv_heads
                    or layer.head_dim % 32
                ):
                    raise ValueError(f"Layer {i}: invalid Q/KV dimensions")
                if layer.kv_heads % 4 and 4 % layer.kv_heads:
                    raise ValueError(
                        f"Layer {i}: KV heads cannot be sharded or replicated"
                    )
                att = "mixer." if self.family == "nemotron_h" else "self_attn."
                for p in "qkvo":
                    require(att + p + "_proj.weight")
                for p in "qk":
                    if layer.qk_norm:
                        require(att + p + "_norm.weight")
                    elif pre + att + p + "_norm.weight" in inv:
                        raise ValueError("Unexpected QK norm")
                if layer.rotary_dim % 2 or layer.rotary_dim > layer.head_dim:
                    raise ValueError("Invalid partial RoPE dimension")
                if self.attention_bias:
                    for p in "qkv":
                        require(att + p + "_proj.bias")
            elif layer.kind == "gdn":
                for p in (
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_a.weight",
                    "in_proj_b.weight",
                    "out_proj.weight",
                    "conv1d.weight",
                    "A_log",
                    "dt_bias",
                    "norm.weight",
                ):
                    require("linear_attn." + p)
            elif layer.kind == "mamba":
                for p in (
                    "in_proj.weight",
                    "out_proj.weight",
                    "conv1d.weight",
                    "conv1d.bias",
                    "A_log",
                    "D",
                    "dt_bias",
                    "norm.weight",
                ):
                    require("mixer." + p)
            elif layer.kind == "kda":
                for p in (
                    "q_proj.weight",
                    "k_proj.weight",
                    "v_proj.weight",
                    "o_proj.weight",
                    "q_conv1d.weight",
                    "k_conv1d.weight",
                    "v_conv1d.weight",
                    "f_a_proj.weight",
                    "f_b_proj.weight",
                    "g_a_proj.weight",
                    "g_b_proj.weight",
                    "b_proj.weight",
                    "A_log",
                    "dt_bias",
                    "o_norm.weight",
                ):
                    require("self_attn." + p)
            else:
                if layer.kind != "moe":
                    raise ValueError(f"Unknown mixer: {layer.kind}")
            expected = set()
            for t in expert_layers[i]:
                for e in [t.expert] if t.expert is not None else range(t.shape[0]):
                    ps = (
                        ("gate", "up") if t.projection == "gate_up" else (t.projection,)
                    )
                    for p in ps:
                        if (e, p) in expected:
                            raise ValueError("Duplicate expert projection")
                        expected.add((e, p))
            if layer.moe:
                projections = (
                    ("up", "down")
                    if self.activation == "relu2"
                    else ("gate", "up", "down")
                )
                if expected != {
                    (e, p) for e in range(self.experts) for p in projections
                }:
                    raise ValueError(f"Layer {i}: incomplete expert coverage")
                group = (
                    "mixer."
                    if self.family == "nemotron_h"
                    else "moe."
                    if self.family == "step3p7"
                    else "mlp."
                )
                require(group + "gate.weight", (self.experts, self.hidden))
                if self.router_bias and not any(
                    pre + group + leaf in inv
                    for leaf in (
                        "gate.e_score_correction_bias",
                        "e_score_correction_bias",
                        "router_bias",
                    )
                ):
                    raise ValueError(f"Layer {i}: missing router correction bias")
                if self.shared:
                    shared = (
                        "share_expert."
                        if self.family == "step3p7"
                        else group
                        + ("shared_expert." if self.shared_gate else "shared_experts.")
                    )
                    for projection in projections:
                        shape = (
                            (self.hidden, self.shared)
                            if projection == "down"
                            else (self.shared, self.hidden)
                        )
                        require(shared + projection + "_proj.weight", shape)
                if self.shared_gate:
                    require(group + "shared_expert_gate.weight", (1, self.hidden))
                if self.family == "nemotron_h":
                    require(
                        group + "fc1_latent_proj.weight", (self.latent, self.hidden)
                    )
                    require(
                        group + "fc2_latent_proj.weight", (self.hidden, self.latent)
                    )
            elif expected:
                raise ValueError("Unexpected experts in dense layer")
            elif self.family != "nemotron_h":
                for projection in ("gate", "up", "down"):
                    require("mlp." + projection + "_proj.weight")
        return {
            "tensor_count": len(inv),
            "layers": dict(Counter(layer.kind for layer in self.layers)),
            "moe_layers": sum(layer.moe for layer in self.layers),
            "index_sha256": self.index_sha256,
        }

    def to_dict(self):
        return asdict(self)


def load_specs():
    return {slug: ModelSpec.load(slug)[0] for slug in PROFILES}
