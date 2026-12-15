# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tensor names, logical shapes and TP4/EP4 placement for the local checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from math import prod
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
CHIPS = 4
INDEX = "model.safetensors.index.json"


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    family: str
    mode: str = "bfp4_r"
    bpw: int = 325  # hundredths of a bit per routed weight


MODELS = {
    "gpt-oss-120b": Model("gpt-oss-120b", "openai/gpt-oss-120b", "gpt_oss", "bfp4"),
    "nvidia-nemotron-3-super-120b-a12b-bf16": Model(
        "NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "nemotron_h",
    ),
    "nvidia-nemotron-3_5-super-vl-120b-a12b-bf16": Model(
        "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "nemotron_h",
    ),
    "qwen3_5-122b-a10b": Model("Qwen3.5-122B-A10B", "Qwen/Qwen3.5-122B-A10B", "qwen3_5_moe"),
    "glm-4_5-air": Model("GLM-4.5-Air", "zai-org/GLM-4.5-Air", "glm4_moe"),
    "solar-open-100b": Model("Solar-Open-100B", "upstage/Solar-Open-100B", "solar_open"),
    "devstral-2-123b-instruct-2512": Model(
        "Devstral-2-123B-Instruct-2512", "mistralai/Devstral-2-123B-Instruct-2512", "ministral3", "bfp4",
    ),
    "minimax-m3_1-flash": Model(
        "MiniMax-M3.1-Flash", "MiniMaxAI/MiniMax-M3.1-Flash", "minimax_m3_vl", "mckp",
    ),
    "step-3_7-flash": Model("Step-3.7-Flash", "stepfun-ai/Step-3.7-Flash", "step3p7", "mckp"),
    "solar-open2-250b": Model(
        "Solar-Open2-250B", "upstage/Solar-Open2-250B", "solar_open2", "mckp", 310,
    ),
    "k-exaone-236b-a23b": Model("K-EXAONE-236B-A23B", "LGAI-EXAONE/K-EXAONE-236B-A23B", "exaone_moe", "mckp"),
    "qwen3-235b-a22b-instruct-2507": Model(
        "Qwen3-235B-A22B-Instruct-2507", "Qwen/Qwen3-235B-A22B-Instruct-2507", "qwen3_moe", "mckp",
    ),
}

DTYPE_BYTES = {
    "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "I8": 1,
    "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E8M0": 1, "F8_E8M0FNU": 1,
}


class MissingIndex(ValueError):
    """The supplied index is an unresolved Git LFS pointer."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_index(path: Path) -> dict:
    raw = path.read_bytes()
    if raw.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        values = dict(line.split(" ", 1) for line in raw.decode().splitlines())
        resolved = path.with_name("model.safetensors.index.resolved.json")
        if not resolved.is_file():
            raise MissingIndex(f"{path}: Git LFS object {values['oid']} ({values['size']} bytes) required")
        raw = resolved.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if values["oid"] != f"sha256:{digest}" or len(raw) != int(values["size"]):
            raise ValueError(f"{resolved}: Git LFS size or digest mismatch")
    result = json.loads(raw, object_pairs_hook=_unique)
    result["index_sha256"] = hashlib.sha256(raw).hexdigest()
    weight_map = result["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{path}: expected a nonempty weight_map")
    for name, shard in weight_map.items():
        if not name or not isinstance(shard, str) or not re.fullmatch(r"[\w.-]+\.safetensors", shard):
            raise ValueError(f"{path}: invalid tensor-to-shard entry {name!r}: {shard!r}")
    return result


@dataclass(frozen=True)
class TensorSpec:
    role: str
    shape: tuple[int, ...] | None
    precision: str
    placement: str = "replicate"
    dtype: str = "BF16"
    layer: int | None = None
    expert: int | None = None
    projection: str | None = None
    segments: tuple[int, ...] = ()
    source_shape: tuple[int, ...] | None = None
    auxiliary: bool = False
    sidecars: dict[str, tuple[tuple[int, ...] | None, str]] = field(default_factory=dict)
    source_transposed: bool = False

    @property
    def params(self):
        return None if self.shape is None else prod(self.shape)

    @property
    def source_bytes(self):
        shape = self.source_shape if self.source_shape is not None else self.shape
        return None if shape is None else prod(shape) * DTYPE_BYTES[self.dtype]


class Adapter:
    def __init__(self, model: Model, config: dict):
        self.model, self.config = model, config
        self.c = c = config.get("text_config", config.get("llm_config", config))
        self.family = f = model.family
        accepted = {f, "nemotron_h_omni"} if f == "nemotron_h" else {f}
        if config.get("model_type") not in accepted:
            raise ValueError(f"{model.name}: unexpected model_type {config.get('model_type')!r}")
        self.h = c["hidden_size"]
        self.layers = c.get("num_hidden_layers") or len(c["layers_block_type"])
        self.vocab = c["vocab_size"]
        self.q_heads = c["num_attention_heads"]
        self.kv_heads = c.get("num_key_value_heads", c.get("num_attention_groups"))
        self.head_dim = c["head_dim"]
        self.e = next((c[k] for k in (
            "n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts",
        ) if k in c), 0)
        self.i = c.get("moe_intermediate_size", c.get("intermediate_size"))
        self.shared = next((c[k] for k in (
            "shared_expert_intermediate_size", "moe_shared_expert_intermediate_size",
            "shared_intermediate_size", "share_expert_dim",
        ) if k in c), self.i * c.get("num_shared_experts", c.get("n_shared_experts", 0)))
        self.latent = c.get("moe_latent_size", self.h)
        self.quant = config.get("quantization_config", {}).get("quant_method")
        self.prefix = {
            "qwen3_5_moe": "model.language_model.",
            "nemotron_h": "language_model.backbone." if "llm_config" in config else "backbone.",
            "minimax_m3_vl": "language_model.model.",
        }.get(f, "model.")
        self.head_name = "language_model.lm_head.weight" if (
            f == "nemotron_h" and "llm_config" in config or f == "minimax_m3_vl"
        ) else "lm_head.weight"
        self.embed_name = self.prefix + ("embeddings.weight" if f == "nemotron_h" else "embed_tokens.weight")
        self.norm_name = self.prefix + ("norm_f.weight" if f == "nemotron_h" else "norm.weight")

    def layer_kind(self, layer):
        c, f = self.c, self.family
        if f == "nemotron_h":
            if "layers_block_type" in c:
                return c["layers_block_type"][layer]
            return {"*": "attention", "E": "moe", "M": "mamba"}[c["hybrid_override_pattern"][layer]]
        if f == "qwen3_5_moe" and c["layer_types"][layer] == "linear_attention":
            return "gdn"
        if f == "solar_open2" and layer not in c["gqa_layers"]:
            return "kda"
        return "attention"

    def heads(self, layer, auxiliary=False):
        if self.family == "step3p7" and layer is not None and layer < len(self.c["layer_types"]):
            other = self.c["attention_other_setting"]
            if self.c["layer_types"][layer] == other["attention_type"]:
                return other["num_attention_heads"], other["num_attention_groups"]
        if self.family == "solar_open2" and self.layer_kind(layer) == "kda":
            linear = self.c["linear_attn_config"]
            return linear["num_heads"], linear.get("num_kv_heads") or linear["num_heads"]
        return self.q_heads, self.kv_heads

    def window(self, layer):
        c = self.c
        if "sliding_windows" in c:
            return c["sliding_windows"][layer]
        if "layer_types" in c and c["layer_types"][layer] == "sliding_attention":
            return c["sliding_window"]
        return 0

    def _attention(self, suffix, layer, auxiliary):
        h, d, f = self.h, self.head_dim, self.family
        q, kv = self.heads(layer, auxiliary)
        kda = f == "solar_open2" and self.layer_kind(layer) == "kda"
        role = "gdn_kda" if kda else "attention"
        m = re.fullmatch(r"([qkvo])_proj\.(weight|bias)", suffix)
        if m:
            p, kind = m.groups()
            widths = {"q": (q * d * (2 if f == "qwen3_5_moe" else 1), h),
                      "k": (kv * d, h), "v": (kv * d, h), "o": (h, q * d)}
            placement = {"q": "rows", "k": "kv", "v": "kv", "o": "cols"}[p]
            if kind == "bias":
                return TensorSpec(role, widths[p][:1], "bf16", "replicate" if p == "o" else placement)
            return TensorSpec(role, widths[p], "bfp4" if f == "ministral3" else "bfp8", placement)
        if suffix in {"q_norm.weight", "k_norm.weight"}:
            return TensorSpec(role, (d,), "bf16")
        if f == "minimax_m3_vl":
            sparse = self.c["sparse_attention_config"]
            index_dim = sparse["sparse_index_dim"]
            if suffix in {"index_q_norm.weight", "index_k_norm.weight"}:
                return TensorSpec(role, (index_dim,), "bf16")
            if suffix == "index_q_proj.weight":
                return TensorSpec(role, (sparse["sparse_num_index_heads"] * index_dim, h), "bfp8", "rows")
            if suffix == "index_k_proj.weight":
                return TensorSpec(role, (index_dim, h), "bfp8")
        if f == "gpt_oss" and suffix == "sinks":
            return TensorSpec(role, (q,), "bf16", "rows")
        if suffix == "g_proj.weight" and f in {"solar_open2", "step3p7"}:
            return TensorSpec(role, (q * d, h), "bfp8", "rows") if f == "solar_open2" else TensorSpec(
                role, (q, h), "bf16", "rows",
            )
        if kda:
            if suffix in {"A_log", "dt_bias"}:
                shape = (1, 1, q, 1) if suffix == "A_log" else (q * d,)
                return TensorSpec(role, shape, "bf16", "heads3" if suffix == "A_log" else "rows")
            if suffix == "o_norm.weight":
                return TensorSpec(role, (d,), "bf16")
            if re.fullmatch(r"[qkv]_conv1d.weight", suffix):
                n = (q if suffix[0] == "q" else kv) * d
                return TensorSpec(role, (n, 1, self.c["linear_attn_config"]["short_conv_kernel_size"]), "bf16", "rows")
            if suffix == "b_proj.weight":
                return TensorSpec(role, (q, h), "bf16", "rows")
            if suffix in {"f_a_proj.weight", "g_a_proj.weight"}:
                return TensorSpec(role, (d, h), "bfp8")
            if suffix in {"f_b_proj.weight", "g_b_proj.weight"}:
                return TensorSpec(role, (q * d, d), "bfp8", "rows")
        return None

    def _recurrent(self, suffix):
        c = self.c
        if self.family == "nemotron_h":
            n = c["mamba_num_heads"]
            inner = n * c["mamba_head_dim"]
            group = c["n_groups"] * c["ssm_state_size"]
            seg = (inner, group, group)
            conv = sum(seg)
            return {
                "in_proj.weight": TensorSpec("mamba", (inner + conv + n, self.h), "bfp8", "segments", segments=(inner, *seg, n)),
                "out_proj.weight": TensorSpec("mamba", (self.h, inner), "bfp8", "cols"),
                "conv1d.weight": TensorSpec("mamba", (conv, 1, c["conv_kernel"]), "bf16", "segments", segments=seg),
                "conv1d.bias": TensorSpec("mamba", (conv,), "bf16", "segments", segments=seg),
                "norm.weight": TensorSpec("mamba", (inner,), "bf16", "rows"),
                "A_log": TensorSpec("mamba", (n,), "bf16", "rows"),
                "D": TensorSpec("mamba", (n,), "bf16", "rows"),
                "dt_bias": TensorSpec("mamba", (n,), "bf16", "rows"),
            }.get(suffix)
        k = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        v_heads, vd = c["linear_num_value_heads"], c["linear_value_head_dim"]
        v = v_heads * vd
        return {
            "in_proj_qkv.weight": TensorSpec("gdn_kda", (2 * k + v, self.h), "bfp8", "segments", segments=(k, k, v)),
            "in_proj_z.weight": TensorSpec("gdn_kda", (v, self.h), "bfp8", "rows"),
            "out_proj.weight": TensorSpec("gdn_kda", (self.h, v), "bfp8", "cols"),
            "in_proj_a.weight": TensorSpec("gdn_kda", (v_heads, self.h), "bf16", "rows"),
            "in_proj_b.weight": TensorSpec("gdn_kda", (v_heads, self.h), "bf16", "rows"),
            "conv1d.weight": TensorSpec("gdn_kda", (2 * k + v, 1, c["linear_conv_kernel_dim"]), "bf16", "segments", segments=(k, k, v)),
                "A_log": TensorSpec("gdn_kda", (v_heads,), "fp32", "rows", "F32"),
            "dt_bias": TensorSpec("gdn_kda", (v_heads,), "bf16", "rows"),
                "norm.weight": TensorSpec("gdn_kda", (vd,), "fp32", dtype="F32"),
        }.get(suffix)

    def _expert(self, suffix):
        f, e, i, h = self.family, self.e, self.i, self.latent
        if f == "gpt_oss":
            match = re.fullmatch(r"experts\.(gate_up|down)_proj_(blocks|scales|bias)", suffix)
            if match:
                p, kind = match.groups()
                o, n = (2 * i, h) if p == "gate_up" else (h, i)
                if kind == "blocks":
                    return TensorSpec("routed_experts", (e, o, n), "expert", "expert", "U8",
                                      projection=p, source_shape=(e, o, n // 32, 16),
                                      sidecars={"scales": ((e, o, n // 32), "U8")})
                if kind == "scales":
                    return TensorSpec("quant_metadata", (e, o, n // 32), "sidecar", dtype="U8")
                return TensorSpec("routed_experts", (e, o), "bf16", "expert", projection=p + "_bias")
        match = re.fullmatch(r"experts\.(\d+)\.(gate|up|down)_proj\.weight", suffix)
        if match:
            expert, p = int(match[1]), match[2]
            if expert >= e:
                raise ValueError(f"Expert {expert} outside [0, {e})")
            return TensorSpec("routed_experts", (h, i) if p == "down" else (i, h),
                              "expert", "expert", expert=expert, projection=p)
        match = re.fullmatch(r"(?:experts\.)?(gate_up|gate|up|down)_proj(?:\.weight)?", suffix)
        if match and (f == "step3p7" or suffix.startswith("experts.")):
            p = match[1]
            o, n = (h, i) if p == "down" else (i * (2 if p == "gate_up" else 1), h)
            return TensorSpec("routed_experts", (e, o, n), "expert", "expert", projection=p)
        return None

    def _ffn(self, group, suffix):
        h, f = self.h, self.family
        if group not in {"share_expert", "shared_expert", "shared_experts"}:
            spec = self._expert(suffix) if group != "mlp" or suffix.startswith("experts.") else None
            if spec is not None:
                return spec
        if suffix in {"gate.weight", "router.weight", "router.bias", "gate.e_score_correction_bias",
                      "e_score_correction_bias", "router_bias", "shared_expert_gate.weight"}:
            shape = (self.e, h) if suffix in {"gate.weight", "router.weight"} else (self.e,)
            if suffix == "shared_expert_gate.weight":
                shape = (1, h)
            if suffix.endswith("e_score_correction_bias") and f in {
                "nemotron_h", "solar_open", "solar_open2", "minimax_m3_vl",
            }:
                return TensorSpec("buffer", shape, "fp32", dtype="F32")
            if f in {"step3p7", "minimax_m3_vl"} and suffix in {"gate.weight", "router_bias"}:
                return TensorSpec("router", shape, "fp32", dtype="F32")
            return TensorSpec("router", shape, "bf16")
        match = re.fullmatch(r"(?:(shared_experts?|share_expert)\.)?(gate|up|down)_proj\.weight", suffix)
        if match:
            shared = bool(match[1]) or group.startswith("share")
            i = self.shared if shared else self.c.get("dense_intermediate_size", self.c.get("intermediate_size", self.i))
            down = match[2] == "down"
            return TensorSpec("shared_experts" if shared else "dense_mlp",
                              (h, i) if down else (i, h), "bfp4", "cols" if down else "rows")
        if f == "nemotron_h" and suffix in {"fc1_latent_proj.weight", "fc2_latent_proj.weight"}:
            shape = (self.latent, h) if suffix.startswith("fc1") else (h, self.latent)
            return TensorSpec("latent_projection", shape, "bfp8")
        return None

    def _vision(self, name):
        v = self.config.get("vision_config", {})
        role = "vision"
        if self.family == "qwen3_5_moe" and name.startswith("model.visual."):
            h, i, out, s = (v[k] for k in ("hidden_size", "intermediate_size", "out_hidden_size", "spatial_merge_size"))
            merge = h * s * s
            suffix = name.removeprefix("model.visual.")
            suffix = re.sub(r"^blocks\.\d+\.", "", suffix)
            shapes = {
                "attn.qkv.weight": (3 * h, h), "attn.qkv.bias": (3 * h,),
                "attn.proj.weight": (h, h), "attn.proj.bias": (h,),
                "mlp.linear_fc1.weight": (i, h), "mlp.linear_fc1.bias": (i,),
                "mlp.linear_fc2.weight": (h, i), "mlp.linear_fc2.bias": (h,),
                "norm1.weight": (h,), "norm1.bias": (h,), "norm2.weight": (h,), "norm2.bias": (h,),
                "merger.norm.weight": (h,), "merger.norm.bias": (h,),
                "merger.linear_fc1.weight": (merge, merge), "merger.linear_fc1.bias": (merge,),
                "merger.linear_fc2.weight": (out, merge), "merger.linear_fc2.bias": (out,),
                "patch_embed.proj.weight": (h, v["in_channels"], v["temporal_patch_size"], v["patch_size"], v["patch_size"]),
                "patch_embed.proj.bias": (h,), "pos_embed.weight": (v["num_position_embeddings"], h),
            }
            if suffix in shapes:
                return TensorSpec(role, shapes[suffix], "bf16")
        if self.family == "step3p7" and (name.startswith("vision_model.") or name == "vit_large_projector.weight"):
            h, p = v["width"], v["patch_size"]
            suffix = re.sub(r"^vision_model\.(?:transformer\.resblocks\.\d+\.)?", "", name)
            shapes = {
                "conv1.weight": (h, 3, p, p), "ln_pre.weight": (h,), "ln_pre.bias": (h,),
                "positional_embedding": None,
                "attn.in_proj_weight": (3 * h, h), "attn.in_proj_bias": (3 * h,),
                "attn.out_proj.weight": (h, h), "attn.out_proj.bias": (h,),
                "mlp.c_fc.weight": None, "mlp.c_fc.bias": None,
                "mlp.c_proj.weight": None, "mlp.c_proj.bias": (h,),
                "ln_1.weight": (h,), "ln_1.bias": (h,), "ln_2.weight": (h,), "ln_2.bias": (h,),
                "ls_1.gamma": (h,), "ls_2.gamma": (h,),
                "vit_downsampler1.weight": None, "vit_downsampler1.bias": None,
                "vit_downsampler2.weight": None, "vit_downsampler2.bias": None,
                "vit_large_projector.weight": None,
            }
            if suffix in shapes:
                return TensorSpec(role, shapes[suffix], "bf16")
        if self.family == "nemotron_h" and v:
            h = v["hidden_size"]
            suffix = re.sub(r"^vision_model\.radio_model\.model\.blocks\.\d+\.", "", name)
            shapes = {
                "attn.qkv.weight": (3 * h, h), "attn.qkv.bias": (3 * h,),
                "attn.proj.weight": (h, h), "attn.proj.bias": (h,),
                "mlp.fc1.weight": (4 * h, h), "mlp.fc1.bias": (4 * h,),
                "mlp.fc2.weight": (h, 4 * h), "mlp.fc2.bias": (h,),
                "norm1.weight": (h,), "norm1.bias": (h,), "norm2.weight": (h,), "norm2.bias": (h,),
                "vision_projector.vision_final_layernorm.weight": (h,),
                "vision_projector.vision_final_layernorm.bias": (h,),
                "mlp1.0.weight": (4 * h,),
                "mlp1.1.weight": (self.config["projector_hidden_size"], 4 * h),
                "mlp1.3.weight": (self.h, self.config["projector_hidden_size"]),
                "vision_model.radio_model.model.patch_generator.cls_token.token": (v["num_cls_tokens"] + v["num_registers"], h),
                "vision_model.radio_model.model.patch_generator.embedder.weight": (h, v["num_channels"] * v["patch_size"] ** 2),
                "vision_model.radio_model.model.patch_generator.video_embedder.weight": (h, v["video_temporal_patch_size"] * v["num_channels"] * v["patch_size"] ** 2),
                "vision_model.radio_model.model.patch_generator.pos_embed": (1, (v["max_img_size"] // v["patch_size"]) ** 2, h),
            }
            if suffix in shapes:
                return TensorSpec(role, shapes[suffix], "bf16")
            if name in {"vision_model.radio_model.input_conditioner.norm_mean", "vision_model.radio_model.input_conditioner.norm_std"}:
                return TensorSpec("buffer", None, "fp32", dtype="F32")
            if name == "vision_model.summary_idxs":
                return TensorSpec("buffer", (len(v["summary_idxs"]),), "raw", dtype="I64")
        if self.family == "minimax_m3_vl":
            h, i = v["hidden_size"], v["intermediate_size"]
            suffix = re.sub(r"^vision_tower\.vision_model\.encoder\.layers\.\d+\.", "", name)
            clip = {
                "mlp.fc1.weight": (i, h), "mlp.fc1.bias": (i,),
                "mlp.fc2.weight": (h, i), "mlp.fc2.bias": (h,),
                "layer_norm1.weight": (h,), "layer_norm1.bias": (h,),
                "layer_norm2.weight": (h,), "layer_norm2.bias": (h,),
                "vision_tower.vision_model.pre_layrnorm.weight": (h,),
                "vision_tower.vision_model.pre_layrnorm.bias": (h,),
            }
            if suffix in clip:
                return TensorSpec(role, clip[suffix], "bf16")
            attn = re.fullmatch(r"self_attn\.(q|k|v|out)_proj\.(weight|bias)", suffix)
            if attn:
                return TensorSpec(role, (h, h) if attn[2] == "weight" else (h,), "bf16")
            if name == "vision_tower.vision_model.embeddings.patch_embedding.weight":
                p = v["patch_size"]
                return TensorSpec(role, (h, v["num_channels"], 2, p, p), "fp32", dtype="F32")
            projector = re.fullmatch(r"(multi_modal_projector|patch_merge_mlp)\.linear_([12])\.(weight|bias)", name)
            if projector:
                group, layer, kind = projector.groups()
                hidden = self.config["projector_hidden_size"]
                spatial = self.config["img_token_compression_config"]["spatial_merge_size"]
                incoming = hidden if layer == "2" else (h if group == "multi_modal_projector" else self.h * spatial ** 2)
                return TensorSpec(role, (hidden, incoming) if kind == "weight" else (hidden,), "bf16")
        return None

    def _minimax_source(self, layer, suffix):
        quant = self.config["quantization_config"]
        expert = re.fullmatch(
            r"block_sparse_moe\.experts\.(\d+)\.w([123])\."
            r"(weight_packed|weight_scale|weight_global_scale|input_global_scale)", suffix,
        )
        if expert:
            e, proj, leaf = int(expert[1]), {"1": "gate", "2": "down", "3": "up"}[expert[2]], expert[3]
            if e >= self.e:
                raise ValueError(f"MiniMax expert {e} outside [0, {self.e})")
            out, k = (self.h, self.i) if proj == "down" else (self.i, self.h)
            sidecars = {
                "weight_scale": ((out, k // quant["group_size"]), "F8_E4M3"),
                "weight_global_scale": ((), "F32"),
                "input_global_scale": ((), "F32"),
            }
            if leaf == "weight_packed":
                return TensorSpec(
                    "routed_experts", (out, k), "expert", "expert", "U8", layer=layer,
                    expert=e, projection=proj, source_shape=(out, k // 2), sidecars=sidecars,
                )
            shape, dtype = sidecars[leaf]
            return TensorSpec("quant_metadata", shape, "sidecar", dtype=dtype, layer=layer)
        scale_suffix = ".weight_scale_inv"
        is_scale = suffix.endswith(scale_suffix)
        target = suffix.removesuffix(scale_suffix) + ".weight" if is_scale else suffix
        spec = self._layer(layer, target, False)
        if spec is None:
            return None
        if spec.precision not in {"bfp4", "bfp8"}:
            return replace(spec, layer=layer) if not is_scale else None
        out, k = spec.shape
        block_cols = quant["weight_block_size"][1]
        shape = (out, -(-k // block_cols))
        if is_scale:
            return TensorSpec("quant_metadata", shape, "sidecar", dtype="U8", layer=layer)
        return replace(spec, dtype="F8_E4M3", layer=layer, sidecars={"weight_scale_inv": (shape, "U8")})

    def _layer(self, layer, suffix, auxiliary):
        if suffix in {"norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
                      "enorm.weight", "hnorm.weight", "final_layernorm.weight",
                      "shared_head.norm.weight", "transformer.shared_head.norm.weight"}:
            return TensorSpec("norm", (self.h,), "bf16")
        if suffix == "eh_proj.weight":
            return TensorSpec("mtp_projection", (self.h, 2 * self.h), "bfp8", "rows")
        if suffix in {"embed_tokens.weight", "shared_head.head.weight", "transformer.shared_head.output.weight"}:
            return TensorSpec("mtp_projection", (self.vocab, self.h), "bfp8", "rows")
        group, _, key = suffix.partition(".")
        if group == "linear_attn" or (group == "mixer" and not auxiliary and self.layer_kind(layer) == "mamba"):
            return self._recurrent(key)
        if group in {"self_attn", "mixer"}:
            spec = self._attention(key, layer, auxiliary)
            if spec is not None:
                return spec
        if group in {"mlp", "mixer", "moe", "share_expert", "block_sparse_moe"}:
            return self._ffn(group, key)
        return None

    def spec(self, name: str) -> TensorSpec:
        if name == self.head_name:
            return TensorSpec("lm_head", (self.vocab, self.h), "bfp4" if self.family == "ministral3" else "bfp8", "rows")
        if name == self.embed_name:
            return TensorSpec("embedding", (self.vocab, self.h), "bf16",
                              "replicate" if self.family == "gpt_oss" else "cols")
        if name == self.norm_name:
            return TensorSpec("norm", (self.h,), "bf16")
        match = re.fullmatch(re.escape(self.prefix) + r"layers\.(\d+)\.(.+)", name)
        mtp = re.fullmatch(r"(?:language_model\.)?mtp\.layers\.(\d+)\.(.+)", name)
        if match or mtp:
            layer, suffix = int((match or mtp)[1]), (match or mtp)[2]
            auxiliary = mtp is not None or layer >= self.layers
            if self.family == "minimax_m3_vl" and not auxiliary:
                spec = self._minimax_source(layer, suffix)
            elif self.quant == "fp8":
                _, _, leaf = suffix.rpartition(".")
                if leaf in {"weight_scale_inv", "activation_scale"}:
                    return TensorSpec("quant_metadata", (), "sidecar", layer=layer)
                spec = self._layer(layer, suffix, auxiliary)
                if spec and spec.precision in {"bfp4", "bfp8"}:
                    return replace(spec, dtype="F8_E4M3", layer=layer, auxiliary=auxiliary,
                                   sidecars={"weight_scale_inv": ((), "BF16"), "activation_scale": ((), "BF16")})
            else:
                spec = self._layer(layer, suffix, auxiliary)
            if spec:
                return replace(spec, layer=layer, auxiliary=auxiliary)
        if re.fullmatch(r"mtp\.(norm|pre_fc_norm_embedding|pre_fc_norm_hidden)\.weight", name):
            return TensorSpec("norm", (self.h,), "bf16", auxiliary=True)
        if name == "mtp.fc.weight":
            return TensorSpec("mtp_projection", (self.h, 2 * self.h), "bfp8", "rows", auxiliary=True)
        vision = self._vision(name)
        if vision:
            return vision
        raise ValueError(f"{self.family}: unmapped tensor {name}")

    def sidecar_key(self, name, tag):
        if self.quant == "mxfp4":
            return name.removesuffix("_blocks") + "_scales"
        if self.quant == "fp8":
            return name.removesuffix(".weight") + "." + tag
        if self.quant == "mxfp8" and self.family == "minimax_m3_vl":
            return name.rsplit(".", 1)[0] + "." + tag
        raise ValueError(f"Unrecognized quantization sidecar {tag} for {name}")

    def inventory(self, index):
        weight_map = index["weight_map"]
        specs = {name: self.spec(name) for name in weight_map}
        for name in (self.head_name, self.embed_name, self.norm_name):
            if name not in specs:
                raise ValueError(f"{self.model.name}: missing required tensor {name}")
        paired = set()
        for name, spec in specs.items():
            for tag in spec.sidecars:
                sidecar = self.sidecar_key(name, tag)
                if sidecar not in specs or specs[sidecar].precision != "sidecar" or sidecar in paired:
                    raise ValueError(f"{self.model.name}: missing or conflicting quantization sidecar {sidecar}")
                paired.add(sidecar)
        orphans = {name for name, spec in specs.items() if spec.precision == "sidecar"} - paired
        if orphans:
            raise ValueError(f"{self.model.name}: orphan quantization sidecars {sorted(orphans)[:4]}")
        return specs


def default_meta_dir(slug: str) -> Path:
    base = os.environ.get("TT_STRATA_META_DIR")
    return (Path(base) / slug) if base else (ROOT / "meta" / slug)


def load_model(meta: Path, model: Model):
    cfg_path = meta / "config.json"
    idx_path = meta / INDEX
    if not (cfg_path.is_file() and idx_path.is_file()):
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(model.repo, "config.json"))
        idx_path = Path(hf_hub_download(model.repo, INDEX))
    config = json.loads(cfg_path.read_text(), object_pairs_hook=_unique)
    return Adapter(model, config), read_index(idx_path)


def shard_slices(spec: TensorSpec, rank: int, kv_heads: int = 0, q_heads: int = 0):
    """Yield source slices (axis and spans) for one TP rank in HF row-major order."""
    if rank not in range(CHIPS) or spec.shape is None:
        raise ValueError(f"Invalid rank or unknown shape: {rank}, {spec}")
    p = spec.placement
    if p in {"replicate", "expert"}:
        return None, ()
    axis = {"cols": 1, "heads3": 2}.get(p, 0)
    dims = spec.segments if p == "segments" else (spec.shape[axis],)
    spans, offset = [], 0
    for dim in dims:
        if p == "kv":
            if not kv_heads or q_heads % kv_heads or q_heads % CHIPS or dim % kv_heads:
                raise ValueError(f"Invalid attention grouping: Q={q_heads}, KV={kv_heads}, width={dim}")
            if kv_heads < CHIPS and CHIPS % kv_heads == 0:
                width = dim // kv_heads
                start = rank // (CHIPS // kv_heads) * width
                spans.append((start, start + width))
                continue
        if dim % CHIPS:
            raise ValueError(f"Cannot split {p} width {dim} or segments {dims} over {CHIPS} ranks")
        width = dim // CHIPS
        spans.append((offset + rank * width, offset + (rank + 1) * width))
        offset += dim
    return axis, tuple(spans)
