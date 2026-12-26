# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Save teacher-forced text logits and score KL against the local Ant checkpoint."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from tt_strata.packers.pack_ling32_air import (
    INDEX, PINNED_HASHES, REVISION, Layout, air_layout, file_identity, plan_shards, read_weights, shard_hash,
    text_config, verified_metadata,
)
from tt_strata.runners.bh_kda_mla import (
    absorbed_mla_forward_ref, kda_forward_ref, rms_norm_ref, sigmoid_group_router_ref, swiglu_clamped_ref,
)
from tt_strata.packers.ling32_store_state import atomic_write

EMBED = "model.word_embeddings.weight"
HEAD = "lm_head.weight"
BATCH_ROWS = 32
ACCEPTANCE_ROWS = 3060
ACCEPTANCE_TEXTS = 3
PROTOCOL = "ling32-tp4ep4-teacher-forced-v1"


class Weights:
    def __init__(self, root: Path, layout: Layout):
        self.root, self.layout = root, layout
        config, index = (
            verified_metadata((root / name).read_bytes(), name, PINNED_HASHES) for name in ("config.json", INDEX)
        )
        self.cfg = text_config(json.loads(config))
        self.index = json.loads(index)["weight_map"]
        self.shards = plan_shards(self.index, layout)
        self.verified = {}

    @contextmanager
    def open_shard(self, shard: str):
        path = self.root / shard
        identity = file_identity(path)
        if shard not in self.verified:
            if shard_hash(path) != PINNED_HASHES[shard] or file_identity(path) != identity:
                raise ValueError(f"Pinned digest mismatch or source changed for {shard}")
            self.verified[shard] = identity
        if self.verified[shard] != identity:
            raise ValueError(f"Source changed while scoring {shard}")
        with safe_open(path, framework="pt", device="cpu") as reader:
            yield reader
        if file_identity(path) != identity:
            raise ValueError(f"Source changed while scoring {shard}")

    def dense(self, part: str, names=None):
        specs = self.layout.dense[part]
        if names is not None:
            specs = {name: specs[name] for name in names}
        with self.open_shard(self.index[next(iter(specs))]) as reader:
            return read_weights(reader, specs)

    def experts(self, layer: int, selected: set[int]):
        for shard, job in self.shards.items():
            experts = selected.intersection(job.experts.get(layer, ()))
            if experts:
                with self.open_shard(shard) as reader:
                    for expert in sorted(experts):
                        weights = read_weights(reader, self.layout.expert_specs(layer, expert))
                        yield expert, tuple(weights.values())


def ant_swiglu(x, w_gate, w_up, w_down, limit=0):
    return swiglu_clamped_ref(x, w_gate, w_up, w_down, limit, clamp_after_silu=True)


def attention(x, weights, cfg, layer):
    p = f"model.layers.{layer}.attention."

    def w(name):
        return weights[p + name]

    if (layer + 1) % cfg["layer_group_size"] == 0:
        return absorbed_mla_forward_ref(
            x, 0, w_q=w("q_proj.weight"), w_kv_a=w("kv_a_proj_with_mqa.weight"),
            kv_a_norm_w=w("kv_a_layernorm.weight"), w_kv_b=w("kv_b_proj.weight"),
            w_g_head=w("g_proj.weight"), w_o=w("dense.weight"), n_heads=cfg["num_attention_heads"],
            kv_lora_rank=cfg["kv_lora_rank"], qk_nope_dim=cfg["qk_nope_head_dim"], qk_rope_dim=cfg["qk_rope_head_dim"],
            v_dim=cfg["v_head_dim"], rope_theta=cfg["rope_theta"],
            rope_interleave=cfg.get("rope_interleave", True), eps=cfg["rms_norm_eps"],
        )
    y, _, _ = kda_forward_ref(
        x, w_q=w("q_proj.weight"), w_k=w("k_proj.weight"), w_v=w("v_proj.weight"),
        q_conv_w=w("q_conv1d.weight"), k_conv_w=w("k_conv1d.weight"), v_conv_w=w("v_conv1d.weight"),
        w_f=w("f_proj.weight"), w_g=w("g_proj.weight"), w_b=w("b_proj.weight"), a_log=w("A_log"),
        dt_bias=w("dt_bias"), o_norm_w=w("o_norm.weight"), w_o=w("o_proj.weight"),
        num_heads=cfg["num_attention_heads"], head_dim=cfg["head_dim"], conv_k=cfg["short_conv_kernel_size"],
        lower_bound=cfg["kda_lower_bound"], eps=cfg["rms_norm_eps"],
    )
    return y


def feed_forward(x, weights, source: Weights, layer: int):
    prefix = f"model.layers.{layer}.mlp."
    c = source.cfg

    def swiglu_weights(p):
        return tuple(weights[p + f"{proj}_proj.weight"] for proj in ("gate", "up", "down"))

    if layer < c["first_k_dense_replace"]:
        return ant_swiglu(x, *swiglu_weights(prefix))
    ids, scores = sigmoid_group_router_ref(
        x, weights[prefix + "gate.weight"], weights[prefix + "gate.expert_bias"], top_k=c["num_experts_per_tok"],
        n_group=c["n_group"], topk_group=c["topk_group"], routed_scaling_factor=c["routed_scaling_factor"],
        norm_topk_prob=c["norm_topk_prob"],
    )
    host_ids = ids.cpu().numpy()
    limit = c["expert_swiglu_limit_list"][layer]
    # Accumulate in top-k slot order even when source shards visit experts in a different order.
    routed = x.new_empty((*ids.shape, x.shape[-1]))
    for expert, matrices in source.experts(layer, set(map(int, np.unique(host_ids)))):
        rows, slots = (torch.as_tensor(idx, device=x.device) for idx in np.nonzero(host_ids == expert))
        w = tuple(t.to(x.device, dtype=torch.float32) for t in matrices)
        routed[rows, slots] = ant_swiglu(x[rows], *w, limit) * scores[rows, slots, None]
    shared = ant_swiglu(
        x, *swiglu_weights(prefix + "shared_experts."), c["share_expert_swiglu_limit_list"][layer],
    )
    return routed.sum(dim=1) + shared


@torch.inference_mode()
def save_logits(source: Weights, tokens: list[list[int]], out: Path, label: str, device: torch.device) -> list[Path]:
    c = source.cfg
    eps = c["rms_norm_eps"]
    sizes = [len(ids) for ids in tokens]
    embed = source.dense("global", (EMBED,))[EMBED]
    x = embed[torch.tensor([token for ids in tokens for token in ids])].to(device, dtype=torch.float32)
    del embed
    for layer in range(c["num_hidden_layers"]):
        weights = {k: t.to(device, dtype=torch.float32) for k, t in source.dense(f"layer_{layer:02d}").items()}
        p = f"model.layers.{layer}."
        normed = rms_norm_ref(x, weights[p + "input_layernorm.weight"], eps)
        x = x + torch.cat([attention(part, weights, c, layer) for part in normed.split(sizes)])
        normed = rms_norm_ref(x, weights[p + "post_attention_layernorm.weight"], eps)
        x = x + feed_forward(normed, weights, source, layer)
        del normed, weights
        print(f"{label}: layer {layer + 1}/{c['num_hidden_layers']}", flush=True)
    final = source.dense("global", ("model.norm.weight", HEAD))
    norm = final["model.norm.weight"].to(device, dtype=torch.float32)
    head = final[HEAD].to(device, dtype=torch.float32)
    del final
    paths = []
    for i, part in enumerate(x.split(sizes)):
        path = out / f"{label}-{i:02d}.npy"
        logits = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(sizes[i], c["vocab_size"]))
        for start in range(0, sizes[i], BATCH_ROWS):
            batch = rms_norm_ref(part[start:start + BATCH_ROWS], norm, eps)
            logits[start:start + len(batch)] = F.linear(batch, head).cpu().numpy()
        logits.flush()
        del logits
        paths.append(path)
    return paths


@torch.inference_mode()
def kl(reference: list[Path], target: list[Path]) -> dict:
    counts, sums = [], []
    for ref_file, target_file in zip(reference, target, strict=True):
        ref = np.load(ref_file, mmap_mode="r")
        other = np.load(target_file, mmap_mode="r")
        if ref.ndim != 2 or ref.shape != other.shape or not len(ref):
            raise ValueError(f"Invalid logit shapes for {ref_file.name} and {target_file.name}")
        if ref.dtype != np.float32 or other.dtype != np.float32:
            raise ValueError("Expected FP32 logit files")
        total = 0.0
        for start in range(0, len(ref), BATCH_ROWS):
            s = slice(start, start + BATCH_ROWS)
            log_p = F.log_softmax(torch.from_numpy(ref[s].copy()).double(), dim=-1)
            log_q = F.log_softmax(torch.from_numpy(other[s].copy()).double(), dim=-1)
            log_ratio = log_q - log_p
            near_zero = log_ratio.clamp(-1.0, 1.0)
            p = log_p.exp()
            # Adding q - p integrates to zero. expm1 avoids cancellation near a tie.
            small = p * (torch.expm1(near_zero) - near_zero)
            large = log_q.exp() - p * (1 + log_ratio)
            total += torch.where(log_ratio.abs() <= 1.0, small, large).sum().item()
        if not np.isfinite(total):
            raise ValueError(f"Nonfinite KL for {target_file.name}")
        counts.append(len(ref))
        sums.append(total)
    return {
        "per_text_mean_nats": [total / n for total, n in zip(sums, counts, strict=True)],
        "mean_nats": sum(sums) / sum(counts),
    }


def config_digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def read_token_files(paths: list[Path], vocab: int, max_seq: int):
    tokens, report = [], []
    for path in paths:
        ids = json.loads(path.read_bytes())
        if not isinstance(ids, list) or not 0 < len(ids) <= max_seq or any(
            type(i) is not int or not 0 <= i < vocab for i in ids
        ):
            raise ValueError(f"{path}: expected a nonempty JSON array of valid token IDs within {max_seq} positions")
        tokens.append(ids)
        ids_bytes = np.asarray(ids, dtype="<u4").tobytes()
        report.append({"sha256": hashlib.sha256(ids_bytes).hexdigest(), "rows": len(ids)})
    if len(tokens) != ACCEPTANCE_TEXTS or sum(map(len, tokens)) != ACCEPTANCE_ROWS:
        raise ValueError(f"Expected {ACCEPTANCE_TEXTS} token files with {ACCEPTANCE_ROWS} positions in total")
    return tokens, report


def save_runner_logits(stage, tokens, token_report, dest: Path, settings: dict):
    dest.mkdir()
    for i, ids in enumerate(tokens):
        path = dest / f"logits-{i:02d}.npy"
        logits = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(ids), stage.vocab))
        _, dump = stage.prefill_stage(ids[:1], None, return_logits=True)
        logits[0] = dump["logits"].cpu().numpy()
        for pos, token in enumerate(ids[1:], start=1):
            logits[pos] = stage.decode_stage(token, pos, None, return_logits=True).cpu().numpy()
        logits.flush()
        del logits
        with path.open("rb") as f:
            os.fsync(f.fileno())
    metadata = {
        "protocol": PROTOCOL, "config_sha256": config_digest(stage.cfg), "tokens": token_report,
        "runner_settings": settings,
    }
    atomic_write(dest / "manifest.json", lambda p: p.write_text(json.dumps(metadata, indent=2) + "\n"))


def runner_logits(root: Path, tokens: list[dict], cfg: dict):
    meta = json.loads((root / "manifest.json").read_bytes())
    if meta.get("protocol") != PROTOCOL or meta.get("tokens") != tokens or meta.get("config_sha256") != config_digest(cfg):
        raise ValueError(f"{root}: runner protocol, token IDs or config differ")
    paths = [root / f"logits-{i:02d}.npy" for i in range(len(tokens))]
    for path, token in zip(paths, tokens, strict=True):
        data = np.load(path, mmap_mode="r")
        if data.shape != (token["rows"], cfg["vocab_size"]) or data.dtype != np.float32:
            raise ValueError(f"{path}: expected one full FP32 vocabulary row per input token")
    return paths, meta["runner_settings"]


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", required=True, type=Path, help=f"Local Ant snapshot at {REVISION}")
    ap.add_argument("--present-logits", required=True, type=Path, help="Logits from ling32_runner --kl-out")
    ap.add_argument("--candidate-logits", type=Path, help="Logits from ling32_runner --kl-out")
    ap.add_argument("--tokens", required=True, type=Path, nargs=3, help="JSON arrays of token IDs, one text per file")
    ap.add_argument("--out-dir", required=True, type=Path, help="New directory for original logits and the report")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:N (one GPU)")
    ap.add_argument("--cpu-threads", default=4, type=int)
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or args.cpu_threads < 1:
        ap.error("Choose CPU or one CUDA device and positive --cpu-threads")
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable")

    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    original = Weights(args.original, air_layout())
    cfg = original.cfg
    tokens, token_report = read_token_files(args.tokens, cfg["vocab_size"], cfg["max_position_embeddings"])
    present, settings = runner_logits(args.present_logits, token_report, cfg)
    candidate = None
    if args.candidate_logits is not None:
        candidate, candidate_settings = runner_logits(args.candidate_logits, token_report, cfg)
        if candidate_settings != settings:
            raise ValueError("Present and candidate runner settings differ")

    args.out_dir.mkdir()
    reference = save_logits(original, tokens, args.out_dir, "original", device)
    report = {
        "reference_revision": REVISION, "arithmetic": "PyTorch FP32, text-only",
        "device": str(device), "token_files": token_report, "rows": sum(map(len, tokens)),
        "runner_settings": settings, "present": kl(reference, present),
    }
    if candidate is not None:
        report["candidate"] = kl(reference, candidate)
        report["candidate_at_most_present"] = report["candidate"]["mean_nats"] <= report["present"]["mean_nats"]
    output = json.dumps(report, indent=2) + "\n"
    atomic_write(args.out_dir / "report.json", lambda p: p.write_text(output))
    print(output, end="")
    if report.get("candidate_at_most_present") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
