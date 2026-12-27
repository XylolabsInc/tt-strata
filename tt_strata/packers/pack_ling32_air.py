# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build the portable Ling32Store from the original block-FP8 text checkpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
from itertools import batched
import json
import math
import os
from pathlib import Path
import re
import shutil
from urllib.request import urlopen
from uuid import uuid4

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.format.tensix_format import CODEC_BFP4_R, NPU_TILE_BYTES, TILE, bfp4_tiles_bytes, fwht128
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib
from tt_strata.packers.ling32_store_state import PACK_FORMAT, atomic_write, portable_pack_id, store_lock
from tt_strata.packers.pack_glm53_mckp import deq_fp8_block128

REPO = "inclusionAI/Ling-3.2-air"
REVISION = "ff099487f6f57165e6fa9386ad61fddfafc78b76"
INDEX = "model.safetensors.index.json"
FP8 = "F8_E4M3"
BF16 = "BF16"
F32 = "F32"
TORCH_DTYPES = {BF16: torch.bfloat16, F32: torch.float32}

# SHA-256 of the pinned checkpoint files.
PINNED_HASHES = {
    "config.json": "4ec6b169201d9c543cb03fc9645dbbfad391eb34b7b3e189cc058ae80c2ec7c1",
    "model-00001-of-00013.safetensors": "5821a0174b6132d4313e25a8d4e1985452b501cc3cab0bb848ac61e2297fb582",
    "model-00002-of-00013.safetensors": "c36b2eb33c9d37aaab7ed1e38c8044bbd46521b99759877ec4157ee78e2ff133",
    "model-00003-of-00013.safetensors": "96be0b735057a0324ad84af786d942fb15d9b49d2d281ec101c4dad61e32f330",
    "model-00004-of-00013.safetensors": "917e4c58a4c92cf86d39440fd3f3aa31e8f67febcb206c1c05b250f62bc5b586",
    "model-00005-of-00013.safetensors": "77aaf79b2a2f08e556aedc7520e45363ffb5b13f0d3a9252e9dfba0d8ff39cd0",
    "model-00006-of-00013.safetensors": "1fed8e51b7e858fce594b8f2a32e1b8e6db4f0d9ada28e8624d19e3b446196a6",
    "model-00007-of-00013.safetensors": "d4db0b072c0f27f7c37e9a28b80389269c6ba934300979860b2b3b3ec0cb0a7e",
    "model-00008-of-00013.safetensors": "323bbdbcf5043bd13051a7c0dc4fec4fa4ae58248aba5e9056f71126c343a581",
    "model-00009-of-00013.safetensors": "91d11fbda3b9965367ec042e4edc0e5774bb3593aee5b73f3a6bf719371a8bbf",
    "model-00010-of-00013.safetensors": "db91a6f73d4abef3127d6bfbe49dc43a399ff5455aba425bad95047b60052a3f",
    "model-00011-of-00013.safetensors": "76bb6c98e9bbb79a719a2499fb4810d5d629ca540fe276e11492326bdb34a804",
    "model-00012-of-00013.safetensors": "6e5b1373064eef8762fb42c3058d06d0d58467ae40961a67a44559a6fa902b27",
    "model-00013-of-00013.safetensors": "d8a7a185e364a1c5089025258d4cd14b9f68f19f5f510db92e6976e80a210e77",
    "model.safetensors.index.json": "19640ae4d52afb2acc9b2f6ece393bea0fdbfcd448ff57c12f00c5451cd8bf9f",
    "tokenizer.json": "e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050",
}


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    source: str
    packed: str


@dataclass(frozen=True)
class Layout:
    dense: dict[str, dict[str, TensorSpec]]
    h: int
    i: int
    e: int
    moe_layers: range

    @property
    def expert_bytes(self) -> int:
        return 3 * (self.h // TILE) * (self.i // TILE) * NPU_TILE_BYTES[CODEC_BFP4_R]

    def expert_specs(self, layer: int, expert: int) -> dict[str, TensorSpec]:
        prefix = f"model.layers.{layer}.mlp.experts.{expert}."
        return {
            prefix + "gate_proj.weight": TensorSpec((self.i, self.h), FP8, "BFP4_R"),
            prefix + "up_proj.weight": TensorSpec((self.i, self.h), FP8, "BFP4_R"),
            prefix + "down_proj.weight": TensorSpec((self.h, self.i), FP8, "BFP4_R"),
        }


def air_layout() -> Layout:
    h, i, e = 2560, 768, 512

    def fp8(*shape):
        return TensorSpec(shape, FP8, BF16)

    def widen(*shape):
        return TensorSpec(shape, BF16, F32)

    def f32(*shape):
        return TensorSpec(shape, F32, F32)

    matrix = TensorSpec((157184, h), BF16, BF16)
    dense = {"global": {
        "model.word_embeddings.weight": matrix,
        "model.norm.weight": widen(h),
        "lm_head.weight": matrix,
    }}
    mla = {
        "q_proj.weight": fp8(6144, h),
        "kv_a_proj_with_mqa.weight": fp8(576, h),
        "kv_a_layernorm.weight": widen(512),
        "kv_b_proj.weight": fp8(8192, 512),
        "g_proj.weight": widen(32, h),
        "dense.weight": fp8(h, 4096),
    }
    kda = {f"{proj}_proj.weight": fp8(4096, h) for proj in ("q", "k", "v", "f", "g")}
    kda.update({f"{proj}_conv1d.weight": widen(4096, 1, 4) for proj in ("q", "k", "v")})
    kda.update({
        "b_proj.weight": widen(32, h), "o_proj.weight": fp8(h, 4096),
        "o_norm.weight": widen(128), "A_log": f32(32), "dt_bias": f32(4096),
    })
    for layer in range(42):
        prefix = f"model.layers.{layer}."
        tensors = {prefix + k: widen(h) for k in ("input_layernorm.weight", "post_attention_layernorm.weight")}
        attn = mla if (layer + 1) % 6 == 0 else kda
        tensors.update({prefix + "attention." + k: spec for k, spec in attn.items()})
        mlp = prefix + "mlp."
        width = 6144 if layer < 2 else i
        ff = mlp
        if layer >= 2:
            tensors[mlp + "gate.weight"] = widen(e, h)
            tensors[mlp + "gate.expert_bias"] = f32(e)
            ff += "shared_experts."
        tensors[ff + "gate_proj.weight"] = fp8(width, h)
        tensors[ff + "up_proj.weight"] = fp8(width, h)
        tensors[ff + "down_proj.weight"] = fp8(h, width)
        dense[f"layer_{layer:02d}"] = tensors
    return Layout(dense, h, i, e, range(2, 42))


def text_config(config: dict) -> dict:
    c = config.get("text_config", config)
    fields = {
        "num_hidden_layers": 42, "first_k_dense_replace": 2, "layer_group_size": 6,
        "hidden_size": 2560, "intermediate_size": 6144, "moe_intermediate_size": 768,
        "moe_shared_expert_intermediate_size": 768, "num_experts": 512, "num_experts_per_tok": 8,
        "vocab_size": 157184, "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 128,
        "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "gated_attention_proj_granularity_type": "head_wise", "use_mla_nope": False, "linear_silu": True,
        "short_conv_kernel_size": 4, "no_kda_lora": True, "kda_safe_gate": True, "kda_lower_bound": -5.0,
        "n_group": 8, "topk_group": 4, "norm_topk_prob": True, "score_function": "sigmoid",
        "expert_swiglu_limit_list": [0] * 35 + [4] * 7,
        "share_expert_swiglu_limit_list": [0] * 34 + [5] * 6 + [7] * 2,
    }
    for key, expected in fields.items():
        if c.get(key) != expected:
            raise ValueError(f"Unsupported Ling-3.2-air config field {key}: {c.get(key)!r}")
    if config.get("tie_word_embeddings") or c.get("tie_word_embeddings") or c.get("q_lora_rank") is not None:
        raise ValueError("The Ling-3.2-air layout requires separate embedding/head and direct MLA Q")
    if config.get("norm_query_embeds"):
        raise ValueError("The Ling32 runner expects the pinned model's query projection")
    if config.get("rope_scaling") or c.get("rope_scaling"):
        raise ValueError("The Ling32 runner expects the pinned model's unscaled RoPE")
    quant = config.get("quantization_config", c.get("quantization_config", {}))
    if quant and (quant.get("fmt") != "e4m3" or quant.get("weight_block_size") != [128, 128]):
        raise ValueError("Ling-3.2-air source scales must use E4M3 with 128x128 blocks")
    return c


def source_headers(specs: dict[str, TensorSpec]):
    for name, spec in specs.items():
        yield name, spec.shape, spec.source
        if spec.source == FP8:
            yield name + "_scale_inv", tuple((n + 127) // 128 for n in spec.shape), F32


@dataclass
class Shard:
    dense: list[str] = field(default_factory=list)
    experts: dict[int, list[int]] = field(default_factory=lambda: defaultdict(list))


def plan_shards(weight_map: dict[str, str], layout: Layout) -> dict[str, Shard]:
    def shard_for(specs):
        keys = [name for name, _, _ in source_headers(specs)]
        names = {weight_map.get(key) for key in keys}
        if None in names:
            raise ValueError(f"Missing source tensor {next(key for key in keys if key not in weight_map)}")
        if len(names) != 1:
            raise ValueError(f"Split shard group starting at {keys[0]}")
        name = names.pop()
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.safetensors", name):
            raise ValueError(f"Invalid shard name {name!r}")
        return name

    shards = defaultdict(Shard)
    for part, specs in layout.dense.items():
        shards[shard_for(specs)].dense.append(part)
    for layer in layout.moe_layers:
        for expert in range(layout.e):
            shard = shard_for(layout.expert_specs(layer, expert))
            shards[shard].experts[layer].append(expert)
    return dict(sorted(shards.items()))


def read_weights(reader, specs: dict[str, TensorSpec], *, pack: bool = False) -> dict[str, torch.Tensor]:
    for name, shape, dtype in source_headers(specs):
        header = reader.get_slice(name)
        if tuple(header.get_shape()) != shape or header.get_dtype() != dtype:
            raise ValueError(f"Expected {name} with {dtype} shape {shape}")
    result = {}
    for name, spec in specs.items():
        weight = reader.get_tensor(name)
        if spec.source == FP8:
            weight = deq_fp8_block128(weight, reader.get_tensor(name + "_scale_inv"))
        if pack:
            weight = weight.to(TORCH_DTYPES[spec.packed])
        result[name] = weight.contiguous()
    return result


def pack_expert(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> bytes:
    tiles = []
    for weight in (gate, up, down):
        rotated = fwht128(weight).T.contiguous()
        tiles.append(torch.cat([bfp4_tiles_bytes(band) for band in rotated.split(256)]))
    gate, up, down = tiles
    gu = torch.stack((gate, up), dim=2)
    return gu.numpy().tobytes() + down.numpy().tobytes()


def expert_path(store: Path, layer: int) -> Path:
    return store / "experts" / f"layer_{layer:02d}.bfp4.bin"


def check_store(store: Path, layout: Layout, *, unpublished: bool = False) -> None:
    if not unpublished:
        portable_pack_id(store)
    files = {store / "dense" / f"{part}.safetensors": specs for part, specs in layout.dense.items()}
    if set((store / "dense").glob("*.safetensors")) != files.keys():
        raise ValueError("Store dense filenames differ from the Ling32 layout")
    for path, specs in files.items():
        with safe_open(path, framework="pt", device="cpu") as f:
            if set(f.keys()) != specs.keys():
                raise ValueError(f"{path}: tensor names differ from the Ling32 layout")
            for name, spec in specs.items():
                s = f.get_slice(name)
                if tuple(s.get_shape()) != spec.shape or s.get_dtype() != spec.packed:
                    raise ValueError(f"{path}: expected {name} with {spec.packed} shape {spec.shape}")
    paths = {expert_path(store, layer) for layer in layout.moe_layers}
    if set((store / "experts").glob("*.bfp4.bin")) != paths:
        raise ValueError("Store expert filenames differ from the Ling32 layout")
    for path in paths:
        if path.stat().st_size != layout.e * layout.expert_bytes:
            raise ValueError(f"{path}: wrong BFP4_R byte length")


def require_free(path: Path, floor: int, extra: int = 0) -> None:
    if shutil.disk_usage(path).free < floor + extra:
        raise OSError(f"{path}: need {floor + extra:,} free bytes before this write")


def read_remote(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        data = response.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2:
        raise ValueError(f"Metadata file {url.rsplit('/', 1)[-1]} is larger than 32 MiB")
    return data


def checkpoint_hashes(repo: str, revision: str, src: Path | None, manifest: Path | None = None) -> dict[str, str]:
    if (repo, revision) == (REPO, REVISION):
        return PINNED_HASHES
    if manifest is not None:
        pinned = json.loads(manifest.read_bytes())
        if (pinned.get("repo"), pinned.get("revision")) != (repo, revision):
            raise ValueError("The source manifest has a different repo or revision")
        return pinned["files"]
    if src is not None:
        raise ValueError("A local snapshot of another revision requires --source-manifest")
    entries = json.loads(read_remote(f"https://huggingface.co/api/models/{repo}/tree/{revision}"))
    return {item["path"]: item.get("lfs", {}).get("oid", item["oid"]) for item in entries if item["type"] == "file"}


def expected_hash(hashes: dict[str, str], name: str, *, shard: bool = False) -> str:
    digest = hashes.get(name, "")
    pattern = r"[0-9a-f]{64}" if shard else r"(?:[0-9a-f]{40}|[0-9a-f]{64})"
    if not re.fullmatch(pattern, digest):
        raise ValueError(f"Missing pinned digest for {name}")
    return digest


def verified_metadata(data: bytes, name: str, hashes: dict[str, str]) -> bytes:
    expected = expected_hash(hashes, name)
    if len(expected) == 40:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    else:
        digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"Pinned digest mismatch for {name}")
    return data


def shard_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def download_shard(url: str, path: Path, floor: int, expected: str) -> None:
    def write(temp):
        digest = hashlib.sha256()
        with urlopen(url, timeout=120) as response:
            length = int(response.headers["Content-Length"])
            require_free(path.parent, floor, length)
            with temp.open("wb") as f:
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    require_free(path.parent, floor, len(chunk))
                    digest.update(chunk)
                    f.write(chunk)
                if f.tell() != length:
                    raise OSError(f"Short download of {path.name}")
        if digest.hexdigest() != expected:
            raise ValueError(f"Pinned digest mismatch for {path.name}")

    atomic_write(path, write)


def pack_shard(path: Path, job: Shard, store: Path, layout: Layout, pool: ThreadPoolExecutor, workers: int, floor: int):
    with safe_open(path, framework="pt", device="cpu") as reader:
        for part in job.dense:
            specs = layout.dense[part]
            size = sum(math.prod(s.shape) * (4 if s.packed == F32 else 2) for s in specs.values())
            require_free(store, floor, size + 65536)
            tensors = read_weights(reader, specs, pack=True)
            atomic_write(store / "dense" / f"{part}.safetensors", lambda p: save_file(tensors, p))
            del tensors

        for layer, experts in job.experts.items():
            output = expert_path(store, layer)
            size = layout.e * layout.expert_bytes
            if not output.exists():
                def allocate(temp):
                    with temp.open("wb") as f:
                        f.truncate(size)

                atomic_write(output, allocate)
            if output.stat().st_size != size:
                raise ValueError(f"{output}: wrong BFP4_R byte length")

            def encode(expert):
                with torch.inference_mode():
                    weights = read_weights(reader, layout.expert_specs(layer, expert))
                    return pack_expert(*weights.values())

            with output.open("r+b") as f:
                for batch in batched(experts, workers):
                    require_free(store, floor, len(batch) * layout.expert_bytes)
                    for expert, blob in zip(batch, pool.map(encode, batch), strict=True):
                        if len(blob) != layout.expert_bytes:
                            raise ValueError(f"{output}: wrong packed expert length")
                        f.seek(expert * layout.expert_bytes)
                        if f.write(blob) != len(blob):
                            raise OSError(f"Short write to {output}")
                f.flush()
                os.fsync(f.fileno())


def pack_store(
    store: Path, src: Path | None, repo: str, revision: str, workers: int, floor: int, layout: Layout | None = None,
    *, source_manifest: Path | None = None,
) -> None:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/"
    origin = {"repo": repo, "revision": revision, "src": str(src.resolve()) if src is not None else None}
    state_path = store / "pack_state.json"
    staging = store / "source-shard"
    with store_lock(store):
        state = None
        if state_path.exists():
            state = json.loads(state_path.read_bytes())
            if state.get("format") != PACK_FORMAT or any(state.get("source", {}).get(k) != v for k, v in origin.items()):
                raise ValueError(f"{state_path}: source or pack format changed")
        elif any(p.name not in ("pack.lock", "pack_state.json.tmp") for p in store.iterdir()):
            raise ValueError(f"Refusing to pack into a nonempty unmanaged store: {store}")

        hashes = checkpoint_hashes(repo, revision, src, source_manifest)
        meta_names = ("config.json", INDEX, "tokenizer.json")
        config, index, tokenizer = (
            verified_metadata((src / name).read_bytes() if src is not None else read_remote(url + name), name, hashes)
            for name in meta_names
        )
        if layout is None:
            text_config(json.loads(config))
            layout = air_layout()
        plan = plan_shards(json.loads(index)["weight_map"], layout)
        sha = {name: expected_hash(hashes, name, shard=True) for name in plan}
        source = {**origin, "hashes": {**sha, **{name: hashes[name] for name in meta_names}}}
        if state is None:
            state = {"format": PACK_FORMAT, "source": source, "pack_id": uuid4().hex, "done": [], "calibrated": False}
        elif state["source"] != source or not set(state["done"]) <= plan.keys():
            raise ValueError(f"{state_path}: source or pack format changed")

        done = set(state["done"])
        if (store / "config.json").exists():
            if done != plan.keys() or (store / "config.json").read_bytes() != config or (
                store / "tokenizer.json"
            ).read_bytes() != tokenizer:
                raise ValueError(f"{state_path}: published store does not match its checkpoint")
            check_store(store, layout)
            return

        # A killed write can leave space in an uncommitted temporary file.
        temporary_outputs = [state_path, store / "config.json", store / "tokenizer.json"]
        temporary_outputs.extend(store / "dense" / f"{part}.safetensors" for part in layout.dense)
        temporary_outputs.extend(expert_path(store, layer) for layer in layout.moe_layers)
        temporary_outputs.extend(staging / name for name in plan)
        for path in temporary_outputs:
            path.with_name(path.name + ".tmp").unlink(missing_ok=True)
        if src is None and staging.is_dir():
            for name in done:
                (staging / name).unlink(missing_ok=True)
        require_free(store, floor)

        state["calibrated"] = False

        def save_state():
            atomic_write(state_path, lambda p: p.write_text(json.dumps(state) + "\n"))

        save_state()
        (store / "dense").mkdir(exist_ok=True)
        (store / "experts").mkdir(exist_ok=True)
        if src is None:
            staging.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, job in plan.items():
                if name in done:
                    continue
                path = (src if src is not None else staging) / name
                if src is None:
                    if path.exists():
                        identity = file_identity(path)
                        if shard_hash(path) != sha[name] or file_identity(path) != identity:
                            path.unlink()
                    if not path.exists():
                        download_shard(url + name, path, floor, sha[name])
                    identity = file_identity(path)
                else:
                    identity = file_identity(path)
                    if shard_hash(path) != sha[name] or file_identity(path) != identity:
                        raise ValueError(f"Pinned digest mismatch or source changed for {name}")
                pack_shard(path, job, store, layout, pool, workers, floor)
                if file_identity(path) != identity:
                    raise ValueError(f"Source changed while packing {name}")
                state["done"].append(name)
                save_state()
                if src is None:
                    path.unlink()
                print(f"Packed {name} ({len(state['done'])}/{len(plan)})", flush=True)
        if src is None:
            staging.rmdir()
        check_store(store, layout, unpublished=True)
        require_free(store, floor, len(config) + len(tokenizer))
        atomic_write(store / "tokenizer.json", lambda p: p.write_bytes(tokenizer))
        atomic_write(store / "config.json", lambda p: p.write_bytes(config))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION, help="Full Hugging Face commit hash")
    ap.add_argument("--src", type=Path, help="Read an immutable local snapshot without network access")
    ap.add_argument("--source-manifest", type=Path, help="Trusted repo/revision/files digest JSON for another local snapshot")
    ap.add_argument("--out-store", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=10, help="Free-space floor for the output filesystem")
    ap.add_argument("--check-only", action="store_true", help="Check portable store names, shapes and dtypes")
    add_rtn_arg(ap)
    args = ap.parse_args(argv)
    require_rtn_or_calib(ap, args, skip=args.check_only)
    if args.check_only:
        text_config(json.loads((args.out_store / "config.json").read_bytes()))
        check_store(args.out_store, air_layout())
    else:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", args.repo):
            ap.error("--repo must be owner/model")
        if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
            ap.error("--revision must be a full 40-character commit hash")
        if args.workers < 1 or not math.isfinite(args.min_free_gib) or args.min_free_gib < 0:
            ap.error("--workers must be positive and --min-free-gib must be finite and nonnegative")
        torch.set_num_threads(1)
        pack_store(args.out_store, args.src, args.repo, args.revision, args.workers, int(args.min_free_gib * 1024**3),
                   source_manifest=args.source_manifest)
    print(f"Ling32 portable store format verified at {args.out_store}", flush=True)


if __name__ == "__main__":
    main()
