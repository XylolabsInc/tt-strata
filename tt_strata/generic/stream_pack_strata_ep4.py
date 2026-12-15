#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stream a checkpoint into four rank files and an EP4 tensor manifest."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
import json
from math import prod
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tt_strata.generic.arch_adapters import CHIPS, INDEX, MODELS, ROOT, DTYPE_BYTES, _unique, default_meta_dir, load_model, read_index
from tt_strata.generic.codecs import (
    Encoded, bf16_bits, bf16_float, decode_matrix, dequant_fp8, dequant_mxfp4,
    dequant_mxfp8, dequant_nvfp4, encode_matrix,
)
from tt_strata.generic.layout import GIB, TILE_BYTES, codec_plan, experts_for, rank_shape

RAW_DTYPES = {
    "BF16": "<u2", "F16": "<f2", "F32": "<f4", "I32": "<i4", "I64": "<i8", "U8": "u1", "I8": "i1",
    "F8_E4M3": "u1", "F8_E4M3FN": "u1", "F8_E8M0": "u1", "F8_E8M0FNU": "u1",
}


def require_free(path, minimum, incoming=0):
    free = shutil.disk_usage(path).free
    if free - incoming < minimum:
        raise OSError(f"{path}: {free / GIB:.3f} GiB free, need {(minimum + incoming) / GIB:.3f} GiB before writing")


@dataclass(frozen=True)
class TensorData:
    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self):
        return prod(self.shape) * DTYPE_BYTES[self.dtype]

    def array(self):
        return np.memmap(self.path, dtype=RAW_DTYPES[self.dtype], mode="r",
                         offset=self.offset, shape=self.shape)

    def spill(self, path, minimum):
        require_free(path.parent, minimum, self.nbytes)
        with self.path.open("rb") as source, path.open("xb") as target:
            source.seek(self.offset)
            left = self.nbytes
            while left:
                chunk = source.read(min(left, 8 << 20))
                if not chunk:
                    raise EOFError(f"{self.path}: incomplete tensor while staging a cross-shard dependency")
                target.write(chunk)
                left -= len(chunk)
        return replace(self, path=path, offset=0)


def read_shard(path):
    """Validate offsets before mapping. Tensor slices are read through NumPy memmap."""
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"{path}: invalid safetensors header length {size}")
        blob = f.read(size)
        if len(blob) != size:
            raise ValueError(f"{path}: truncated safetensors header")
        header = json.loads(blob, object_pairs_hook=_unique)
    start = 8 + size
    end = path.stat().st_size
    data = {}
    ranges = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape, dtype = tuple(entry["shape"]), entry["dtype"]
        lo, hi = entry["data_offsets"]
        if dtype not in DTYPE_BYTES or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"{path}: unsupported dtype or invalid shape for {name}: {dtype} {shape}")
        tensor = TensorData(path, start + lo, shape, dtype)
        if lo < 0 or hi - lo != tensor.nbytes or start + hi > end:
            raise ValueError(f"{path}: invalid data offsets for {name}")
        data[name] = tensor
        ranges.append((lo, hi))
    cursor = 0
    for lo, hi in sorted(ranges):
        if lo != cursor:
            raise ValueError(f"{path}: overlapping tensor data or a gap before {lo}")
        cursor = hi
    if start + cursor != end:
        raise ValueError(f"{path}: trailing bytes after the last tensor")
    return data


def as_float(x, dtype):
    if dtype == "BF16":
        return bf16_float(x)
    if dtype in {"F8_E4M3", "F8_E4M3FN"}:
        return dequant_fp8(x)
    if dtype in {"F8_E8M0", "F8_E8M0FNU"}:
        return np.where(x == 255, np.float32("nan"), np.ldexp(np.float32(1), x.astype(np.int16) - 127))
    return np.asarray(x, dtype=np.float32)


def read_values(tensor, spec, scales, quant, expert=None):
    raw = tensor.array()
    index = slice(None) if expert is None else expert
    if expert is not None:
        raw = raw[index]
    if quant == "mxfp4" and spec.sidecars:
        return dequant_mxfp4(raw, scales["scales"].array()[index])
    if quant == "mxfp8" and spec.sidecars:
        if "weight_global_scale" in scales:
            group = scales["weight_scale"].array()
            global_scale = scales["weight_global_scale"].array().reshape(()).item()
            return dequant_nvfp4(raw, group, global_scale)
        return dequant_mxfp8(raw, scales["weight_scale_inv"].array())
    x = as_float(raw, tensor.dtype)
    if quant == "fp8" and spec.sidecars:
        scale = scales["weight_scale_inv"]
        return x * as_float(scale.array(), scale.dtype).reshape(())
    return x.T if spec.source_transposed else x


def apply_slice(value, axis, spans):
    if axis is None:
        return value
    slices = []
    for lo, hi in spans:
        selection = [slice(None)] * value.ndim
        selection[axis] = slice(lo, hi)
        slices.append(value[tuple(selection)])
    return slices[0] if len(slices) == 1 else np.concatenate(slices, axis=axis)


def plain(value, precision):
    if precision == "bf16":
        data = bf16_bits(value).tobytes()
    elif precision == "fp32":
        data = np.asarray(value, dtype="<f4").tobytes()
    else:
        raise ValueError(f"Unexpected tensor precision: {precision}")
    return Encoded(data, value.shape, value.shape, precision)


class RankWriter:
    def __init__(self, directory, stack, minimum):
        self.directory, self.minimum = directory, minimum
        self.files = [stack.enter_context((directory / f"rank{rank}.bin").open("xb")) for rank in range(CHIPS)]
        self.records = defaultdict(list)

    def write(self, name, rank, spec, encoded, *, expert=None, axis=None, spans=()):
        stream = self.files[rank]
        require_free(self.directory, self.minimum, len(encoded.data))
        self.records[name].append({
            "rank": rank, "offset": stream.tell(), "bytes": len(encoded.data),
            "shape": encoded.shape, "padded_shape": encoded.padded, "codec": encoded.codec,
            "role": spec.role, "auxiliary": spec.auxiliary, "layer": spec.layer, "expert": expert,
            "projection": spec.projection, "slice_axis": axis, "slice_spans": spans,
            "resident_format": spec.precision,
        })
        stream.write(encoded.data)

    def finish(self, adapter, mode, hundredths, headers, repo, revision):
        for file in self.files:
            file.flush()
            os.fsync(file.fileno())
        manifest = {
            "format": "quietbox-strata-ep4", "version": 1, "chips": CHIPS, "family": adapter.family,
            "repo": repo, "revision": revision, "mode": mode, "target_bpw": hundredths / 100 if mode == "mckp" else None,
            "ranks": [{"name": f"rank{n}.bin", "bytes": f.tell()} for n, f in enumerate(self.files)],
            "config": adapter.config, "records": self.records, "source_headers": headers,
        }
        raw = (json.dumps(manifest, separators=(",", ":")) + "\n").encode()
        require_free(self.directory, self.minimum, len(raw))
        with (self.directory / "manifest.json").open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())


def _shape_check(name, spec, tensor):
    expected = spec.source_shape if spec.source_shape is not None else spec.shape
    # Some HF scalar coefficients are stored as length-one tensors. Nonmatrix
    # RADIO parameters also appear with leading singleton dimensions.
    if expected is not None and tensor.shape != expected:
        singleton_ok = spec.precision == "sidecar" and prod(expected) == prod(tensor.shape) == 1
        vision_ok = spec.role == "vision" and prod(expected) == prod(tensor.shape)
        if not (singleton_ok or vision_ok):
            raise ValueError(f"{name}: expected shape {expected}, got {tensor.shape} in {tensor.path.name}")
    if spec.dtype == "U8" and tensor.dtype != "U8":
        raise ValueError(f"{name}: expected packed U8, got {tensor.dtype}")
    if spec.dtype.startswith("F8_E4") and tensor.dtype not in {"F8_E4M3", "F8_E4M3FN"}:
        raise ValueError(f"{name}: expected FP8 E4M3FN, got {tensor.dtype}")
    if spec.precision != "raw" and spec.dtype in {"BF16", "F32"} and tensor.dtype not in {"BF16", "F16", "F32"}:
        raise ValueError(f"{name}: expected floating point coefficients, got {tensor.dtype}")


def pack_tensor(writer, adapter, name, spec, tensor, scales, plan, uniform):
    if spec.precision == "expert" or spec.placement == "expert":
        for rank in range(CHIPS):
            for e in experts_for(spec, rank):
                part = e if spec.expert is None else None
                value = read_values(tensor, spec, scales, adapter.quant, part)
                if spec.precision == "expert":
                    codec = uniform or plan[spec.auxiliary, spec.layer, e]
                    encoded = encode_matrix(value, codec)
                else:
                    encoded = plain(value, "bf16")
                writer.write(name, rank, spec, encoded, expert=e)
        return
    if spec.precision == "raw":
        raw = tensor.array().tobytes()
        for rank in range(CHIPS):
            writer.write(name, rank, spec, Encoded(raw, tensor.shape, tensor.shape, tensor.dtype))
        return
    value = read_values(tensor, spec, scales, adapter.quant)
    if spec.shape is None or spec.role == "vision":
        spec = replace(spec, shape=tuple(value.shape))
    for rank in range(CHIPS):
        _, axis, spans = rank_shape(adapter, spec, rank)
        local = apply_slice(value, axis, spans)
        if spec.precision in TILE_BYTES and adapter.family != "gpt_oss":
            encoded = encode_matrix(local, spec.precision)
        else:
            encoded = plain(local, "fp32" if spec.precision == "fp32" else "bf16")
        writer.write(name, rank, spec, encoded, axis=axis, spans=spans)


def stream_checkpoint(adapter, index, out, acquire, *, mode, hundredths=325, minimum=150 * GIB,
                      repo=None, revision=None, sensitivity=None, progress=print):
    """Pack an indexed source. acquire(shard) is a context manager yielding a local path."""
    if minimum < 0:
        raise ValueError("Minimum free space must be nonnegative")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    specs = adapter.inventory(index)
    plan, uniform = codec_plan(adapter, specs, mode, hundredths, sensitivity)
    by_shard = defaultdict(set)
    for name, shard in index["weight_map"].items():
        by_shard[shard].add(name)
    dependencies = {name: {tag: adapter.sidecar_key(name, tag) for tag in spec.sidecars}
                    for name, spec in specs.items() if spec.sidecars}
    # Iterate sidecar tags, using a reverse edge to resume a waiting tensor.
    dependents = {key: name for name, entries in dependencies.items() for key in entries.values()}
    out.parent.mkdir(parents=True, exist_ok=True)
    require_free(out.parent, minimum)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        stage = Path(temp) / "store"
        stage.mkdir()
        pending_dir = Path(temp) / "pending"
        pending_dir.mkdir()
        pending, headers = {}, {}
        serial = 0
        with ExitStack() as stack:
            writer = RankWriter(stage, stack, minimum)
            for step, (shard, expected) in enumerate(sorted(by_shard.items()), 1):
                require_free(stage, minimum)
                progress(f"[{step}/{len(by_shard)}] {shard}")
                with acquire(shard) as path:
                    current = read_shard(path)
                    if set(current) != expected:
                        raise ValueError(f"{shard}: index/header key mismatch, missing {sorted(expected - current.keys())[:4]}, "
                                         f"extra {sorted(current.keys() - expected)[:4]}")
                    for name, tensor in current.items():
                        _shape_check(name, specs[name], tensor)
                        headers[name] = {"shape": tensor.shape, "dtype": tensor.dtype, "bytes": tensor.nbytes}
                    candidates = sorted({dependents.get(name, name) for name in current})
                    available = current | pending
                    keep = set()
                    for name in candidates:
                        keys = dependencies.get(name, {})
                        needed = (name, *keys.values())
                        if all(key in available for key in needed):
                            scales = {tag: available[key] for tag, key in keys.items()}
                            pack_tensor(writer, adapter, name, specs[name], available[name], scales, plan, uniform)
                            for key in needed:
                                if key in pending:
                                    pending.pop(key).path.unlink()
                        else:
                            keep.update(key for key in needed if key in current)
                    for name in sorted(keep):
                        pending[name] = current[name].spill(pending_dir / str(serial), minimum)
                        serial += 1
            if pending:
                raise ValueError(f"Unmatched cross-shard weights: {sorted(pending)[:4]}")
            expected = {name for name, spec in specs.items() if spec.precision != "sidecar"}
            if set(writer.records) != expected:
                raise ValueError(f"Rank files are missing tensors: {sorted(expected - writer.records.keys())[:4]}")
            writer.finish(adapter, mode, hundredths, headers, repo, revision)
        # Stage and destination share the same filesystem and a completed store is
        # published as a directory. An existing store is never used as scratch.
        if out.exists():
            raise FileExistsError(f"Output already exists: {out}")
        stage.rename(out)


class RankStore:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(), object_pairs_hook=_unique)
        self.records = self.manifest["records"]
        if (self.manifest["format"], self.manifest["version"], self.manifest["chips"]) != ("quietbox-strata-ep4", 1, CHIPS):
            raise ValueError(f"{root}: incompatible rank manifest")
        for rank, entry in enumerate(self.manifest["ranks"]):
            if entry["name"] != f"rank{rank}.bin" or (self.root / entry["name"]).stat().st_size != entry["bytes"]:
                raise ValueError(f"{root}: rank {rank} file does not match the manifest")

    def payload(self, record):
        rank = record["rank"]
        if rank not in range(CHIPS) or record["offset"] < 0 or record["bytes"] < 0:
            raise ValueError(f"{self.root}: invalid rank record")
        with (self.root / f"rank{rank}.bin").open("rb") as f:
            f.seek(record["offset"])
            data = f.read(record["bytes"])
        if len(data) != record["bytes"]:
            raise EOFError(f"{self.root}: incomplete rank {rank} record")
        return data

    def values(self, record):
        payload = self.payload(record)
        codec, shape = record["codec"], tuple(record["shape"])
        if codec == "bf16":
            return bf16_float(np.frombuffer(payload, "<u2")).reshape(shape)
        if codec == "fp32":
            return np.frombuffer(payload, "<f4").copy().reshape(shape)
        if codec in RAW_DTYPES:
            return np.frombuffer(payload, RAW_DTYPES[codec]).copy().reshape(shape)
        return decode_matrix(payload, shape, codec)

    def tensor(self, name):
        records = self.records[name]
        if records[0]["expert"] is not None:
            raise ValueError(f"Read expert records individually: {name}")
        axis = records[0]["slice_axis"]
        if axis is None:
            return self.values(records[0])
        shape = records[0]["shape"].copy()
        shape[axis] = max(hi for record in records for _, hi in record["slice_spans"])
        result = np.empty(shape, dtype=np.float32)
        def _fill(record):
            value = self.values(record)
            offset = 0
            for lo, hi in record["slice_spans"]:
                dest = [slice(None)] * result.ndim
                source = dest.copy()
                dest[axis] = slice(lo, hi)
                source[axis] = slice(offset, offset + hi - lo)
                result[tuple(dest)] = value[tuple(source)]
                offset += hi - lo
        if len(records) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(4, len(records))) as pool:
                list(pool.map(_fill, records))
        else:
            for record in records:
                _fill(record)
        return result


def local_source(root):
    @contextmanager
    def acquire(shard):
        path = root / shard
        if not path.is_file():
            raise FileNotFoundError(path)
        yield path
    return acquire


def hub_source(repo, revision, cache, minimum, delete_raw):
    # Keep cache ownership explicit. An isolated cache has no shared blobs or
    # symlinks that could affect a different job when a completed shard is removed.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url

    resolved = HfApi().model_info(repo, revision=revision).sha
    if not resolved:
        raise ValueError(f"{repo}: could not resolve an immutable revision for {revision!r}")
    cache.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def acquire(shard):
        info = get_hf_file_metadata(hf_hub_url(repo, shard, revision=resolved))
        if info.size is None:
            raise ValueError(f"{repo}/{shard}: Hub did not provide a shard size")
        require_free(cache, minimum, info.size)
        if delete_raw:
            with tempfile.TemporaryDirectory(prefix="shard-", dir=cache) as isolated:
                path = Path(hf_hub_download(repo, shard, revision=resolved, cache_dir=isolated))
                require_free(cache, minimum)
                yield path
        else:
            path = Path(hf_hub_download(repo, shard, revision=resolved, cache_dir=cache))
            require_free(cache, minimum)
            yield path

    return acquire, resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--meta", type=Path, help="Directory containing config.json and the weight index")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, help="Pack an existing local snapshot without Hub access")
    parser.add_argument("--repo", help="Override the Hub repo ID for this metadata")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--delete-raw-shards", action="store_true")
    parser.add_argument("--min-free-gib", type=Decimal, default=Decimal(150))
    parser.add_argument("--mode", choices=("bfp4_r", "mckp", "bfp4"))
    parser.add_argument("--target-bpw", type=Decimal)
    parser.add_argument("--sensitivity", type=Path, help="JSON scores keyed by '<mtp flag>:<layer>:<expert>'")
    args = parser.parse_args()
    if not args.min_free_gib.is_finite() or args.min_free_gib < 0:
        parser.error("--min-free-gib must be finite and nonnegative")
    if args.local_dir is not None and args.delete_raw_shards:
        parser.error("--delete-raw-shards applies to the packer's private download cache")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    model = MODELS[args.model]
    meta = args.meta or default_meta_dir(args.model)
    target = args.target_bpw if args.target_bpw is not None else Decimal(model.bpw) / 100
    if not target.is_finite() or target * 100 != (target * 100).to_integral_value():
        parser.error("--target-bpw must be expressed to at most two decimal places")
    try:
        adapter, index = load_model(meta, model)
        repo = args.repo or model.repo
        mode = args.mode or model.mode
        minimum = int(args.min_free_gib * GIB)
        if args.local_dir is not None:
            if (args.local_dir / INDEX).is_file() and read_index(args.local_dir / INDEX)["weight_map"] != index["weight_map"]:
                raise ValueError("Local snapshot index differs from the selected metadata")
            acquire, revision = local_source(args.local_dir), None
        else:
            cache = args.cache_dir or args.out.parent / "hf-shard-cache"
            acquire, revision = hub_source(repo, args.revision, cache, minimum, args.delete_raw_shards)
        scores = json.loads(args.sensitivity.read_text()) if args.sensitivity else None
        stream_checkpoint(adapter, index, args.out, acquire, mode=mode, hundredths=int(target * 100),
                          minimum=minimum, repo=repo, revision=revision, sensitivity=scores)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Packing failed: {exc}\n")
    print(f"Packed four ranks in {args.out}")


if __name__ == "__main__":
    main()
