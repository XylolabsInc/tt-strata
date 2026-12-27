#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stream one source shard at a time into resumable TP4 and native Strata EP4 stores."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_strata.generic.arch_adapters import INDEX, _unique
from tt_strata.generic.layout import GIB, codec_plan
from tt_strata.generic.stream_pack_strata_ep4 import (
    TensorData,
    _shape_check,
    hub_source,
    pack_tensor,
    read_shard,
    read_values,
    require_free,
)
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib
from tt_strata.wave2 import ROOT
from tt_strata.wave2.bh_store import BankImage, atomic_json, bank_columns, validate_image
from tt_strata.wave2.model_specs import PROFILES, ModelSpec


class DenseWriter:
    """The generic rank format, with a durable offset at each shard transaction."""

    def __init__(self, out, state, minimum):
        self.root, self.minimum = out, minimum
        self.records = defaultdict(list, state.get("records", {}))
        self.files = []
        try:
            for rank in range(4):
                path = out / f"rank{rank}.bin"
                file = path.open("r+b" if path.exists() else "w+b")
                self.files.append(file)
                committed = state.get("rank_sizes", [0] * 4)[rank]
                if path.stat().st_size < committed:
                    raise ValueError(f"Truncated committed dense rank {rank}")
                file.truncate(committed)
                file.seek(committed)
        except BaseException:
            self.close()
            raise

    def write(self, name, rank, spec, encoded, *, expert=None, axis=None, spans=()):
        require_free(self.root, self.minimum, len(encoded.data))
        file = self.files[rank]
        self.records[name].append(
            {
                "rank": rank,
                "offset": file.tell(),
                "bytes": len(encoded.data),
                "shape": encoded.shape,
                "padded_shape": encoded.padded,
                "codec": encoded.codec,
                "role": spec.role,
                "auxiliary": spec.auxiliary,
                "layer": spec.layer,
                "expert": expert,
                "projection": spec.projection,
                "slice_axis": axis,
                "slice_spans": spans,
                "resident_format": spec.precision,
            }
        )
        file.write(encoded.data)

    def sync(self):
        for file in self.files:
            file.flush()
            os.fsync(file.fileno())
        return [file.tell() for file in self.files]

    def close(self):
        for file in self.files:
            file.close()


def image_inventory(
    adapter, inventory, out, mode, target, sensitivity=None, cpb=10, ps=None
):
    plan, uniform = codec_plan(adapter, inventory, mode, target, sensitivity)
    layers = sorted(
        {(t.auxiliary, t.layer) for t in inventory.values() if t.precision == "expert"}
    )
    images = {}
    for aux, layer in layers:
        codecs = [uniform or plan[aux, layer, e] for e in range(adapter.e)]
        # A mixed store always takes the MCKP filename, including a tiny fixture
        # where a small budget happens to select only BFP4 anchors.
        extension = "bfp4.bin" if mode != "mckp" else "mckp"
        prefix = (
            out
            / ("aux_experts" if aux else "experts")
            / f"layer_{layer:02d}.{extension}"
        )
        images[aux, layer] = BankImage(
            prefix,
            adapter.latent,
            adapter.i,
            adapter.e,
            codecs,
            cpb=cpb,
            ps=ps,
            relu2=adapter.family == "nemotron_h",
        )
        image = images[aux, layer]
        if (
            not image.relu2
            and max(n for _, n in bank_columns(adapter.i)) > 3 * image.ps
        ):
            raise ValueError("Gate/up needs at most three output pairs per bank split")
        if max(n for _, n in bank_columns(adapter.latent)) > 4 * cpb:
            raise ValueError("Batched down needs at most four output tiles per worker")
        if image.relu2 and max(n for _, n in bank_columns(adapter.i)) > 4 * cpb:
            raise ValueError(
                "Batched ReLU² up needs at most four output tiles per worker"
            )
    return images, plan, uniform


def pack_expert(image, adapter, spec, tensor, sidecars):
    ids = [spec.expert] if spec.expert is not None else range(spec.shape[0])
    for expert in ids:
        value = read_values(
            tensor,
            spec,
            sidecars,
            adapter.quant,
            expert if spec.expert is None else None,
        )
        if spec.projection == "gate_up":
            if value.shape != (2 * adapter.i, adapter.latent):
                raise ValueError("Invalid fused gate/up source shape")
            image.write_projection(expert, "gate", value[: adapter.i])
            image.write_projection(expert, "up", value[adapter.i :])
        else:
            image.write_projection(expert, spec.projection, value)


def _init_pack_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _prepare_one_expert_writes(image, quant, adapter_i, adapter_latent, spec, tensor, sidecars, expert):
    value = read_values(
        tensor,
        spec,
        sidecars,
        quant,
        expert if spec.expert is None else None,
    )
    if spec.projection == "gate_up":
        if value.shape != (2 * adapter_i, adapter_latent):
            raise ValueError("Invalid fused gate/up source shape")
        return (
            image.prepare_projection(expert, "gate", value[:adapter_i])
            + image.prepare_projection(expert, "up", value[adapter_i:])
        )
    return image.prepare_projection(expert, spec.projection, value)


def _pack_one_expert(image, adapter, spec, tensor, sidecars, expert):
    writes = _prepare_one_expert_writes(
        image, adapter.quant, adapter.i, adapter.latent, spec, tensor, sidecars, expert
    )
    image.apply_writes(writes)


def pack_experts_parallel(jobs, adapter, workers=None, pool=None):
    if not jobs:
        return
    if workers is None:
        workers = int(os.environ.get("WAVE2_PACK_WORKERS", "8"))
    items = []
    for image, spec, tensor, sidecars in jobs:
        ids = [spec.expert] if spec.expert is not None else range(spec.shape[0])
        for expert in ids:
            items.append((image, spec, tensor, sidecars, expert))
    if workers <= 1 or len(items) <= 1 or pool is None:
        for image, spec, tensor, sidecars, expert in items:
            _pack_one_expert(image, adapter, spec, tensor, sidecars, expert)
        return
    batch = max(workers * 2, 16)
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        futs = [
            (
                image,
                pool.submit(
                    _prepare_one_expert_writes,
                    image,
                    adapter.quant,
                    adapter.i,
                    adapter.latent,
                    spec,
                    tensor,
                    sidecars,
                    expert,
                ),
            )
            for image, spec, tensor, sidecars, expert in chunk
        ]
        for image, fut in futs:
            image.apply_writes(fut.result())


def _restore_pending(out, records):
    pending = {}
    keep = set()
    for name, record in records.items():
        path = out / "pending" / record["file"]
        tensor = TensorData(path, 0, tuple(record["shape"]), record["dtype"])
        if not path.is_file() or path.stat().st_size != tensor.nbytes:
            raise ValueError(f"Missing committed cross-shard dependency: {name}")
        pending[name] = tensor
        keep.add(path.name)
    for path in (out / "pending").glob("*"):
        if path.name not in keep:
            path.unlink()
    return pending


def stream_pack(
    spec,
    adapter,
    index,
    out,
    acquire,
    *,
    mode=None,
    target=None,
    minimum=200 * GIB,
    revision=None,
    sensitivity=None,
    cpb=10,
    ps=None,
    progress=print,
    stop_after_shards=None,
):
    """Commit a shard before acquire releases (and deletes) its raw file.

    Replaying a shard overwrites deterministic expert addresses and truncates
    dense ranks to their committed lengths. No full layer is staged in RAM.
    """
    import fcntl

    out = Path(out)
    mode = mode or PROFILES[spec.slug].mode
    target = target or PROFILES[spec.slug].bpw
    if minimum < 0:
        raise ValueError("Minimum free space must be nonnegative")
    spec.validate(adapter, index)
    inventory = adapter.inventory(index)
    images, plan, uniform = image_inventory(
        adapter, inventory, out, mode, target, sensitivity, cpb, ps
    )
    signature = {
        "version": 2,
        "model": spec.slug,
        "repo": spec.repo,
        "revision": revision,
        "index_sha256": spec.index_sha256,
        "config_sha256": spec.config_sha256,
        "mode": mode,
        "target_bpw": target,
        "dn_cpb": cpb,
        "gu_ps": ps,
        "sensitivity": sensitivity,
    }
    out.mkdir(parents=True, exist_ok=True)
    require_free(out, minimum)
    with (out / "pack.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another packer owns this output directory") from error
        state_file = out / "pack_state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(), object_pairs_hook=_unique)
            if state["signature"] != signature:
                raise ValueError(
                    "Resume signature differs: source, mode, target, or layout changed"
                )
            state["calibrated"] = False
        else:
            if (out / "manifest.json").exists() or any(out.glob("rank*.bin")):
                raise ValueError("Refusing to reuse files without pack_state.json")
            state = {
                "signature": signature,
                "completed_shards": [],
                "completed_tensors": [],
                "records": {},
                "rank_sizes": [0] * 4,
                "pending": {},
                "complete": False,
                "calibrated": False,
            }
            atomic_json(state_file, state)
        for image in images.values():
            if image.json.exists() and image.bin.exists():
                image.verify()
            elif state["completed_shards"]:
                raise ValueError(f"Missing committed image {image.bin}")
            else:
                # Creation interrupted before the first shard: recreate that image.
                image.bin.unlink(missing_ok=True)
                image.json.unlink(missing_ok=True)
                require_free(out, minimum, image.nbytes)
                image.create()
        (out / "pending").mkdir(exist_ok=True)
        pending = _restore_pending(out, state["pending"])
        done = set(state["completed_tensors"])
        dependencies = {
            n: {tag: adapter.sidecar_key(n, tag) for tag in t.sidecars}
            for n, t in inventory.items()
            if t.sidecars
        }
        dependents = {
            dep: n for n, sidecars in dependencies.items() for dep in sidecars.values()
        }
        by_shard = defaultdict(set)
        for name, shard in index["weight_map"].items():
            by_shard[shard].add(name)
        writer = DenseWriter(out, state, minimum)
        pack_workers = int(os.environ.get("WAVE2_PACK_WORKERS", "8"))
        pool = None
        if pack_workers > 1 and images:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            pool = ProcessPoolExecutor(
                max_workers=pack_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_pack_worker,
            )
        try:
            count = 0
            for shard, expected in sorted(by_shard.items()):
                if shard in state["completed_shards"]:
                    continue
                require_free(out, minimum)
                progress(
                    f"[{len(state['completed_shards']) + 1}/{len(by_shard)}] {shard}"
                )
                with acquire(shard) as path:
                    current = read_shard(path)
                    if current.keys() != expected:
                        raise ValueError(f"{shard}: index/header key mismatch")
                    for name, tensor in current.items():
                        _shape_check(name, inventory[name], tensor)
                    available = pending | current
                    candidates = sorted({dependents.get(n, n) for n in available})
                    consumed = set()
                    expert_jobs = []
                    expert_needed = []
                    for name in candidates:
                        if name in done:
                            consumed.add(name)
                            continue
                        t = inventory[name]
                        sidecars = dependencies.get(name, {})
                        needed = {name, *sidecars.values()}
                        if not needed <= available.keys():
                            continue
                        if t.precision == "sidecar":
                            continue
                        scales = {tag: available[key] for tag, key in sidecars.items()}
                        if t.precision == "expert":
                            image = images[t.auxiliary, t.layer]
                            # A sparse preallocation is not disk reservation; check
                            # the maximum physical write before every expert tensor.
                            require_free(
                                out, minimum, min(available[name].nbytes, image.nbytes)
                            )
                            expert_jobs.append((image, t, available[name], scales))
                            expert_needed.append(needed)
                        else:
                            pack_tensor(
                                writer,
                                adapter,
                                name,
                                t,
                                available[name],
                                scales,
                                plan,
                                uniform,
                            )
                            done.update(needed)
                            consumed.update(needed)
                    if expert_jobs:
                        pack_experts_parallel(expert_jobs, adapter, workers=pack_workers, pool=pool)
                        for needed in expert_needed:
                            done.update(needed)
                            consumed.update(needed)
                    new_pending = {
                        n: t for n, t in pending.items() if n not in consumed
                    }
                    for name, tensor in current.items():
                        if name not in consumed and name not in done:
                            filename = (
                                hashlib.sha256(name.encode()).hexdigest() + ".raw"
                            )
                            dest = out / "pending" / filename
                            if dest.exists() and dest != tensor.path:
                                dest.unlink()
                            new_pending[name] = tensor.spill(dest, minimum)
                            with dest.open("rb") as staged:
                                os.fsync(staged.fileno())
                    if new_pending:
                        pending_dir = os.open(out / "pending", os.O_RDONLY)
                        try:
                            os.fsync(pending_dir)
                        finally:
                            os.close(pending_dir)
                    state["rank_sizes"] = writer.sync()
                    # Each touched expert file is flushed before publishing state.
                    touched = {
                        (inventory[n].auxiliary, inventory[n].layer)
                        for n in consumed
                        if inventory[n].precision == "expert"
                    }
                    for key in touched:
                        with images[key].bin.open("r+b") as file:
                            os.fsync(file.fileno())
                    state["records"] = dict(writer.records)
                    state["completed_tensors"] = sorted(done)
                    state["completed_shards"].append(shard)
                    state["pending"] = {
                        n: {"file": t.path.name, "shape": t.shape, "dtype": t.dtype}
                        for n, t in new_pending.items()
                    }
                    atomic_json(state_file, state)
                    # The old state is no longer needed; its pending tensors can go.
                    keep = {t.path.name for t in new_pending.values()}
                    for old in (out / "pending").glob("*"):
                        if old.name not in keep:
                            old.unlink()
                    pending = new_pending
                count += 1
                if stop_after_shards is not None and count >= stop_after_shards:
                    return state
            if pending or done != inventory.keys():
                raise ValueError(
                    f"Incomplete checkpoint: {sorted(inventory.keys() - done)[:5]}"
                )
            for image in images.values():
                validate_image(image.json)
            atomic_json(out / "config.json", adapter.config)
            atomic_json(out / "model_spec.json", spec.to_dict())
            manifest = {
                "format": "quietbox-wave2-ep4",
                "version": 2,
                "chips": 4,
                "family": adapter.family,
                "repo": spec.repo,
                "revision": revision,
                "mode": mode,
                "target_bpw": target / 100 if mode == "mckp" else None,
                "config": adapter.config,
                "records": dict(writer.records),
                "ranks": [
                    {"name": f"rank{rank}.bin", "bytes": n}
                    for rank, n in enumerate(state["rank_sizes"])
                ],
                "experts": {
                    f"{int(aux)}:{layer}": {
                        "prefix": str(image.prefix.relative_to(out)),
                        "header": str(image.json.relative_to(out)),
                    }
                    for (aux, layer), image in images.items()
                },
                "source_signature": signature,
                "calibrated": False,
                "resident_modalities": "text; vision and MTP tensors retained on disk",
            }
            atomic_json(out / "manifest.json", manifest)
            state["complete"] = True
            atomic_json(state_file, state)
            return state
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
            writer.close()


@contextmanager
def private_local_shard(source, cache, shard, minimum):
    """Local snapshots remain usable; only the packer's private shard copy is removed."""
    import tempfile

    cache.mkdir(parents=True, exist_ok=True)
    path = source / shard
    require_free(cache, minimum, path.stat().st_size)
    with tempfile.TemporaryDirectory(prefix="shard-", dir=cache) as temp:
        dest = Path(temp) / shard
        shutil.copyfile(path, dest)
        require_free(cache, minimum)
        yield dest


@contextmanager
def managed_cache(root, out):
    """Recover orphaned raw downloads without touching another job's cache."""
    import fcntl
    import re

    job = hashlib.sha256(os.fsencode(out.resolve())).hexdigest()[:24]
    cache = root / f"wave2-{job}"
    cache.mkdir(parents=True, exist_ok=True)
    if cache.is_symlink():
        raise ValueError(f"Expected a private cache directory: {cache}")
    with (cache / "cache.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another packer owns this raw shard cache") from error
        for entry in cache.iterdir():
            if (
                re.fullmatch(r"shard-[a-z0-9_]{8}", entry.name)
                and entry.is_dir()
                and not entry.is_symlink()
            ):
                shutil.rmtree(entry)
        yield cache


def local_revision(source, index):
    digest = hashlib.sha256(os.fsencode(source.resolve()))
    for shard in sorted(set(index["weight_map"].values())):
        info = (source / shard).stat()
        digest.update(f"{shard}\0{info.st_size}\0{info.st_mtime_ns}\n".encode())
    return "local:" + digest.hexdigest()


def source_revision(out, requested):
    if requested is not None:
        return requested
    state_path = out / "pack_state.json"
    if state_path.exists():
        revision = json.loads(state_path.read_text())["signature"]["revision"]
        if revision and not revision.startswith("local:"):
            return revision
    return "main"


def pack_from_source(args, spec, adapter, index, out, mode, target, sensitivity):
    minimum = int(args.min_free_gib * GIB)
    cache_root = args.cache_dir or out.parent / (out.name + "-raw-cache")
    with managed_cache(cache_root, out) as cache:
        if args.local_dir:
            from tt_strata.generic.arch_adapters import read_index

            source = args.local_dir
            source_index = read_index(source / INDEX)
            source_config = json.loads((source / "config.json").read_text())
            revision = local_revision(source, index)

            def acquire(shard):
                return private_local_shard(source, cache, shard, minimum)

        else:
            from huggingface_hub import hf_hub_download

            acquire, revision = hub_source(
                spec.repo, source_revision(out, args.revision), cache, minimum, True
            )
            config_path = Path(
                hf_hub_download(
                    spec.repo, "config.json", revision=revision, cache_dir=cache
                )
            )
            index_path = Path(
                hf_hub_download(spec.repo, INDEX, revision=revision, cache_dir=cache)
            )
            source_config = json.loads(config_path.read_text())
            source_index = json.loads(index_path.read_text())
        if (
            source_config != adapter.config
            or source_index["weight_map"] != index["weight_map"]
        ):
            raise ValueError(
                "Source config or weight index differs from the verified metadata"
            )
        stream_pack(
            spec,
            adapter,
            index,
            out,
            acquire,
            mode=mode,
            target=target,
            minimum=minimum,
            revision=revision,
            sensitivity=sensitivity,
            cpb=args.dn_cpb,
            ps=args.gu_ps,
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PROFILES, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--meta", type=Path)
    p.add_argument("--local-dir", type=Path)
    p.add_argument(
        "--revision",
        help="Hub revision (defaults to the saved revision on resume, main on a new pack)",
    )
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--delete-raw-shards", action="store_true", required=True)
    p.add_argument("--min-free-gib", type=Decimal, default=Decimal(200))
    p.add_argument("--mode", choices=("bfp4_r", "bfp4", "mckp"))
    p.add_argument("--target-bpw", type=Decimal)
    p.add_argument("--sensitivity", type=Path)
    p.add_argument("--dn-cpb", type=int, default=10)
    p.add_argument("--gu-ps", type=int)
    p.add_argument(
        "--plan",
        action="store_true",
        help="Validate metadata and print the allocation without downloading",
    )
    add_rtn_arg(p)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    require_rtn_or_calib(p, args, skip=args.plan)
    if not args.min_free_gib.is_finite() or args.min_free_gib < 200:
        p.error("--min-free-gib must be finite and at least 200")
    if args.dn_cpb < 1 or args.gu_ps is not None and args.gu_ps < 1:
        p.error("Bank parallelism must be positive")
    if not args.plan and args.out is None:
        p.error("--out is required unless --plan is used")
    profile = PROFILES[args.model]
    mode = args.mode or profile.mode
    if mode != profile.mode:
        p.error(
            f"The verified packing preset for {args.model} uses --mode {profile.mode}"
        )
    target = (
        args.target_bpw if args.target_bpw is not None else Decimal(profile.bpw) / 100
    )
    if (
        not target.is_finite()
        or target * 100 != int(target * 100)
        or int(target * 100) != profile.bpw
    ):
        p.error("--target-bpw must match the selected preset")
    try:
        spec, adapter, index = ModelSpec.load(args.model, args.meta)
        report = spec.validate(adapter, index)
        sensitivity = (
            json.loads(args.sensitivity.read_text()) if args.sensitivity else None
        )
        out = args.out or Path("plan-only")
        inventory = adapter.inventory(index)
        images, _, _ = image_inventory(
            adapter,
            inventory,
            out,
            mode,
            profile.bpw,
            sensitivity,
            args.dn_cpb,
            args.gu_ps,
        )
        if args.plan:
            payload = {
                "model": args.model,
                "repo": spec.repo,
                "mode": mode,
                "metadata": report,
                "expert_images": len(images),
                "expert_dma_bytes": sum(x.nbytes for x in images.values()),
                "weight_estimate_gib_per_chip": profile.weights_gib,
                "target_bpw": profile.bpw / 100 if mode == "mckp" else None,
            }
            fit_path = ROOT / "fit_matrix_100b_250b.json"
            if fit_path.is_file():
                fit = json.loads(fit_path.read_text())["models"][profile.meta]
                context = fit["context"]["32768"]
                payload["fit_matrix_weight_gib_per_chip"] = round(
                    max(fit["weight_bytes_by_rank"]) / GIB, 3
                )
                payload["fit_matrix_32k_gib_per_chip"] = max(
                    context["total_gib_by_rank"]
                )
            print(json.dumps(payload, indent=2))
            return 0
        pack_from_source(
            args, spec, adapter, index, out, mode, profile.bpw, sensitivity
        )
        print(f"Complete: {out / 'manifest.json'}")
        return 0
    except (OSError, ValueError, KeyError) as error:
        p.exit(1, f"Packing failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
