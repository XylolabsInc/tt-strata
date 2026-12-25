#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% Lossless 4-chip Blackhole EP4 `bfloat8_b` packer for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Runs pure CPU/NumPy/PyTorch with ZERO `import ttnn` (safe on any host or container without device locks).
Outputs a self-contained QuietBox 2 store under `--out-dir`:
  - `params.json`, `tekken.json`, `LICENSE.md`, `pack_meta.json`
  - `dense/global.safetensors`             (BF16 embed, wide_residual_readout, final norm, lm_head)
  - `dense/block_{00..39}.safetensors`     (BF16 non-routed block weights; drops unused `.qscale_weight`)
  - `experts/layer_{sub:02d}_bfp8_ep4.bin` (4 EP ranks x [up_data, dn_data, table], exact `moe_relu2` layout)
  - `experts/layer_{sub:02d}_bfp8_ep4.json` (metadata + byte offsets for zero-copy memmap upload)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.packers.pack_nemochonk_flash import parse_blocks, unpack_mxfp4

TILE = 32
TB8 = 1088  # BFP8_b tile: 64 exponent bytes + 1024 sign+7-bit mantissa bytes
PACK_VERSION = 1


def _split(total: int, parts: int) -> list[tuple[int, int]]:
    q, r = divmod(total, parts)
    out, s = [], 0
    for i in range(parts):
        c = q + (1 if i < r else 0)
        out.append((s, c))
        s += c
    return out


def _gu_pairs(e: int, bank: int, banks: int, pairs: int) -> tuple[int, int]:
    return _split(pairs, banks)[(bank - e) % banks]


def _up_groups(it: int, banks: int, max_gw: int = 4) -> tuple[int, int]:
    max_nc = -(-it // banks)
    G = max(1, -(-max_nc // max_gw))
    gw = max(1, -(-max_nc // G))
    assert gw <= 4, (it, banks, G, gw)
    return G, gw


def bfp8_tiles(w: np.ndarray | torch.Tensor) -> np.ndarray:
    """float32 [K, N] -> uint8 [K//32, N//32, 1088] exact tt-metal BFP8_b tiles (matches moe8.bfp8_tiles)."""
    w = np.ascontiguousarray(w.float().numpy() if isinstance(w, torch.Tensor) else w, np.float32)
    k, n = w.shape
    assert k % TILE == 0 and n % TILE == 0, w.shape
    t = w.reshape(k // 32, 32, n // 32, 32).transpose(0, 2, 1, 3)
    f = t.reshape(k // 32, n // 32, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5)
    f = np.ascontiguousarray(f).reshape(k // 32, n // 32, 64, 16)
    bits = f.view(np.uint32)
    exp = (bits >> 23) & 0xFF
    sign = bits >> 31
    man = (bits & 0x7FFFFF) | (1 << 23)
    shared = exp.max(axis=-1, keepdims=True)
    diff = (shared - exp).astype(np.int64)
    m = np.where(diff > 31, 0, man.astype(np.int64) >> np.minimum(diff, 31))
    shift = 17
    rnd = m & ((1 << shift) - 1)
    m = m >> shift
    guard = m & 1
    tie = 1 << (shift - 1)
    m = m + ((rnd > tie) | ((rnd == tie) & (guard == 1)))
    m = np.minimum(m, 127)
    m = np.where(exp == 0, 0, m)
    s = np.where(m == 0, 0, sign)
    body = (s << 7 | m).astype(np.uint8).reshape(k // 32, n // 32, 1024)
    head = shared.reshape(k // 32, n // 32, 64).astype(np.uint8)
    return np.concatenate([head, body], axis=-1)


def _load_keys_local(src_dir: Path, wm: dict[str, str], keys: list[str]) -> dict[str, torch.Tensor]:
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        by_shard.setdefault(wm[k], []).append(k)
    out: dict[str, torch.Tensor] = {}
    for sh, ks in by_shard.items():
        with safe_open(str(src_dir / sh), framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = f.get_tensor(k)
    return out


def pack_dense_store(src_dir: Path, wm: dict[str, str], blocks: list[dict[str, Any]], out_dir: Path, resume: bool = True) -> None:
    dense_dir = out_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    glob_path = dense_dir / "global.safetensors"
    if not (resume and glob_path.exists()):
        t0 = time.time()
        gkeys = ["tok_embeddings.weight", "wide_residual_readout.read_logit", "norm.weight", "output.weight"]
        gt = _load_keys_local(src_dir, wm, gkeys)
        save_file(gt, str(glob_path) + ".tmp")
        os.replace(str(glob_path) + ".tmp", glob_path)
        print(f"[dense] wrote global.safetensors ({glob_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)

    by_sub: dict[int, list[str]] = {}
    for k in wm:
        if ".experts." in k or k.endswith(".qscale_weight"):
            continue
        m = re.match(r"^layers\.(\d+)\.", k)
        if m:
            by_sub.setdefault(int(m.group(1)), []).append(k)

    for b in blocks:
        bi = b["block_idx"]
        bp = dense_dir / f"block_{bi:02d}.safetensors"
        if resume and bp.exists():
            continue
        t0 = time.time()
        sub_ids = {b["mixer_idx"]}
        if b["ffn_idx"] is not None:
            sub_ids.add(b["ffn_idx"])
        keys: list[str] = []
        for s in sorted(sub_ids):
            keys.extend(sorted(by_sub.get(s, [])))
        tensors = _load_keys_local(src_dir, wm, keys)
        save_file(tensors, str(bp) + ".tmp")
        os.replace(str(bp) + ".tmp", bp)
        if (bi + 1) % 10 == 0 or bi == len(blocks) - 1:
            print(f"[dense] block_{bi:02d}.safetensors ({len(tensors)} tensors, {bp.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


def pack_nano_moe_layer_ep4(
    src_dir: Path,
    wm: dict[str, str],
    sub: int,
    out_dir: Path,
    *,
    E: int = 512,
    H: int = 768,
    I: int = 4096,
    chips: int = 4,
    banks: int = 8,
    cpb: int = 3,
    workers: int = 6,
) -> dict[str, Any]:
    """Pack one Nano-95B MoE sublayer into exact `moe_relu2` BFP8_b EP4 layout (`e % chips == rank`)."""
    t0 = time.time()
    exp_dir = out_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    bin_path = exp_dir / f"layer_{sub:02d}_bfp8_ep4.bin"
    json_path = exp_dir / f"layer_{sub:02d}_bfp8_ep4.json"

    assert E % chips == 0
    E_loc = E // chips
    kt, it, ht = H // TILE, I // TILE, H // TILE
    cols = _split(ht, banks)
    per_core = [_split(c, cpb) for _, c in cols]
    width = max(c for _, c in cols)
    G, gw = _up_groups(it, banks)
    per_tile = TB8 * kt
    up_sizes = [sum(_gu_pairs(e_loc, b, banks, it)[1] * per_tile for e_loc in range(E_loc)) for b in range(banks)]
    up_size = max(64, -(-max(up_sizes) // 64) * 64)
    dn_size = E_loc * it * width * TB8

    # Load all raw MXFP4 tensors for this sublayer (~1.5 GiB total across 512 experts)
    keys: list[str] = []
    for e in range(E):
        p = f"layers.{sub}.experts.{e}."
        keys.extend([p + "w1.weight", p + "w1.weight_scale", p + "w2.weight", p + "w2.weight_scale"])
    raw = _load_keys_local(src_dir, wm, keys)
    t_load = time.time() - t0

    up_ranks = [np.zeros((banks, up_size), dtype=np.uint8) for _ in range(chips)]
    dn_ranks = [np.zeros((banks, dn_size), dtype=np.uint8) for _ in range(chips)]
    tbl_ranks = [np.zeros((E_loc, 16), dtype=np.uint32) for _ in range(chips)]

    # Precompute deterministic per-(e_loc, bank) byte offsets for parallel fills
    up_offs = np.zeros((E_loc, banks), dtype=np.uint32)
    fill = [0] * banks
    for e_loc in range(E_loc):
        for b in range(banks):
            _, cnt = _gu_pairs(e_loc, b, banks, it)
            up_offs[e_loc, b] = fill[b]
            fill[b] += cnt * per_tile
    for r in range(chips):
        tbl_ranks[r][:, :banks] = up_offs

    def _pack_one_expert(e: int) -> None:
        r = e % chips
        e_loc = e // chips
        p = f"layers.{sub}.experts.{e}."
        w1 = unpack_mxfp4(raw[p + "w1.weight"], raw[p + "w1.weight_scale"])  # [I, H] fp32
        w2 = unpack_mxfp4(raw[p + "w2.weight"], raw[p + "w2.weight_scale"])  # [H, I] fp32
        t_up = bfp8_tiles(w1.t().contiguous().numpy()).reshape(kt, it, TB8)
        t_dn = bfp8_tiles(w2.t().contiguous().numpy()).reshape(it, ht, TB8)

        up_dst = up_ranks[r]
        for b in range(banks):
            p0, cnt = _gu_pairs(e_loc, b, banks, it)
            blk = t_up[:, p0 : p0 + cnt]
            if G > 1:
                flat = np.concatenate([blk[:, c : c + gw].reshape(-1) for c in range(0, cnt, gw)])
            else:
                flat = blk.reshape(-1)
            off = int(up_offs[e_loc, b])
            up_dst[b, off : off + flat.size] = flat

        dn_dst = dn_ranks[r]
        base = e_loc * it * width * TB8
        for b, (c0, _) in enumerate(cols):
            for j0, jc in per_core[b]:
                flat = t_dn[:, c0 + j0 : c0 + j0 + jc].reshape(-1)
                off = base + it * j0 * TB8
                dn_dst[b, off : off + flat.size] = flat

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_pack_one_expert, range(E)))
    raw.clear()

    # Write contiguous binary layout: rank 0..chips-1 of (up_data, dn_data, table)
    tmp_bin = str(bin_path) + ".tmp"
    rank_records: list[dict[str, Any]] = []
    cur = 0
    with open(tmp_bin, "wb") as f:
        for r in range(chips):
            u_bytes = up_ranks[r].nbytes
            d_bytes = dn_ranks[r].nbytes
            t_bytes = tbl_ranks[r].nbytes
            rec = {
                "rank": r,
                "up_off": cur,
                "up_bytes": u_bytes,
                "dn_off": cur + u_bytes,
                "dn_bytes": d_bytes,
                "tbl_off": cur + u_bytes + d_bytes,
                "tbl_bytes": t_bytes,
            }
            f.write(up_ranks[r].tobytes())
            f.write(dn_ranks[r].tobytes())
            f.write(tbl_ranks[r].tobytes())
            cur += u_bytes + d_bytes + t_bytes
            rank_records.append(rec)
    os.replace(tmp_bin, bin_path)

    meta = {
        "version": PACK_VERSION,
        "kind": "relu2",
        "dtype": "bfp8",
        "tb": TB8,
        "sublayer": sub,
        "E_total": E,
        "E": E_loc,
        "H": H,
        "I": I,
        "chips": chips,
        "banks": banks,
        "cpb": cpb,
        "up_shape": [banks, up_size],
        "dn_shape": [banks, dn_size],
        "tbl_shape": [E_loc, 16],
        "dn_cols": [list(x) for x in cols],
        "dn_core": [[list(y) for y in x] for x in per_core],
        "dn_width": width,
        "ranks": rank_records,
        "per_chip_bytes": up_ranks[0].nbytes + dn_ranks[0].nbytes + tbl_ranks[0].nbytes,
    }
    tmp_json = str(json_path) + ".tmp"
    Path(tmp_json).write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_json, json_path)

    dt = time.time() - t0
    print(
        f"[L{sub:02d}] lossless bfp8 EP{chips} packed in {dt:.1f}s (load={t_load:.1f}s) | "
        f"{meta['per_chip_bytes'] / (1024**2):.1f} MiB/chip ({cur / (1024**3):.2f} GiB total)",
        flush=True,
    )
    return {
        "sublayer": sub,
        "per_chip_bytes": meta["per_chip_bytes"],
        "total_bytes": cur,
        "elapsed_s": round(dt, 2),
    }


def _resumed_stats(exp_dir: Path, sub: int, chips: int) -> dict[str, Any] | None:
    """Reconstruct this layer's contribution to the store's DRAM budget."""
    stem = exp_dir / f"layer_{sub:02d}_bfp8_ep4"
    binary, sidecar = stem.with_suffix(".bin"), stem.with_suffix(".json")
    if not binary.is_file() or not sidecar.is_file():
        return None
    meta = json.loads(sidecar.read_text())
    size = binary.stat().st_size
    per_chip = int(meta["per_chip_bytes"])
    if (meta["sublayer"], meta["chips"]) != (sub, chips) or per_chip <= 0 or size != chips * per_chip:
        raise ValueError(f"Inconsistent packed layer {stem.name}. Repack with --no-resume.")
    return {"sublayer": sub, "per_chip_bytes": per_chip, "total_bytes": size, "elapsed_s": 0.0}


def load_nano_ep4_layer(dev, store_dir: str | Path, sub: int, *, chips: int = 4) -> dict[str, Any]:
    """Load one pre-packed lossless `bfloat8_b` EP4 Nano-95B MoE layer onto a Blackhole MeshDevice."""
    import ttnn
    from moe import moe_relu2

    exp_dir = Path(store_dir) / "experts"
    meta = json.loads((exp_dir / f"layer_{sub:02d}_bfp8_ep4.json").read_text())
    assert int(meta["chips"]) == chips, (meta["chips"], chips)
    mm = np.memmap(exp_dir / f"layer_{sub:02d}_bfp8_ep4.bin", dtype=np.uint8, mode="r")

    up_shape = tuple(meta["up_shape"])
    dn_shape = tuple(meta["dn_shape"])
    tbl_shape = tuple(meta["tbl_shape"])
    dn_cols = [tuple(x) for x in meta["dn_cols"]]
    dn_core = [[tuple(y) for y in x] for x in meta["dn_core"]]
    hosts = []
    for rec in meta["ranks"]:
        u0, u1 = int(rec["up_off"]), int(rec["up_off"]) + int(rec["up_bytes"])
        d0, d1 = int(rec["dn_off"]), int(rec["dn_off"]) + int(rec["dn_bytes"])
        t0, t1 = int(rec["tbl_off"]), int(rec["tbl_off"]) + int(rec["tbl_bytes"])
        hosts.append(
            {
                "version": int(meta["version"]),
                "kind": "relu2",
                "E": int(meta["E"]),
                "H": int(meta["H"]),
                "I": int(meta["I"]),
                "banks": int(meta["banks"]),
                "cpb": int(meta["cpb"]),
                "dtype": ttnn.bfloat8_b,
                "tb": int(meta["tb"]),
                "up_data": np.array(mm[u0:u1], copy=True).reshape(up_shape),
                "dn_data": np.array(mm[d0:d1], copy=True).reshape(dn_shape),
                "table": np.frombuffer(bytes(mm[t0:t1]), dtype=np.uint32).reshape(tbl_shape).copy(),
                "dn_cols": dn_cols,
                "dn_core": dn_core,
                "dn_width": int(meta["dn_width"]),
                "kblock": False,
                "dn8": False,
            }
        )
    del mm
    if chips == 1:
        return moe_relu2.pack_relu2_upload(dev, hosts[0])
    return moe_relu2.pack_relu2_upload_mesh(dev, hosts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack NemoChonk-Nano-95B lossless bfloat8_b EP4 store for QuietBox 2.")
    ap.add_argument("--src-dir", type=Path, default=None, help="Local consolidated safetensors directory")
    ap.add_argument("--repo", type=str, default=None, help="Optional HF repo ID to snapshot_download into local cache")
    ap.add_argument("--revision", type=str, default="main", help="HF revision when --repo is used")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output lossless EP4 store directory")
    ap.add_argument("--workers", type=int, default=6, help="CPU packing threads")
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--layers", type=str, default="", help="Optional comma-separated MoE sublayer indices")
    ap.add_argument("--only-dense", action="store_true")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--min-free-gib", type=float, default=10.0, help="Stop before a layer when less disk space is free")
    args = ap.parse_args()

    src_dir = args.src_dir
    if src_dir is None and args.repo is not None:
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(repo_id=args.repo, revision=args.revision))
    assert src_dir is not None, "Provide --src-dir or --repo"
    args.src_dir = src_dir

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        src_f = args.src_dir / fn
        dst_f = args.out_dir / fn
        if src_f.exists() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)

    params = json.loads((args.out_dir / "params.json").read_text())
    wm = json.loads((args.src_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    blocks = parse_blocks(params)
    moe_subs = [b["mixer_idx"] for b in blocks if b["ffn_type"] == "moe"]
    print(f"[nano-pack] parsed {len(blocks)} blocks ({len(moe_subs)} MoE sublayers: {moe_subs[:4]}..{moe_subs[-2:]})", flush=True)

    resume = not args.no_resume
    if not args.skip_dense:
        pack_dense_store(args.src_dir, wm, blocks, args.out_dir, resume=resume)
    if args.only_dense:
        return

    E = int(params["moe"]["num_experts"])
    H = int(params["moe"].get("expert_latent_dim", params["moe"].get("latent_dim")))
    I = int(params["moe"]["expert_hidden_dim"])
    target_subs = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else moe_subs

    exp_dir = args.out_dir / "experts"
    by_layer = {}
    if resume:
        for sub in target_subs:
            entry = _resumed_stats(exp_dir, sub, args.chips)
            if entry is not None:
                by_layer[sub] = entry
    pending = [s for s in target_subs if s not in by_layer]
    print(f"[nano-pack] {len(target_subs) - len(pending)} already packed, {len(pending)} to pack", flush=True)

    t_all = time.time()
    for idx, sub in enumerate(pending):
        free_gib = shutil.disk_usage(args.out_dir).free / (1024**3)
        if free_gib < args.min_free_gib:
            raise OSError(f"{free_gib:.1f} GiB free before layer {sub}, --min-free-gib is {args.min_free_gib:g}")
        res = pack_nano_moe_layer_ep4(
            args.src_dir,
            wm,
            sub,
            args.out_dir,
            E=E,
            H=H,
            I=I,
            chips=args.chips,
            banks=8,
            cpb=3,
            workers=args.workers,
        )
        by_layer[sub] = res
        print(f"  progress {idx + 1}/{len(pending)} | elapsed={time.time() - t_all:.1f}s | free={free_gib:.1f} GiB", flush=True)

    stats = [by_layer[s] for s in target_subs]
    tot_chip = sum(int(r["per_chip_bytes"]) for r in stats)
    meta_out = {
        "source_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "moe_format": "bfloat8_b_ep4_lossless",
        "chips": args.chips,
        "experts_per_chip_gib": round(tot_chip / (1024**3), 4),
        "layers": stats,
    }
    (args.out_dir / "pack_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(f"[NANO PACK ALL DONE] {len(stats)} MoE layers | experts={tot_chip / (1024**3):.4f} GiB/chip | {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
