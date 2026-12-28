#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""0-Chip Streaming Exporter: Qwen/Qwen3.8-Flash-Next-FP8 (185.6 GB) -> Blackhole Strata BFP4_R + PLE (INT4-b32 & INT2-b32).

- Reuses already-downloaded shards in --reuse-dir when present
- Prefetches 1 shard ahead via huggingface_hub (respecting QuietBox 500 Mbit/s cap)
- Immediately quantizes & writes completed experts (512/layer -> experts/layer_XX.bfp4.bin)
  and PLE shards (128 shards -> ple/ple_int4_{codes,scales}.bin + ple_int2_{codes,scales}.bin)
- Saves dense backbone weights per layer (dense/layer_XX.safetensors + dense/global.safetensors)
- Packs the multi-token prediction layer like the others: its experts as experts/layer_48.bfp4.bin,
  its dense weights under their original names in dense/mtp.safetensors
- Deletes each temporary FP8 shard immediately after packing (resumable via state.json)
- With --calib-codes DIR the experts come from strata_calib_qnext.py (codes_sNN.pt, one for every layer,
  the prediction layer included); the layout is the same, and shards with nothing but experts are not read
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.format.tensix_format import bfp4_tiles_bytes, fwht128
from tt_strata.packers import weight_sums as weight_sums_tool
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib
from tt_strata.runners import paths as _paths

REPO = "Qwen/Qwen3.8-Flash-Next-FP8"
REV = "7fb48d708ca6cd8eeed8f4db0433be18af96984f"
PREFIX = "model.language_model."

H, I, E, L = 2560, 640, 512, 48
MTP_LAYER = L  # the prediction layer follows the last decoder layer
KT, IT, PAIRS = H // 32, I // 32, I // 32
GU_EXP_BYTES = KT * (2 * PAIRS) * 576  # 1,843,200
DN_EXP_BYTES = IT * KT * 576           #   921,600
EXP_BYTES = GU_EXP_BYTES + DN_EXP_BYTES  # 2,764,800
LAYER_EXP_BYTES = E * EXP_BYTES          # 1,415,577,600

PLE_SHARD_ROWS = 2_500_012
PLE_NUM_SHARDS = 128
PLE_TOTAL_ROWS = PLE_SHARD_ROWS * PLE_NUM_SHARDS  # 320,001,536 (div by 32!)

RE_EXP = re.compile(r"^(model\.language_model|mtp)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
RE_PLE_SHARD = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
RE_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


def tensor_unit(key: str) -> tuple[str, int]:
    """The part of the store a tensor belongs to: ("exp" | "dense", layer), ("ple", shard) or ("global", 0)."""
    if m := RE_EXP.match(key):
        return "exp", MTP_LAYER + int(m.group(2)) if m.group(1) == "mtp" else int(m.group(2))
    if m := RE_PLE_SHARD.match(key):
        return "ple", int(m.group(1))
    if key.startswith("mtp."):
        return "dense", MTP_LAYER
    if m := RE_LAYER.match(key):
        return "dense", int(m.group(1))
    return "global", 0


def dense_file(layer: int) -> str:
    return "dense/mtp.safetensors" if layer == MTP_LAYER else f"dense/layer_{layer:02d}.safetensors"


def deq_fp8_block128(w_fp8: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
    M, K = w_fp8.shape
    return (w_fp8.float().reshape(M // 128, 128, K // 128, 128) * s_inv.float()[:, None, :, None]).reshape(M, K)


def pack_one_expert_bfp4(wg_f: torch.Tensor, wu_f: torch.Tensor, wd_f: torch.Tensor) -> bytes:
    """FWHT-128 rotate + pack (gate, up, down) into exact Blackhole BFP4_R bytes (2,764,800 B)."""
    wg_r = fwht128(wg_f)
    wu_r = fwht128(wu_f)
    wd_r = fwht128(wd_f)
    tg = bfp4_tiles_bytes(wg_r.T.contiguous())   # [80, 20, 576]
    tu = bfp4_tiles_bytes(wu_r.T.contiguous())   # [80, 20, 576]
    t_gu = torch.stack([tg, tu], dim=2).reshape(KT, 2 * PAIRS, 576).contiguous()
    t_dn = bfp4_tiles_bytes(wd_r.T.contiguous()).contiguous()
    return t_gu.numpy().tobytes() + t_dn.numpy().tobytes()


def pack_ple_chunk_int4_int2(raw_fp8: torch.Tensor, w_scale: float):
    """Pack [M, 160] FP8 PLE chunk -> (i4_codes[M,80] u8, i4_sc[M,5] u16, i2_codes[M,40] u8, i2_sc[M,5] u16)."""
    M = raw_fp8.shape[0]
    x = (raw_fp8.float() * w_scale).reshape(M, 5, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0

    # INT4-b32 symmetric [-7..+7] stored as unsigned nibble q+8 in [1..15] (0 unused / zero)
    s4 = (amax / 7.0).clamp_min(1e-8)
    s4 = torch.where(nz, s4, torch.zeros_like(s4))
    s4_bf16 = s4.squeeze(-1).to(torch.bfloat16)
    s4_eff = s4_bf16.float().unsqueeze(-1).clamp_min(1e-8)
    q4 = torch.where(nz, (torch.round(x / s4_eff).clamp(-7, 7) + 8).to(torch.uint8), torch.full_like(x, 8, dtype=torch.uint8))
    q4p = q4.reshape(M, 80, 2)
    i4_codes = (q4p[..., 0] | (q4p[..., 1] << 4)).contiguous().numpy()
    i4_sc = s4_bf16.view(torch.uint16).contiguous().numpy()

    # INT2-b32 symmetric {-1.5, -0.5, +0.5, +1.5} with 3 ALS iterations
    s2 = (amax / 1.85).clamp_min(1e-8)
    for _ in range(3):
        q2f = torch.floor(x / s2 + 2.0).clamp(0.0, 3.0)
        c2 = q2f - 1.5
        s2 = ((x * c2).sum(dim=-1, keepdim=True) / (c2 * c2).sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
    s2 = torch.where(nz, s2, torch.zeros_like(s2))
    s2_bf16 = s2.squeeze(-1).to(torch.bfloat16)
    s2_eff = s2_bf16.float().unsqueeze(-1).clamp_min(1e-8)
    q2 = torch.where(nz, torch.floor(x / s2_eff + 2.0).clamp(0.0, 3.0).to(torch.uint8), torch.zeros_like(x, dtype=torch.uint8))
    q2p = q2.reshape(M, 40, 4)
    i2_codes = (q2p[..., 0] | (q2p[..., 1] << 2) | (q2p[..., 2] << 4) | (q2p[..., 3] << 6)).contiguous().numpy()
    i2_sc = s2_bf16.view(torch.uint16).contiguous().numpy()

    return i4_codes, i4_sc, i2_codes, i2_sc


CALIB_FORMAT = "strata-calib-bfp4r/1"


def write_calibrated_experts(codes: Path, store: Path, layers: set[int], state: dict) -> None:
    """Write experts/layer_XX.bfp4.bin of every layer from its codes, after checking the sum, the source and the settings."""
    if MTP_LAYER in layers:  # the runner norms the drafter's hidden streams the way its codes were calibrated
        result = codes / "result.json"
        kind = json.loads(result.read_text())["layers"].get("mtp_norm") if result.is_file() else None
        if kind not in ("one", "each"):
            raise ValueError(f"{result}: mtp_norm is {kind!r}, expected 'one' or 'each'")
        if state.get("mtp_norm") not in (None, kind):
            raise ValueError(f"{store} was started with mtp_norm {state['mtp_norm']!r}, the codes have {kind!r}; use another --store")
        state["mtp_norm"] = kind
    files = {lay: codes / f"codes_s{lay:02d}.pt" for lay in sorted(layers)}
    missing = [lay for lay, p in files.items() if not (p.is_file() and Path(f"{p}.sha256").is_file())]
    if missing:
        raise ValueError(f"{codes}: no calibrated codes for layers {missing}")
    for lay, p in files.items():
        want = Path(f"{p}.sha256").read_text().split()[0]
        if state["calib_codes"].get(str(lay)) == want and lay in state["done_layers_exp"]:
            continue
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != want:
            raise ValueError(f"{p}: SHA-256 mismatch")
        c = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        del data
        if (c["format"], c["mixer_sub"], c["source"]) != (CALIB_FORMAT, lay, f"{REPO}@{REV}"):
            raise ValueError(f"{p}: holds {c['format']} of layer {c['mixer_sub']} from {c['source']}")
        if c["experts"].dtype != torch.uint8 or tuple(c["experts"].shape) != (E, EXP_BYTES):
            raise ValueError(f"{p}: codes of shape {tuple(c['experts'].shape)}, expected {(E, EXP_BYTES)}")
        if state["calib"] not in (None, c["calib"]):
            raise ValueError(f"{p}: calibrated with other settings than the layers before it")
        state["calib"] = c["calib"]
        out = store / f"experts/layer_{lay:02d}.bfp4.bin"
        c["experts"].numpy().tofile(f"{out}.part")
        os.replace(f"{out}.part", out)
        state["calib_codes"][str(lay)] = want
        if lay not in state["done_layers_exp"]:
            state["done_layers_exp"].append(lay)
        (store / "pack_state.json").write_text(json.dumps(state, indent=2))
        print(f"  [LAYER EXP DONE] L{lay:02d} (calibrated codes {want[:16]})", flush=True)


def ensure_file_size(path: Path, size: int):
    if not path.exists() or path.stat().st_size != size:
        with open(path, "wb") as f:
            f.truncate(size)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("qwen38_store"))
    ap.add_argument("--reuse-dir", default=_paths.default_cache_dir("qwen38_shards"))
    ap.add_argument("--dl-tmp", default=_paths.default_cache_dir("qwen38_dl_tmp"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all 131 shards")
    ap.add_argument("--calib-codes", type=Path, help="Folder with calibrated expert codes (codes_sNN.pt and .sha256) of every layer")
    add_rtn_arg(ap)
    args = ap.parse_args(argv)
    require_rtn_or_calib(ap, args, calib_arg="calib_codes")

    torch.set_num_threads(1)
    store = Path(args.store)
    reuse = Path(args.reuse_dir)
    dl_tmp = Path(args.dl_tmp)
    (store / "dense").mkdir(parents=True, exist_ok=True)
    (store / "experts").mkdir(parents=True, exist_ok=True)
    (store / "ple").mkdir(parents=True, exist_ok=True)
    dl_tmp.mkdir(parents=True, exist_ok=True)

    # Copy config & index, download tokenizer files
    shutil.copy2(reuse / "config.json", store / "config.json")
    shutil.copy2(reuse / "model.safetensors.index.json", store / "model.safetensors.index.json")
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        dst = store / tok_file
        if not dst.exists():
            try:
                p = hf_hub_download(REPO, tok_file, revision=REV, local_dir=str(store))
                print(f"[INIT] Downloaded {tok_file}", flush=True)
            except Exception as ex:
                print(f"[INIT] Skipped optional {tok_file}: {ex}", flush=True)

    idx_map = json.loads((store / "model.safetensors.index.json").read_text())["weight_map"]
    shard_to_keys = defaultdict(list)
    layer_dense_expected = defaultdict(set)
    global_dense_expected = set()
    exp_layers: set[int] = set()
    for k, sh in idx_map.items():
        if not (k.startswith((PREFIX, "mtp.")) or k == "lm_head.weight"):
            continue
        shard_to_keys[sh].append(k)
        kind, n = tensor_unit(k)
        if kind == "dense":
            layer_dense_expected[n].add(k)
        elif kind == "exp":
            exp_layers.add(n)
        elif kind == "global":
            global_dense_expected.add(k)

    all_shards = sorted(shard_to_keys.keys())
    if args.max_shards > 0:
        all_shards = all_shards[:args.max_shards]

    state_path = store / "pack_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"done_shards": [], "done_ple_shards": [], "done_layers_exp": [], "done_layers_dense": []}
    calibrated = args.calib_codes is not None
    if state["done_layers_exp"] and state.get("calibrated", False) != calibrated:
        ap.error(f"{store} was started {'without' if calibrated else 'with'} calibrated codes; use another --store")
    state["calibrated"] = calibrated
    if calibrated:
        state.setdefault("calib", None)
        state.setdefault("calib_codes", {})
        write_calibrated_experts(args.calib_codes, store, exp_layers, state)
    done_shards = set(state["done_shards"])
    done_ple = set(state["done_ple_shards"])

    # Read PLE weight_scale from already-downloaded model-00005
    with safe_open(str(reuse / "model-00005-of-00131.safetensors"), framework="pt", device="cpu") as f:
        ple_scale = float(f.get_tensor(PREFIX + "layers.1.ple.ple_embedding.ngram_embedding.weight_scale").float().item())
    print(f"[INIT] PLE weight_scale={ple_scale:.8f} | shards={len(all_shards)} (already done={len(done_shards)})", flush=True)

    # Pre-allocate PLE mmap files (sparse until written; ~44.8 GB total)
    p_i4c = store / "ple/ple_int4_codes.bin"
    p_i4s = store / "ple/ple_int4_scales.bin"
    p_i2c = store / "ple/ple_int2_codes.bin"
    p_i2s = store / "ple/ple_int2_scales.bin"
    ensure_file_size(p_i4c, PLE_TOTAL_ROWS * 80)
    ensure_file_size(p_i4s, PLE_TOTAL_ROWS * 10)
    ensure_file_size(p_i2c, PLE_TOTAL_ROWS * 40)
    ensure_file_size(p_i2s, PLE_TOTAL_ROWS * 10)

    mm_i4c = np.memmap(p_i4c, dtype=np.uint8, mode="r+", shape=(PLE_TOTAL_ROWS, 80))
    mm_i4s = np.memmap(p_i4s, dtype=np.uint16, mode="r+", shape=(PLE_TOTAL_ROWS, 5))
    mm_i2c = np.memmap(p_i2c, dtype=np.uint8, mode="r+", shape=(PLE_TOTAL_ROWS, 40))
    mm_i2s = np.memmap(p_i2s, dtype=np.uint16, mode="r+", shape=(PLE_TOTAL_ROWS, 5))

    # Expert mmap handles opened lazily per layer
    exp_mmaps: dict[int, np.memmap] = {}
    exp_counts: dict[int, int] = defaultdict(int)
    pending_exp: dict[tuple[int, int], dict[str, torch.Tensor]] = defaultdict(dict)
    pending_dense_layer: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    pending_global: dict[str, torch.Tensor] = {}

    # Load any already-saved global/layer dense tensors if resuming
    if (store / "dense/global.safetensors").exists():
        with safe_open(str(store / "dense/global.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                pending_global[k] = f.get_tensor(k)

    def get_exp_mm(lay: int) -> np.memmap:
        if lay not in exp_mmaps:
            ep = store / f"experts/layer_{lay:02d}.bfp4.bin"
            ensure_file_size(ep, LAYER_EXP_BYTES)
            exp_mmaps[lay] = np.memmap(ep, dtype=np.uint8, mode="r+", shape=(E, EXP_BYTES))
        return exp_mmaps[lay]

    # Tensors of unfinished layers were only in memory, so a restart reads their shards again.
    complete = {"exp": set(state["done_layers_exp"]), "dense": set(state["done_layers_dense"]), "ple": done_ple}

    def stored(key: str) -> bool:
        kind, n = tensor_unit(key)
        return key in pending_global if kind == "global" else n in complete[kind]

    done_shards = {sh for sh in (all_shards if calibrated else done_shards) if all(map(stored, shard_to_keys[sh]))}
    # Order: shards with reuse first or strictly sequential 00001..00131 (sequential keeps pending RAM tiny!)
    todo_shards = [sh for sh in all_shards if sh not in done_shards]
    print(f"[START] Processing {len(todo_shards)} shards with {args.workers} CPU workers (2-shard prefetch)...", flush=True)

    # Prefetch queue (max 1 shard downloaded ahead -> peak dl_tmp <= 2.8 GB!)
    q_dl: queue.Queue = queue.Queue(maxsize=2)
    stop_ev = threading.Event()
    dl_err = []

    def downloader():
        for sh in todo_shards:
            if stop_ev.is_set():
                break
            local_reuse = reuse / sh
            if local_reuse.exists():
                q_dl.put((sh, local_reuse, False))
                continue
            for attempt in range(4):
                try:
                    t_d0 = time.time()
                    p_str = hf_hub_download(REPO, sh, revision=REV, local_dir=str(dl_tmp))
                    dt = time.time() - t_d0
                    sz_mb = Path(p_str).stat().st_size / 1e6
                    print(f"  [DL] {sh} ({sz_mb:.0f} MB in {dt:.1f}s = {sz_mb*8/max(dt,0.1):.0f} Mbps)", flush=True)
                    q_dl.put((sh, Path(p_str), True))
                    break
                except Exception as ex:
                    print(f"  [DL RETRY {attempt+1}] {sh}: {ex}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                dl_err.append(f"Failed to download {sh}")
                stop_ev.set()
                break
        q_dl.put(None)

    t_dl = threading.Thread(target=downloader, daemon=True)
    t_dl.start()

    pool = ThreadPoolExecutor(max_workers=args.workers)
    t_start = time.time()
    n_done_run = 0
    total_exp_packed = 0
    total_ple_packed = len(done_ple)

    try:
        while True:
            item = q_dl.get()
            if item is None:
                break
            sh, sh_path, should_delete = item
            t_p0 = time.time()
            ready_experts = []
            ple_jobs = []

            with safe_open(str(sh_path), framework="pt", device="cpu") as f:
                for k in shard_to_keys[sh]:
                    unit, lay = tensor_unit(k)
                    if unit in ("exp", "dense") and lay in complete[unit]:
                        continue
                    if unit == "exp":
                        eid, proj, kind = int((m_e := RE_EXP.match(k)).group(3)), m_e.group(4), m_e.group(5)
                        slot = pending_exp[(lay, eid)]
                        slot[f"{proj}.{kind}"] = f.get_tensor(k)
                        if len(slot) == 6:
                            ready_experts.append((lay, eid, pending_exp.pop((lay, eid))))
                        continue
                    if unit == "ple":
                        if lay not in done_ple:
                            ple_jobs.append((lay, f.get_tensor(k)))
                        continue
                    # Dense tensor (layer or global)
                    t = f.get_tensor(k)
                    if unit == "dense":
                        pending_dense_layer[lay][k] = t
                    else:
                        pending_global[k] = t

            # Pack ready experts in parallel
            if ready_experts:
                def _do_exp(job):
                    lay, eid, d = job
                    wg = deq_fp8_block128(d["gate_proj.weight"], d["gate_proj.weight_scale_inv"])
                    wu = deq_fp8_block128(d["up_proj.weight"], d["up_proj.weight_scale_inv"])
                    wd = deq_fp8_block128(d["down_proj.weight"], d["down_proj.weight_scale_inv"])
                    return lay, eid, pack_one_expert_bfp4(wg, wu, wd)

                for lay, eid, blob in pool.map(_do_exp, ready_experts):
                    mm = get_exp_mm(lay)
                    mm[eid, :] = np.frombuffer(blob, dtype=np.uint8)
                    exp_counts[lay] += 1
                    total_exp_packed += 1
                    if exp_counts[lay] == E:
                        mm.flush()
                        del exp_mmaps[lay]
                        if lay not in state["done_layers_exp"]:
                            state["done_layers_exp"].append(lay)
                        print(f"  [LAYER EXP DONE] L{lay:02d} (512/512 experts, 1.416 GB BFP4_R)", flush=True)

            # Pack PLE shards in parallel chunks (250k rows per chunk -> 10 chunks per PLE shard!)
            for sn, raw_fp8 in ple_jobs:
                row0 = sn * PLE_SHARD_ROWS
                chunk = 250_000
                ranges = [(r0, min(PLE_SHARD_ROWS, r0 + chunk)) for r0 in range(0, PLE_SHARD_ROWS, chunk)]
                def _do_ple(rr):
                    a, b = rr
                    return a, b, pack_ple_chunk_int4_int2(raw_fp8[a:b], ple_scale)
                for a, b, (i4c, i4s, i2c, i2s) in pool.map(_do_ple, ranges):
                    mm_i4c[row0 + a : row0 + b] = i4c
                    mm_i4s[row0 + a : row0 + b] = i4s
                    mm_i2c[row0 + a : row0 + b] = i2c
                    mm_i2s[row0 + a : row0 + b] = i2s
                done_ple.add(sn)
                total_ple_packed += 1
                del raw_fp8

            # Flush any completed dense layers immediately to disk!
            for lay in list(pending_dense_layer.keys()):
                if len(pending_dense_layer[lay]) == len(layer_dense_expected[lay]):
                    save_file(pending_dense_layer.pop(lay), str(store / dense_file(lay)))
                    if lay not in state["done_layers_dense"]:
                        state["done_layers_dense"].append(lay)

            # Delete temporary downloaded shard immediately (keep reuse_dir intact)
            if should_delete and sh_path.exists():
                sh_path.unlink()
                pass

            done_shards.add(sh)
            n_done_run += 1
            state["done_shards"] = sorted(done_shards)
            state["done_ple_shards"] = sorted(done_ple)
            state_path.write_text(json.dumps(state, indent=2))

            dt_p = time.time() - t_p0
            el = time.time() - t_start
            eta_m = (el / n_done_run) * (len(todo_shards) - n_done_run) / 60.0
            print(
                f"[{len(done_shards):3d}/{len(all_shards)}] {sh} packed in {dt_p:.1f}s "
                f"(exp_ready={len(ready_experts)}, ple={len(ple_jobs)}, pending_exp={len(pending_exp)}) | "
                f"total_exp={total_exp_packed}, total_ple={total_ple_packed}/128 | elapsed={el/60:.1f}m ETA={eta_m:.1f}m",
                flush=True,
            )
    finally:
        stop_ev.set()
        pool.shutdown(wait=True)
        for mm in exp_mmaps.values():
            mm.flush()
        mm_i4c.flush(); mm_i4s.flush(); mm_i2c.flush(); mm_i2s.flush()
        if pending_global:
            save_file(pending_global, str(store / "dense/global.safetensors"))
        for lay, d in pending_dense_layer.items():
            save_file(d, str(store / dense_file(lay)))

    if dl_err:
        raise RuntimeError(f"Download errors: {dl_err}")
    if args.max_shards == 0:
        missing = {
            "experts": sorted(exp_layers - set(state["done_layers_exp"])),
            "dense": sorted(set(layer_dense_expected) - set(state["done_layers_dense"])),
            "n-gram shards": sorted(set(range(PLE_NUM_SHARDS)) - done_ple),
            "global": sorted(global_dense_expected - set(pending_global)),
        }
        if any(missing.values()):
            raise RuntimeError(f"incomplete store: {({k: v for k, v in missing.items() if v})}")
        weight_sums_tool.write(store)
    print(f"\nPACK_QWEN38_FULL_COMPLETE! shards={len(done_shards)}/{len(all_shards)}, exp_layers={len(state["done_layers_exp"])}/{len(exp_layers)}, ple={len(done_ple)}/{PLE_NUM_SHARDS}", flush=True)


if __name__ == "__main__":
    main()
