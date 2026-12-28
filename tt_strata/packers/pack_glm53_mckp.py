#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Streaming FP8 -> Blackhole Native MCKP_2.55 (S3_K + S2_K) Packer for glm5_next MoE models (GLM-5.3-Flash, Hydra-1-Flash).

Geometry: 45L (3 dense L0..2 + 42 MoE L3..44), H=4096, I=2048, E=288, k=8, 34x KDA + 11x NoPE MLA + Sinkhorn mHC.
DRAM budget on QuietBox (4 x 31.8 GiB Blackhole p300c, TP2xPP2 [22, 23]):
  - --s3-frac 0.30 (MCKP_2.55, 2.626 bpw): 93.1 GiB experts + ~8.1 GiB backbone = ~25.8 GiB/chip (6.0 GiB free!)
  - --s3-frac 0.50 (MCKP_2.85, 2.850 bpw): 101.0 GiB experts + ~8.1 GiB backbone = ~27.8 GiB/chip (4.0 GiB free!)

Streams 62 FP8 shards from HuggingFace (or reads an existing --local-dir without deleting shards), deletes each temp
shard immediately after packing (keeping NVMe well under 120 GiB!), preserves full resume via pack_state.json, and
stores pre-quantized FWHT-128 (S3_K / S2_K codes + G=64 BF16 scales) per layer for <2s/layer Blackhole loading.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
import urllib.request

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.kernels import weight_sums
from tt_strata.packers import weight_sums as weight_sums_tool
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib
from tt_strata.runners import paths as _paths


def _sf():
    _paths.ensure_kernels_on_path()
    from tt_strata.format import tensix_format as sf

    return sf

REPO = "zai-org/GLM-5.3-Flash"
REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"  # of REPO
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
PREFIX = "model.language_model."


def resolve_base_url(repo: str = REPO, revision: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}"
H = 4096
I_MOE = 2048
E_MOE = 288
FIRST_MOE_LAYER = 3
N_LAYERS = 45

RE_EXP = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
RE_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


def deq_fp8_block128(w_fp8: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
    M, K = w_fp8.shape
    bm, bk = s_inv.shape
    s_exp = s_inv.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:M, :K]
    return w_fp8.float() * s_exp


def layer_s3_quota(layer_id: int, global_s3_frac: float) -> int:
    """Layer-sensitivity MCKP quota: prioritize early (L3..7) & late (L40..44) layers for S3_K!"""
    # Compute smooth weights across 42 MoE layers (L3..44) normalized to global_s3_frac
    ws = []
    for l in range(FIRST_MOE_LAYER, N_LAYERS):
        if l <= 7 or l >= 40:
            ws.append(1.6)
        elif l <= 12 or l >= 35:
            ws.append(1.15)
        else:
            ws.append(0.75)
    mean_w = sum(ws) / len(ws)
    frac = min(1.0, max(0.0, global_s3_frac * (ws[layer_id - FIRST_MOE_LAYER] / mean_w)))
    # Keep multiple of 4 so EP4 (e % 4) and EP2 (e % 2) stay identically balanced per chip.
    q = int(round(frac * E_MOE / 4.0)) * 4
    return min(E_MOE, max(0, q))


def select_ep4_s3_experts(norms: dict[int, float], quota: int) -> set[int]:
    """Pick top Frobenius-norm experts balanced identically across all 4 EP4 ranks (e % 4)."""
    per_rank = quota // 4
    s3_set: set[int] = set()
    for r in range(4):
        ranked = sorted((e for e in norms if e % 4 == r), key=lambda e: norms[e], reverse=True)
        s3_set.update(ranked[:per_rank])
    return s3_set


def pack_expert_codes_bytes(w_gu: torch.Tensor, w_dn: torch.Tensor, codec: int) -> tuple[bytes, bytes, bytes, bytes]:
    """FWHT-128 rotate + quantize (gu [4096,4096], dn [4096,2048]) to compact Strata S2_K or S3_K bytes.

    Returns (q_gu_packed_bytes, sc_gu_u16_bytes, q_dn_packed_bytes, sc_dn_u16_bytes) in bit-packed
    byte representation ready for fast zero-FWHT Blackhole DRAM packing!
    """
    sf = _sf()
    assert codec in (sf.CODEC_S2K, sf.CODEC_S3K)
    w_gu_r = sf.fwht128(w_gu.float())
    w_dn_r = sf.fwht128(w_dn.float())
    q_gu, sc_gu = sf.quantize_to_strata_codes(w_gu_r, codec)  # q: uint8 [2I, H], sc: bf16 [2I, H//64]
    q_dn, sc_dn = sf.quantize_to_strata_codes(w_dn_r, codec)  # q: uint8 [H, I],  sc: bf16 [H, I//64]
    return codes_to_bytes(q_gu, sc_gu, q_dn, sc_dn, codec)


def codes_to_bytes(
    q_gu: torch.Tensor, sc_gu: torch.Tensor, q_dn: torch.Tensor, sc_dn: torch.Tensor, codec: int
) -> tuple[bytes, bytes, bytes, bytes]:
    """Codes and scales of one expert -> the four byte strings of a `.mckp.bin` record."""
    sf = _sf()

    def _bitpack(q_u8: torch.Tensor, c: int) -> bytes:
        arr = q_u8.to(torch.uint8).numpy().reshape(-1)
        if c == sf.CODEC_S2K:
            # 4 x 2-bit codes per byte
            a4 = arr.reshape(-1, 4)
            packed = (a4[:, 0] | (a4[:, 1] << 2) | (a4[:, 2] << 4) | (a4[:, 3] << 6)).astype(np.uint8)
            return packed.tobytes()
        # S3_K: 2-bit low plane (4 per byte) + 1-bit high plane (8 per byte)
        lo = (arr & 3).reshape(-1, 4)
        lo_p = (lo[:, 0] | (lo[:, 1] << 2) | (lo[:, 2] << 4) | (lo[:, 3] << 6)).astype(np.uint8)
        hi = ((arr >> 2) & 1).reshape(-1, 8)
        hi_p = np.zeros(hi.shape[0], dtype=np.uint8)
        for b in range(8):
            hi_p |= (hi[:, b] << b).astype(np.uint8)
        return lo_p.tobytes() + hi_p.tobytes()

    sc_gu_b = sc_gu.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    sc_dn_b = sc_dn.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    return _bitpack(q_gu, codec), sc_gu_b, _bitpack(q_dn, codec), sc_dn_b


def unpack_expert_codes_bytes(
    q_gu_b: bytes, sc_gu_b: bytes, q_dn_b: bytes, sc_dn_b: bytes, codec: int, H_dim: int = H, I_dim: int = I_MOE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of pack_expert_codes_bytes -> (q_gu [2I,H] u8, sc_gu [2I,H//64] bf16, q_dn [H,I] u8, sc_dn [H,I//64] bf16)."""
    sf = _sf()
    def _unbitpack(raw: bytes, n_elems: int, c: int) -> torch.Tensor:
        if c == sf.CODEC_S2K:
            p = np.frombuffer(raw, dtype=np.uint8)
            out = np.empty((p.size, 4), dtype=np.uint8)
            for j in range(4):
                out[:, j] = (p >> (2 * j)) & 3
            return torch.from_numpy(out.reshape(n_elems).copy())
        n_lo = n_elems // 4
        lo = np.frombuffer(raw[:n_lo], dtype=np.uint8)
        hi = np.frombuffer(raw[n_lo:], dtype=np.uint8)
        out = np.empty(n_elems, dtype=np.uint8)
        for j in range(4):
            out[j::4] = (lo >> (2 * j)) & 3
        for b in range(8):
            out[b::8] |= (((hi >> b) & 1) << 2).astype(np.uint8)
        return torch.from_numpy(out.copy())

    q_gu = _unbitpack(q_gu_b, 2 * I_dim * H_dim, codec).reshape(2 * I_dim, H_dim)
    q_dn = _unbitpack(q_dn_b, H_dim * I_dim, codec).reshape(H_dim, I_dim)
    sc_gu = torch.from_numpy(np.frombuffer(sc_gu_b, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(2 * I_dim, H_dim // 64)
    sc_dn = torch.from_numpy(np.frombuffer(sc_dn_b, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(H_dim, I_dim // 64)
    return q_gu, sc_gu, q_dn, sc_dn


def save_layer_mckp_pack(out_dir: Path, layer_id: int, experts_raw: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], global_s3_frac: float, pool: ThreadPoolExecutor):
    """Assign S3_K vs S2_K across 288 experts by Frobenius norm salience & write layer_XX.mckp.bin + .json."""
    quota = layer_s3_quota(layer_id, global_s3_frac)
    norms = {e: float(experts_raw[e][2].float().norm()) for e in range(E_MOE)}
    s3_set = select_ep4_s3_experts(norms, quota)
    sf = _sf()
    codecs = [sf.CODEC_S3K if e in s3_set else sf.CODEC_S2K for e in range(E_MOE)]

    def _one(e: int):
        wg, wu, wd = experts_raw[e]
        w_gu = torch.cat([wg, wu], dim=0).contiguous()
        return e, codecs[e], pack_expert_codes_bytes(w_gu, wd, codecs[e])

    cur = _write_layer(out_dir, layer_id, pool.map(_one, range(E_MOE)), len(s3_set))
    return len(s3_set), cur


def check_state_repo(state: dict, repo: str, store: Path) -> None:
    """GLM-5.3-Flash and hydra-1-flash share one geometry, so only the recorded repo tells their stores apart."""
    if state.get("repo") not in (None, repo):
        raise ValueError(f"{store} was packed from {state['repo']}, not {repo}; use another --out-store or pass --repo")


def check_calib_store(layer_id: int, calib: dict) -> set[int]:
    """Experts in S3_K; raises unless the store fits this geometry and holds every expert in one codec."""
    sf = _sf()
    shapes = tuple(calib["w1"]["shape"]), tuple(calib["w2"]["shape"])
    if shapes != ((2 * I_MOE, H), (H, I_MOE)):
        raise ValueError(f"layer {layer_id}: store shapes {shapes} do not fit H={H}, I={I_MOE}")
    s2, s3 = ({p: set(calib[p][c]["experts"].tolist()) for p in ("w1", "w2")} for c in (sf.CODEC_S2K, sf.CODEC_S3K))
    if s2["w1"] != s2["w2"] or s3["w1"] != s3["w2"] or s2["w1"] & s3["w1"] or s2["w1"] | s3["w1"] != set(range(E_MOE)):
        raise ValueError(f"layer {layer_id}: the store must hold every expert in exactly one codec, the same for w1 and w2")
    return s3["w1"]


def save_layer_calib_pack(out_dir: Path, layer_id: int, calib: dict, pool: ThreadPoolExecutor):
    """Write layer_XX.mckp.bin + .json from a calibrated code store; each expert keeps the codec it was calibrated in."""
    from tt_strata.format.strata_calib import calib_expert_codes

    sf = _sf()
    s3 = check_calib_store(layer_id, calib)

    def _one(e: int):
        codec = sf.CODEC_S3K if e in s3 else sf.CODEC_S2K
        return e, codec, codes_to_bytes(*calib_expert_codes(calib, "w1", codec, e), *calib_expert_codes(calib, "w2", codec, e), codec)

    return len(s3), _write_layer(out_dir, layer_id, pool.map(_one, range(E_MOE)), len(s3), calibrated=True, source=calib.get("source"))


def _write_layer(out_dir: Path, layer_id: int, packed, s3_count: int, **extra) -> int:
    records = []
    digest = hashlib.sha256()
    bin_path = out_dir / f"layer_{layer_id:02d}.mckp.bin"
    meta_path = out_dir / f"layer_{layer_id:02d}.mckp.json"
    cur = 0
    # The runner prefers the prepacked image over these files and the prepacker skips a layer that has one: drop it.
    prefix = out_dir / f"layer_{layer_id:02d}.mckp"
    for old in out_dir.glob(f"{prefix.name}.bh_ep*"):
        old.unlink()
        weight_sums.forget(old)
    for suffix in ("json", "bin"):
        Path(f"{prefix}.bh_tp4i.{suffix}").unlink(missing_ok=True)
    weight_sums.forget(f"{prefix}.bh_tp4i.bin")
    meta_path.unlink(missing_ok=True)
    tmp = bin_path.with_suffix(".bin.part")
    with open(tmp, "wb") as fb:
        for e, c_id, (qgu, sgu, qdn, sdn) in packed:
            rec = {"e": e, "codec": c_id, "off": cur, "lens": [len(qgu), len(sgu), len(qdn), len(sdn)]}
            for data in (qgu, sgu, qdn, sdn):
                fb.write(data)
                digest.update(data)
            cur += sum(rec["lens"])
            records.append(rec)
    os.replace(tmp, bin_path)
    meta_path.write_text(json.dumps({"layer": layer_id, "H": H, "I": I_MOE, "E": E_MOE, "s3_count": s3_count,
                                     "bytes": cur, "records": records, "codes_sha256": digest.hexdigest(), **extra}))
    return cur


def download_file(url: str, dst: Path, retries: int = 5):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    headers = {"User-Agent": "python-urllib/3"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    f.write(buf)
            tmp.replace(dst)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(2**attempt, 16))


def _wait_for_local_file(path: Path, poll_s: float = 2.0, timeout_s: float = 14400.0) -> Path:
    t0 = time.time()
    while True:
        if path.is_file() and path.stat().st_size > 0:
            return path
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for local shard: {path}")
        time.sleep(poll_s)


def _store_has_calib_codes(out_store: Path) -> bool:
    """True when out_store already holds calibrated experts, so an upstream pass only extracts dense layers."""
    state_path = out_store / "pack_state.json"
    if not state_path.is_file():
        return False
    try:
        return bool(json.loads(state_path.read_text()).get("calib_codes"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO, help="Hugging Face repo ID (e.g. zai-org/GLM-5.3-Flash or perplexity-ai/hydra-1-flash)")
    ap.add_argument("--revision", default="", help=f"Hugging Face revision; default {REVISION[:12]} for {REPO}, main for another --repo")
    ap.add_argument("--local-dir", default="", help="Optional local directory with downloaded FP8 shards (read in place, never deleted)")
    ap.add_argument("--wait-local", action="store_true", help="Wait for each shard to appear in --local-dir during concurrent downloads")
    ap.add_argument("--out-store", default=_paths.default_store_dir("glm53_store"))
    ap.add_argument("--dl-tmp", default=_paths.default_cache_dir("glm53_dl_tmp"))
    ap.add_argument("--s3-frac", type=float, default=0.30, help="Global S3_K fraction (0.30=MCKP_2.55 -> 27.8 GiB/chip; 0.62=MCKP_2.87 -> 30.7 GiB/chip)")
    ap.add_argument("--experts-only", action="store_true", help="Skip dense layer extraction when dense/ is already packed")
    ap.add_argument("--calib-codes", type=Path, help="Write the expert files from calibrated stores (codes_sNN.pt); reads no upstream shard")
    add_rtn_arg(ap)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    dense_into_calib = (
        not args.rtn
        and args.calib_codes is None
        and _store_has_calib_codes(Path(args.out_store))
    )
    require_rtn_or_calib(ap, args, skip=args.dry_run or dense_into_calib, calib_arg="calib_codes")

    args.revision = args.revision or (REVISION if args.repo == REPO else "main")
    base_url = resolve_base_url(args.repo, args.revision)
    local_dir = Path(args.local_dir) if args.local_dir else None

    if args.dry_run:
        tot_s3 = sum(layer_s3_quota(l, args.s3_frac) for l in range(FIRST_MOE_LAYER, N_LAYERS))
        tot_e = (N_LAYERS - FIRST_MOE_LAYER) * E_MOE
        # Bytes per expert in Blackhole Fix A format: S2_K = 7.08 MB, S3_K = 10.22 MB
        s2_b = int(2.25 / 8 * (3 * H * I_MOE))
        s3_b = int(3.25 / 8 * (3 * H * I_MOE))
        exp_gib = (tot_s3 * s3_b + (tot_e - tot_s3) * s2_b) / (1024**3)
        print(json.dumps({
            "model": args.repo, "revision": args.revision, "base_url": base_url,
            "s3_frac_target": args.s3_frac, "s3_frac_actual": round(tot_s3 / tot_e, 4),
            "s3_experts": tot_s3, "s2_experts": tot_e - tot_s3, "experts_gib": round(exp_gib, 2),
            "per_chip_4xBH_gib_est": round(exp_gib / 4.0 + 2.5, 2), "free_per_chip_gib_est": round(31.8 - (exp_gib / 4.0 + 2.5), 2),
        }, indent=2))
        return

    if args.calib_codes is not None:
        from tt_strata.format.strata_calib import load_calib_store

        exp_dir = Path(args.out_store) / "experts"
        for lay in range(FIRST_MOE_LAYER, N_LAYERS):  # check every store before the first write
            calib = load_calib_store(args.calib_codes, lay, repo=args.repo, mmap=True)
            if calib is None:
                raise FileNotFoundError(f"{args.calib_codes} has no store for layer {lay}")
            if not calib.get("source"):  # GLM-5.3-Flash and hydra-1-flash share one geometry
                raise ValueError(f"{args.calib_codes}: the store for layer {lay} does not name its source model")
            check_calib_store(lay, calib)
        state_path = Path(args.out_store) / "pack_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"done_shards": [], "done_layers_exp": []}
        check_state_repo(state, args.repo, Path(args.out_store))
        exp_dir.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({**state, "repo": args.repo, "calib_codes": str(args.calib_codes), "calibrated": True}, indent=2))
        # Remove every old layer first, so that an interrupted run cannot be loaded as a mix of RTN and calibrated layers.
        for old in exp_dir.glob("layer_*.mckp.*"):
            old.unlink()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for lay in range(FIRST_MOE_LAYER, N_LAYERS):
                calib = load_calib_store(args.calib_codes, lay, repo=args.repo)
                s3_cnt, n_bytes = save_layer_calib_pack(exp_dir, lay, calib, pool)
                print(f"  [CALIB] L{lay:02d}: {s3_cnt} S3_K + {E_MOE - s3_cnt} S2_K = {n_bytes / 1e9:.2f} GB", flush=True)
        return

    store = Path(args.out_store)
    dl_tmp = Path(args.dl_tmp)
    state_path = store / "pack_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done_shards": [], "done_layers_exp": []}
    check_state_repo(state, args.repo, store)
    if state.get("done_shards") and state.get("revision") != args.revision:
        raise ValueError(f"{store} has shards from revision {state.get('revision')!r}. Use a new --out-store for {args.revision}.")
    (store / "dense").mkdir(parents=True, exist_ok=True)
    (store / "experts").mkdir(parents=True, exist_ok=True)
    if local_dir is None:
        dl_tmp.mkdir(parents=True, exist_ok=True)

    for fn in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        p = store / fn
        if not p.exists():
            if local_dir is not None and (local_dir / fn).is_file():
                shutil.copy2(local_dir / fn, p)
            else:
                download_file(f"{base_url}/{fn}", p)
    for fn in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        p = store / fn
        if not p.exists():
            if local_dir is not None and (local_dir / fn).is_file():
                shutil.copy2(local_dir / fn, p)
            else:
                try:
                    download_file(f"{base_url}/{fn}", p, retries=2)
                except Exception:
                    pass
    idx = json.loads((store / "model.safetensors.index.json").read_text())["weight_map"]

    dense_only = bool(state.get("calib_codes"))
    if dense_only:
        if args.experts_only:
            raise ValueError(f"{store} holds calibrated experts; pack RTN codes into another --out-store")
        print(f"[GLM53] {store} holds calibrated experts: extracting the dense layers only", flush=True)
    state["repo"] = args.repo
    state["revision"] = args.revision
    state["s3_frac"] = args.s3_frac
    if not dense_only:
        state["calibrated"] = False
    done_shards = set(state["done_shards"])

    # Group text keys by shard & count expected dense keys per layer (skip MTP layer >= N_LAYERS)
    def _keep_key(k: str) -> bool:
        if k == "lm_head.weight":
            return True
        if not k.startswith(PREFIX):
            return False
        m = RE_LAYER.match(k)
        if m and int(m.group(1)) >= N_LAYERS:
            return False
        return True

    all_shards = sorted({sh for k, sh in idx.items() if _keep_key(k)})
    layer_dense_exp = defaultdict(set)
    for k in idx:
        if not _keep_key(k):
            continue
        if RE_EXP.match(k) or k.endswith(".weight_scale_inv"):
            continue
        m = RE_LAYER.match(k)
        if m:
            layer_dense_exp[int(m.group(1))].add(k)

    todo_shards = [s for s in all_shards if s not in done_shards]
    print(f"[GLM53] {len(done_shards)}/{len(all_shards)} shards done, {len(todo_shards)} remaining | s3_frac={args.s3_frac}", flush=True)

    # Background 1-shard prefetch thread
    q: queue.Queue = queue.Queue(maxsize=1)
    dl_err = []

    def _prefetch():
        for sh in todo_shards:
            try:
                if local_dir is not None:
                    src = local_dir / sh
                    if args.wait_local:
                        _wait_for_local_file(src)
                    if not src.is_file():
                        raise FileNotFoundError(f"Missing local shard: {src}")
                    q.put((sh, src, False))
                else:
                    dst = dl_tmp / sh
                    t0 = time.time()
                    download_file(f"{base_url}/{sh}", dst)
                    mbps = (dst.stat().st_size * 8 / 1e6) / max(time.time() - t0, 1e-6)
                    print(f"  [DL] {sh} ({dst.stat().st_size/1e6:.0f} MB @ {mbps:.0f} Mbps)", flush=True)
                    q.put((sh, dst, True))
            except Exception as e:
                dl_err.append((sh, repr(e)))
                q.put(None)
                return
        q.put(None)

    threading.Thread(target=_prefetch, daemon=True).start()

    pending_dense: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    pending_global: dict[str, torch.Tensor] = {}
    pending_fp8_scales: dict[str, torch.Tensor] = {}
    pending_fp8_weights: dict[str, torch.Tensor] = {}
    pending_exp: dict[int, dict[int, dict[str, torch.Tensor]]] = defaultdict(lambda: defaultdict(dict))

    pool = ThreadPoolExecutor(max_workers=args.workers)
    t_start = time.time()
    n_done_run = 0
    try:
        while True:
            item = q.get()
            if item is None:
                break
            sh, sh_path, unlink_after = item
            with safe_open(str(sh_path), framework="pt", device="cpu") as f:
                keys = list(f.keys())
                for k in keys:
                    if not _keep_key(k):
                        continue
                    t = f.get_tensor(k)
                    me = RE_EXP.match(k)
                    if me and dense_only:
                        continue
                    if me:
                        lay, eid, proj, kind = int(me.group(1)), int(me.group(2)), me.group(3), me.group(4)
                        pending_exp[lay][eid][f"{proj}.{kind}"] = t
                        continue
                    if args.experts_only:
                        continue
                    # Non-expert dense/global FP8 or BF16/F32
                    if k.endswith(".weight_scale_inv"):
                        base_k = k[: -len("_scale_inv")]
                        if base_k in pending_fp8_weights:
                            deq = deq_fp8_block128(pending_fp8_weights.pop(base_k), t).to(torch.bfloat16)
                            ml = RE_LAYER.match(base_k)
                            (pending_dense[int(ml.group(1))] if ml else pending_global)[base_k] = deq
                        else:
                            pending_fp8_scales[base_k] = t
                    elif t.dtype == torch.float8_e4m3fn:
                        if k in pending_fp8_scales:
                            deq = deq_fp8_block128(t, pending_fp8_scales.pop(k)).to(torch.bfloat16)
                            ml = RE_LAYER.match(k)
                            (pending_dense[int(ml.group(1))] if ml else pending_global)[k] = deq
                        else:
                            pending_fp8_weights[k] = t
                    else:
                        ml = RE_LAYER.match(k)
                        (pending_dense[int(ml.group(1))] if ml else pending_global)[k] = t

            # Flush any complete MoE layer (all 288 experts x 6 tensors)
            for lay in list(pending_exp.keys()):
                ed = pending_exp[lay]
                if len(ed) == E_MOE and all(len(v) == 6 for v in ed.values()):
                    exps_f32 = {
                        e: (
                            deq_fp8_block128(ed[e]["gate_proj.weight"], ed[e]["gate_proj.weight_scale_inv"]),
                            deq_fp8_block128(ed[e]["up_proj.weight"], ed[e]["up_proj.weight_scale_inv"]),
                            deq_fp8_block128(ed[e]["down_proj.weight"], ed[e]["down_proj.weight_scale_inv"]),
                        )
                        for e in range(E_MOE)
                    }
                    del pending_exp[lay]
                    s3_cnt, n_bytes = save_layer_mckp_pack(store / "experts", lay, exps_f32, args.s3_frac, pool)
                    del exps_f32
                    if lay not in state["done_layers_exp"]:
                        state["done_layers_exp"].append(lay)
                    print(f"  [GLM53 LAYER EXP DONE] L{lay:02d} (288/288: {s3_cnt} S3_K + {E_MOE-s3_cnt} S2_K = {n_bytes/1e9:.2f} GB)", flush=True)

            # Flush any complete dense layer
            for lay in list(pending_dense.keys()):
                if len(pending_dense[lay]) == len(layer_dense_exp[lay]):
                    save_file(pending_dense.pop(lay), str(store / f"dense/layer_{lay:02d}.safetensors"))

            if unlink_after:
                sh_path.unlink(missing_ok=True)
            done_shards.add(sh)
            n_done_run += 1
            state["done_shards"] = sorted(done_shards)
            state_path.write_text(json.dumps(state, indent=2))
            el = time.time() - t_start
            eta_m = (el / n_done_run) * (len(todo_shards) - n_done_run) / 60.0
            print(f"[GLM53 {len(done_shards):2d}/{len(all_shards)}] {sh} done | exp_layers={len(state['done_layers_exp'])}/42 | elapsed={el/60:.1f}m ETA={eta_m:.1f}m", flush=True)
    finally:
        pool.shutdown(wait=True)
        if pending_global:
            gp = store / "dense/global.safetensors"
            if gp.exists():
                with safe_open(str(gp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        pending_global.setdefault(k, f.get_tensor(k))
            save_file(pending_global, str(gp))
        for lay, d in pending_dense.items():
            lp = store / f"dense/layer_{lay:02d}.safetensors"
            if lp.exists():
                with safe_open(str(lp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        d.setdefault(k, f.get_tensor(k))
            save_file(d, str(lp))

    if dl_err:
        raise RuntimeError(f"Download errors: {dl_err}")
    missing = set(range(FIRST_MOE_LAYER, N_LAYERS)) - set(state["done_layers_exp"])
    if not dense_only and missing:
        raise RuntimeError(f"{store} has incomplete expert layers {sorted(missing)}. Repack into a new --out-store.")
    weight_sums_tool.write(store)
    print(f"PACK_GLM53_MCKP_COMPLETE! shards={len(done_shards)}/{len(all_shards)}, exp_layers={len(state['done_layers_exp'])}/42", flush=True)


if __name__ == "__main__":
    main()
