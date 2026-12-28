#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Streaming 4-chip Blackhole EP4 / TP4_I Strata packer for mistralai/NemoChonk-Flash-422B-A24B-Preview.

Reads consolidated safetensors either from a local `--src-dir` OR directly over an HTTP Range
endpoint (`--http-url`, e.g. another machine on the LAN) with ZERO full-checkpoint disk copy on QuietBox!

Outputs a self-contained QuietBox 2 Strata store under `--out-dir`:
  - `params.json`, `tekken.json`, `LICENSE.md`, `pack_meta.json`
  - `dense/global.safetensors`             (BF16 embed, wide_residual_readout, final norm, lm_head)
  - `dense/block_{00..51}.safetensors`     (BF16 non-routed block weights)
  - Default (`--sharding ep`): `experts/layer_{sub:02d}_s{0..3}.mckp.{json,bh_ep4.json,bh_ep4.bin}`
      Direct 4-chip Blackhole EP4 DMA layout (H=1536, I_sub=1792, E=512, act_mode="clamped_relu2",
      gu_ps=2, dn_cpb=6, banks=8), with balanced per-rank (`e % 4`) S3_K promotion driven by
      CLEAN `imatrix_stats.pt` (when provided) or depth-weighted Frobenius importance.
  - Opt-in (`--sharding tp4_i`): `experts/layer_{sub:02d}.mckp.{json,bh_tp4i.json,bh_tp4i.bin}`
      Direct 4-chip Blackhole TP4_I width-sharded DMA layout where chip `r` owns slice `r`
      (`I_loc=1792`) for all `E=512` experts (zero `CODEC_SKIP`, 1 launch/layer instead of 4).
      Can also be produced without re-quantization from an existing EP4 store via `--transcode-from-ep4`.

Experts are packed from calibrated code stores (`--calib-codes DIR`) or, with `--rtn`, rounded to nearest from the
upstream weights. One of the two has to be given; the packed size is the same.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
import urllib.parse
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.format.strata_calib import calib_expert_codes, load_calib_store
from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    TILE,
    fwht128,
    fwht128_and_quantize_strata,
    mxfp4_fwht128_and_quantize_strata,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
    quantize_to_strata_codes,
    unpack_mxfp4_fast_f32,
)
from tt_strata.kernels import weight_sums
from tt_strata.kernels.strata_moe_tp4i import (
    align_wrow,
    check_sidecar,
    transcode_ep4_layer_files,
    validate_tp4i_shape,
)


def _align64(n: int) -> int:
    return (n + 63) & ~63


def default_gu_ps(I: int, banks: int) -> int:
    pairs = I // TILE
    max_bp = (pairs + banks - 1) // banks
    if max_bp <= 3:
        return 1
    if max_bp == 8:
        return 4
    return (max_bp + 2) // 3


def _dn_bank_cols(H: int, banks: int) -> list[tuple[int, int]]:
    nt = H // TILE
    q, r = divmod(nt, banks)
    out = []
    c0 = 0
    for b in range(banks):
        nc = q + (1 if b < r else 0)
        out.append((c0, nc))
        c0 += nc
    return out


def _dn_core_slices(bank_cols: list[tuple[int, int]], cpb: int) -> list[tuple[int, int, int, int]]:
    out = []
    for b, (gc0, bnc) in enumerate(bank_cols):
        q, r = divmod(bnc, cpb)
        off = 0
        for j in range(cpb):
            nc = q + (1 if j < r else 0)
            out.append((b, off, nc, gc0 + off))
            off += nc
    return out

# OCP MXFP4 E2M1 LUT
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_DTYPE_MAP = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


def unpack_mxfp4(w_u8: torch.Tensor, sc_u8: torch.Tensor) -> torch.Tensor:
    fast = unpack_mxfp4_fast_f32(w_u8, sc_u8)
    if fast is not None:
        return fast
    n, k_half = w_u8.shape
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((_E2M1_LUT[lo], _E2M1_LUT[hi]), dim=-1).reshape(n, k_half * 2)
    sc_f32 = (sc_u8.to(torch.int32) << 23).view(torch.float32)
    sc_f32 = torch.where(sc_u8 == 0, torch.full_like(sc_f32, 2.0 ** -127), sc_f32)
    return (vals.reshape(n, -1, 32) * sc_f32.unsqueeze(-1)).reshape(n, k_half * 2)


def parse_blocks(params: dict[str, Any]) -> list[dict[str, Any]]:
    pat: str = params["hybrid_layer_pattern"]
    dsa_sharing = (params.get("dsa") or {}).get("sharing", "")
    sharing_list = [s.strip() for s in dsa_sharing.split(",")] if dsa_sharing else []
    blocks: list[dict[str, Any]] = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        assert ch in ("M", "*"), f"Unexpected mixer symbol {ch!r} at {i}"
        mixer_idx = i
        mixer_type = "gdp" if ch == "M" else "dsa"
        has_indexer = mixer_type == "dsa" and (not sharing_list or sharing_list[i] == "full")
        ffn_type = "none"
        ffn_idx: int | None = None
        if i + 1 < len(pat) and pat[i + 1] in ("-", "E"):
            ffn_type = "dense" if pat[i + 1] == "-" else "moe"
            ffn_idx = (i + 1) if ffn_type == "dense" else mixer_idx
            i += 2
        else:
            i += 1
        blocks.append(
            {
                "block_idx": len(blocks),
                "mixer_idx": mixer_idx,
                "mixer_type": mixer_type,
                "has_indexer": has_indexer,
                "ffn_type": ffn_type,
                "ffn_idx": ffn_idx,
            }
        )
    return blocks


class ShardSource:
    """Unified local-file or HTTP-Range reader for consolidated safetensors shards."""

    def __init__(self, *, src_dir: Path | None = None, http_url: str | None = None):
        assert (src_dir is not None) ^ (http_url is not None), "Provide exactly one of src_dir or http_url"
        self.src_dir = src_dir
        self.http_url = http_url.rstrip("/") if http_url else None
        self._parsed = urllib.parse.urlparse(self.http_url) if self.http_url else None
        self._tls = threading.local()
        self.weight_map: dict[str, str] = json.loads(self.read_text("consolidated.safetensors.index.json"))["weight_map"]
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _conn(self) -> http.client.HTTPConnection:
        c = getattr(self._tls, "conn", None)
        if c is None:
            assert self._parsed is not None
            c = http.client.HTTPConnection(self._parsed.hostname, self._parsed.port or 80, timeout=180)
            self._tls.conn = c
        return c

    def _reset_conn(self) -> None:
        c = getattr(self._tls, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:
                pass
            self._tls.conn = None

    def read_bytes(self, rel: str, start: int | None = None, end: int | None = None) -> bytes:
        if self.src_dir is not None:
            p = self.src_dir / rel
            with p.open("rb") as f:
                if start is None:
                    return f.read()
                f.seek(start)
                return f.read(end - start)
        assert self._parsed is not None
        path = (self._parsed.path.rstrip("/") + "/" + rel.lstrip("/"))
        hdrs = {"Connection": "keep-alive"}
        if start is not None:
            hdrs["Range"] = f"bytes={start}-{end - 1}"
        for attempt in range(5):
            try:
                conn = self._conn()
                conn.request("GET", path, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                if resp.status not in (200, 206):
                    raise OSError(f"HTTP {resp.status} for {path}")
                if start is not None and len(data) != (end - start):
                    raise EOFError(f"Short read on {rel} [{start}:{end}]: got {len(data)}")
                return data
            except Exception:
                self._reset_conn()
                if attempt == 4:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def read_text(self, rel: str) -> str:
        return self.read_bytes(rel).decode("utf-8")

    def _shard_header(self, shard: str) -> tuple[int, dict[str, Any]]:
        if shard not in self._headers:
            n = struct.unpack("<Q", self.read_bytes(shard, 0, 8))[0]
            hdr = json.loads(self.read_bytes(shard, 8, 8 + n))
            self._headers[shard] = (8 + n, hdr)
        return self._headers[shard]

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        base, hdr = self._shard_header(shard)
        meta = hdr[key]
        dt_str = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        raw = self.read_bytes(shard, base + lo, base + hi)
        dt, itemsize = _DTYPE_MAP[dt_str]
        assert len(raw) == int(np.prod(shape)) * itemsize
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        return torch.from_numpy(arr).view(dt).reshape(shape)

    def get_tensors_batch(self, keys: list[str]) -> dict[str, torch.Tensor]:
        """Fast local `safe_open` (zero-copy mmap) OR coalesced HTTP Range-read."""
        if self.src_dir is not None:
            by_sh: dict[str, list[str]] = {}
            for key in keys:
                by_sh.setdefault(self.weight_map[key], []).append(key)
            out: dict[str, torch.Tensor] = {}
            for shard, ks in by_sh.items():
                with safe_open(str(self.src_dir / shard), framework="pt", device="cpu") as f:
                    for key in ks:
                        out[key] = f.get_tensor(key)
            return out

        by_shard: dict[str, list[tuple[int, int, str, str, tuple[int, ...]]]] = {}
        for key in keys:
            shard = self.weight_map[key]
            base, hdr = self._shard_header(shard)
            meta = hdr[key]
            lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            by_shard.setdefault(shard, []).append((base + lo, base + hi, key, meta["dtype"], tuple(int(x) for x in meta["shape"])))

        out: dict[str, torch.Tensor] = {}
        MAX_CHUNK = 32 * 1024 * 1024
        MAX_GAP = 1024 * 1024
        spans: list[tuple[str, int, int, list[tuple[int, int, str, str, tuple[int, ...]]]]] = []
        for shard, items in by_shard.items():
            items.sort(key=lambda x: x[0])
            i = 0
            while i < len(items):
                g_lo = items[i][0]
                g_hi = items[i][1]
                j = i + 1
                while j < len(items):
                    n_lo, n_hi = items[j][0], items[j][1]
                    if (n_lo - g_hi) <= MAX_GAP and (n_hi - g_lo) <= MAX_CHUNK:
                        g_hi = max(g_hi, n_hi)
                        j += 1
                    else:
                        break
                spans.append((shard, g_lo, g_hi, items[i:j]))
                i = j

        def _fetch_span(sp):
            shard, g_lo, g_hi, sub_items = sp
            buf = self.read_bytes(shard, g_lo, g_hi)
            mv = memoryview(buf)
            res = {}
            for k_lo, k_hi, key, dt_str, shape in sub_items:
                dt, _ = _DTYPE_MAP[dt_str]
                arr = np.frombuffer(mv[k_lo - g_lo : k_hi - g_lo], dtype=np.uint8).copy()
                res[key] = torch.from_numpy(arr).view(dt).reshape(shape)
            return res

        if self.http_url is not None and len(spans) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(spans))) as pool:
                for res in pool.map(_fetch_span, spans):
                    out.update(res)
        else:
            for sp in spans:
                out.update(_fetch_span(sp))
        return out


def build_balanced_codec_plan(
    moe_sublayers: list[int],
    n_experts: int,
    chips: int,
    s3_frac: float,
    imatrix_stats_path: Path | None = None,
) -> dict[int, list[int]]:
    """Build per-layer, per-expert codec plan in {CODEC_S2K, CODEC_S3K}, balanced per EP rank (e % chips).

    When `imatrix_stats_path` is provided, ranks experts globally within each rank bucket by
    activation-weighted importance (`s2` / `cnt` from CLEAN calibration); otherwise uses a
    U-shaped depth profile emphasizing earliest & final MoE layers.
    """
    n_layers = len(moe_sublayers)
    plan: dict[int, list[int]] = {sub: [CODEC_S2K] * n_experts for sub in moe_sublayers}
    if s3_frac <= 0.0:
        return plan

    scores = np.ones((n_layers, n_experts), dtype=np.float64)
    if imatrix_stats_path is not None and imatrix_stats_path.exists():
        st = torch.load(str(imatrix_stats_path), map_location="cpu", weights_only=False)
        for li, sub in enumerate(moe_sublayers):
            for e in range(n_experts):
                k1 = f"layers.{sub}.experts.{e}.w1.weight"
                k2 = f"layers.{sub}.experts.{e}.w2.weight"
                val = 0.0
                for kk in (k1, k2):
                    if isinstance(st, dict) and kk in st:
                        rec = st[kk]
                        if isinstance(rec, dict) and "s2" in rec:
                            s2 = rec["s2"]
                            val += float(s2.float().sum().item()) if torch.is_tensor(s2) else float(np.sum(s2))
                        elif torch.is_tensor(rec):
                            val += float(rec.float().sum().item())
                if val > 0.0:
                    scores[li, e] = val
        print(f"[plan] Loaded imatrix_stats from {imatrix_stats_path} (min={scores.min():.3e}, max={scores.max():.3e})", flush=True)
    else:
        # Depth-weighted U-shape (first 6 & last 6 MoE layers highest priority)
        for li in range(n_layers):
            d = min(li, n_layers - 1 - li)
            scores[li, :] = 1.0 + 2.0 * np.exp(-d / 4.0)

    # Promote exact same count per (layer, rank) OR globally balanced per rank!
    # Balancing per (layer, rank) guarantees ZERO per-rank bank padding waste across all 4 chips!
    per_layer_rank_total = n_experts // chips
    # Allocate S3_K count per layer proportional to mean layer score, snapped to multiples of `chips`
    tot_s3_pairs = int(round(s3_frac * n_layers * per_layer_rank_total))
    # Sort all (li, rank_slot) by exact per-rank expert score so every rank gets identical S3 count per layer
    layer_scores = scores.mean(axis=1)
    # Build per-(li, rank) sorted expert lists
    layer_s3_per_rank = [0] * n_layers
    # Greedy top-up by marginal importance of the next 4-expert (1 per rank) group in layer li
    rank_sorted: list[list[list[int]]] = []
    for li in range(n_layers):
        rs = []
        for r in range(chips):
            exps = [e for e in range(n_experts) if (e % chips) == r]
            exps.sort(key=lambda e: scores[li, e], reverse=True)
            rs.append(exps)
        rank_sorted.append(rs)

    candidates = []
    for li in range(n_layers):
        for slot in range(per_layer_rank_total):
            grp_score = sum(scores[li, rank_sorted[li][r][slot]] for r in range(chips))
            candidates.append((grp_score, li, slot))
    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, li, slot in candidates[:tot_s3_pairs]:
        sub = moe_sublayers[li]
        for r in range(chips):
            plan[sub][rank_sorted[li][r][slot]] = CODEC_S3K
        layer_s3_per_rank[li] += 1

    actual_s3 = sum(sum(1 for c in v if c == CODEC_S3K) for v in plan.values())
    total_e = n_layers * n_experts
    print(
        f"[plan] Balanced EP{chips} MCKP: S3_K={actual_s3}/{total_e} ({100.0 * actual_s3 / total_e:.2f}%) "
        f"| per-layer S3/rank min={min(layer_s3_per_rank)} max={max(layer_s3_per_rank)}",
        flush=True,
    )
    return plan


def pack_dense_store(src: ShardSource, params: dict[str, Any], blocks: list[dict[str, Any]], out_dir: Path, resume: bool = True) -> None:
    dense_dir = out_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    # 1) Global weights
    glob_path = dense_dir / "global.safetensors"
    if not (resume and glob_path.exists()):
        t0 = time.time()
        gkeys = ["tok_embeddings.weight", "wide_residual_readout.read_logit", "norm.weight", "output.weight"]
        gt = src.get_tensors_batch(gkeys)
        save_file(gt, str(glob_path) + ".tmp")
        weight_sums.forget(glob_path)
        os.replace(str(glob_path) + ".tmp", glob_path)
        print(f"[dense] wrote global.safetensors ({glob_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)

    # 2) Per-block non-routed weights
    all_keys = list(src.weight_map.keys())
    by_sublayer: dict[int, list[str]] = {}
    for k in all_keys:
        if ".experts." in k:
            continue
        m = re.match(r"^layers\.(\d+)\.", k)
        if m:
            by_sublayer.setdefault(int(m.group(1)), []).append(k)

    for b in blocks:
        bi = b["block_idx"]
        bp = dense_dir / f"block_{bi:02d}.safetensors"
        if resume and bp.exists():
            continue
        t0 = time.time()
        sub_ids = {b["mixer_idx"]}
        if b["ffn_idx"] is not None:
            sub_ids.add(b["ffn_idx"])
        keys = []
        for s in sorted(sub_ids):
            keys.extend(sorted(by_sublayer.get(s, [])))
        tensors = src.get_tensors_batch(keys)
        save_file(tensors, str(bp) + ".tmp")
        weight_sums.forget(bp)
        os.replace(str(bp) + ".tmp", bp)
        if (bi + 1) % 10 == 0 or bi == len(blocks) - 1:
            print(f"[dense] block_{bi:02d}.safetensors ({len(tensors)} tensors, {bp.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


def pack_moe_sublayer_ep4(
    src: ShardSource,
    sub: int,
    codecs: list[int],
    out_dir: Path,
    *,
    H: int = 1536,
    I_full: int = 7168,
    n_slices: int = 4,
    E: int = 512,
    chips: int = 4,
    banks: int = 8,
    dn_cpb: int = 6,
    workers: int = 12,
    resume: bool = True,
    prefetched: dict[str, torch.Tensor] | None = None,
    calib_store: dict[str, Any] | None = None,
    codecs_dn: list[int] | None = None,
) -> dict[str, Any]:
    """Stream one MoE sublayer (512 MXFP4 experts) -> 4 direct Blackhole EP4 DMA slices.

    `codecs` sets the gate/up codec per expert and `codecs_dn` the down codec (default: the same). With
    `calib_store` (see `tt_strata.format.strata_calib`), the codes and scales come from that offline calibration
    instead of the RTN fast path; the bank layout and metadata are unchanged.
    """
    if codecs_dn is None:
        codecs_dn = codecs
    exp_dir = out_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    I_sub = I_full // n_slices
    assert I_sub % 64 == 0 and H % 128 == 0 and I_sub % 128 == 0
    pairs = (I_sub // TILE) // 2
    gu_ps = default_gu_ps(pairs * TILE, banks)
    q_p, r_p = divmod(pairs, banks)
    bank_cols = _dn_bank_cols(H, banks)
    assert min(nc for _, nc in bank_cols) >= dn_cpb, (
        f"dn_cpb={dn_cpb} leaves empty down-projection cores: H={H} gives {[nc for _, nc in bank_cols]} tiles per bank"
    )
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    CODEC_SKIP = 255
    gu_r = 256
    dn_r = 256

    done_all = all(
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.bin").exists()
        and (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.json").exists()
        and (exp_dir / f"layer_{sub:02d}_s{s}.mckp.json").exists()
        for s in range(n_slices)
    )
    if resume and done_all:
        tot_b = sum((exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.bin").stat().st_size for s in range(n_slices))
        print(f"[moe L{sub:02d}] already packed ({tot_b / (1024**3):.3f} GiB total / {tot_b / chips / (1024**3):.3f} GiB/chip), skipping", flush=True)
        return {"sublayer": sub, "skipped": True, "per_chip_bytes": tot_b // chips}

    # Drop the old manifests first: an interrupted repack must not leave a new image under an old description.
    for s in range(n_slices):
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.json").unlink(missing_ok=True)
    t0 = time.time()
    if calib_store is not None:
        # Codes and scales come from the store: the MXFP4 source is not read at all.
        raw_tensors = {}
        t_fetch = 0.0
    elif prefetched is not None:
        raw_tensors = prefetched
        t_fetch = 0.0
    else:
        keys = []
        for e in range(E):
            p = f"layers.{sub}.experts.{e}."
            keys.extend([p + "w1.weight", p + "w1.weight_scale", p + "w2.weight", p + "w2.weight_scale"])
        raw_tensors = src.get_tensors_batch(keys)
        t_fetch = time.time() - t0

    # Per-slice, per-rank bank chunks
    # chunks[s][rank][bank] -> list of uint8 tensors
    gu_chunks: list[list[list[list[torch.Tensor]]]] = [
        [[[] for _ in range(banks)] for _ in range(chips)] for _ in range(n_slices)
    ]
    dn_chunks: list[list[list[list[torch.Tensor]]]] = [
        [[[] for _ in range(banks)] for _ in range(chips)] for _ in range(n_slices)
    ]
    gu_off = [[[0] * banks for _ in range(chips)] for _ in range(n_slices)]
    dn_off = [[[0] * banks for _ in range(chips)] for _ in range(n_slices)]
    gu_meta = [np.zeros((chips, E * banks, 16), dtype=np.uint32) for _ in range(n_slices)]
    dn_meta = [np.zeros((chips, E * banks, 16), dtype=np.uint32) for _ in range(n_slices)]
    for s in range(n_slices):
        gu_meta[s][:, :, 0] = CODEC_SKIP
        dn_meta[s][:, :, 0] = CODEC_SKIP

    def _encode_expert(e: int):
        p = f"layers.{sub}.experts.{e}."
        if calib_store is None:
            w1_u8 = raw_tensors[p + "w1.weight"]       # [7168, 768] u8
            s1_u8 = raw_tensors[p + "w1.weight_scale"] # [7168, 48] u8
            w2_u8 = raw_tensors[p + "w2.weight"]       # [1536, 3584] u8
            s2_u8 = raw_tensors[p + "w2.weight_scale"] # [1536, 224] u8
        cd = int(codecs[e])
        cd2 = int(codecs_dn[e])
        if calib_store is not None:
            q1_full, sc1_full = calib_expert_codes(calib_store, "w1", cd, e)
            q2_full, sc2_full = calib_expert_codes(calib_store, "w2", cd2, e)
            assert q1_full.shape == (I_full, H) and q2_full.shape == (H, I_full), (q1_full.shape, q2_full.shape)
        per_slice = []
        for s in range(n_slices):
            r0, r1 = s * I_sub, (s + 1) * I_sub
            if calib_store is not None:
                # FWHT-128 blocks and 64-wide scale groups never cross a slice boundary (I_sub % 128 == 0),
                # so the slice of the full calibrated matrix is exactly what the device reads for that slice.
                q1, sc1 = q1_full[r0:r1], sc1_full[r0:r1]
                q2, sc2 = q2_full[:, r0:r1], sc2_full[:, r0 // 64 : r1 // 64]
            else:
                res1 = mxfp4_fwht128_and_quantize_strata(w1_u8[r0:r1], s1_u8[r0:r1], cd)
                res2 = mxfp4_fwht128_and_quantize_strata(
                    w2_u8[:, r0 // 2 : r1 // 2], s2_u8[:, r0 // 32 : r1 // 32], cd2
                )
                if res1 is not None and res2 is not None:
                    q1, sc1 = res1
                    q2, sc2 = res2
                else:
                    w1s = unpack_mxfp4(w1_u8[r0:r1], s1_u8[r0:r1])
                    w2s = unpack_mxfp4(w2_u8[:, r0 // 2 : r1 // 2], s2_u8[:, r0 // 32 : r1 // 32])
                    q1, sc1 = fwht128_and_quantize_strata(w1s, cd)
                    q2, sc2 = fwht128_and_quantize_strata(w2s, cd2)
            q1_kn = q1.T.contiguous()
            q2_kn = q2.T.contiguous()

            gu_pb = []
            for b in range(banks):
                rk = (b + banks - (e % banks)) % banks
                b_pairs = q_p + (1 if rk < r_p else 0)
                b_p0 = rk * q_p + min(rk, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                sb = pack_scales_compact_bank(sc1[c0 * TILE : c1 * TILE])
                wb, hb = pack_strata_bank_codes(q1_kn[:, c0 * TILE : c1 * TILE], cd)
                gu_pb.append((cd, wb, sb, hb))

            dn_pb = []
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = pack_scales_compact_bank(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                wb, hb = pack_strata_bank_codes(q2_kn[:, gc0 * TILE : (gc0 + bnc) * TILE], cd2)
                dn_pb.append((cd2, wb, sb, hb))
            per_slice.append((gu_pb, dn_pb))
        return e, per_slice

    # Encode in parallel batches of 64 to keep RAM bounded
    torch.set_num_threads(1)
    for e0 in range(0, E, 64):
        e1 = min(E, e0 + 64)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_encode_expert, range(e0, e1)))
        for e, per_slice in results:
            rank = e % chips
            for s, (gu_pb, dn_pb) in enumerate(per_slice):
                for b, (cd, wb, sb, hb) in enumerate(gu_pb):
                    woff = gu_off[s][rank][b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    gu_chunks[s][rank][b].append(wb)
                    gu_off[s][rank][b] += wpad

                    soff = gu_off[s][rank][b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    gu_chunks[s][rank][b].append(sb)
                    gu_off[s][rank][b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = gu_off[s][rank][b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        gu_chunks[s][rank][b].append(hb)
                        gu_off[s][rank][b] += hpad

                    row = e * banks + b
                    gu_meta[s][rank, row, 0] = cd
                    gu_meta[s][rank, row, 1] = woff
                    gu_meta[s][rank, row, 2] = soff
                    gu_meta[s][rank, row, 3] = hoff

                for b, (cd, wb, sb, hb) in enumerate(dn_pb):
                    woff = dn_off[s][rank][b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    dn_chunks[s][rank][b].append(wb)
                    dn_off[s][rank][b] += wpad

                    soff = dn_off[s][rank][b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    dn_chunks[s][rank][b].append(sb)
                    dn_off[s][rank][b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = dn_off[s][rank][b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        dn_chunks[s][rank][b].append(hb)
                        dn_off[s][rank][b] += hpad

                    row = e * banks + b
                    dn_meta[s][rank, row, 0] = cd
                    dn_meta[s][rank, row, 1] = woff
                    dn_meta[s][rank, row, 2] = soff
                    dn_meta[s][rank, row, 3] = hoff
            # Free source tensors immediately as we go
            p = f"layers.{sub}.experts.{e}."
            for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                raw_tensors.pop(p + suf, None)

    del raw_tensors
    per_chip_total = 0
    for s in range(n_slices):
        gu_max_all = max(max(gu_off[s][r]) for r in range(chips))
        dn_max_all = max(max(dn_off[s][r]) for r in range(chips))
        gu_wrow = _align64(-(-gu_max_all // gu_r))
        dn_wrow = _align64(-(-dn_max_all // dn_r))
        gu_bsize = gu_r * gu_wrow
        dn_bsize = dn_r * dn_wrow

        gu_ranks = []
        dn_ranks = []
        for r in range(chips):
            gflats = []
            dflats = []
            for b in range(banks):
                gc = torch.cat(gu_chunks[s][r][b])
                if gc.numel() < gu_bsize:
                    gc = torch.cat([gc, torch.zeros(gu_bsize - gc.numel(), dtype=torch.uint8)])
                gflats.append(gc.reshape(gu_r, gu_wrow))
                dc = torch.cat(dn_chunks[s][r][b])
                if dc.numel() < dn_bsize:
                    dc = torch.cat([dc, torch.zeros(dn_bsize - dc.numel(), dtype=torch.uint8)])
                dflats.append(dc.reshape(dn_r, dn_wrow))
            gu_ranks.append(torch.stack(gflats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous().numpy())
            dn_ranks.append(torch.stack(dflats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous().numpy())

        gu_stack = np.ascontiguousarray(np.stack(gu_ranks, axis=0))
        gum_stack = np.ascontiguousarray(gu_meta[s].view(np.uint8).reshape(chips, E * banks, 64))
        dn_stack = np.ascontiguousarray(np.stack(dn_ranks, axis=0))
        dnm_stack = np.ascontiguousarray(dn_meta[s].view(np.uint8).reshape(chips, E * banks, 64))

        # Write direct fast-DMA .bh_ep4.bin + .bh_ep4.json + lightweight .mckp.json
        ep_bin = exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.bin"
        ep_json = exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.json"
        mckp_json = exp_dir / f"layer_{sub:02d}_s{s}.mckp.json"

        tensors_meta = {}
        off_b = 0
        with open(str(ep_bin) + ".tmp", "wb") as fb:
            for name, arr in (("gu", gu_stack), ("gu_meta", gum_stack), ("dn", dn_stack), ("dn_meta", dnm_stack)):
                mv = memoryview(arr).cast("B")
                tensors_meta[name] = {"off": off_b, "nbytes": mv.nbytes, "shape": list(arr.shape), "dtype": "uint8"}
                fb.write(mv)
                off_b += mv.nbytes
        for changed in {ep_bin, exp_dir / f"layer_{sub:02d}_s0.mckp.bh_ep{chips}.bin"}:  # s0 also lists the four slices together
            weight_sums.forget(changed)
        os.replace(str(ep_bin) + ".tmp", ep_bin)
        gu_chunks[s] = []
        dn_chunks[s] = []
        del gu_ranks, dn_ranks, gu_stack, gum_stack, dn_stack, dnm_stack

        ep_meta = {
            "H": H,
            "I": I_sub,
            "E": E,
            "chips": chips,
            "banks": banks,
            "gu_ps": gu_ps,
            "dn_cpb": dn_cpb,
            "act_mode": "clamped_relu2",
            "gu_r": gu_r,
            "dn_r": dn_r,
            "gu_wrow": gu_wrow,
            "dn_wrow": dn_wrow,
            "tensors": tensors_meta,
            # What this image holds: images for several chip counts share one .mckp.json.
            "codecs": codecs,
            "codecs_dn": codecs_dn,
            "calibrated": calib_store is not None,
            "calib_sha256": calib_store.get("sha256") if calib_store is not None else None,
        }
        ep_json.write_text(json.dumps(ep_meta, indent=2) + "\n")
        mckp_json.write_text(
            json.dumps(
                {
                    "H": H,
                    "I": I_sub,
                    "E": E,
                    "act_mode": "clamped_relu2",
                    "sublayer": sub,
                    "slice": s,
                    "s3_count": sum(1 for c in codecs if c == CODEC_S3K),
                    "codecs": codecs,
                    "codecs_dn": codecs_dn,
                    "s3_count_dn": sum(1 for c in codecs_dn if c == CODEC_S3K),
                    "calibrated": calib_store is not None,
                    "calib_sha256": calib_store.get("sha256") if calib_store is not None else None,
                }
            )
            + "\n"
        )
        per_chip_total += banks * (gu_bsize + dn_bsize) + E * banks * 128

    s3_cnt = sum(1 for c in codecs if c == CODEC_S3K)
    dt_tot = time.time() - t0
    print(
        f"[moe L{sub:02d}] DONE in {dt_tot:.1f}s (fetch={t_fetch:.1f}s) | S3={s3_cnt}/{E} "
        f"| per_chip={per_chip_total / (1024**3):.4f} GiB",
        flush=True,
    )
    return {"sublayer": sub, "s3_count": s3_cnt, "per_chip_bytes": per_chip_total, "seconds": round(dt_tot, 1)}


def pack_moe_sublayer_tp4i(
    src: ShardSource,
    sub: int,
    codecs: list[int],
    out_dir: Path,
    *,
    H: int = 1536,
    I_full: int = 7168,
    E: int = 512,
    chips: int = 4,
    banks: int = 8,
    dn_cpb: int = 6,
    workers: int = 12,
    resume: bool = True,
    prefetched: dict[str, torch.Tensor] | None = None,
    calib_store: dict[str, Any] | None = None,
    codecs_dn: list[int] | None = None,
) -> dict[str, Any]:
    """Stream one MoE sublayer -> 1 direct Blackhole TP4_I DMA image (chip r owns slice r of all E experts)."""
    if codecs_dn is None:
        codecs_dn = codecs
    exp_dir = out_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    shape = validate_tp4i_shape(H, I_full, E, chips, act_mode="clamped_relu2", banks=banks, dn_cpb=dn_cpb)
    I_loc = shape["I_loc"]
    pairs = shape["pairs"]
    gu_ps = shape["gu_ps"]
    q_p, r_p = divmod(pairs, banks)
    bank_cols = shape["bank_cols"]
    assert min(nc for _, nc in bank_cols) >= dn_cpb, (
        f"dn_cpb={dn_cpb} leaves empty down-projection cores: H={H} gives {[nc for _, nc in bank_cols]} tiles per bank"
    )
    gu_r = 256
    dn_r = 256

    tp_bin = exp_dir / f"layer_{sub:02d}.mckp.bh_tp4i.bin"
    tp_json = exp_dir / f"layer_{sub:02d}.mckp.bh_tp4i.json"
    mckp_json = exp_dir / f"layer_{sub:02d}.mckp.json"
    if resume and tp_bin.exists() and tp_json.exists() and mckp_json.exists():
        try:
            check_sidecar(tp_bin, json.loads(tp_json.read_text()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[moe L{sub:02d} tp4_i] repacking: {exc}", flush=True)
        else:
            tot_b = tp_bin.stat().st_size
            print(f"[moe L{sub:02d} tp4_i] already packed, skipping", flush=True)
            return {"sublayer": sub, "skipped": True, "per_chip_bytes": tot_b // chips}

    mckp_json.unlink(missing_ok=True)
    t0 = time.time()
    if calib_store is not None:
        raw_tensors = {}
        t_fetch = 0.0
    elif prefetched is not None:
        raw_tensors = prefetched
        t_fetch = 0.0
    else:
        keys = []
        for e in range(E):
            p = f"layers.{sub}.experts.{e}."
            keys.extend([p + "w1.weight", p + "w1.weight_scale", p + "w2.weight", p + "w2.weight_scale"])
        raw_tensors = src.get_tensors_batch(keys)
        t_fetch = time.time() - t0

    gu_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(banks)] for _ in range(chips)]
    dn_chunks: list[list[list[torch.Tensor]]] = [[[] for _ in range(banks)] for _ in range(chips)]
    gu_off = [[0] * banks for _ in range(chips)]
    dn_off = [[0] * banks for _ in range(chips)]
    gu_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)
    dn_meta = np.zeros((chips, E * banks, 16), dtype=np.uint32)

    def _encode_expert(e: int):
        p = f"layers.{sub}.experts.{e}."
        if calib_store is None:
            w1_u8 = raw_tensors[p + "w1.weight"]
            s1_u8 = raw_tensors[p + "w1.weight_scale"]
            w2_u8 = raw_tensors[p + "w2.weight"]
            s2_u8 = raw_tensors[p + "w2.weight_scale"]
        cd = int(codecs[e])
        cd2 = int(codecs_dn[e])
        if calib_store is not None:
            q1_full, sc1_full = calib_expert_codes(calib_store, "w1", cd, e)
            q2_full, sc2_full = calib_expert_codes(calib_store, "w2", cd2, e)
            assert q1_full.shape == (I_full, H) and q2_full.shape == (H, I_full), (q1_full.shape, q2_full.shape)
        per_rank = []
        for r in range(chips):
            r0, r1 = r * I_loc, (r + 1) * I_loc
            if calib_store is not None:
                q1, sc1 = q1_full[r0:r1], sc1_full[r0:r1]
                q2, sc2 = q2_full[:, r0:r1], sc2_full[:, r0 // 64 : r1 // 64]
            else:
                res1 = mxfp4_fwht128_and_quantize_strata(w1_u8[r0:r1], s1_u8[r0:r1], cd)
                res2 = mxfp4_fwht128_and_quantize_strata(
                    w2_u8[:, r0 // 2 : r1 // 2], s2_u8[:, r0 // 32 : r1 // 32], cd2
                )
                if res1 is not None and res2 is not None:
                    q1, sc1 = res1
                    q2, sc2 = res2
                else:
                    w1s = unpack_mxfp4(w1_u8[r0:r1], s1_u8[r0:r1])
                    w2s = unpack_mxfp4(w2_u8[:, r0 // 2 : r1 // 2], s2_u8[:, r0 // 32 : r1 // 32])
                    q1, sc1 = fwht128_and_quantize_strata(w1s, cd)
                    q2, sc2 = fwht128_and_quantize_strata(w2s, cd2)
            q1_kn = q1.T.contiguous()
            q2_kn = q2.T.contiguous()

            gu_pb = []
            for b in range(banks):
                rk = (b + banks - (e % banks)) % banks
                b_pairs = q_p + (1 if rk < r_p else 0)
                b_p0 = rk * q_p + min(rk, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                sb = pack_scales_compact_bank(sc1[c0 * TILE : c1 * TILE])
                wb, hb = pack_strata_bank_codes(q1_kn[:, c0 * TILE : c1 * TILE], cd)
                gu_pb.append((cd, wb, sb, hb))

            dn_pb = []
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = pack_scales_compact_bank(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                wb, hb = pack_strata_bank_codes(q2_kn[:, gc0 * TILE : (gc0 + bnc) * TILE], cd2)
                dn_pb.append((cd2, wb, sb, hb))
            per_rank.append((gu_pb, dn_pb))
        return e, per_rank

    torch.set_num_threads(1)
    for e0 in range(0, E, 64):
        e1 = min(E, e0 + 64)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_encode_expert, range(e0, e1)))
        for e, per_rank in results:
            for r, (gu_pb, dn_pb) in enumerate(per_rank):
                for b, (cd, wb, sb, hb) in enumerate(gu_pb):
                    woff = gu_off[r][b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    gu_chunks[r][b].append(wb)
                    gu_off[r][b] += wpad

                    soff = gu_off[r][b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    gu_chunks[r][b].append(sb)
                    gu_off[r][b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = gu_off[r][b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        gu_chunks[r][b].append(hb)
                        gu_off[r][b] += hpad

                    row = e * banks + b
                    gu_meta[r, row, 0] = cd
                    gu_meta[r, row, 1] = woff
                    gu_meta[r, row, 2] = soff
                    gu_meta[r, row, 3] = hoff

                for b, (cd, wb, sb, hb) in enumerate(dn_pb):
                    woff = dn_off[r][b]
                    wpad = _align64(wb.numel())
                    if wpad > wb.numel():
                        wb = torch.cat([wb, torch.zeros(wpad - wb.numel(), dtype=torch.uint8)])
                    dn_chunks[r][b].append(wb)
                    dn_off[r][b] += wpad

                    soff = dn_off[r][b]
                    spad = _align64(sb.numel())
                    if spad > sb.numel():
                        sb = torch.cat([sb, torch.zeros(spad - sb.numel(), dtype=torch.uint8)])
                    dn_chunks[r][b].append(sb)
                    dn_off[r][b] += spad

                    hoff = 0
                    if hb is not None:
                        hoff = dn_off[r][b]
                        hpad = _align64(hb.numel())
                        if hpad > hb.numel():
                            hb = torch.cat([hb, torch.zeros(hpad - hb.numel(), dtype=torch.uint8)])
                        dn_chunks[r][b].append(hb)
                        dn_off[r][b] += hpad

                    row = e * banks + b
                    dn_meta[r, row, 0] = cd
                    dn_meta[r, row, 1] = woff
                    dn_meta[r, row, 2] = soff
                    dn_meta[r, row, 3] = hoff
            p = f"layers.{sub}.experts.{e}."
            for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                raw_tensors.pop(p + suf, None)

    del raw_tensors
    gu_max_all = max(max(gu_off[r]) for r in range(chips))
    dn_max_all = max(max(dn_off[r]) for r in range(chips))
    gu_wrow = align_wrow(-(-gu_max_all // gu_r))
    dn_wrow = align_wrow(-(-dn_max_all // dn_r))
    gu_bsize = gu_r * gu_wrow
    dn_bsize = dn_r * dn_wrow

    gu_ranks = []
    dn_ranks = []
    for r in range(chips):
        gflats, dflats = [], []
        for b in range(banks):
            gc = torch.cat(gu_chunks[r][b])
            if gc.numel() < gu_bsize:
                gc = torch.cat([gc, torch.zeros(gu_bsize - gc.numel(), dtype=torch.uint8)])
            gflats.append(gc.reshape(gu_r, gu_wrow))
            dc = torch.cat(dn_chunks[r][b])
            if dc.numel() < dn_bsize:
                dc = torch.cat([dc, torch.zeros(dn_bsize - dc.numel(), dtype=torch.uint8)])
            dflats.append(dc.reshape(dn_r, dn_wrow))
        gu_ranks.append(torch.stack(gflats, dim=1).reshape(gu_r, banks * gu_wrow).contiguous().numpy())
        dn_ranks.append(torch.stack(dflats, dim=1).reshape(dn_r, banks * dn_wrow).contiguous().numpy())

    gu_stack = np.ascontiguousarray(np.stack(gu_ranks, axis=0))
    gum_stack = np.ascontiguousarray(gu_meta.view(np.uint8).reshape(chips, E * banks, 64))
    dn_stack = np.ascontiguousarray(np.stack(dn_ranks, axis=0))
    dnm_stack = np.ascontiguousarray(dn_meta.view(np.uint8).reshape(chips, E * banks, 64))

    tensors_meta = {}
    off_b = 0
    digest = hashlib.sha256()
    with open(str(tp_bin) + ".tmp", "wb") as fb:
        for name, arr in (("gu", gu_stack), ("gu_meta", gum_stack), ("dn", dn_stack), ("dn_meta", dnm_stack)):
            mv = memoryview(arr).cast("B")
            tensors_meta[name] = {"off": off_b, "nbytes": mv.nbytes, "shape": list(arr.shape), "dtype": "uint8"}
            fb.write(mv)
            digest.update(mv)
            off_b += mv.nbytes
    tp_json.unlink(missing_ok=True)
    weight_sums.forget(tp_bin)
    os.replace(str(tp_bin) + ".tmp", tp_bin)
    del gu_chunks, dn_chunks, gu_ranks, dn_ranks, gu_stack, gum_stack, dn_stack, dnm_stack

    tp_meta = {
        "sharding": "tp4_i",
        "H": H,
        "I": I_loc,
        "I_full": I_full,
        "E": E,
        "E_loc": E,
        "chips": chips,
        "banks": banks,
        "gu_ps": gu_ps,
        "dn_cpb": dn_cpb,
        "act_mode": "clamped_relu2",
        "group_size": 64,
        "gu_r": gu_r,
        "dn_r": dn_r,
        "gu_wrow": gu_wrow,
        "dn_wrow": dn_wrow,
        "tensors": tensors_meta,
        "codecs": codecs,
        "codecs_dn": codecs_dn,
        "calibrated": calib_store is not None,
        "calib_sha256": calib_store.get("sha256") if calib_store is not None else None,
    }
    tp_meta["payload_sha256"] = digest.hexdigest()
    tmp_json = tp_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(tp_meta, indent=2) + "\n")
    os.replace(tmp_json, tp_json)
    mckp_json.write_text(
        json.dumps(
            {
                "sharding": "tp4_i",
                "H": H,
                "I": I_loc,
                "I_full": I_full,
                "E": E,
                "chips": chips,
                "act_mode": "clamped_relu2",
                "sublayer": sub,
                "s3_count": sum(1 for c in codecs if c == CODEC_S3K),
                "codecs": codecs,
                "codecs_dn": codecs_dn,
                "s3_count_dn": sum(1 for c in codecs_dn if c == CODEC_S3K),
                "calibrated": calib_store is not None,
                "calib_sha256": calib_store.get("sha256") if calib_store is not None else None,
            }
        )
        + "\n"
    )
    per_chip_total = banks * (gu_bsize + dn_bsize) + E * banks * 128
    s3_cnt = sum(1 for c in codecs if c == CODEC_S3K)
    dt_tot = time.time() - t0
    print(
        f"[moe L{sub:02d} tp4_i] DONE in {dt_tot:.1f}s (fetch={t_fetch:.1f}s) | S3={s3_cnt}/{E} "
        f"| per_chip={per_chip_total / (1024**3):.4f} GiB",
        flush=True,
    )
    return {"sublayer": sub, "s3_count": s3_cnt, "per_chip_bytes": per_chip_total, "seconds": round(dt_tot, 1)}


def transcode_ep4_store_to_tp4i(
    ep4_dir: Path,
    out_dir: Path,
    *,
    chips: int = 4,
    layers: list[int] | None = None,
    resume: bool = True,
    min_free_gib: float = 10.0,
) -> dict[str, Any]:
    """Transcode an existing 4-slice EP4 NemoChonk-Flash store to TP4_I with zero re-quantization."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        src_p = ep4_dir / fn
        dst_p = out_dir / fn
        if src_p.is_file() and not dst_p.exists():
            dst_p.write_bytes(src_p.read_bytes())
    if out_dir.resolve() != ep4_dir.resolve():
        src_dense = ep4_dir / "dense"
        dst_dense = out_dir / "dense"
        if src_dense.is_dir() and not dst_dense.exists():
            os.symlink(src_dense.resolve(), dst_dense)

    params = json.loads((out_dir / "params.json").read_text())
    blocks = parse_blocks(params)
    moe_sublayers = [b["mixer_idx"] for b in blocks if b["ffn_type"] == "moe"]
    target_subs = layers if layers else moe_sublayers
    exp_out = out_dir / "experts"
    exp_out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    stats = []
    for idx, sub in enumerate(target_subs):
        out_pref = exp_out / f"layer_{sub:02d}.mckp"
        tp_bin = Path(f"{out_pref}.bh_tp4i.bin")
        tp_json = Path(f"{out_pref}.bh_tp4i.json")
        mckp_json = Path(f"{out_pref}.json")
        if resume and tp_bin.is_file() and tp_json.is_file() and mckp_json.is_file():
            tot_b = tp_bin.stat().st_size
            stats.append({"sublayer": sub, "skipped": True, "per_chip_bytes": tot_b // chips})
            continue
        if min_free_gib > 0.0:
            free_gib = shutil.disk_usage(out_dir).free / (1024**3)
            if free_gib < min_free_gib:
                raise OSError(
                    f"Disk floor guard triggered: {free_gib:.1f} GiB free < {min_free_gib:.0f} GiB "
                    f"before transcode L{sub:02d}"
                )
        mckp_json.unlink(missing_ok=True)
        t_l = time.time()
        slice_prefixes = [ep4_dir / f"experts/layer_{sub:02d}_s{s}.mckp" for s in range(chips)]
        res = transcode_ep4_layer_files(slice_prefixes, out_pref, chips=chips, sublayer=sub)
        dt = time.time() - t_l
        stats.append({"sublayer": sub, "per_chip_bytes": int(res["per_chip_bytes"]), "seconds": round(dt, 1)})
        print(
            f"[transcode L{sub:02d}] {idx + 1}/{len(target_subs)} in {dt:.1f}s "
            f"| per_chip={res['per_chip_bytes'] / (1024**3):.4f} GiB",
            flush=True,
        )

    tot_exp_chip = sum(int(r["per_chip_bytes"]) for r in stats)
    meta_out = {
        "sharding": "tp4_i",
        "transcoded_from": str(ep4_dir),
        "chips": chips,
        "experts_per_chip_bytes": tot_exp_chip,
        "experts_per_chip_gib": round(tot_exp_chip / (1024**3), 4),
        "layers": stats,
    }
    meta_name = "pack_meta_tp4i.json" if out_dir.resolve() == ep4_dir.resolve() else "pack_meta.json"
    (out_dir / meta_name).write_text(json.dumps(meta_out, indent=2) + "\n")
    print(
        f"[TRANSCODE TP4_I DONE] {len(stats)} MoE layers | "
        f"experts={tot_exp_chip / (1024**3):.4f} GiB/chip | {time.time() - t0:.1f}s",
        flush=True,
    )
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-pack NemoChonk-Flash-422B into 4-chip Blackhole EP4/TP4_I Strata.")
    ap.add_argument("--src-dir", type=Path, default=None, help="Local consolidated safetensors directory")
    ap.add_argument("--repo", type=str, default=None, help="Optional HF repo ID to snapshot_download into local cache")
    ap.add_argument("--revision", type=str, default="main", help="HF revision when --repo is used")
    ap.add_argument("--http-url", type=str, default=None, help="Read-only HTTP Range base URL")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output Strata store directory")
    ap.add_argument(
        "--sharding", type=str, default="ep", choices=("ep", "tp4_i"),
        help="Expert sharding layout: 'ep' (default 4-slice EP4) or 'tp4_i' (opt-in 1-slice width-sharded TP4_I)",
    )
    ap.add_argument(
        "--transcode-from-ep4", type=Path, default=None,
        help="Transcode an existing 4-slice EP4 store into TP4_I sidecars without re-quantizing",
    )
    ap.add_argument("--s3-frac", type=float, default=0.0, help="Fraction of routed experts promoted to S3_K (balanced per rank)")
    ap.add_argument("--imatrix-stats", type=Path, default=None, help="Optional CLEAN imatrix_stats.pt for MCKP S3_K promotion")
    ap.add_argument(
        "--calib-codes", type=Path, default=None,
        help="Directory of calibrated code stores (codes_sNN.pt, strata_calib format); required unless --rtn or --only-dense",
    )
    ap.add_argument("--rtn", action="store_true", help="Pack round-to-nearest experts instead (same size, higher KL)")
    ap.add_argument(
        "--codec-plan", type=Path, default=None,
        help='JSON {sublayer: [codec per expert] | {"w1": [...], "w2": [...]}}; overrides --s3-frac/--imatrix-stats',
    )
    ap.add_argument("--workers", type=int, default=12, help="CPU packing threads (keep <= 16 during silicon runs)")
    ap.add_argument("--layers", type=str, default="", help="Comma-separated MoE sublayer indices to pack (empty = all)")
    ap.add_argument("--chips", type=int, default=4, help="EP ranks (1 = single-chip store, file suffix bh_ep1)")
    ap.add_argument("--n-slices", type=int, default=4, help="I slices per MoE layer (I_sub = expert_hidden_dim / n_slices)")
    ap.add_argument("--dn-cpb", type=int, default=6, help="Down-projection cores per DRAM bank (<= H/32/8)")
    ap.add_argument(
        "--source-model", type=str, default="mistralai/NemoChonk-Flash-422B-A24B-Preview", help="Recorded in pack_meta.json"
    )
    ap.add_argument("--only-dense", action="store_true")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--min-free-gib", type=float, default=10.0, help="Stop before a layer when less disk space is free")
    args = ap.parse_args()

    if args.transcode_from_ep4 is not None:
        if args.chips != 4:
            ap.error("--transcode-from-ep4 requires --chips 4")
        target_layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else None
        transcode_ep4_store_to_tp4i(
            args.transcode_from_ep4,
            args.out_dir,
            chips=args.chips,
            layers=target_layers,
            resume=not args.no_resume,
            min_free_gib=args.min_free_gib,
        )
        return

    if args.sharding == "tp4_i" and args.chips != args.n_slices:
        ap.error(f"--sharding tp4_i requires --chips ({args.chips}) == --n-slices ({args.n_slices})")
    if not args.only_dense and args.rtn == (args.calib_codes is not None):
        ap.error("pass either --calib-codes DIR (calibrated experts) or --rtn (round to nearest; the same size, higher KL)")
    if not args.only_dense and args.calib_codes is not None and not args.calib_codes.is_dir():
        ap.error(f"--calib-codes {args.calib_codes} is not a directory")

    src_dir = args.src_dir
    if src_dir is None and args.repo is not None:
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(repo_id=args.repo, revision=args.revision))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = ShardSource(src_dir=src_dir, http_url=args.http_url)

    # Copy metadata & tokenizer files
    for fn in ("params.json", "tekken.json", "LICENSE.md"):
        dst = args.out_dir / fn
        if not dst.exists():
            dst.write_bytes(src.read_bytes(fn))
    params = json.loads((args.out_dir / "params.json").read_text())
    blocks = parse_blocks(params)
    moe_sublayers = [b["mixer_idx"] for b in blocks if b["ffn_type"] == "moe"]
    print(f"[pack] parsed {len(blocks)} blocks ({len(moe_sublayers)} MoE sublayers: {moe_sublayers[:4]}..{moe_sublayers[-2:]})", flush=True)

    resume = not args.no_resume
    target_subs = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else moe_sublayers
    if args.calib_codes is not None and not args.only_dense:
        missing = [s for s in target_subs if not (args.calib_codes / f"codes_s{s:02d}.pt").is_file()]
        if missing:  # before the dense store and the first expert layer are written
            raise FileNotFoundError(f"--calib-codes {args.calib_codes} has no store for MoE sublayers {missing}")
        for s in target_subs:
            load_calib_store(args.calib_codes, s, repo=args.source_model, n_slices=args.n_slices, mmap=True)
    if not args.skip_dense:
        pack_dense_store(src, params, blocks, args.out_dir, resume=resume)
    if args.only_dense:
        return

    E = int(params["moe"]["num_experts"])
    H = int(params["moe"].get("expert_latent_dim", params["moe"].get("latent_dim")))
    I_full = int(params["moe"]["expert_hidden_dim"])
    chips, n_slices = args.chips, args.n_slices
    assert E % chips == 0 and I_full % n_slices == 0, (E, chips, I_full, n_slices)
    plan_dn: dict[int, list[int]] = {}
    if args.codec_plan is not None:
        raw_plan = json.loads(args.codec_plan.read_text())
        plan = {}
        for k, v in raw_plan.items():
            if isinstance(v, dict):
                plan[int(k)], plan_dn[int(k)] = [int(c) for c in v["w1"]], [int(c) for c in v["w2"]]
            else:
                plan[int(k)] = [int(c) for c in v]
        assert set(plan) == set(moe_sublayers), "codec plan must cover every MoE sublayer"
        for sub_id in moe_sublayers:
            for cl in (plan[sub_id], plan_dn.get(sub_id, plan[sub_id])):
                assert len(cl) == E and set(cl) <= {CODEC_S2K, CODEC_S3K}, sub_id
    else:
        plan = build_balanced_codec_plan(moe_sublayers, E, chips=chips, s3_frac=args.s3_frac, imatrix_stats_path=args.imatrix_stats)

    def _layer_keys(sub_id: int) -> list[str]:
        ks = []
        for e in range(E):
            p = f"layers.{sub_id}.experts.{e}."
            ks.extend([p + "w1.weight", p + "w1.weight_scale", p + "w2.weight", p + "w2.weight_scale"])
        return ks

    def _calib_sha(sub_id: int) -> str | None:
        if args.calib_codes is None:
            return None
        path = args.calib_codes / f"codes_s{sub_id:02d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"--calib-codes {args.calib_codes} has no store for MoE sublayer {sub_id}")
        if sub_id not in calib_sha:
            with open(path, "rb") as fh:
                calib_sha[sub_id] = hashlib.file_digest(fh, "sha256").hexdigest()
        return calib_sha[sub_id]

    calib_sha: dict[int, str] = {}

    def _layer_done(sub_id: int) -> bool:
        """True when the layer is packed as asked; raises when it was packed from other codes or another plan."""
        if not _layer_files(sub_id):
            return False
        want = (plan[sub_id], plan_dn.get(sub_id, plan[sub_id]), _calib_sha(sub_id))
        if args.sharding == "tp4_i":
            stem = args.out_dir / "experts" / f"layer_{sub_id:02d}.mckp"
            try:
                m = json.loads(Path(f"{stem}.bh_tp4i.json").read_text())
                check_sidecar(Path(f"{stem}.bh_tp4i.bin"), m)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[moe L{sub_id:02d} tp4_i] repacking: {exc}", flush=True)
                return False
            have_sha = m.get("calib_sha256") or ("unknown" if m.get("calibrated") else None)
            if "codecs" in m and (m["codecs"], m.get("codecs_dn", m["codecs"]), have_sha) != want:
                raise ValueError(
                    f"{args.out_dir}: L{sub_id:02d} tp4_i was packed from other codes or another codec plan; "
                    "use a new --out-dir, or --no-resume to repack"
                )
            return True
        for s in range(n_slices):
            stem = args.out_dir / "experts" / f"layer_{sub_id:02d}_s{s}.mckp"
            try:
                m = json.loads(Path(f"{stem}.bh_ep{chips}.json").read_text())
                check_sidecar(Path(f"{stem}.bh_ep{chips}.bin"), m)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[moe L{sub_id:02d} ep{chips}] repacking: {exc}", flush=True)
                return False
            if "codecs" not in m:  # packs from before the image recorded it: the shared manifest may describe another image
                if args.calib_codes is not None:
                    raise ValueError(f"{args.out_dir}: L{sub_id:02d} s{s} does not record its codes; use a new --out-dir or --no-resume")
                m = json.loads(Path(f"{stem}.json").read_text())
            have_sha = m.get("calib_sha256") or ("unknown" if m.get("calibrated") else None)
            if "codecs" in m and (m["codecs"], m.get("codecs_dn", m["codecs"]), have_sha) != want:
                raise ValueError(
                    f"{args.out_dir}: L{sub_id:02d} s{s} was packed from other codes or another codec plan; "
                    "use a new --out-dir, or --no-resume to repack"
                )
        return True

    def _layer_files(sub_id: int) -> bool:
        exp_dir = args.out_dir / "experts"
        if args.sharding == "tp4_i":
            return (
                (exp_dir / f"layer_{sub_id:02d}.mckp.bh_tp4i.bin").exists()
                and (exp_dir / f"layer_{sub_id:02d}.mckp.bh_tp4i.json").exists()
                and (exp_dir / f"layer_{sub_id:02d}.mckp.json").exists()
            )
        return all(
            (exp_dir / f"layer_{sub_id:02d}_s{s}.mckp.bh_ep{chips}.bin").exists()
            and (exp_dir / f"layer_{sub_id:02d}_s{s}.mckp.bh_ep{chips}.json").exists()
            and (exp_dir / f"layer_{sub_id:02d}_s{s}.mckp.json").exists()
            for s in range(n_slices)
        )

    def _done_stats(sub_id: int) -> dict[str, Any]:
        # A resumed run must still count the layers packed earlier, or pack_meta.json undercounts the store.
        exp_dir = args.out_dir / "experts"
        if args.sharding == "tp4_i":
            tot_b = (exp_dir / f"layer_{sub_id:02d}.mckp.bh_tp4i.bin").stat().st_size
            s3 = json.loads((exp_dir / f"layer_{sub_id:02d}.mckp.json").read_text()).get("s3_count")
            return {"sublayer": sub_id, "skipped": True, "s3_count": s3, "per_chip_bytes": tot_b // chips}
        tot_b = sum((exp_dir / f"layer_{sub_id:02d}_s{s}.mckp.bh_ep{chips}.bin").stat().st_size for s in range(n_slices))
        s3 = json.loads((exp_dir / f"layer_{sub_id:02d}_s0.mckp.json").read_text()).get("s3_count")
        return {"sublayer": sub_id, "skipped": True, "s3_count": s3, "per_chip_bytes": tot_b // chips}

    def _need_store(sub_id: int) -> dict[str, Any] | None:
        if args.calib_codes is None:
            return None
        sha = _calib_sha(sub_id)
        return {**load_calib_store(args.calib_codes, sub_id, repo=args.source_model, n_slices=n_slices), "sha256": sha}

    pending_subs = [s for s in target_subs if not (resume and _layer_done(s))]
    print(f"[pack] {len(target_subs) - len(pending_subs)} already packed, {len(pending_subs)} to pack", flush=True)

    t_all = time.time()
    stats = [_done_stats(s) for s in target_subs if s not in pending_subs]
    use_prefetch = (args.http_url is not None) and args.calib_codes is None
    pf_pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
    next_fut = None
    if use_prefetch and pending_subs:
        next_fut = pf_pool.submit(src.get_tensors_batch, _layer_keys(pending_subs[0]))

    try:
        for idx, sub in enumerate(pending_subs):
            free_gib = shutil.disk_usage(args.out_dir).free / (1024**3)
            if free_gib < args.min_free_gib:
                raise OSError(f"{free_gib:.1f} GiB free before layer {sub}, --min-free-gib is {args.min_free_gib:g}")
            t_wait = 0.0
            raw_cur = None
            if use_prefetch:
                t_wait0 = time.time()
                raw_cur = next_fut.result()
                t_wait = time.time() - t_wait0
                if idx + 1 < len(pending_subs):
                    next_fut = pf_pool.submit(src.get_tensors_batch, _layer_keys(pending_subs[idx + 1]))
                else:
                    next_fut = None
            if args.sharding == "tp4_i":
                res = pack_moe_sublayer_tp4i(
                    src,
                    sub,
                    plan[sub],
                    args.out_dir,
                    H=H,
                    I_full=I_full,
                    E=E,
                    chips=chips,
                    banks=8,
                    dn_cpb=args.dn_cpb,
                    workers=args.workers,
                    resume=False,
                    prefetched=raw_cur,
                    calib_store=_need_store(sub),
                    codecs_dn=plan_dn.get(sub),
                )
            else:
                res = pack_moe_sublayer_ep4(
                    src,
                    sub,
                    plan[sub],
                    args.out_dir,
                    H=H,
                    I_full=I_full,
                    n_slices=n_slices,
                    E=E,
                    chips=chips,
                    banks=8,
                    dn_cpb=args.dn_cpb,
                    workers=args.workers,
                    resume=False,
                    prefetched=raw_cur,
                    calib_store=_need_store(sub),
                    codecs_dn=plan_dn.get(sub),
                )
            if args.calib_codes is not None and res.get("skipped") is None:
                res["calibrated"] = True
            res["fetch_wait_s"] = round(t_wait, 1)
            stats.append(res)
            print(
                f"  progress {idx + 1}/{len(pending_subs)} (wait={t_wait:.1f}s) | "
                f"elapsed={time.time() - t_all:.1f}s | free={free_gib:.1f} GiB",
                flush=True,
            )
    finally:
        if pf_pool is not None:
            pf_pool.shutdown(wait=False)

    stats.sort(key=lambda r: int(r["sublayer"]))
    tot_exp_chip = sum(int(r["per_chip_bytes"]) for r in stats)
    meta_out = {
        "source_model": args.source_model,
        **({"sharding": "tp4_i"} if args.sharding == "tp4_i" else {}),
        "chips": chips,
        "n_slices": n_slices,
        "dn_cpb": args.dn_cpb,
        "s3_frac": args.s3_frac,
        "imatrix_stats": str(args.imatrix_stats) if args.imatrix_stats else None,
        "codec_plan": str(args.codec_plan) if args.codec_plan else None,
        "calib_codes": str(args.calib_codes) if args.calib_codes else None,
        "experts_per_chip_bytes": tot_exp_chip,
        "experts_per_chip_gib": round(tot_exp_chip / (1024**3), 4),
        "layers": stats,
    }
    (args.out_dir / "pack_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(f"[PACK ALL DONE] {len(stats)} MoE layers | experts={tot_exp_chip / (1024**3):.4f} GiB/chip | {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
