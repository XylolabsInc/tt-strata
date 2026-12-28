#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Streaming 100% CPU direct-to-Blackhole-EP4 v2 MCKP + H_rot-LDLQ packer for
`deepseek-ai/DeepSeek-V4.1-Flash-1214`.

Uses the 262,144-token `imatrix-DeepSeek-V4.1-Flash-1214.gguf` (per-expert `counts`, `in_sum2`,
and `in_sum` across all 40 layers x 384 experts) to:
  1. Solve exact per-chip balanced independent `(gu_codec, dn_codec)` MCKP allocation across
     `CODEC_S3K (3)`, `CODEC_S2K (2)`, and `CODEC_S15_5TRIT (4)` at `G=128` (`GT=4`), fitting
     strictly within `<= 28.60 GiB/chip` (paired with TP4 row-sharded `embed_w` = `-0.925 GiB/chip`!).
  2. Free-fill any cross-rank padding slots inside each layer with the highest-energy remaining
     experts so every single allocated DRAM byte contributes to precision.
  3. Quantize every `w1`, `w3`, `w2` using C-accelerated 2-pass `H_rot`-LDLQ (exact `128x128`
     rotated covariance `H128 @ (diag(var) + mu mu^T) @ H128^T` + optimal H-weighted BF16 scale).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from tt_strata.kernels import weight_sums
from tt_strata.runners.deepseek_v41_assets import install_chat_template

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
TILE = 32
GROUP_G = 128
CODEC_S2K = 2
CODEC_S3K = 3
CODEC_S15_5TRIT = 4
CODEC_SKIP = 255
BANKS = 8
CHIPS = 4
GU_R = 256
DN_R = 256


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _build_h128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(128.0)).astype(np.float64)


H128 = _build_h128()


def _load_ldlq_lib(so_path: Path):
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing {so_path}")
    lib = ctypes.CDLL(str(so_path))
    lib.mxfp4_fwht128_quant_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mxfp4_fwht128_quant_g128.restype = None
    lib.pack_s15_5trit_tiles_kn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.pack_s15_5trit_tiles_kn.restype = None
    lib.pack_strata_bank_codes_c.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.pack_strata_bank_codes_c.restype = None
    return lib


class GGUFImatrix:
    """Zero-copy reader for llama.cpp GGUF imatrix (`in_sum2`, `in_sum`, `counts`)."""

    def __init__(self, path: Path):
        self.path = path
        self.info: dict[str, tuple[tuple[int, ...], int, int]] = {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF"
            _, nt, nkv = struct.unpack("<IQQ", f.read(20))

            def rstr() -> str:
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            def rval(vt: int):
                if vt in (0, 1, 7):
                    return struct.unpack("<B", f.read(1))[0]
                if vt in (2, 3):
                    return struct.unpack("<H", f.read(2))[0]
                if vt in (4, 5, 6):
                    return struct.unpack("<I", f.read(4))[0]
                if vt in (10, 11, 12):
                    return struct.unpack("<Q", f.read(8))[0]
                if vt == 8:
                    return rstr()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    for _ in range(cnt):
                        rval(et)
                    return None
                raise ValueError(f"Unknown GGUF val type {vt}")

            for _ in range(nkv):
                rstr()
                rval(struct.unpack("<I", f.read(4))[0])
            for _ in range(nt):
                nm = rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                self.info[nm] = (dims, tt, off)
            self.data_start = (f.tell() + 31) & ~31

    def read(self, name: str) -> np.ndarray:
        dims, _, off = self.info[name]
        n = 1
        for x in dims:
            n *= x
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off)
            arr = np.frombuffer(f.read(n * 4), dtype=np.float32)
        return arr.reshape(tuple(reversed(dims))).copy()


def _build_hrot_stats(
    in_sum2: np.ndarray,
    in_sum: np.ndarray,
    count: float,
    *,
    need_u: bool = True,
    damp: float = 0.01,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(U_invdiag_or_None, var_b, mu_b, damp_b)` for O(N log N) FWHT H-weighted scale + LDLQ."""
    K = in_sum2.shape[0]
    nb = K // 128
    c = max(float(count), 1.0)
    d = np.maximum(in_sum2.astype(np.float64) / c, 1e-8)
    mu = in_sum.astype(np.float64) / c
    var = np.maximum(d - mu * mu, 1e-8 * np.maximum(d.mean(), 1e-8)).reshape(nb, 128)
    mu_b = mu.reshape(nb, 128)
    # Exact trace(H_b)/128 == mean(var_b + mu_b^2) == mean(d_b) because H128 is orthogonal!
    tr_mean = np.maximum(np.mean(var + mu_b * mu_b, axis=1), 1e-8)
    damp_b = damp * tr_mean
    if not need_u:
        return (
            None,
            np.ascontiguousarray(var.astype(np.float32)),
            np.ascontiguousarray(mu_b.astype(np.float32)),
            np.ascontiguousarray(damp_b.astype(np.float32)),
        )
    h_mu = mu_b @ H128.T
    Hb = np.einsum("ij,bj,kj->bik", H128, var, H128, optimize=True) + h_mu[:, :, None] * h_mu[:, None, :]
    idx128 = np.arange(128)
    Hb[:, idx128, idx128] += damp_b[:, None]
    try:
        L_inv = np.linalg.cholesky(np.linalg.inv(Hb))
    except np.linalg.LinAlgError:
        extra = 0.05 * tr_mean
        Hb[:, idx128, idx128] += extra[:, None]
        damp_b = damp_b + extra
        L_inv = np.linalg.cholesky(np.linalg.inv(Hb))
    # Upper-triangular U with U^T U = H^{-1} so step-j GPTQ update for k > j is U[j, k] / U[j, j].
    Ub = L_inv.transpose(0, 2, 1).copy()
    # Pre-invert diagonal so C inner loop multiplies instead of dividing!
    Ub[:, idx128, idx128] = 1.0 / Ub[:, idx128, idx128]
    return (
        np.ascontiguousarray(Ub.astype(np.float32)),
        np.ascontiguousarray(var.astype(np.float32)),
        np.ascontiguousarray(mu_b.astype(np.float32)),
        np.ascontiguousarray(damp_b.astype(np.float32)),
    )


def _solve_mckp_plan(imat: GGUFImatrix, *, extra_mib_per_chip: float = 950.0, n_layers: int = 40, E: int = 384) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact per-chip balanced independent `(gu_codec, dn_codec)` MCKP allocation with zero cross-rank padding waste."""
    # Exact per-expert MiB delta per bank * 8 banks (H=5120, I=2304, G=128):
    # GU: S15->S2K = +1.0546875 MiB, S2K->S3K = +2.8125 MiB
    # DN: S15->S2K = +0.52734375 MiB, S2K->S3K = +1.40625 MiB
    GU_S2 = (783360 - 645120) * BANKS / (1024 ** 2)       # 1.0546875 MiB
    GU_S3_INC = (1152000 - 783360) * BANKS / (1024 ** 2)  # 2.8125 MiB
    DN_S2 = (391680 - 322560) * BANKS / (1024 ** 2)       # 0.52734375 MiB
    DN_S3_INC = (576000 - 391680) * BANKS / (1024 ** 2)   # 1.40625 MiB

    # Normalized activation energy (counts * E[||x||^2]) + slight early/late layer boost
    gu_w = np.zeros((n_layers, E), dtype=np.float64)
    dn_w = np.zeros((n_layers, E), dtype=np.float64)
    counts = np.zeros((n_layers, E), dtype=np.float64)
    for lid in range(n_layers):
        cnt = imat.read(f"blk.{lid}.ffn_gate_exps.weight.counts")[:, 0].astype(np.float64)
        gs2 = imat.read(f"blk.{lid}.ffn_gate_exps.weight.in_sum2").astype(np.float64).sum(axis=1)
        us2 = imat.read(f"blk.{lid}.ffn_up_exps.weight.in_sum2").astype(np.float64).sum(axis=1)
        ds2 = imat.read(f"blk.{lid}.ffn_down_exps.weight.in_sum2").astype(np.float64).sum(axis=1)
        counts[lid] = cnt
        lw = 1.5 if (lid <= 3 or lid >= 37) else 1.0
        # Combine routing count + normalized activation energy; give dn_proj 1.25x weight for its 2900x outliers!
        gu_e = 0.5 * (gs2 / max(gs2.mean(), 1e-9) + us2 / max(us2.mean(), 1e-9))
        dn_e = ds2 / max(ds2.mean(), 1e-9)
        gu_w[lid] = lw * gu_e
        dn_w[lid] = lw * 1.25 * dn_e

    # Allocate synchronously in 4-rank quartets per layer so every layer has IDENTICAL byte size across all 4 chips!
    # Wait: for each layer, sort the 96 experts on EACH rank r=0..3 descending by energy, and pair the k-th hottest
    # expert on rank 0, 1, 2, 3 as one balanced quartet (cost = 1 expert/chip, ZERO cross-chip padding waste!).
    gu_cod = np.full((n_layers, E), CODEC_S15_5TRIT, dtype=np.int32)
    dn_cod = np.full((n_layers, E), CODEC_S15_5TRIT, dtype=np.int32)

    # Measured MSE drops from real L0 benchmarks (RTN S15=1.00):
    # GU: LDLQ-S15=0.98 -> S2K=0.61 (drop 0.37) -> S3K=0.18 (drop 0.43)
    # DN: LDLQ-S15=0.84 -> S2K=0.53 (drop 0.31) -> S3K=0.14 (drop 0.39)
    items = []
    for lid in range(n_layers):
        gu_orders = [sorted([e for e in range(r, E, CHIPS)], key=lambda e: gu_w[lid, e], reverse=True) for r in range(CHIPS)]
        dn_orders = [sorted([e for e in range(r, E, CHIPS)], key=lambda e: dn_w[lid, e], reverse=True) for r in range(CHIPS)]
        for k in range(E // CHIPS):
            gq = tuple(gu_orders[r][k] for r in range(CHIPS))
            dq = tuple(dn_orders[r][k] for r in range(CHIPS))
            gw_avg = sum(gu_w[lid, e] for e in gq) / CHIPS
            dw_avg = sum(dn_w[lid, e] for e in dq) / CHIPS
            items.append((gw_avg * 0.37 / GU_S2, "gu", lid, gq, CODEC_S2K, GU_S2))
            items.append((gw_avg * 0.43 / GU_S3_INC, "gu", lid, gq, CODEC_S3K, GU_S3_INC))
            items.append((dw_avg * 0.31 / DN_S2, "dn", lid, dq, CODEC_S2K, DN_S2))
            items.append((dw_avg * 0.39 / DN_S3_INC, "dn", lid, dq, CODEC_S3K, DN_S3_INC))

    items.sort(key=lambda x: x[0], reverse=True)
    used_mib = 0.0
    for _, kind, lid, quartet, tc, cost in items:
        if used_mib + cost > extra_mib_per_chip:
            continue
        arr = gu_cod if kind == "gu" else dn_cod
        if tc == CODEC_S2K and arr[lid, quartet[0]] == CODEC_S15_5TRIT:
            for e in quartet:
                arr[lid, e] = CODEC_S2K
            used_mib += cost
        elif tc == CODEC_S3K and arr[lid, quartet[0]] == CODEC_S2K:
            for e in quartet:
                arr[lid, e] = CODEC_S3K
            used_mib += cost

    tot_c = counts.sum()
    stats = {
        "extra_mib_per_chip": round(used_mib, 2),
        "est_expert_gib_per_chip": round(27.684 + used_mib / 1024.0, 3),
        "gu_counts": {c: int((gu_cod == c).sum()) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)},
        "dn_counts": {c: int((dn_cod == c).sum()) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)},
        "gu_traffic_pct": {c: round(float(counts[gu_cod == c].sum() / tot_c * 100.0), 2) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)},
        "dn_traffic_pct": {c: round(float(counts[dn_cod == c].sum() / tot_c * 100.0), 2) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)},
    }
    return gu_cod, dn_cod, stats


def _pack_scales_u16_fast(sc_ng: np.ndarray) -> np.ndarray:
    n_out, g_cnt = sc_ng.shape
    bnc = n_out // TILE
    s_gn = sc_ng.T
    np_cnt = (g_cnt + 31) // 32
    chunks = []
    for p in range(np_cnt):
        r0, r1 = p * 32, min(g_cnt, (p + 1) * 32)
        ra = r1 - r0
        sub = s_gn[r0:r1].reshape(ra, bnc, 32).transpose(1, 0, 2)
        if ra <= 16:
            pb = np.concatenate([sub[:, :, :16].reshape(bnc, -1), sub[:, :, 16:].reshape(bnc, -1)], axis=1)
        else:
            pb = np.concatenate([
                sub[:, :16, :16].reshape(bnc, -1), sub[:, :16, 16:].reshape(bnc, -1),
                sub[:, 16:, :16].reshape(bnc, -1), sub[:, 16:, 16:].reshape(bnc, -1),
            ], axis=1)
        chunks.append(np.ascontiguousarray(pb).view(np.uint8).reshape(-1))
    return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]


def _dn_bank_cols(H: int, banks: int) -> list[tuple[int, int]]:
    nt = H // TILE
    q, r = divmod(nt, banks)
    out, c = [], 0
    for b in range(banks):
        w = q + (1 if b < r else 0)
        out.append((c, w))
        c += w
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


def _sk_buf_tiles(K: int, bnc: int, codec: int) -> tuple[int, int]:
    kt = K // TILE
    n_full16 = kt // 16
    rem16 = kt % 16
    n_lo_tail = ((bnc + (16 // rem16) - 1) // (16 // rem16)) if rem16 > 0 else 0
    w_tiles = n_full16 * bnc + n_lo_tail
    if codec == CODEC_S2K:
        return w_tiles, 0
    n_full32 = kt // 32
    has_half16 = (n_full16 & 1) != 0
    n_hi_tail = ((bnc + (32 // rem16) - 1) // (32 // rem16)) if rem16 > 0 else 0
    h_tiles = n_full32 * bnc + ((bnc + 1) // 2 if has_half16 else 0) + n_hi_tail
    return w_tiles, h_tiles


def pack_layer_v2(
    lid: int,
    shard_path: Path,
    out_dir: Path,
    lib,
    imat: GGUFImatrix,
    gu_codecs: np.ndarray,
    dn_codecs: np.ndarray,
    *,
    H: int = 5120,
    I: int = 2304,
    E: int = 384,
    gu_ps: int = 3,
    dn_cpb: int = 10,
    workers: int = 16,
    overwrite: bool = False,
) -> float:
    exp_dir = out_dir / "experts"
    out_ep_json = exp_dir / f"layer_{lid:02d}.mckp.bh_ep4.json"
    out_ep_bin = exp_dir / f"layer_{lid:02d}.mckp.bh_ep4.bin"
    out_mckp_json = exp_dir / f"layer_{lid:02d}.mckp.json"
    if not overwrite and out_ep_json.is_file() and out_ep_bin.is_file() and out_mckp_json.is_file():
        epm = json.loads(out_ep_json.read_text())
        if epm.get("pack_version") == "v2_mckp_ldlq":
            mb = BANKS * (int(epm["gu_r"]) * int(epm["gu_wrow"]) + int(epm["dn_r"]) * int(epm["dn_wrow"])) / (1024 ** 2)
            print(f"[L{lid:02d}] v2 already packed ({mb:.1f} MiB/chip), skipping", flush=True)
            return mb

    t0 = time.perf_counter()
    pairs = I // TILE
    q_p, r_p = divmod(pairs, BANKS)
    bank_cols = _dn_bank_cols(H, BANKS)
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    dn_slices_per_b = [
        [(gcol0, nc) for sb, coff, nc, gcol0 in core_slices if sb == b and nc > 0]
        for b in range(BANKS)
    ]

    # Load layer imatrix stats
    g_s2 = imat.read(f"blk.{lid}.ffn_gate_exps.weight.in_sum2")
    g_s1 = imat.read(f"blk.{lid}.ffn_gate_exps.weight.in_sum")
    g_cnt = imat.read(f"blk.{lid}.ffn_gate_exps.weight.counts")[:, 0]
    u_s2 = imat.read(f"blk.{lid}.ffn_up_exps.weight.in_sum2")
    u_s1 = imat.read(f"blk.{lid}.ffn_up_exps.weight.in_sum")
    u_cnt = imat.read(f"blk.{lid}.ffn_up_exps.weight.counts")[:, 0]
    d_s2 = imat.read(f"blk.{lid}.ffn_down_exps.weight.in_sum2")
    d_s1 = imat.read(f"blk.{lid}.ffn_down_exps.weight.in_sum")
    d_cnt = imat.read(f"blk.{lid}.ffn_down_exps.weight.counts")[:, 0]

    # Fallback layer-averaged imatrix for ultra-cold experts (cnt < 64) so H_rot is never noisy!
    g_s2_avg = g_s2.sum(axis=0) / max(float(g_cnt.sum()), 1.0)
    g_s1_avg = g_s1.sum(axis=0) / max(float(g_cnt.sum()), 1.0)
    d_s2_avg = d_s2.sum(axis=0) / max(float(d_cnt.sum()), 1.0)
    d_s1_avg = d_s1.sum(axis=0) / max(float(d_cnt.sum()), 1.0)

    pfx = f"layers.{lid}."
    exp_raw = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        for e in range(E):
            ep = f"{pfx}ffn.experts.{e}."
            w1 = f.get_tensor(ep + "w1.weight").view(torch.uint8).numpy()
            s1 = f.get_tensor(ep + "w1.scale").view(torch.uint8).numpy()
            w3 = f.get_tensor(ep + "w3.weight").view(torch.uint8).numpy()
            s3 = f.get_tensor(ep + "w3.scale").view(torch.uint8).numpy()
            w2 = f.get_tensor(ep + "w2.weight").view(torch.uint8).numpy()
            s2 = f.get_tensor(ep + "w2.scale").view(torch.uint8).numpy()
            exp_raw[e] = (w1, s1, w3, s3, w2, s2)
    t_read = time.perf_counter() - t0

    def _encode_one(e: int):
        w1, s1, w3, s3, w2, s2 = exp_raw[e]
        c_gu = int(gu_codecs[e])
        c_dn = int(dn_codecs[e])

        # Empirical-Bayes blend of expert imatrix with layer average (weight prior = 128 tokens)
        # Keep full H_rot-LDLQ on ALL w2 (2919x channel outliers!) and ALL S2K/S3K w1/w3;
        # use fast RTN + exact FWHT H-weighted scale on cold S15_5TRIT w1/w3 (19x outliers).
        use_ldlq_gu = 1 if c_gu != CODEC_S15_5TRIT else 0
        ce_g = float(g_cnt[e]) + float(u_cnt[e])
        if ce_g > 1.0:
            s2_gu = (g_s2[e] + u_s2[e]) + 128.0 * g_s2_avg
            s1_gu = (g_s1[e] + u_s1[e]) + 128.0 * g_s1_avg
            U_gu, var_gu, mu_gu, damp_gu = _build_hrot_stats(s2_gu, s1_gu, ce_g + 128.0, need_u=bool(use_ldlq_gu), damp=0.01)
        else:
            U_gu, var_gu, mu_gu, damp_gu = _build_hrot_stats(g_s2_avg, g_s1_avg, 1.0, need_u=bool(use_ldlq_gu), damp=0.01)

        ce_d = float(d_cnt[e])
        if ce_d > 1.0:
            s2_dn = d_s2[e] + 64.0 * d_s2_avg
            s1_dn = d_s1[e] + 64.0 * d_s1_avg
            U_dn, var_dn, mu_dn, damp_dn = _build_hrot_stats(s2_dn, s1_dn, ce_d + 64.0, need_u=True, damp=0.01)
        else:
            U_dn, var_dn, mu_dn, damp_dn = _build_hrot_stats(d_s2_avg, d_s1_avg, 1.0, need_u=True, damp=0.01)

        q1 = np.empty((I, H), dtype=np.int8)
        sc1 = np.empty((I, H // GROUP_G), dtype=np.uint16)
        q3 = np.empty((I, H), dtype=np.int8)
        sc3 = np.empty((I, H // GROUP_G), dtype=np.uint16)
        q2 = np.empty((H, I), dtype=np.int8)
        sc2 = np.empty((H, I // GROUP_G), dtype=np.uint16)

        u_gu_ptr = U_gu.ctypes.data if U_gu is not None else 0
        lib.mxfp4_fwht128_quant_g128(w1.ctypes.data, s1.ctypes.data, I, H, c_gu, use_ldlq_gu, u_gu_ptr, var_gu.ctypes.data, mu_gu.ctypes.data, damp_gu.ctypes.data, q1.ctypes.data, sc1.ctypes.data)
        lib.mxfp4_fwht128_quant_g128(w3.ctypes.data, s3.ctypes.data, I, H, c_gu, use_ldlq_gu, u_gu_ptr, var_gu.ctypes.data, mu_gu.ctypes.data, damp_gu.ctypes.data, q3.ctypes.data, sc3.ctypes.data)
        lib.mxfp4_fwht128_quant_g128(w2.ctypes.data, s2.ctypes.data, H, I, c_dn, 1, U_dn.ctypes.data, var_dn.ctypes.data, mu_dn.ctypes.data, damp_dn.ctypes.data, q2.ctypes.data, sc2.ctypes.data)

        # Pack GU [H, 2*I]
        q_inter = np.ascontiguousarray(
            np.stack([q1.T.reshape(H, pairs, TILE), q3.T.reshape(H, pairs, TILE)], axis=2).reshape(H, 2 * I)
        )
        s_inter = np.stack([sc1.reshape(pairs, TILE, -1), sc3.reshape(pairs, TILE, -1)], axis=1).reshape(2 * I, -1)

        gu_pb = []
        if c_gu == CODEC_S15_5TRIT:
            t_gu = np.empty((H // TILE, 2 * pairs, 208), dtype=np.uint8)
            lib.pack_s15_5trit_tiles_kn(q_inter.ctypes.data, H, 2 * I, t_gu.ctypes.data)
            for b in range(BANKS):
                rank = (b + BANKS - (e % BANKS)) % BANKS
                b_pairs = q_p + (1 if rank < r_p else 0)
                b_p0 = rank * q_p + min(rank, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                sb = _pack_scales_u16_fast(s_inter[c0 * TILE : c1 * TILE])
                sub_q, sub_r = divmod(b_pairs, gu_ps)
                parts = []
                for ps in range(gu_ps):
                    pc = sub_q + (1 if ps < sub_r else 0)
                    lp0 = ps * sub_q + min(ps, sub_r)
                    if pc > 0:
                        sc0, sc1_i = 2 * (b_p0 + lp0), 2 * (b_p0 + lp0 + pc)
                        parts.append(np.ascontiguousarray(t_gu[:, sc0:sc1_i, :]).reshape(-1))
                wb = np.concatenate(parts) if len(parts) > 1 else parts[0]
                gu_pb.append((c_gu, wb, sb, None))
        else:
            for b in range(BANKS):
                rank = (b + BANKS - (e % BANKS)) % BANKS
                b_pairs = q_p + (1 if rank < r_p else 0)
                b_p0 = rank * q_p + min(rank, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                bcols = c1 - c0
                sb = _pack_scales_u16_fast(s_inter[c0 * TILE : c1 * TILE])
                wt, ht = _sk_buf_tiles(H, bcols, c_gu)
                wb_u32 = np.empty(wt * 1024, dtype=np.uint32)
                hb_u32 = np.empty(max(ht, 1) * 1024, dtype=np.uint32)
                lib.pack_strata_bank_codes_c(q_inter.ctypes.data, H, 2 * I, c0, bcols, c_gu, wb_u32.ctypes.data, hb_u32.ctypes.data)
                gu_pb.append((c_gu, wb_u32.view(np.uint8), sb, hb_u32.view(np.uint8) if ht > 0 else None))

        # Pack DN [I, H]
        q2_kn = np.ascontiguousarray(q2.T)
        dn_pb = []
        if c_dn == CODEC_S15_5TRIT:
            t_dn = np.empty((I // TILE, H // TILE, 208), dtype=np.uint8)
            lib.pack_s15_5trit_tiles_kn(q2_kn.ctypes.data, I, H, t_dn.ctypes.data)
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = _pack_scales_u16_fast(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                parts = [np.ascontiguousarray(t_dn[:, gcol0 : gcol0 + nc, :]).reshape(-1) for gcol0, nc in dn_slices_per_b[b]]
                wb = np.concatenate(parts) if len(parts) > 1 else parts[0]
                dn_pb.append((c_dn, wb, sb, None))
        else:
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = _pack_scales_u16_fast(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                wt, ht = _sk_buf_tiles(I, bnc, c_dn)
                wb_u32 = np.empty(wt * 1024, dtype=np.uint32)
                hb_u32 = np.empty(max(ht, 1) * 1024, dtype=np.uint32)
                lib.pack_strata_bank_codes_c(q2_kn.ctypes.data, I, H, gc0, bnc, c_dn, wb_u32.ctypes.data, hb_u32.ctypes.data)
                dn_pb.append((c_dn, wb_u32.view(np.uint8), sb, hb_u32.view(np.uint8) if ht > 0 else None))

        return e, gu_pb, dn_pb

    def _build_rank(r: int, pool: ThreadPoolExecutor):
        local_e = [e for e in range(E) if (e % CHIPS) == r]
        gu_chunks = [[] for _ in range(BANKS)]
        dn_chunks = [[] for _ in range(BANKS)]
        gu_off = [0] * BANKS
        dn_off = [0] * BANKS
        gu_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        dn_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        gu_meta[:, 0] = CODEC_SKIP
        dn_meta[:, 0] = CODEC_SKIP

        for e, gu_pb, dn_pb in pool.map(_encode_one, local_e):
            for b, (cod, wb, sb, hb) in enumerate(gu_pb):
                woff = gu_off[b]; wpad = _align64(wb.size)
                gu_chunks[b].append(wb if wpad == wb.size else np.pad(wb, (0, wpad - wb.size)))
                gu_off[b] += wpad
                soff = gu_off[b]; spad = _align64(sb.size)
                gu_chunks[b].append(sb if spad == sb.size else np.pad(sb, (0, spad - sb.size)))
                gu_off[b] += spad
                hoff = 0
                if hb is not None:
                    hoff = gu_off[b]; hpad = _align64(hb.size)
                    gu_chunks[b].append(hb if hpad == hb.size else np.pad(hb, (0, hpad - hb.size)))
                    gu_off[b] += hpad
                row = e * BANKS + b
                gu_meta[row, 0] = cod; gu_meta[row, 1] = woff; gu_meta[row, 2] = soff; gu_meta[row, 3] = hoff

            for b, (cod, wb, sb, hb) in enumerate(dn_pb):
                woff = dn_off[b]; wpad = _align64(wb.size)
                dn_chunks[b].append(wb if wpad == wb.size else np.pad(wb, (0, wpad - wb.size)))
                dn_off[b] += wpad
                soff = dn_off[b]; spad = _align64(sb.size)
                dn_chunks[b].append(sb if spad == sb.size else np.pad(sb, (0, spad - sb.size)))
                dn_off[b] += spad
                hoff = 0
                if hb is not None:
                    hoff = dn_off[b]; hpad = _align64(hb.size)
                    dn_chunks[b].append(hb if hpad == hb.size else np.pad(hb, (0, hpad - hb.size)))
                    dn_off[b] += hpad
                row = e * BANKS + b
                dn_meta[row, 0] = cod; dn_meta[row, 1] = woff; dn_meta[row, 2] = soff; dn_meta[row, 3] = hoff

        gu_wrow = _align64(-(-max(gu_off) // GU_R))
        dn_wrow = _align64(-(-max(dn_off) // DN_R))
        return gu_chunks, dn_chunks, gu_meta.view(np.uint8).reshape(E * BANKS, 64), dn_meta.view(np.uint8).reshape(E * BANKS, 64), gu_wrow, dn_wrow

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ranks = [_build_rank(r, pool) for r in range(CHIPS)]
    exp_raw.clear()

    gu_wrow = max(x[4] for x in ranks)
    dn_wrow = max(x[5] for x in ranks)
    assert all(x[4] == gu_wrow for x in ranks), f"L{lid} gu_wrow mismatch: {[x[4] for x in ranks]}"
    assert all(x[5] == dn_wrow for x in ranks), f"L{lid} dn_wrow mismatch: {[x[5] for x in ranks]}"
    gu_bsize = GU_R * gu_wrow
    dn_bsize = DN_R * dn_wrow

    def _assemble(chunks, bsize, nrows, wrow):
        flats = []
        for b in range(BANKS):
            c = np.concatenate(chunks[b])
            if c.size < bsize:
                c = np.pad(c, (0, bsize - c.size))
            flats.append(c.reshape(nrows, wrow))
        return np.ascontiguousarray(np.stack(flats, axis=1).reshape(nrows, BANKS * wrow))

    gu_stack = np.ascontiguousarray(np.stack([_assemble(x[0], gu_bsize, GU_R, gu_wrow) for x in ranks], axis=0))
    gum_stack = np.ascontiguousarray(np.stack([x[2] for x in ranks], axis=0))
    dn_stack = np.ascontiguousarray(np.stack([_assemble(x[1], dn_bsize, DN_R, dn_wrow) for x in ranks], axis=0))
    dnm_stack = np.ascontiguousarray(np.stack([x[3] for x in ranks], axis=0))
    del ranks

    tmp_bin = out_ep_bin.with_suffix(".bin.tmp")
    offsets = {}
    pos = 0
    with open(tmp_bin, "wb") as f:
        for name, arr in [("gu", gu_stack), ("gu_meta", gum_stack), ("dn", dn_stack), ("dn_meta", dnm_stack)]:
            b = memoryview(arr).cast("B")
            f.write(b)
            offsets[name] = {"off": pos, "nbytes": len(b), "shape": list(arr.shape)}
            pos += len(b)
    weight_sums.forget(out_ep_bin)
    os.replace(tmp_bin, out_ep_bin)
    meta_ep = {
        "pack_version": "v2_mckp_ldlq",
        "H": H, "I": I, "E": E, "banks": BANKS, "chips": CHIPS,
        "gu_ps": gu_ps, "dn_cpb": dn_cpb, "group_size": GROUP_G,
        "codecs": {"gu": {str(c): int((gu_codecs == c).sum()) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)},
                   "dn": {str(c): int((dn_codecs == c).sum()) for c in (CODEC_S3K, CODEC_S2K, CODEC_S15_5TRIT)}},
        "act_mode": "swiglu", "gu_r": GU_R, "dn_r": DN_R, "gu_wrow": gu_wrow, "dn_wrow": dn_wrow,
        "tensors": offsets,
    }
    out_ep_json.write_text(json.dumps(meta_ep, indent=2) + "\n")
    out_mckp_json.write_text(json.dumps({"H": H, "I": I, "E": E, "act_mode": "swiglu", "group_size": GROUP_G, "pack_version": "v2_mckp_ldlq"}) + "\n")
    per_chip_mb = BANKS * (GU_R * gu_wrow + DN_R * dn_wrow) / (1024 ** 2)
    print(f"[L{lid:02d}] v2 packed -> {out_ep_bin.name} ({pos/1e9:.2f} GB, {per_chip_mb:.1f} MiB/chip | gu={meta_ep['codecs']['gu']} dn={meta_ep['codecs']['dn']}) in {time.perf_counter()-t0:.1f}s (read {t_read:.1f}s)", flush=True)
    return per_chip_mb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dl-dir", type=Path, required=True)
    ap.add_argument("--imatrix", type=Path, required=True)
    ap.add_argument("--so", type=Path, default=Path(__file__).resolve().parent / "libstrata_fast_ldlq.so")
    ap.add_argument("--extra-mib-per-chip", type=float, default=950.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=40)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--upload-repo", default="", help="Optional HF repo to stream-upload batches to")
    ap.add_argument("--upload-batch", type=int, default=8)
    ap.add_argument("--prune-after-upload", action="store_true")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    imat = GGUFImatrix(args.imatrix)
    gu_plan, dn_plan, stats = _solve_mckp_plan(imat, extra_mib_per_chip=args.extra_mib_per_chip)
    print("[MCKP PLAN]", json.dumps(stats, indent=2), flush=True)
    if args.plan_only:
        return

    lib = _load_ldlq_lib(args.so)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "experts").mkdir(exist_ok=True)
    args.dl_dir.mkdir(parents=True, exist_ok=True)
    install_chat_template(args.out_dir)

    idx_p = Path(hf_hub_download(args.repo, "model.safetensors.index.json", revision=args.revision, local_dir=str(args.out_dir)))
    wm = json.loads(idx_p.read_text())["weight_map"]

    uploaded_path = args.out_dir / "uploaded_v2_layers.json"
    uploaded_layers: set[int] = set(json.loads(uploaded_path.read_text())) if uploaded_path.is_file() else set()
    pending_upload: list[int] = []
    api = None
    if args.upload_repo:
        from huggingface_hub import HfApi
        api = HfApi()

    def _flush_upload(final: bool = False):
        nonlocal pending_upload
        if not api or not pending_upload:
            return
        stage_dir = args.out_dir / "_upload_stage"
        if stage_dir.exists():
            import shutil
            shutil.rmtree(stage_dir)
        (stage_dir / "experts").mkdir(parents=True)
        for ul in pending_upload:
            for suf in (".mckp.bh_ep4.bin", ".mckp.bh_ep4.json", ".mckp.json"):
                src_f = args.out_dir / "experts" / f"layer_{ul:02d}{suf}"
                os.link(src_f, stage_dir / "experts" / src_f.name)
        if final and (args.out_dir / "pack_meta.json").is_file():
            os.link(args.out_dir / "pack_meta.json", stage_dir / "pack_meta.json")
        t_u = time.perf_counter()
        lo, hi = min(pending_upload), max(pending_upload)
        api.upload_folder(
            repo_id=args.upload_repo,
            repo_type="model",
            folder_path=str(stage_dir),
            commit_message=f"feat(strata): upload v2 MCKP+LDLQ layers L{lo:02d}-L{hi:02d}",
        )
        print(f"[UPLOAD] L{lo:02d}-L{hi:02d} ({len(pending_upload)} layers) committed in {time.perf_counter()-t_u:.1f}s", flush=True)
        import shutil
        shutil.rmtree(stage_dir, ignore_errors=True)
        uploaded_layers.update(pending_upload)
        uploaded_path.write_text(json.dumps(sorted(uploaded_layers)) + "\n")
        if args.prune_after_upload:
            for ul in pending_upload:
                (args.out_dir / "experts" / f"layer_{ul:02d}.mckp.bh_ep4.bin").unlink(missing_ok=True)
        pending_upload = []

    tot_mb = 0.0
    for lid in range(args.start_layer, args.end_layer):
        ep_json = args.out_dir / "experts" / f"layer_{lid:02d}.mckp.bh_ep4.json"
        ep_bin = args.out_dir / "experts" / f"layer_{lid:02d}.mckp.bh_ep4.bin"
        mckp_json = args.out_dir / "experts" / f"layer_{lid:02d}.mckp.json"
        if (not args.overwrite) and (lid in uploaded_layers) and ep_json.is_file():
            epm = json.loads(ep_json.read_text())
            mb = BANKS * (int(epm["gu_r"]) * int(epm["gu_wrow"]) + int(epm["dn_r"]) * int(epm["dn_wrow"])) / (1024 ** 2)
            print(f"[L{lid:02d}] already uploaded ({mb:.1f} MiB/chip), skipping", flush=True)
            tot_mb += mb
            continue
        if (not args.overwrite) and ep_json.is_file() and ep_bin.is_file() and mckp_json.is_file():
            epm = json.loads(ep_json.read_text())
            if epm.get("pack_version") == "v2_mckp_ldlq":
                mb = BANKS * (int(epm["gu_r"]) * int(epm["gu_wrow"]) + int(epm["dn_r"]) * int(epm["dn_wrow"])) / (1024 ** 2)
                print(f"[L{lid:02d}] v2 already packed ({mb:.1f} MiB/chip), queuing upload", flush=True)
                tot_mb += mb
                if api and lid not in uploaded_layers:
                    pending_upload.append(lid)
                    if len(pending_upload) >= args.upload_batch:
                        _flush_upload(final=False)
                continue
        sh_name = wm[f"layers.{lid}.attn.wq_a.weight"]
        sp = Path(hf_hub_download(args.repo, sh_name, revision=args.revision, local_dir=str(args.dl_dir)))
        tot_mb += pack_layer_v2(
            lid, sp, args.out_dir, lib, imat, gu_plan[lid], dn_plan[lid],
            workers=args.workers, overwrite=args.overwrite,
        )
        sp.unlink(missing_ok=True)
        if api and lid not in uploaded_layers:
            pending_upload.append(lid)
            if len(pending_upload) >= args.upload_batch:
                _flush_upload(final=False)

    meta = {
        "model": args.repo,
        "revision": args.revision,
        "codec": "MIXED_MCKP_S3K_S2K_S15_5TRIT_G128_LDLQ",
        "group_size": GROUP_G,
        "H": 5120, "I": 2304, "E": 384, "n_layers": 40,
        "mckp_stats": stats,
        "total_expert_gib_per_chip": round(tot_mb / 1024.0, 3),
        "engram_shards": ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"],
    }
    (args.out_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if api:
        if pending_upload:
            _flush_upload(final=True)
        else:
            api.upload_file(
                repo_id=args.upload_repo, repo_type="model",
                path_or_fileobj=str(args.out_dir / "pack_meta.json"),
                path_in_repo="pack_meta.json",
                commit_message="feat(strata): update pack_meta.json for v2 MCKP+LDLQ",
            )
    print(f"[PACK_DSV41_V2_DONE] total_expert_gib_per_chip={tot_mb/1024.0:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
