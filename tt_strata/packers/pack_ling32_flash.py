#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Streaming 100% CPU direct-to-Blackhole-EP4 packer for `inclusionAI/Ling-3.2-flash`
(`bailing_moe_v3_vl` / `bailing_hybrid`, 72L = 4 dense + 68 MoE, H=4096, I_dense=10240,
I_moe=1280, E=512 top-8, 63 KDA + 9 MLA, G=128 mixed CODEC_S2K + CODEC_S15_5TRIT).

Fits cleanly on 4-chip QuietBox 2 Blackhole (`31.34 GiB/chip <= 31.86 GiB/chip`) with:
  - TP4 row-sharded `word_embeddings` (`0.300 GiB/chip`)
  - TP4 `STRATA_KDA_FMT=bfp4` KDA (`1.661 GiB/chip`) + BFP8 MLA/dense/shared/lm_head (`1.136 GiB/chip`)
  - EP4 mixed `CODEC_S2K` (early/late armor: `dn` L04..07 & L68..71, `gu` L04 & L71) +
    `CODEC_S15_5TRIT` (`G=128`, 205+3 bit-exact 5-trit) across all 68 MoE layers (`28.243 GiB/chip`).
Streams 1-2 shards (~10-20 GB) at a time with peak local disk < 35 GiB!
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
import shutil
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib

REPO = "inclusionAI/Ling-3.2-flash"
REV = "e3042e5f03c61d012b1574a0956bb03b16f464fc"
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
H_DIM = 4096
I_MOE = 1280
E_TOT = 512
N_LAYERS = 72
FIRST_MOE = 4
GU_PS = 2
DN_CPB = 8

S2K_DN_LAYERS = {4, 5, 6, 7, 68, 69, 70, 71}
S2K_GU_LAYERS = {4, 71}


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _load_lib(so_path: Path):
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing {so_path}")
    lib = ctypes.CDLL(str(so_path))
    lib.fp8_b128_fwht128_quant_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fp8_b128_fwht128_quant_g128.restype = None
    lib.pack_s15_5trit_tiles_kn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.pack_s15_5trit_tiles_kn.restype = None
    lib.pack_strata_bank_codes_c.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.pack_strata_bank_codes_c.restype = None
    return lib


def _fp8_e4m3_lut() -> np.ndarray:
    u = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    return np.ascontiguousarray(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))


def _dequant_fp8_b128(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    rows, cols = w.shape
    wf = w.float()
    sf = scale_inv.float()
    rb, cb = sf.shape
    sc_exp = sf.repeat_interleave(128, dim=0)[:rows].repeat_interleave(128, dim=1)[:, :cols]
    return (wf * sc_exp).to(torch.bfloat16).contiguous()


def _pack_q8_g32(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tf = t.float()
    sh = tf.shape
    assert sh[-1] % 32 == 0, sh
    g = tf.reshape(*sh[:-1], sh[-1] // 32, 32)
    sc = g.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    q = torch.round(g / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(sh).contiguous()
    return q, sc.to(torch.bfloat16).contiguous()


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


def pack_dense_q8(out_dir: Path, dl_dir: Path, wm: dict[str, str], repo: str, rev: str) -> None:
    dense_dir = out_dir / "dense_q8"
    dense_dir.mkdir(parents=True, exist_ok=True)
    if (dense_dir / "global.safetensors").is_file() and (dense_dir / f"layer_{N_LAYERS - 1:02d}.safetensors").is_file():
        print("[DENSE] dense_q8 already packed, skipping", flush=True)
        return

    t0 = time.perf_counter()
    need_shards = sorted({
        sh for k, sh in wm.items()
        if not k.startswith("model.visual.") and not k.startswith("linear_proj.") and ".experts." not in k
    })
    print(f"[DENSE] Downloading {len(need_shards)} dense shards: {need_shards}", flush=True)
    handles = {}
    for sh in need_shards:
        p = Path(hf_hub_download(repo, sh, revision=rev, local_dir=str(dl_dir)))
        handles[sh] = safe_open(str(p), framework="pt", device="cpu")

    def get_bf16(k: str) -> torch.Tensor:
        t = handles[wm[k]].get_tensor(k)
        sk = k + "_scale_inv"
        if t.dtype == torch.float8_e4m3fn and sk in wm:
            sc = handles[wm[sk]].get_tensor(sk)
            return _dequant_fp8_b128(t, sc)
        return t

    # Global tensors (word_embeddings, norm, lm_head)
    g_out: dict[str, torch.Tensor] = {}
    for gk in ("model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"):
        t = get_bf16(gk)
        if t.ndim == 2 and t.numel() >= 1_000_000 and (t.shape[-1] % 32 == 0):
            q, s = _pack_q8_g32(t)
            g_out[gk + ".q8"] = q
            g_out[gk + ".q8_s"] = s
        else:
            g_out[gk] = t.contiguous()
    save_file(g_out, str(dense_dir / "global.safetensors"))
    del g_out
    print(f"[DENSE] global.safetensors saved ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Per-layer non-expert tensors
    for lid in range(N_LAYERS):
        pfx = f"model.layers.{lid}."
        l_keys = sorted(
            k for k in wm
            if k.startswith(pfx) and ".experts." not in k and not k.endswith("_scale_inv")
        )
        l_out: dict[str, torch.Tensor] = {}
        for k in l_keys:
            t = get_bf16(k)
            keep_exact = any(
                k.endswith(s) for s in (
                    "layernorm.weight", "o_norm.weight", "A_log", "dt_bias",
                    "conv1d.weight", "b_proj.weight", "gate.weight", "gate.expert_bias",
                )
            ) or (".attention.g_proj.weight" in k and t.shape[0] <= 128)
            if (not keep_exact) and t.ndim == 2 and t.shape[-1] % 32 == 0 and t.numel() >= 262_144:
                q, s = _pack_q8_g32(t)
                l_out[k + ".q8"] = q
                l_out[k + ".q8_s"] = s
            else:
                l_out[k] = t.contiguous()
        save_file(l_out, str(dense_dir / f"layer_{lid:02d}.safetensors"))
        if (lid + 1) % 18 == 0 or lid == N_LAYERS - 1:
            print(f"[DENSE] layer_{lid:02d}.safetensors saved ({time.perf_counter() - t0:.1f}s)", flush=True)
    handles.clear()
    # Delete shard 1 right away (no experts live in shard 1!)
    sh1 = dl_dir / "model-00001-of-00054.safetensors"
    if sh1.is_file():
        sh1.unlink()
        print("[DENSE] Deleted model-00001-of-00054.safetensors", flush=True)


def pack_moe_layer(
    lid: int,
    shard_paths: dict[str, Path],
    wm: dict[str, str],
    out_dir: Path,
    lib,
    fp8_lut: np.ndarray,
    *,
    workers: int = 16,
    overwrite: bool = False,
) -> float:
    exp_dir = out_dir / "experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_ep_json = exp_dir / f"layer_{lid:02d}.mckp.bh_ep4.json"
    out_ep_bin = exp_dir / f"layer_{lid:02d}.mckp.bh_ep4.bin"
    out_mckp_json = exp_dir / f"layer_{lid:02d}.mckp.json"
    if not overwrite and out_ep_json.is_file() and out_ep_bin.is_file() and out_mckp_json.is_file():
        epm = json.loads(out_ep_json.read_text())
        mb = BANKS * (int(epm["gu_r"]) * int(epm["gu_wrow"]) + int(epm["dn_r"]) * int(epm["dn_wrow"])) / (1024 ** 2)
        print(f"[L{lid:02d}] already packed ({mb:.1f} MiB/chip), skipping", flush=True)
        return mb

    t0 = time.perf_counter()
    c_gu = CODEC_S2K if lid in S2K_GU_LAYERS else CODEC_S15_5TRIT
    c_dn = CODEC_S2K if lid in S2K_DN_LAYERS else CODEC_S15_5TRIT
    pairs = I_MOE // TILE
    q_p, r_p = divmod(pairs, BANKS)
    bank_cols = _dn_bank_cols(H_DIM, BANKS)
    core_slices = _dn_core_slices(bank_cols, DN_CPB)
    dn_slices_per_b = [
        [(gcol0, nc) for sb, _coff, nc, gcol0 in core_slices if sb == b and nc > 0]
        for b in range(BANKS)
    ]

    handles = {sh: safe_open(str(p), framework="pt", device="cpu") for sh, p in shard_paths.items()}
    exp_raw = {}
    pfx = f"model.layers.{lid}.mlp.experts."
    for e in range(E_TOT):
        ep = f"{pfx}{e}."
        def _rd(name):
            k = ep + name
            return handles[wm[k]].get_tensor(k)
        wg = _rd("gate_proj.weight").view(torch.uint8).numpy()
        sg = _rd("gate_proj.weight_scale_inv").float().numpy()
        wu = _rd("up_proj.weight").view(torch.uint8).numpy()
        su = _rd("up_proj.weight_scale_inv").float().numpy()
        wd = _rd("down_proj.weight").view(torch.uint8).numpy()
        sd = _rd("down_proj.weight_scale_inv").float().numpy()
        exp_raw[e] = (wg, sg, wu, su, wd, sd)
    handles.clear()
    t_read = time.perf_counter() - t0

    def _encode_one(e: int):
        wg, sg, wu, su, wd, sd = exp_raw[e]
        q1 = np.empty((I_MOE, H_DIM), dtype=np.int8)
        sc1 = np.empty((I_MOE, H_DIM // GROUP_G), dtype=np.uint16)
        q3 = np.empty((I_MOE, H_DIM), dtype=np.int8)
        sc3 = np.empty((I_MOE, H_DIM // GROUP_G), dtype=np.uint16)
        q2 = np.empty((H_DIM, I_MOE), dtype=np.int8)
        sc2 = np.empty((H_DIM, I_MOE // GROUP_G), dtype=np.uint16)

        lib.fp8_b128_fwht128_quant_g128(wg.ctypes.data, sg.ctypes.data, fp8_lut.ctypes.data, I_MOE, H_DIM, c_gu, q1.ctypes.data, sc1.ctypes.data)
        lib.fp8_b128_fwht128_quant_g128(wu.ctypes.data, su.ctypes.data, fp8_lut.ctypes.data, I_MOE, H_DIM, c_gu, q3.ctypes.data, sc3.ctypes.data)
        lib.fp8_b128_fwht128_quant_g128(wd.ctypes.data, sd.ctypes.data, fp8_lut.ctypes.data, H_DIM, I_MOE, c_dn, q2.ctypes.data, sc2.ctypes.data)

        q_inter = np.ascontiguousarray(
            np.stack([q1.T.reshape(H_DIM, pairs, TILE), q3.T.reshape(H_DIM, pairs, TILE)], axis=2).reshape(H_DIM, 2 * I_MOE)
        )
        s_inter = np.stack([sc1.reshape(pairs, TILE, -1), sc3.reshape(pairs, TILE, -1)], axis=1).reshape(2 * I_MOE, -1)

        gu_pb = []
        if c_gu == CODEC_S15_5TRIT:
            t_gu = np.empty((H_DIM // TILE, 2 * pairs, 208), dtype=np.uint8)
            lib.pack_s15_5trit_tiles_kn(q_inter.ctypes.data, H_DIM, 2 * I_MOE, t_gu.ctypes.data)
            for b in range(BANKS):
                rank = (b + BANKS - (e % BANKS)) % BANKS
                b_pairs = q_p + (1 if rank < r_p else 0)
                b_p0 = rank * q_p + min(rank, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                sb = _pack_scales_u16_fast(s_inter[c0 * TILE : c1 * TILE])
                sub_q, sub_r = divmod(b_pairs, GU_PS)
                parts = []
                for ps in range(GU_PS):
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
                wt, ht = _sk_buf_tiles(H_DIM, bcols, c_gu)
                wb_u32 = np.empty(wt * 1024, dtype=np.uint32)
                hb_u32 = np.empty(max(ht, 1) * 1024, dtype=np.uint32)
                lib.pack_strata_bank_codes_c(q_inter.ctypes.data, H_DIM, 2 * I_MOE, c0, bcols, c_gu, wb_u32.ctypes.data, hb_u32.ctypes.data)
                gu_pb.append((c_gu, wb_u32.view(np.uint8), sb, hb_u32.view(np.uint8) if ht > 0 else None))

        q2_kn = np.ascontiguousarray(q2.T)
        dn_pb = []
        if c_dn == CODEC_S15_5TRIT:
            t_dn = np.empty((I_MOE // TILE, H_DIM // TILE, 208), dtype=np.uint8)
            lib.pack_s15_5trit_tiles_kn(q2_kn.ctypes.data, I_MOE, H_DIM, t_dn.ctypes.data)
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = _pack_scales_u16_fast(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                parts = [np.ascontiguousarray(t_dn[:, gcol0 : gcol0 + nc, :]).reshape(-1) for gcol0, nc in dn_slices_per_b[b]]
                wb = np.concatenate(parts) if len(parts) > 1 else parts[0]
                dn_pb.append((c_dn, wb, sb, None))
        else:
            for b, (gc0, bnc) in enumerate(bank_cols):
                sb = _pack_scales_u16_fast(sc2[gc0 * TILE : (gc0 + bnc) * TILE])
                wt, ht = _sk_buf_tiles(I_MOE, bnc, c_dn)
                wb_u32 = np.empty(wt * 1024, dtype=np.uint32)
                hb_u32 = np.empty(max(ht, 1) * 1024, dtype=np.uint32)
                lib.pack_strata_bank_codes_c(q2_kn.ctypes.data, I_MOE, H_DIM, gc0, bnc, c_dn, wb_u32.ctypes.data, hb_u32.ctypes.data)
                dn_pb.append((c_dn, wb_u32.view(np.uint8), sb, hb_u32.view(np.uint8) if ht > 0 else None))

        return e, gu_pb, dn_pb

    def _build_rank(r: int, pool: ThreadPoolExecutor):
        local_e = [e for e in range(E_TOT) if (e % CHIPS) == r]
        gu_chunks = [[] for _ in range(BANKS)]
        dn_chunks = [[] for _ in range(BANKS)]
        gu_off = [0] * BANKS
        dn_off = [0] * BANKS
        gu_meta = np.zeros((E_TOT * BANKS, 16), dtype=np.uint32)
        dn_meta = np.zeros((E_TOT * BANKS, 16), dtype=np.uint32)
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
        return gu_chunks, dn_chunks, gu_meta.view(np.uint8).reshape(E_TOT * BANKS, 64), dn_meta.view(np.uint8).reshape(E_TOT * BANKS, 64), gu_wrow, dn_wrow

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ranks = [_build_rank(r, pool) for r in range(CHIPS)]
    exp_raw.clear()

    gu_wrow = max(x[4] for x in ranks)
    dn_wrow = max(x[5] for x in ranks)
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
    os.replace(tmp_bin, out_ep_bin)
    meta_ep = {
        "pack_version": "ling32_flash_v1_mixed_s2k_s15",
        "H": H_DIM, "I": I_MOE, "E": E_TOT, "banks": BANKS, "chips": CHIPS,
        "gu_ps": GU_PS, "dn_cpb": DN_CPB, "group_size": GROUP_G,
        "codecs": {"gu": {str(c_gu): E_TOT}, "dn": {str(c_dn): E_TOT}},
        "act_mode": "swiglu", "gu_r": GU_R, "dn_r": DN_R, "gu_wrow": gu_wrow, "dn_wrow": dn_wrow,
        "tensors": offsets,
    }
    out_ep_json.write_text(json.dumps(meta_ep, indent=2) + "\n")
    out_mckp_json.write_text(json.dumps({"H": H_DIM, "I": I_MOE, "E": E_TOT, "act_mode": "swiglu", "group_size": GROUP_G, "pack_version": meta_ep["pack_version"]}) + "\n")
    per_chip_mb = BANKS * (GU_R * gu_wrow + DN_R * dn_wrow) / (1024 ** 2)
    print(f"[L{lid:02d}] packed -> {out_ep_bin.name} ({pos/1e9:.2f} GB, {per_chip_mb:.1f} MiB/chip | gu=c{c_gu} dn=c{c_dn}) in {time.perf_counter()-t0:.1f}s (read {t_read:.1f}s)", flush=True)
    return per_chip_mb


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dl-dir", type=Path, required=True)
    ap.add_argument("--so", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--start-layer", type=int, default=FIRST_MOE)
    ap.add_argument("--end-layer", type=int, default=N_LAYERS)
    ap.add_argument("--upload-repo", default="")
    ap.add_argument("--upload-batch", type=int, default=8)
    ap.add_argument("--prune-after-upload", action="store_true")
    add_rtn_arg(ap)
    args = ap.parse_args(argv)
    require_rtn_or_calib(ap, args)

    torch.set_num_threads(1)
    lib = _load_lib(args.so)
    fp8_lut = _fp8_e4m3_lut()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "experts").mkdir(exist_ok=True)
    args.dl_dir.mkdir(parents=True, exist_ok=True)

    # Download metadata & tokenizer files (keep model.safetensors.index.json in dl_dir only!)
    meta_files = (
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
        "tokenization_bailing.py", "LICENSE",
    )
    for fname in meta_files:
        try:
            hf_hub_download(args.repo, fname, revision=args.revision, local_dir=str(args.out_dir))
        except Exception as e:
            print(f"[META] skip {fname}: {e}", flush=True)
    idx_path = Path(hf_hub_download(args.repo, "model.safetensors.index.json", revision=args.revision, local_dir=str(args.dl_dir)))
    wm = json.loads(idx_path.read_text())["weight_map"]
    (args.out_dir / "strata_manifest.json").write_text(json.dumps({
        "base_model": args.repo,
        "base_revision": args.revision,
        "pack_version": "ling32_flash_v1_mixed_s2k_s15",
        "num_layers": N_LAYERS,
        "first_moe_layer": FIRST_MOE,
        "H": H_DIM,
        "I_moe": I_MOE,
        "E": E_TOT,
        "group_size": GROUP_G,
        "chips": CHIPS,
        "banks": BANKS,
        "gu_ps": GU_PS,
        "dn_cpb": DN_CPB,
        "s2k_dn_layers": sorted(S2K_DN_LAYERS),
        "s2k_gu_layers": sorted(S2K_GU_LAYERS),
        "calibrated": False,
    }, indent=2) + "\n")

    api = None
    if args.upload_repo:
        from huggingface_hub import HfApi
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=tok)
        api.create_repo(args.upload_repo, repo_type="model", private=True, exist_ok=True)

    # 1. Pack dense_q8 (global + L00..L71 non-experts) and upload right away!
    pack_dense_q8(args.out_dir, args.dl_dir, wm, args.repo, args.revision)
    up_state_p = args.out_dir / "uploaded_layers.json"
    up_state = json.loads(up_state_p.read_text()) if up_state_p.is_file() else {"dense": False, "layers": []}
    if api and not up_state.get("dense"):
        st_dir = args.out_dir / "_upload_stage"
        if st_dir.exists():
            shutil.rmtree(st_dir)
        st_dir.mkdir(parents=True)
        for fn in (*meta_files, "strata_manifest.json"):
            fp = args.out_dir / fn
            if fp.is_file():
                os.link(fp, st_dir / fn)
        (st_dir / "dense_q8").mkdir()
        for f in sorted((args.out_dir / "dense_q8").glob("*.safetensors")):
            os.link(f, st_dir / "dense_q8" / f.name)
        t_u = time.perf_counter()
        api.upload_folder(folder_path=str(st_dir), repo_id=args.upload_repo, repo_type="model", commit_message="Upload Ling-3.2-flash-Strata dense_q8 + metadata")
        shutil.rmtree(st_dir)
        up_state["dense"] = True
        up_state_p.write_text(json.dumps(up_state, indent=2) + "\n")
        print(f"[UPLOAD] dense_q8 uploaded in {time.perf_counter() - t_u:.1f}s", flush=True)
        if args.prune_after_upload:
            shutil.rmtree(args.out_dir / "dense_q8")

    # Map each shard -> max MoE layer using it (for immediate cleanup!)
    layer_shards: dict[int, list[str]] = {}
    shard_max_layer: dict[str, int] = {}
    for lid in range(FIRST_MOE, N_LAYERS):
        pfx = f"model.layers.{lid}.mlp.experts."
        shs = sorted({sh for k, sh in wm.items() if k.startswith(pfx)})
        layer_shards[lid] = shs
        for sh in shs:
            shard_max_layer[sh] = max(shard_max_layer.get(sh, -1), lid)

    uploaded_set = set(int(x) for x in up_state.get("layers", []))
    pending: list[int] = []

    def _flush():
        nonlocal pending
        if not api or not pending:
            return
        st_dir = args.out_dir / "_upload_stage"
        if st_dir.exists():
            shutil.rmtree(st_dir)
        (st_dir / "experts").mkdir(parents=True)
        for ul in pending:
            for suf in (".mckp.bh_ep4.bin", ".mckp.bh_ep4.json", ".mckp.json"):
                src = args.out_dir / "experts" / f"layer_{ul:02d}{suf}"
                os.link(src, st_dir / "experts" / src.name)
        t_u = time.perf_counter()
        api.upload_folder(
            folder_path=str(st_dir),
            repo_id=args.upload_repo,
            repo_type="model",
            commit_message=f"Upload Ling-3.2-flash-Strata experts L{pending[0]:02d}-L{pending[-1]:02d}",
        )
        shutil.rmtree(st_dir)
        print(f"[UPLOAD] L{pending[0]:02d}-L{pending[-1]:02d} uploaded in {time.perf_counter() - t_u:.1f}s", flush=True)
        for ul in pending:
            uploaded_set.add(ul)
            if args.prune_after_upload:
                for suf in (".mckp.bh_ep4.bin", ".mckp.bh_ep4.json", ".mckp.json"):
                    p = args.out_dir / "experts" / f"layer_{ul:02d}{suf}"
                    if p.is_file():
                        p.unlink()
        up_state["layers"] = sorted(uploaded_set)
        up_state_p.write_text(json.dumps(up_state, indent=2) + "\n")
        xet_dir = os.environ.get("HF_XET_CACHE", "")
        if xet_dir and Path(xet_dir).is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)
            Path(xet_dir).mkdir(parents=True, exist_ok=True)
        pending = []

    tot_mb = 0.0
    for lid in range(args.start_layer, args.end_layer):
        if lid in uploaded_set:
            print(f"[L{lid:02d}] already uploaded, skipping", flush=True)
            continue
        sh_paths = {}
        for sh in layer_shards[lid]:
            sh_paths[sh] = Path(hf_hub_download(args.repo, sh, revision=args.revision, local_dir=str(args.dl_dir)))
        tot_mb += pack_moe_layer(lid, sh_paths, wm, args.out_dir, lib, fp8_lut, workers=args.workers)
        # Immediately unlink shards no longer needed by any future layer!
        for sh in layer_shards[lid]:
            if shard_max_layer.get(sh, -1) <= lid:
                p = args.dl_dir / sh
                if p.is_file():
                    p.unlink()
        pending.append(lid)
        if len(pending) >= args.upload_batch:
            _flush()
    _flush()
    # Final cleanup of dl_dir
    shutil.rmtree(args.dl_dir, ignore_errors=True)
    print(f"[DONE] Ling-3.2-flash-Strata packed & uploaded! total_new_mb/chip={tot_mb:.1f}", flush=True)


if __name__ == "__main__":
    main()
