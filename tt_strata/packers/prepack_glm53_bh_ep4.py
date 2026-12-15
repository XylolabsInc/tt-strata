#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""0-chip offline pre-packer: converts GLM-5.3-Flash .mckp.bin/.json -> ready-to-DMA .bh_ep4.bin/.json.

Produces BIT-EXACT 8-bank Blackhole EP4 DRAM images (4 ranks: e % 4 == r) matching
strata_moe.pack_layer_from_mixed_store(chips=4, H=4096, I=2048, E=288, dn_cpb=10).
"""

from __future__ import annotations

import argparse
from tt_strata.runners import paths as _paths
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

TILE = 32
CODEC_SKIP = 255
BANKS = 8
CHIPS = 4
GU_R = 256
DN_R = 256


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _dn_bank_cols(H: int, banks: int) -> list[tuple[int, int]]:
    nt = H // TILE
    q, r = divmod(nt, banks)
    out, c = [], 0
    for b in range(banks):
        w = q + (1 if b < r else 0)
        out.append((c, w))
        c += w
    return out


def unbp_fast(buf: memoryview, n: int, codec: int) -> np.ndarray:
    n_lo = n // 4
    lo = np.frombuffer(buf[:n_lo], dtype=np.uint8)
    out = np.empty((n_lo, 4), dtype=np.uint8)
    out[:, 0] = lo & 3
    out[:, 1] = (lo >> 2) & 3
    out[:, 2] = (lo >> 4) & 3
    out[:, 3] = (lo >> 6) & 3
    out = out.reshape(n)
    if codec == 3:
        hi = np.unpackbits(np.frombuffer(buf[n_lo:], dtype=np.uint8), bitorder="little")
        out |= (hi << 2)
    return out


def pack_codes_u8_fast(arr_kn: np.ndarray, codec: int):
    k, n = arr_kn.shape
    kt, bnc = k // TILE, n // TILE
    assert kt % 32 == 0, f"Expected kt%32==0, got {kt}"
    f = arr_kn.reshape(kt, 2, 16, bnc, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(kt, bnc, 1024)
    n16 = kt // 16
    lo4 = (f & 3).reshape(n16, 4, 4, bnc, 1024).transpose(0, 3, 4, 1, 2)
    wb = (lo4[..., 0] | (lo4[..., 1] << 2) | (lo4[..., 2] << 4) | (lo4[..., 3] << 6)).reshape(-1)
    if codec == 2:
        return wb, None
    n32 = kt // 32
    hi = ((f >> 2) & 1).reshape(n32, 32, bnc, 1024).transpose(0, 2, 3, 1)
    hb = np.packbits(hi, axis=-1, bitorder="little").reshape(-1)
    return wb, hb


def pack_scales_u16_fast(sc_ng: np.ndarray) -> np.ndarray:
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


def prepack_one_layer(mckp_json: Path, workers: int = 12) -> bool:
    stem = str(mckp_json)[:-5]
    out_json = Path(f"{stem}.bh_ep4.json")
    out_bin = Path(f"{stem}.bh_ep4.bin")
    if out_json.exists() and out_bin.exists():
        return False

    t0 = time.perf_counter()
    manifest = json.loads(mckp_json.read_text())
    H, I, E = int(manifest["H"]), int(manifest["I"]), int(manifest["E"])
    assert E % CHIPS == 0
    pairs = I // TILE
    q_p, r_p = divmod(pairs, BANKS)
    bank_cols = _dn_bank_cols(H, BANKS)
    recs_by_e = {int(r["e"]): r for r in manifest["records"]}
    raw = Path(f"{stem}.bin").read_bytes()
    mv = memoryview(raw)

    def _enc(e: int):
        r = recs_by_e[e]
        codec = int(r["codec"])
        off = int(r["off"])
        l0, l1, l2, l3 = [int(x) for x in r["lens"]]
        p0 = off; p1 = p0 + l0; p2 = p1 + l1; p3 = p2 + l2; p4 = p3 + l3
        q_gu = unbp_fast(mv[p0:p1], 2 * I * H, codec).reshape(2 * I, H)
        sc_gu = np.frombuffer(mv[p1:p2], dtype=np.uint16).reshape(2 * I, H // 64)
        q_dn = unbp_fast(mv[p2:p3], H * I, codec).reshape(H, I)
        sc_dn = np.frombuffer(mv[p3:p4], dtype=np.uint16).reshape(H, I // 64)

        qi = np.stack([q_gu[:I].T.reshape(H, pairs, TILE), q_gu[I:].T.reshape(H, pairs, TILE)], axis=2).reshape(H, 2 * I)
        si = np.stack([sc_gu[:I].reshape(pairs, TILE, -1), sc_gu[I:].reshape(pairs, TILE, -1)], axis=1).reshape(2 * I, -1)

        gu_pb = []
        for b in range(BANKS):
            rank = (b + BANKS - (e % BANKS)) % BANKS
            b_pairs = q_p + (1 if rank < r_p else 0)
            b_p0 = rank * q_p + min(rank, r_p)
            c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
            sb = pack_scales_u16_fast(si[c0 * TILE : c1 * TILE])
            wb, hb = pack_codes_u8_fast(qi[:, c0 * TILE : c1 * TILE], codec)
            gu_pb.append((codec, wb, sb, hb))

        q_dn_t = q_dn.T
        dn_pb = []
        for b, (gc0, bnc) in enumerate(bank_cols):
            sb = pack_scales_u16_fast(sc_dn[gc0 * TILE : (gc0 + bnc) * TILE])
            wb, hb = pack_codes_u8_fast(q_dn_t[:, gc0 * TILE : (gc0 + bnc) * TILE], codec)
            dn_pb.append((codec, wb, sb, hb))
        return e, gu_pb, dn_pb

    def _build_rank(rank_id: int, pool: ThreadPoolExecutor):
        local_e = [e for e in range(E) if (e % CHIPS) == rank_id]
        gu_chunks = [[] for _ in range(BANKS)]
        dn_chunks = [[] for _ in range(BANKS)]
        gu_off = [0] * BANKS
        dn_off = [0] * BANKS
        gu_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        dn_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        gu_meta[:, 0] = CODEC_SKIP
        dn_meta[:, 0] = CODEC_SKIP

        for e, gu_pb, dn_pb in pool.map(_enc, local_e):
            for b, (codec, wb, sb, hb) in enumerate(gu_pb):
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
                gu_meta[row, 0] = codec; gu_meta[row, 1] = woff; gu_meta[row, 2] = soff; gu_meta[row, 3] = hoff

            for b, (codec, wb, sb, hb) in enumerate(dn_pb):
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
                dn_meta[row, 0] = codec; dn_meta[row, 1] = woff; dn_meta[row, 2] = soff; dn_meta[row, 3] = hoff

        gu_wrow = _align64(-(-max(gu_off) // GU_R))
        dn_wrow = _align64(-(-max(dn_off) // DN_R))
        return gu_chunks, dn_chunks, gu_meta.view(np.uint8).reshape(E * BANKS, 64), dn_meta.view(np.uint8).reshape(E * BANKS, 64), gu_wrow, dn_wrow

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ranks = [_build_rank(r, pool) for r in range(CHIPS)]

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

    tmp_bin = Path(f"{stem}.bh_ep4.bin.tmp")
    offsets = {}
    pos = 0
    with open(tmp_bin, "wb") as f:
        for name, arr in [("gu", gu_stack), ("gu_meta", gum_stack), ("dn", dn_stack), ("dn_meta", dnm_stack)]:
            b = memoryview(arr).cast("B")
            f.write(b)
            offsets[name] = {"off": pos, "nbytes": len(b), "shape": list(arr.shape)}
            pos += len(b)
    os.replace(tmp_bin, out_bin)
    meta = {
        "H": H, "I": I, "E": E, "banks": BANKS, "chips": CHIPS,
        "gu_r": GU_R, "dn_r": DN_R, "gu_wrow": gu_wrow, "dn_wrow": dn_wrow,
        "tensors": offsets,
    }
    tmp_json = Path(f"{stem}.bh_ep4.json.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_json, out_json)
    print(f"[PREPACK EP4] {mckp_json.name} -> {out_bin.name} ({pos / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts-dir", default=str(Path(_paths.default_store_dir("glm53_store")) / "experts"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    jsons = sorted(Path(args.experts_dir).glob("layer_*.mckp.json"))
    done = 0
    for jp in jsons:
        if prepack_one_layer(jp, workers=args.workers):
            done += 1
    print(f"[PREPACK EP4 DONE] packed {done}/{len(jsons)} layers in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
