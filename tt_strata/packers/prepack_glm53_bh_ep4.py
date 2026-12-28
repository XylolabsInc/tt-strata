#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline GLM-5.3-Flash and Hydra pre-packer for EP4 and TP4_I.

Produces BIT-EXACT 8-bank Blackhole EP4 DRAM images (4 ranks: e % 4 == r) matching
strata_moe.pack_layer_from_mixed_store(chips=4, H=4096, I=2048, E=288, dn_cpb=10).
With --sharding tp4_i, writes the same width-sharded buffers as direct .mckp loading.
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

from tt_strata.kernels import weight_sums
from tt_strata.packers import weight_sums as weight_sums_tool

TILE = 32
CODEC_SKIP = 255
BANKS = 8
CHIPS = 4
GU_R = 256
DN_R = 256


def sidecar_matches_mckp(prefix, sidecar) -> bool:
    """Whether a packed image comes from the codes beside it. Packs from before v0.1.4 carry no checksum and are taken as they are."""
    manifest = Path(f"{prefix}.json")
    want = json.loads(manifest.read_text()).get("codes_sha256") if manifest.is_file() else None
    return want is None or sidecar.get("mckp_sha256") == want


def _resumable_sidecar(prefix, json_path, bin_path):
    from tt_strata.kernels.strata_moe_tp4i import check_sidecar_size

    try:
        meta = json.loads(json_path.read_text())
        check_sidecar_size(bin_path, meta)
        return meta if sidecar_matches_mckp(prefix, meta) else None
    except (KeyError, OSError, TypeError, ValueError):
        return None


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


def prepack_one_layer(mckp_json: Path, workers: int = 12, *, resume: bool = True) -> bool:
    stem = str(mckp_json)[:-5]
    out_json = Path(f"{stem}.bh_ep4.json")
    out_bin = Path(f"{stem}.bh_ep4.bin")
    if resume and _resumable_sidecar(stem, out_json, out_bin) is not None:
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
    out_json.unlink(missing_ok=True)
    weight_sums.forget(out_bin)
    os.replace(tmp_bin, out_bin)
    meta = {
        "H": H, "I": I, "E": E, "banks": BANKS, "chips": CHIPS,
        "gu_r": GU_R, "dn_r": DN_R, "gu_wrow": gu_wrow, "dn_wrow": dn_wrow,
        "mckp_sha256": manifest.get("codes_sha256"),
        "tensors": offsets,
    }
    tmp_json = Path(f"{stem}.bh_ep4.json.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_json, out_json)
    print(f"[PREPACK EP4] {mckp_json.name} -> {out_bin.name} ({pos / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return True


def ep4_codec_tables(path: Path, meta: dict):
    """Map only the metadata tables and verify the routed codec of each local expert."""
    E = int(meta["E"])
    tables = []
    for name in ("gu_meta", "dn_meta"):
        spec = meta["tensors"][name]
        tables.append(weight_sums.part(path, spec, name, copy=True).view("<u4").reshape(CHIPS, E, BANKS, 16))
    local = np.arange(E) % CHIPS
    gu_codecs, dn_codecs = (m[local, np.arange(E), :, 0] for m in tables)
    if not (np.isin(gu_codecs, (2, 3)).all()
            and np.array_equal(gu_codecs, dn_codecs)
            and (gu_codecs == gu_codecs[:, :1]).all()):
        raise ValueError(f"{path}: EP4 owner banks must have the same S2_K or S3_K codec per expert")
    return tables, gu_codecs[:, 0].tolist()


def transcode_ep4_to_tp4i(prefix: Path, shape: dict, *, workers: int = 8) -> dict:
    """Split the GLM EP4 image into TP4_I banks using its packed code planes and scales."""
    import torch

    from tt_strata.kernels.strata_moe_tp4i import CODEC_S3K, U32_TILE, _assemble_tp4i_banks

    H = shape["H"]
    meta = json.loads(Path(f"{prefix}.bh_ep4.json").read_text())
    path = Path(f"{prefix}.bh_ep4.bin")
    (gm, dm), codecs = ep4_codec_tables(path, meta)

    def banks(projection):
        data = weight_sums.part(path, meta["tensors"][projection], projection)
        rows, width = (int(meta[f"{projection}_{key}"]) for key in ("r", "wrow"))
        return data.reshape(CHIPS, rows, BANKS, width).transpose(0, 2, 1, 3).reshape(CHIPS, BANKS, -1)

    gu, dn = banks("gu"), banks("dn")
    src_cols = 2 * shape["I_full"] // (BANKS * TILE)  # 16 gate/up tiles per EP4 bank
    dst_cols = src_cols // CHIPS                     # 4 gate/up tiles per TP4_I bank
    dn_cols = H // (BANKS * TILE)

    def groups(bank, offset, count, cols, page_bytes):
        stop = offset + count * cols * page_bytes
        return bank[offset:stop].reshape(count, cols, page_bytes)

    def blob(array):
        return torch.from_numpy(np.array(array, copy=True, order="C").reshape(-1))

    def expert(e):
        owner, shift = e % CHIPS, e % BANKS
        codec = codecs[e]
        kt = H // TILE
        per_rank = []
        for rank in range(CHIPS):
            gate_up, down = [], []
            half = rank % 2
            for bank in range(BANKS):
                logical = (bank - shift) % BANKS
                # Each intermediate slice takes two consecutive EP4 banks, after undoing the expert's bank rotation.
                bank_group, part = divmod(logical, CHIPS)
                src = (rank * (BANKS // CHIPS) + bank_group + shift) % BANKS
                cols = slice(part * dst_cols, (part + 1) * dst_cols)
                _, w, s, h = gm[owner, e, src, :4]
                data = gu[owner, src]
                wl = groups(data, w, kt // 16, src_cols, U32_TILE)[:, cols]
                sc = groups(data, s, H // 2048, src_cols, 2048)[:, cols]
                hi = groups(data, h, kt // 32, src_cols, U32_TILE)[:, cols] if codec == CODEC_S3K else None
                gate_up.append((codec, blob(wl), blob(sc), blob(hi) if hi is not None else None))

                _, w, s, h = dm[owner, e, bank, :4]
                data = dn[owner, bank]
                wl = groups(data, w, CHIPS, dn_cols, U32_TILE)[rank]
                # Compact scales have two row faces of 16 groups each. Keep 8 rows from each column face.
                sc = groups(data, s, 1, dn_cols, 2048).reshape(dn_cols, 2, 2, 16, 32)
                sc = sc[:, rank // 2, :, half * 8:(half + 1) * 8]
                hi = None
                if codec == CODEC_S3K:
                    # For IT=16, the high plane puts two output columns in each word, 16 bits each.
                    plane = groups(data, h, 2, dn_cols, U32_TILE)[rank // 2].reshape(-1, 2, 1024, 4)
                    hi = plane[:, :, :, half * 2:(half + 1) * 2].transpose(0, 2, 1, 3)
                down.append((codec, blob(wl), blob(sc), blob(hi) if hi is not None else None))
            per_rank.append((gate_up, down))
        return per_rank

    return _assemble_tp4i_banks(shape, codecs, codecs, expert, workers=workers)


def prepack_tp4i_one_layer(mckp_json: Path, workers: int = 12, *, resume: bool = True) -> bool:
    from tt_strata.kernels.strata_moe_tp4i import pack_tp4i_from_mckp_file, write_tp4i_sidecar

    prefix = mckp_json.with_suffix("")
    meta = json.loads(mckp_json.read_text())
    dn_cpb = int(os.environ.get("STRATA_DN_CPB", "10"))
    out_json, out_bin = Path(f"{prefix}.bh_tp4i.json"), Path(f"{prefix}.bh_tp4i.bin")
    existing = _resumable_sidecar(prefix, out_json, out_bin) if resume else None
    if existing is not None:
        codecs = [r["codec"] for r in sorted(meta["records"], key=lambda r: r["e"])]
        if (existing["H"], existing["I_full"], existing["E"], existing["codecs"]) != (
            meta["H"], meta["I"], meta["E"], codecs,
        ):
            raise ValueError(f"{out_json}: TP4_I image uses another shape or codec plan. Use --no-resume to rebuild.")
        if existing.get("dn_cpb") == dn_cpb:
            return False

    t0 = time.perf_counter()
    packed = pack_tp4i_from_mckp_file(
        prefix, H=int(meta["H"]), I_full=int(meta["I"]), E=int(meta["E"]), chips=CHIPS,
        banks=BANKS, gu_ps=None, dn_cpb=dn_cpb, act_mode="swiglu", workers=workers,
    )
    out_json.unlink(missing_ok=True)
    bin_path, _ = write_tp4i_sidecar(prefix, packed, extra_meta={"mckp_sha256": meta.get("codes_sha256")})
    print(f"[PREPACK TP4_I] {mckp_json.name} -> {bin_path.name} "
          f"({bin_path.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts-dir", default=str(Path(_paths.default_store_dir("glm53_store")) / "experts"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sharding", choices=("ep", "tp4_i"), default="ep")
    ap.add_argument("--no-resume", action="store_true", help="Rebuild completed sidecars")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jsons = sorted(Path(args.experts_dir).glob("layer_*.mckp.json"))
    prepack = prepack_tp4i_one_layer if args.sharding == "tp4_i" else prepack_one_layer
    done = 0
    for jp in jsons:
        if prepack(jp, workers=args.workers, resume=not args.no_resume):
            done += 1
    layout = "TP4_I" if args.sharding == "tp4_i" else "EP4"
    weight_sums_tool.extend(Path(args.experts_dir).parent)
    print(f"[PREPACK {layout} DONE] packed {done}/{len(jsons)} layers in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
