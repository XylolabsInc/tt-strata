#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""0-chip offline pre-packer: converts BFP4_R layer_XX.bfp4.bin -> instant DMA .bh_ep4.bin/.json.

Produces BIT-EXACT 8-bank Blackhole EP4 DRAM images (4 ranks: e % 4 == r) matching
strata_moe.pack_layer_from_bfp4_store(chips=4, H=H, I=I, E=E, dn_cpb=10).
Works for both Qwen3.8-Flash-Next (H=2560, I=640, E=512, 48L) and Ling-3.2-air (H=2560, I=768, E=512, 40L).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from tt_strata.kernels import weight_sums
from tt_strata.packers import weight_sums as weight_sums_tool
from tt_strata.packers.ling32_store_state import atomic_write, portable_pack_id, store_lock

TILE = 32
BFP4_TB = 576
CODEC_BFP4_R = 0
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


def _dn_core_slices(bank_cols: list[tuple[int, int]], cpb: int) -> list[tuple[int, int, int, int]]:
    out = []
    for b, (gc0, bnc) in enumerate(bank_cols):
        q, r = divmod(bnc, cpb)
        c = 0
        for _ in range(cpb):
            nc = q + (1 if len([1 for x in out if x[0] == b]) < r else 0)
            out.append((b, c, nc, gc0 + c))
            c += nc
    return out


def prepack_one(bin_path: Path, *, H: int, I: int, E: int, dn_cpb: int = 10, gu_ps: int = 1) -> str:
    stem = str(bin_path)
    ps_sfx = "" if gu_ps == 1 else f"_ps{gu_ps}"
    out_json = Path(f"{stem}.bh_ep4{ps_sfx}.json")
    out_bin = Path(f"{stem}.bh_ep4{ps_sfx}.bin")
    pack_id = portable_pack_id(bin_path.parent.parent) if bin_path.parent.name == "experts" else None
    if out_json.is_file() and out_bin.is_file():
        try:
            meta = json.loads(out_json.read_bytes())
            expected = {"H": H, "I": I, "E": E, "dn_cpb": dn_cpb, "gu_ps": gu_ps, "pack_id": pack_id}
            size = sum(t["nbytes"] for t in meta["tensors"].values())
            if all(meta.get(k) == v for k, v in expected.items()) and out_bin.stat().st_size == size:
                return f"skip {bin_path.name}"
        except (KeyError, TypeError, ValueError):
            pass

    t0 = time.perf_counter()
    assert E % CHIPS == 0
    kt, it, pairs = H // TILE, I // TILE, I // TILE
    q_p, r_p = divmod(pairs, BANKS)
    gu_exp_b = kt * (2 * pairs) * BFP4_TB
    dn_exp_b = it * kt * BFP4_TB
    exp_b = gu_exp_b + dn_exp_b
    bank_cols = _dn_bank_cols(H, BANKS)
    core_slices = _dn_core_slices(bank_cols, dn_cpb)
    dn_slices_per_b = [[(gcol0, nc) for sb, _coff, nc, gcol0 in core_slices if sb == b and nc > 0] for b in range(BANKS)]
    E_loc = E // CHIPS
    mm = np.memmap(str(bin_path), dtype=np.uint8, mode="r", shape=(E, exp_b))

    def _build(rank_id: int):
        local_e = [e for e in range(E) if (e % CHIPS) == rank_id]
        raw = np.array(mm[local_e], copy=True)
        gu_raw = raw[:, :gu_exp_b].reshape(E_loc, kt, 2 * pairs, BFP4_TB)
        dn_raw = raw[:, gu_exp_b:].reshape(E_loc, it, kt, BFP4_TB)

        gu_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        gu_meta[:, 0] = CODEC_SKIP
        gu_bank_sizes = [0] * BANKS
        for e_glob in local_e:
            for b in range(BANKS):
                rk = (b + BANKS - (e_glob % BANKS)) % BANKS
                bp = q_p + (1 if rk < r_p else 0)
                gu_bank_sizes[b] += _align64(kt * (2 * bp) * BFP4_TB)
        gu_wrow = _align64(-(-max(gu_bank_sizes) // GU_R))
        gu_bsize = GU_R * gu_wrow
        gu_banks = np.zeros((BANKS, gu_bsize), dtype=np.uint8)
        gu_off = [0] * BANKS
        for li, e_glob in enumerate(local_e):
            g_e = gu_raw[li]
            for b in range(BANKS):
                rk = (b + BANKS - (e_glob % BANKS)) % BANKS
                bp = q_p + (1 if rk < r_p else 0)
                bp0 = rk * q_p + min(rk, r_p)
                off = gu_off[b]
                if gu_ps == 1:
                    c0, c1 = 2 * bp0, 2 * (bp0 + bp)
                    blob = np.ascontiguousarray(g_e[:, c0:c1, :]).reshape(-1)
                    gu_banks[b, off : off + blob.size] = blob
                    sz = blob.size
                else:
                    sub_q, sub_r = divmod(bp, gu_ps)
                    cur = off
                    for ps_i in range(gu_ps):
                        pc_i = sub_q + (1 if ps_i < sub_r else 0)
                        lp0 = ps_i * sub_q + min(ps_i, sub_r)
                        if pc_i > 0:
                            sc0, sc1 = 2 * (bp0 + lp0), 2 * (bp0 + lp0 + pc_i)
                            blob = np.ascontiguousarray(g_e[:, sc0:sc1, :]).reshape(-1)
                            gu_banks[b, cur : cur + blob.size] = blob
                            cur += blob.size
                    sz = cur - off
                gu_meta[e_glob * BANKS + b, 0] = CODEC_BFP4_R
                gu_meta[e_glob * BANKS + b, 1] = off
                gu_off[b] += _align64(sz)
        gu_host = np.ascontiguousarray(gu_banks.reshape(BANKS, GU_R, gu_wrow).transpose(1, 0, 2).reshape(GU_R, BANKS * gu_wrow))

        dn_meta = np.zeros((E * BANKS, 16), dtype=np.uint32)
        dn_meta[:, 0] = CODEC_SKIP
        dn_bank_sizes = [E_loc * _align64(it * bank_cols[b][1] * BFP4_TB) for b in range(BANKS)]
        dn_wrow = _align64(-(-max(dn_bank_sizes) // DN_R))
        dn_bsize = DN_R * dn_wrow
        dn_banks = np.zeros((BANKS, dn_bsize), dtype=np.uint8)
        dn_off = [0] * BANKS
        for li, e_glob in enumerate(local_e):
            d_e = dn_raw[li]
            for b in range(BANKS):
                off = dn_off[b]
                cur = off
                for gcol0, nc in dn_slices_per_b[b]:
                    blob = np.ascontiguousarray(d_e[:, gcol0 : gcol0 + nc, :]).reshape(-1)
                    dn_banks[b, cur : cur + blob.size] = blob
                    cur += blob.size
                dn_meta[e_glob * BANKS + b, 0] = CODEC_BFP4_R
                dn_meta[e_glob * BANKS + b, 1] = off
                dn_off[b] += _align64(cur - off)
        dn_host = np.ascontiguousarray(dn_banks.reshape(BANKS, DN_R, dn_wrow).transpose(1, 0, 2).reshape(DN_R, BANKS * dn_wrow))
        return gu_host, gu_meta.view(np.uint8).reshape(E * BANKS, 64), dn_host, dn_meta.view(np.uint8).reshape(E * BANKS, 64), gu_wrow, dn_wrow

    ranks = [_build(r) for r in range(CHIPS)]
    gu_wrow = max(x[4] for x in ranks)
    dn_wrow = max(x[5] for x in ranks)

    def _pad_w(arr: np.ndarray, w: int) -> np.ndarray:
        if arr.shape[1] == BANKS * w:
            return arr
        out = np.zeros((arr.shape[0], BANKS * w), dtype=np.uint8)
        old_w = arr.shape[1] // BANKS
        out.reshape(arr.shape[0], BANKS, w)[:, :, :old_w] = arr.reshape(arr.shape[0], BANKS, old_w)
        return out

    gu_stack = np.ascontiguousarray(np.stack([_pad_w(x[0], gu_wrow) for x in ranks], axis=0))
    gum_stack = np.ascontiguousarray(np.stack([x[1] for x in ranks], axis=0))
    dn_stack = np.ascontiguousarray(np.stack([_pad_w(x[2], dn_wrow) for x in ranks], axis=0))
    dnm_stack = np.ascontiguousarray(np.stack([x[3] for x in ranks], axis=0))

    offsets = {}
    pos = 0

    def write_image(temp):
        nonlocal pos
        with temp.open("wb") as f:
            for name, arr in [("gu", gu_stack), ("gu_meta", gum_stack), ("dn", dn_stack), ("dn_meta", dnm_stack)]:
                b = memoryview(arr).cast("B")
                if f.write(b) != len(b):
                    raise OSError(f"Short write to {temp}")
                offsets[name] = {"off": pos, "nbytes": len(b), "shape": list(arr.shape)}
                pos += len(b)

    weight_sums.forget(out_bin)
    atomic_write(out_bin, write_image)
    meta = {
        "H": H, "I": I, "E": E, "banks": BANKS, "chips": CHIPS, "dn_cpb": dn_cpb, "gu_ps": gu_ps,
        "gu_r": GU_R, "dn_r": DN_R, "gu_wrow": gu_wrow, "dn_wrow": dn_wrow,
        "tensors": offsets, "pack_id": pack_id,
    }
    atomic_write(out_json, lambda p: p.write_text(json.dumps(meta, indent=2)))
    return f"ok {bin_path.name} ({pos / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts-dir", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--I", type=int, required=True)
    ap.add_argument("--E", type=int, required=True)
    ap.add_argument("--dn-cpb", type=int, default=10)
    ap.add_argument("--gu-ps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    experts = Path(args.experts_dir)
    root = experts.parent if experts.name == "experts" else experts
    with store_lock(root):
        portable_pack_id(root)
        files = sorted(experts.glob("layer_*.bfp4.bin"))
        print(f"Pre-packing {len(files)} BFP4_R layers -> .bh_ep4 (H={args.H}, I={args.I}, E={args.E}) with {args.workers} workers...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for msg in pool.map(lambda p: prepack_one(p, H=args.H, I=args.I, E=args.E, dn_cpb=args.dn_cpb, gu_ps=args.gu_ps), files):
                print(" ", msg, flush=True)
        weight_sums_tool.extend(root)
    print(f"DONE {len(files)} layers in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
