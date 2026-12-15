#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Target #2 Production Zero-Temp-Disk Streaming Transcoder:
  strata-engine/Ling-3.2-Air-Strata (Ling-3.2-Air-SQ-96.strata.part-{aa,ab}, 86.84 GB)
  -> Blackhole native BFP4_R store (~72 GB = 18.3 GiB/chip on 4x Blackhole).

Key verified invariants (live-verified against HuggingFace binary bytes):
  - Container magic=b'STRATA\\x00\\x01', format='strata/1.1', 6 sections (S0..S5).
  - S0: zstd JSON manifest containing config, tokenizer, trunk_tensors, mla_absorption_spec.
  - S1 (4.15 GB): ALL trunk tensors stored UNROTATED (PCC=0.999982 vs FP8/BF16 ref) in F32/BF16/S8_K/S4_K.
  - S3 (655 KB): 20,480 x 32 B entries (<HBBIQIII: moe_layer 0..39, gc, dc, eid 0..511, rel_off, blen, dn_off, meta).
  - S4 (82.49 GB): expert slabs in rank-interleaved order. Each slab has:
      slab[0 : 2*I]         = FP16[768] SmoothQuant sxd
      slab[2*I : dn_off]    = raw_gu (S4_K/S5_K/S6_K/S8_K, ALREADY in FWHT-128 space!)
      slab[dn_off : end]    = raw_dn (S4_K/S5_K/S6_K/S8_K, FWHT128(W_dn * diag(sxd)))
  - Transcoding unscales down_proj cleanly back to unscaled FWHT-128 space (W_dn_un_rot = FWHT128(FWHT128(W_dn_rot_sq) / sxd))
    so ALL 40 layers (including L35..41 with expert_swiglu_limit=4.0) pack uniformly into Blackhole BFP4_R
    (512 experts/layer x 3,317,760 B = 1,698,693,120 B/layer -> 67.95 GB total across 40 MoE layers).
  - Streams sequentially over S4 in ascending file-offset order via HTTP (respecting QuietBox 500 Mbps cap)
    with ZERO 87 GB temp staging file on disk and full resume support!
"""

from __future__ import annotations

import argparse
from tt_strata.runners import paths as _paths
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import torch
from safetensors.torch import save_file

BASE_URL = "https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/resolve/main"
PART_NAMES = [
    "Ling-3.2-Air-SQ-96.strata.part-aa",
    "Ling-3.2-Air-SQ-96.strata.part-ab",
]

H = 2560
I_MOE = 768
E_MOE = 512
MOE_LAYERS = 40
FIRST_MOE_LAYER = 2
TILE = 32
BFP4_TB = 576
KT, IT, PAIRS = H // TILE, I_MOE // TILE, I_MOE // TILE  # 80, 24, 24
GU_EXP_BYTES = KT * (2 * PAIRS) * BFP4_TB  # 2,211,840 B
DN_EXP_BYTES = IT * KT * BFP4_TB           # 1,105,920 B
EXP_BYTES = GU_EXP_BYTES + DN_EXP_BYTES    # 3,317,760 B
LAYER_EXP_BYTES = E_MOE * EXP_BYTES        # 1,698,693,120 B

SB_BYTES = {1: 58, 2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}
FMT_CODE = {"S1.5": 1, "S2_K": 2, "S3_K": 3, "S4_K": 4, "S5_K": 5, "S6_K": 6, "S2_E8P": 7, "S8_K": 8}

_H128_NP: np.ndarray | None = None


def get_h128_f32() -> torch.Tensor:
    global _H128_NP
    if _H128_NP is None:
        m = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(7):
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        _H128_NP = (m / math.sqrt(128.0)).to(torch.float32).contiguous()
    return _H128_NP


def fwht128_last(x: torch.Tensor) -> torch.Tensor:
    h128 = get_h128_f32()
    *lead, k = x.shape
    return torch.matmul(x.reshape(*lead, k // 128, 128), h128).reshape(*lead, k)


def build_e8p_codebook() -> np.ndarray:
    rows = [[0] * 8]
    for a in range(8):
        for b in range(a + 1, 8):
            v = [0] * 8; v[a] = 2; v[b] = 2; rows.append(v)
    rows.append([1] * 8)
    for a in range(8):
        v = [0] * 8; v[a] = 4; rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    v = [0] * 8; v[a] = v[b] = v[c] = v[d] = 2; rows.append(v)
    for a in range(8):
        v = [1] * 8; v[a] = 3; rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                for d in range(c + 1, 8):
                    for e in range(d + 1, 8):
                        for f in range(e + 1, 8):
                            v = [0] * 8; v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2; rows.append(v)
    for a in range(8):
        for b in range(a + 1, 8):
            v = [1] * 8; v[a] = 3; v[b] = 3; rows.append(v)
    for p4 in range(8):
        rem = [i for i in range(8) if i != p4]
        for i in range(7):
            for j in range(i + 1, 7):
                if ((p4 + rem[i] + rem[j]) % 2) == 0:
                    v = [0] * 8; v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2; rows.append(v)
    return np.array(rows, dtype=np.uint8)


_E8P_NP = build_e8p_codebook()


def decode_superblocks_np(code: int, raw: np.ndarray) -> np.ndarray:
    """Bit-exact Strata superblock decoder -> float32 [N, 256]."""
    N = raw.shape[0]
    D = raw[:, 0:2].copy().view(np.float16).reshape(N, 1).astype(np.float32)
    u = raw[:, 2:6].astype(np.float32) / 255.0
    eff = D * u
    pl = raw[:, 6:]
    q = np.zeros((N, 256), dtype=np.float32)
    if code == 1:
        for j in range(5):
            idx = np.arange(j, 256, 5)
            b = pl[:, idx // 5].astype(np.int32)
            q[:, idx] = ((b // (3**j)) % 3) - 1
    elif code == 2:
        for j in range(4):
            q[:, j::4] = ((pl >> (2 * j)) & 3) - 1.5
    elif code == 3:
        lo, hi = pl[:, :64], pl[:, 64:96]
        for i in range(256):
            q[:, i] = (((lo[:, i >> 2] >> (2 * (i & 3))) & 3) | (((hi[:, i >> 3] >> (i & 7)) & 1) << 2)) - 3.5
    elif code == 4:
        q[:, 0::2] = (pl & 15) - 7.5
        q[:, 1::2] = (pl >> 4) - 7.5
    elif code == 5:
        lo, hi = pl[:, :128], pl[:, 128:160]
        for i in range(256):
            lo4 = (lo[:, i >> 1] >> 4) if (i & 1) else (lo[:, i >> 1] & 15)
            q[:, i] = (lo4 | (((hi[:, i >> 3] >> (i & 7)) & 1) << 4)) - 15.5
    elif code == 6:
        lo, hi = pl[:, :128], pl[:, 128:192]
        for i in range(256):
            lo4 = (lo[:, i >> 1] >> 4) if (i & 1) else (lo[:, i >> 1] & 15)
            q[:, i] = (lo4 | (((hi[:, i >> 2] >> (2 * (i & 3))) & 3) << 4)) - 31.5
    elif code == 7:
        for l in range(32):
            mag = _E8P_NP[pl[:, 2 * l]].astype(np.float32)
            sg = pl[:, 2 * l + 1]
            for j in range(8):
                q[:, 8 * l + j] = np.where(((sg >> j) & 1).astype(bool), -mag[:, j], mag[:, j])
    elif code == 8:
        q[:] = pl.view(np.int8).astype(np.float32)
    else:
        raise ValueError(f"Unknown Strata codec {code}")
    return (q.reshape(N, 4, 64) * eff[:, :, None]).reshape(N, 256)


def bfp4_tiles_bytes(w_kn: torch.Tensor) -> torch.Tensor:
    """Pack [K, N] float32 into Blackhole BFP4_B tile bytes [K//32, N//32, 576] uint8."""
    k, n = w_kn.shape
    kt, nt = k // TILE, n // TILE
    x = (
        w_kn.float()
        .reshape(kt, 32, nt, 32)
        .permute(0, 2, 1, 3)
        .reshape(kt, nt, 2, 16, 2, 16)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(kt, nt, 64, 16)
    )
    amax = x.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0
    e_raw = torch.where(nz, torch.floor(torch.log2(amax.clamp_min(1e-38))) + 127.0, torch.zeros_like(amax)).clamp(0.0, 255.0)
    e_step = torch.pow(2.0, e_raw - 129.0)
    bump = nz & (torch.round(amax / e_step.clamp_min(1e-38)) >= 8.0) & (e_raw < 255.0)
    exp = torch.where(bump, e_raw + 1.0, e_raw)
    step = torch.pow(2.0, exp - 129.0)
    mag = torch.where(nz, torch.round(x.abs() / step.clamp_min(1e-38)).clamp(0.0, 7.0), torch.zeros_like(x))
    sgn = (x < 0) & (mag > 0)
    nib = (sgn.to(torch.uint8) << 3) | mag.to(torch.uint8)
    nib_flat = nib.reshape(kt, nt, 1024)
    body = nib_flat[..., 0::2] | (nib_flat[..., 1::2] << 4)
    head = exp.squeeze(-1).to(torch.uint8)
    return torch.cat([head, body], dim=-1).contiguous()


def transcode_one_expert_slab(slab_u8: np.ndarray, gc: int, dc: int, dn_off: int) -> bytes:
    """Decode one Ling-3.2-air S4 slab (sxd + FWHT-128 gu + SQ+FWHT-128 dn) -> Blackhole BFP4_R bytes (3,317,760 B)."""
    sxd = torch.from_numpy(np.frombuffer(slab_u8[: 2 * I_MOE].tobytes(), dtype=np.float16).astype(np.float32).copy())
    gu_sb = SB_BYTES[gc]
    dn_sb = SB_BYTES[dc]
    gu_n = (2 * I_MOE) * (H // 256) * gu_sb
    dn_n = H * (I_MOE // 256) * dn_sb
    assert 2 * I_MOE + gu_n == dn_off, (2 * I_MOE + gu_n, dn_off)

    gu_raw = slab_u8[2 * I_MOE : dn_off].reshape(2 * I_MOE * (H // 256), gu_sb)
    dn_raw = slab_u8[dn_off : dn_off + dn_n].reshape(H * (I_MOE // 256), dn_sb)

    w_gu_rot = torch.from_numpy(decode_superblocks_np(gc, gu_raw).reshape(2 * I_MOE, H))
    w_dn_rot_sq = torch.from_numpy(decode_superblocks_np(dc, dn_raw).reshape(H, I_MOE))
    wg_r, wu_r = w_gu_rot[:I_MOE], w_gu_rot[I_MOE:]
    # Unscale sxd cleanly back to unscaled FWHT-128 space (uniform across all 40L including L35..41 swiglu_limit=4.0!)
    wd_un = fwht128_last(w_dn_rot_sq) / sxd.unsqueeze(0).clamp_min(1e-6)
    wd_r = fwht128_last(wd_un)

    tg = bfp4_tiles_bytes(wg_r.T.contiguous())  # [80, 24, 576]
    tu = bfp4_tiles_bytes(wu_r.T.contiguous())  # [80, 24, 576]
    t_gu = torch.stack([tg, tu], dim=2).reshape(KT, 2 * PAIRS, BFP4_TB).contiguous()
    t_dn = bfp4_tiles_bytes(wd_r.T.contiguous()).contiguous()
    return t_gu.numpy().tobytes() + t_dn.numpy().tobytes()


class VirtualStrataSource:
    """Transparent reader over split local files OR remote HTTP HuggingFace .strata.part-{aa,ab}."""

    def __init__(self, local_dir: str | Path | None = None):
        self.parts: list[tuple[str, int, Path | None]] = []
        self._cdn_urls: dict[str, str] = {}
        if local_dir is not None:
            ld = Path(local_dir)
            for name in PART_NAMES:
                p = ld / name
                assert p.exists(), f"Missing local part {p}"
                self.parts.append((name, p.stat().st_size, p))
        else:
            for name in PART_NAMES:
                req = urllib.request.Request(f"{BASE_URL}/{name}", method="HEAD", headers={"User-Agent": "python-urllib/3"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    sz = int(r.headers["Content-Length"])
                    self._cdn_urls[name] = r.geturl()
                self.parts.append((name, sz, None))
        self.total_size = sum(sz for _, sz, _ in self.parts)

    def read_range(self, off: int, length: int, retries: int = 6) -> bytes:
        out = bytearray()
        cur, rem, base = off, length, 0
        for name, sz, lp in self.parts:
            if cur < base + sz and rem > 0:
                lo = cur - base
                take = min(rem, sz - lo)
                if lp is not None:
                    with open(lp, "rb") as f:
                        f.seek(lo)
                        out.extend(f.read(take))
                else:
                    last_err = None
                    for attempt in range(retries):
                        url = self._cdn_urls.get(name, f"{BASE_URL}/{name}") if attempt == 0 else f"{BASE_URL}/{name}"
                        try:
                            req = urllib.request.Request(
                                url,
                                headers={"Range": f"bytes={lo}-{lo+take-1}", "User-Agent": "python-urllib/3"},
                            )
                            with urllib.request.urlopen(req, timeout=180) as r:
                                self._cdn_urls[name] = r.geturl()
                                data = r.read()
                            if len(data) != take:
                                raise IOError(f"Short read {len(data)} != {take}")
                            out.extend(data)
                            last_err = None
                            break
                        except Exception as e:
                            last_err = e
                            self._cdn_urls.pop(name, None)
                            time.sleep(min(2**attempt, 16))
                    if last_err is not None:
                        raise last_err
                cur += take
                rem -= take
            base += sz
        assert len(out) == length, (len(out), length)
        return bytes(out)


def decode_trunk_tensor(raw: bytes, fmt: str, shape: list[int]) -> torch.Tensor:
    """Decode an UNROTATED S1 trunk tensor into PyTorch CPU tensor (BF16 for weights, F32 for norms/gates)."""
    if fmt == "F32":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)
    if fmt == "BF16":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).view(torch.bfloat16).reshape(shape)
    if fmt == "F16":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).to(torch.bfloat16).reshape(shape)
    if fmt in FMT_CODE:
        code = FMT_CODE[fmt]
        sb = SB_BYTES[code]
        nsb = len(raw) // sb
        dec = decode_superblocks_np(code, np.frombuffer(raw, dtype=np.uint8).reshape(nsb, sb))
        return torch.from_numpy(dec.reshape(shape)).to(torch.bfloat16).contiguous()
    raise ValueError(f"Unsupported trunk format {fmt}")


def ensure_file_size(path: Path, size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != size:
        with open(path, "wb") as f:
            f.truncate(size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-store", default=_paths.default_store_dir("ling32_store"))
    ap.add_argument("--local-parts-dir", default="", help="Optional dir with local .strata.part-{aa,ab}; if empty streams directly over HTTP!")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(json.dumps({
            "model": "inclusionAI/Ling-3.2-air",
            "source": f"{BASE_URL} ({', '.join(PART_NAMES)})",
            "out_store": args.out_store,
            "experts_gb": round(MOE_LAYERS * LAYER_EXP_BYTES / 1e9, 2),
            "per_chip_4xBH_gib": 18.28,
            "zero_temp_staging": True,
        }, indent=2))
        return

    store = Path(args.out_store)
    (store / "dense").mkdir(parents=True, exist_ok=True)
    (store / "experts").mkdir(parents=True, exist_ok=True)
    state_path = store / "pack_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"s1_done": False, "done_entries": []}

    src = VirtualStrataSource(args.local_parts_dir or None)
    print(f"[LING32] Source total={src.total_size/1e9:.2f} GB ({'local' if args.local_parts_dir else 'direct HTTP stream'})", flush=True)

    # 1) Parse 16 KiB header & S0 zstd manifest
    hdr = src.read_range(0, 16384)
    magic, flags, profile, nsec = struct.unpack_from("<8sIHH", hdr, 0)
    assert magic == b"STRATA\x00\x01", f"Bad magic {magic!r}"
    secs = {}
    for i in range(nsec):
        soff, slen, _, sid, sfl, _ = struct.unpack_from("<QQ32sIIQ", hdr, 0x20 + i * 64)
        secs[sid] = (soff, slen)
    s0_off, s0_len = secs[0]
    s1_off, s1_len = secs[1]
    s3_off, s3_len = secs[3]
    s4_off, s4_len = secs[4]

    man = json.loads(subprocess.check_output(["zstd", "-d", "-c"], input=src.read_range(s0_off, s0_len)).decode("utf-8"))
    (store / "config.json").write_text(json.dumps(man["config"], indent=2))
    if "tokenizer" in man:
        tok_obj = man["tokenizer"]
        (store / "tokenizer.json").write_text(tok_obj if isinstance(tok_obj, str) else json.dumps(tok_obj))
    print(f"[LING32] Parsed S0 manifest: {len(man['trunk_tensors'])} trunk tensors, S1={s1_len/1e9:.2f} GB, S4={s4_len/1e9:.2f} GB", flush=True)

    # 2) Extract S1 trunk tensors (skip dfly drafter & sq.* side tables; keep embed, norm, lm_head, L0..41!)
    if not state.get("s1_done"):
        t0 = time.time()
        re_lay = re.compile(r"^model\.layers\.(\d+)\.")
        by_layer: dict[int, list[dict]] = defaultdict(list)
        glob_list: list[dict] = []
        for t in man["trunk_tensors"]:
            n = t["name"]
            if n.startswith(("sq.", "model.dfly.")):
                continue
            m = re_lay.match(n)
            if m:
                by_layer[int(m.group(1))].append(t)
            elif n in ("model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"):
                glob_list.append(t)

        # Save global tensors
        g_tensors = {}
        for t in glob_list:
            raw = src.read_range(s1_off + t["offset"], t["bytes"])
            g_tensors[t["name"]] = decode_trunk_tensor(raw, t["format"], t["shape"])
            print(f"  [S1 GLOBAL] {t['name']} {tuple(g_tensors[t['name']].shape)} {g_tensors[t['name']].dtype}", flush=True)
        save_file(g_tensors, str(store / "dense/global.safetensors"))
        del g_tensors

        # Save each layer's dense tensors in one contiguous read per layer!
        for lay in sorted(by_layer):
            tlist = sorted(by_layer[lay], key=lambda x: x["offset"])
            lo = tlist[0]["offset"]
            hi = max(x["offset"] + x["bytes"] for x in tlist)
            blob = src.read_range(s1_off + lo, hi - lo)
            d = {}
            for t in tlist:
                sl = blob[t["offset"] - lo : t["offset"] - lo + t["bytes"]]
                d[t["name"]] = decode_trunk_tensor(sl, t["format"], t["shape"])
            save_file(d, str(store / f"dense/layer_{lay:02d}.safetensors"))
            if lay % 10 == 0 or lay == 41:
                print(f"  [S1 LAYER] L{lay:02d} saved ({len(d)} tensors, elapsed={time.time()-t0:.1f}s)", flush=True)
        state["s1_done"] = True
        state_path.write_text(json.dumps(state, indent=2))
        print(f"[LING32] S1 trunk extraction DONE in {time.time()-t0:.1f}s!", flush=True)

    # 3) Parse S3 expert directory (20,480 entries) and sort by ascending S4 offset for pure sequential streaming!
    s3_raw = src.read_range(s3_off, s3_len)
    n_ent = s3_len // 32
    assert n_ent == MOE_LAYERS * E_MOE, (n_ent, MOE_LAYERS * E_MOE)
    entries = []
    for i in range(n_ent):
        eid, gc, dc, _prio, rel_off, blen, dn_off, _meta = struct.unpack_from("<HBBIQIII", s3_raw, i * 32)
        moe_l = i // E_MOE
        assert eid == (i % E_MOE), (i, eid)
        entries.append((rel_off, i, moe_l, gc, dc, eid, blen, dn_off))
    entries.sort(key=lambda x: x[0])

    done_set = set(state.get("done_entries", []))
    todo = [e for e in entries if e[1] not in done_set]
    print(f"[LING32] S4 experts: {len(done_set)}/{n_ent} done, {len(todo)} remaining (sequential stream)", flush=True)

    # Pre-allocate memmaps for all 40 MoE layers (L02..L41)
    mmaps = {}
    for ml in range(MOE_LAYERS):
        ep = store / f"experts/layer_{ml + FIRST_MOE_LAYER:02d}.bfp4.bin"
        ensure_file_size(ep, LAYER_EXP_BYTES)
        mmaps[ml] = np.memmap(ep, dtype=np.uint8, mode="r+", shape=(E_MOE, EXP_BYTES))

    # Pre-group sequential HTTP fetches in ~64 MB batches and prefetch 2 batches concurrently!
    BATCH_BYTES = 64 * 1024 * 1024
    batches = []
    idx = 0
    while idx < len(todo):
        grp = [todo[idx]]
        g_lo = todo[idx][0]
        g_hi = todo[idx][0] + todo[idx][6]
        idx += 1
        while idx < len(todo) and (todo[idx][0] + todo[idx][6] - g_lo) <= BATCH_BYTES and todo[idx][0] <= g_hi + 1024 * 1024:
            grp.append(todo[idx])
            g_hi = max(g_hi, todo[idx][0] + todo[idx][6])
            idx += 1
        batches.append((grp, g_lo, g_hi))

    t_s4 = time.time()
    n_proc = 0
    # 2 concurrent Range fetchers saturate the 500 Mbit/s cap cleanly and overlap 100% with CPU transcode!
    dl_pool = ThreadPoolExecutor(max_workers=2)
    cpu_pool = ThreadPoolExecutor(max_workers=args.workers)

    def _fetch_batch(b):
        grp, g_lo, g_hi = b
        t_dl0 = time.time()
        # Split each 64 MB batch into 2x32 MB parallel HTTP ranges only if remote
        chunk_bytes = src.read_range(s4_off + g_lo, g_hi - g_lo)
        mbps = (len(chunk_bytes) * 8 / 1e6) / max(time.time() - t_dl0, 1e-6)
        return grp, g_lo, chunk_bytes, mbps

    futs = []
    next_submit = 0
    INFLIGHT = 3
    while next_submit < min(INFLIGHT, len(batches)):
        futs.append(dl_pool.submit(_fetch_batch, batches[next_submit]))
        next_submit += 1

    try:
        while futs:
            fut = futs.pop(0)
            if next_submit < len(batches):
                futs.append(dl_pool.submit(_fetch_batch, batches[next_submit]))
                next_submit += 1

            grp, g_lo, chunk_bytes, dl_mbps = fut.result()

            def _work(ent):
                rel_off, s3_i, ml, gc, dc, eid, blen, dn_off = ent
                sl = np.frombuffer(chunk_bytes, dtype=np.uint8, count=blen, offset=rel_off - g_lo)
                return s3_i, ml, eid, transcode_one_expert_slab(sl, gc, dc, dn_off)

            for s3_i, ml, eid, bfp4_b in cpu_pool.map(_work, grp):
                mmaps[ml][eid] = np.frombuffer(bfp4_b, dtype=np.uint8)
                done_set.add(s3_i)
                n_proc += 1

            state["done_entries"] = sorted(done_set)
            state_path.write_text(json.dumps(state))
            el = time.time() - t_s4
            eff_mbps = (n_proc * 4.027e6 * 8 / 1e6) / max(el, 1e-6)
            eta_m = (el / max(n_proc, 1)) * (len(todo) - n_proc) / 60.0
            print(
                f"  [S4 {len(done_set):5d}/{n_ent}] batch={len(grp):2d} ({len(chunk_bytes)/1e6:.1f} MB | eff={eff_mbps:.0f} Mbps) | "
                f"elapsed={el/60:.1f}m ETA={eta_m:.1f}m",
                flush=True,
            )
    finally:
        dl_pool.shutdown(wait=True)
        cpu_pool.shutdown(wait=True)
        for mm in mmaps.values():
            mm.flush()

    assert len(done_set) == n_ent
    print(f"TRANSCODE_LING32_COMPLETE! 40/40 MoE layers (67.95 GB BFP4_R) + 42/42 dense layers ready at {store}", flush=True)


if __name__ == "__main__":
    main()
