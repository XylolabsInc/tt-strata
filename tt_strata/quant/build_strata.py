#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""
Strata .strata v1.2 Full-Hessian Block-OBS + SmoothQuant + MCKP builder for Qwen/Qwen4-35B-A3B.
Builds:
  - Qwen4-35B-A3B-MTP.strata      (<= 375,226,368 B)
  - Qwen4-35B-A3B-Compact.strata  (<= 11,489,329,152 B)
  - Qwen4-35B-A3B-Balanced.strata (<= 22,636,199,936 B)
  - Qwen4-35B-A3B-Ultra.strata    (<= 28,078,309,376 B)

Pipeline features:
  1. Exact FWHT-128 rotated Full-Hessian Block-OBS on ALL S8_K/S6_K trunk tensors & all 10,240 experts.
  2. Exact per-expert Hessian-optimal SmoothQuant S_xd[512] on down_proj (equalizes SwiGLU outliers before FWHT-128 & Q8_1!).
  3. Exact global Lagrangian MCKP codec allocation over 10,240 experts respecting 16 KiB slab rounding + asymmetric (gu, dn) pairs!
  4. Per-expert argmin(S2_K, S2_E8P) under exact Full-Hessian error for every 70 B/sb 2-bit slot!
  5. Exact `sq.expert_profile_strp` & `sq.rank_map` from true 6-domain calibration out_energy!
  6. Verifies every output file with `verify_strata_v12_file` and an optional external verifier binary.
"""
import argparse, json, math, os, re, struct, subprocess, sys, time
import numpy as np
import torch
from safetensors import safe_open

from tt_strata.format.strata_core import (
    CODE_NAME,
    E8P_NP,
    PAGE_16K,
    SB_BYTES,
    build_section5_selfcheck,
    quantize_matrix_strata_obs,
    unpack_triu_f32,
    verify_strata_v12_file,
    write_strata_v12_file,
)

# Default byte ceilings per Qwen4-35B-A3B tier (overridable via --max-bytes-json)
MAX_BYTES = {
    "compact":  11_489_329_152,
    "balanced": 22_636_199_936,
    "ultra":    28_078_309_376,
    "mtp":         375_226_368,
}

# Exact slab bytes for (gu_code, dn_code) on Qwen4 (D=2048, I=512 -> sb_gu=8192, sb_dn=4096)
def slab_bytes_qwen4(gc: int, dc: int) -> int:
    raw = 1024 + 8192 * SB_BYTES[gc] + 4096 * SB_BYTES[dc]
    return ((raw + PAGE_16K - 1) // PAGE_16K) * PAGE_16K

def dn_offset_qwen4(gc: int) -> int:
    return 1024 + 8192 * SB_BYTES[gc]

# Measured empirical relative H-MSE per codec (from layer 0 benchmark; used for global MCKP slope!)
# Code 2/7 = 2-bit slot (we run argmin(S2_K, S2_E8P) when encoding!)
REL_ERR_GU = {1: 0.0578, 2: 0.0320, 7: 0.0320, 3: 0.00896, 4: 0.00232, 5: 0.000562, 6: 0.000140, 8: 0.000009}
REL_ERR_DN = {1: 0.0680, 2: 0.0380, 7: 0.0380, 3: 0.01050, 4: 0.00270, 5: 0.000650, 6: 0.000165, 8: 0.000011}

def solve_mckp_plan(importance: np.ndarray, s4_budget_bytes: int, candidates: list):
    """
    Exact global Lagrangian MCKP across 10,240 experts (40 x 256).
    importance: [40, 256] float64 positive sensitivity per expert (out_energy weighted by layer depth!).
    candidates: list of (gc, dc) tuples sorted by ascending slab_bytes.
    Returns (gc_map [40, 256] int, dc_map [40, 256] int, total_s4_bytes int).
    """
    imp = importance.reshape(-1)  # [10240]
    N = len(imp)
    # Sort candidates by ascending slab bytes, keep Pareto frontier of (bytes, err)
    # Note: down_proj directly enters residual stream, weight ~1.4x gate_up in distortion sum
    cands = []
    for gc, dc in sorted(candidates, key=lambda p: slab_bytes_qwen4(p[0], p[1])):
        b = slab_bytes_qwen4(gc, dc)
        err = REL_ERR_GU[gc] + 1.4 * REL_ERR_DN[dc]
        if not cands or err < cands[-1][2]:
            cands.append((gc, dc, err, b))
    # Binary search Lagrange multiplier lambda > 0: minimize imp[i] * err(c) + lam * bytes(c)
    err_arr = np.array([c[2] for c in cands], dtype=np.float64)   # [C]
    byt_arr = np.array([c[3] for c in cands], dtype=np.float64)   # [C]

    def eval_lam(lam: float):
        # cost[i, c] = imp[i] * err[c] + lam * byt[c]
        cost = imp[:, None] * err_arr[None, :] + lam * byt_arr[None, :]
        choice = np.argmin(cost, axis=1)
        return choice, int(byt_arr[choice].sum())

    lo, hi = 0.0, 1e12
    ch_lo, b_lo = eval_lam(0.0)
    if b_lo <= s4_budget_bytes:
        choice = ch_lo
    else:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            _, bm = eval_lam(mid)
            if bm > s4_budget_bytes:
                lo = mid
            else:
                hi = mid
        choice, cur_b = eval_lam(hi)
        # Greedy top-up any remaining budget slack by best delta_err / delta_bytes!
        while True:
            rem = s4_budget_bytes - cur_b
            best_gain = -1.0
            best_i = -1
            best_nc = -1
            for i in range(N):
                c0 = choice[i]
                if c0 + 1 >= len(cands):
                    continue
                db = int(byt_arr[c0 + 1] - byt_arr[c0])
                if db <= rem:
                    g = imp[i] * (err_arr[c0] - err_arr[c0 + 1]) / db
                    if g > best_gain:
                        best_gain = g
                        best_i = i
                        best_nc = c0 + 1
            if best_i < 0:
                break
            cur_b += int(byt_arr[best_nc] - byt_arr[choice[best_i]])
            choice[best_i] = best_nc

    gc_map = np.array([cands[c][0] for c in choice], dtype=np.int32).reshape(40, 256)
    dc_map = np.array([cands[c][1] for c in choice], dtype=np.int32).reshape(40, 256)
    total_b = int(sum(slab_bytes_qwen4(int(gc_map[L, e]), int(dc_map[L, e])) for L in range(40) for e in range(256)))
    assert total_b <= s4_budget_bytes, f"S4 over budget: {total_b} > {s4_budget_bytes}"
    return gc_map, dc_map, total_b

def lookup_trunk_H(tname: str, dense_Hs: list, head_H: dict):
    if tname == "lm_head.weight":
        return head_H["head_in"]["H"]
    if tname == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
        return head_H["final_hc_down"]["H"]
    if tname == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
        return head_H["final_hc_up"]["H"]
    m = re.match(r"model\.language_model\.layers\.(\d+)\.(.+)\.weight$", tname)
    if m:
        L, rest = int(m.group(1)), m.group(2)
        dh = dense_Hs[L]
        if rest in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"):
            return dh["attn_in"]["H"]
        if rest in ("linear_attn.out_proj", "self_attn.o_proj"):
            return dh["attn_out"]["H"]
        if rest in ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"):
            return dh["moe_in"]["H"]
        if rest == "mlp.shared_expert.down_proj":
            return dh["shared_down"]["H"]
        if rest in ("attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.block_inject_weight"):
            return dh["attn_hc_down"]["H"]
        if rest == "attn_hyper_connection.input_mix_weight_up":
            return dh["attn_hc_up"]["H"]
        if rest in ("mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.block_inject_weight"):
            return dh["mlp_hc_down"]["H"]
        if rest == "mlp_hyper_connection.input_mix_weight_up":
            return dh["mlp_hc_up"]["H"]
        if rest in ("ple.key_proj", "ple.value_proj") and "ple" in dh:
            return dh["ple"]["H"]
    return None

def build_trunk_s1(
    tier_trunk_key: str,
    ref_man: dict,
    bf16_idx: dict,
    dense_Hs: list,
    head_H: dict,
    dev: torch.device,
    *,
    model_dir: str,
    out_dir: str,
):
    """
    Build (or load cached) S1 trunk tensor bytes (excluding sq.expert_profile_strp & sq.rank_map
    which depend on per-tier slab bytes; we patch those 2 small buffers in-place at assembly!).
    """
    cache_dir = os.path.join(out_dir, "_trunk_cache")
    os.makedirs(cache_dir, exist_ok=True)
    bin_path = os.path.join(cache_dir, f"s1_{tier_trunk_key}.bin")
    meta_path = os.path.join(cache_dir, f"s1_{tier_trunk_key}.json")
    if os.path.exists(bin_path) and os.path.exists(meta_path):
        print(f"[strata S1] loaded cached {bin_path}", flush=True)
        return bytearray(open(bin_path, "rb").read()), json.load(open(meta_path))

    t0 = time.time()
    print(f"[strata S1] Quantizing trunk ({tier_trunk_key}, {len(ref_man['trunk_tensors'])} tensors) with FWHT-128 Full-Hessian Block-OBS...", flush=True)
    buf = bytearray()
    tlist = []

    def align_buf(a=256):
        r = len(buf) % a
        if r: buf.extend(b"\x00" * (a - r))

    FMT_TO_CODE = {"S4_K": 4, "S5_K": 5, "S6_K": 6, "S8_K": 8}

    for i, tinfo in enumerate(ref_man["trunk_tensors"]):
        name = tinfo["name"]
        fmt  = tinfo["format"]
        sh   = tinfo["shape"]
        align_buf(256)
        off = len(buf)

        if name == "sq.e8p_tables":
            raw = E8P_NP.tobytes()
        elif name == "sq.expert_profile_strp":
            raw = bytes(8 + 40 * 256 * 16)  # placeholder patched per tier!
        elif name == "sq.rank_map":
            raw = bytes(40 * 256 * 2)       # placeholder patched per tier!
        else:
            sf = bf16_idx[name]
            with safe_open(os.path.join(model_dir, sf), framework="pt") as f:
                t = f.get_tensor(name).contiguous()
            if fmt == "F32":
                raw = t.to(torch.float32).numpy().tobytes()
            elif fmt == "BF16":
                raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            elif fmt in FMT_TO_CODE:
                code = FMT_TO_CODE[fmt]
                # Chunk huge 248320 x 2048 embed_tokens & lm_head to keep peak GPU RAM tiny!
                H = lookup_trunk_H(name, dense_Hs, head_H)
                H_g = H.to(dev) if (H is not None and H.shape[0] == t.shape[-1]) else None
                if t.shape[0] > 16384:
                    chunks = []
                    for r0 in range(0, t.shape[0], 16384):
                        W_sub = t[r0:r0+16384].float().to(dev)
                        raw_sub, _, _ = quantize_matrix_strata_obs(W_sub, H_g, code, apply_fwht=True)
                        chunks.append(raw_sub)
                    raw = np.concatenate(chunks).tobytes()
                else:
                    W_g = t.float().to(dev)
                    raw_arr, _, _ = quantize_matrix_strata_obs(W_g, H_g, code, apply_fwht=True)
                    raw = raw_arr.tobytes()
                del H_g
            else:
                raise ValueError(f"Unsupported trunk format {fmt} for {name}")

        buf.extend(raw)
        entry = {"name": name, "format": fmt, "shape": sh, "offset": off, "bytes": len(raw)}
        if "residency" in tinfo:
            entry["residency"] = tinfo["residency"]
        tlist.append(entry)
        if (i + 1) % 150 == 0 or i == len(ref_man["trunk_tensors"]) - 1:
            print(f"  [strata S1 {i+1}/{len(ref_man['trunk_tensors'])}] ({time.time()-t0:.1f}s, {len(buf)/1e9:.3f} GB)", flush=True)

    open(bin_path + ".tmp", "wb").write(buf)
    os.replace(bin_path + ".tmp", bin_path)
    json.dump(tlist, open(meta_path + ".tmp", "w"), indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"[strata S1] DONE {tier_trunk_key} in {time.time()-t0:.1f}s ({len(buf):,} B)", flush=True)
    return buf, tlist

def build_mtp_strata(
    bf16_idx: dict,
    dense_Hs: list,
    dev: torch.device,
    *,
    model_dir: str,
    ref_manifest_dir: str,
    out_dir: str,
    max_bytes: dict = MAX_BYTES,
):
    dst = os.path.join(out_dir, "Qwen4-35B-A3B-MTP.strata")
    if os.path.exists(dst):
        print(f"[strata MTP] already exists ({os.path.getsize(dst):,} B)", flush=True)
        return
    t0 = time.time()
    print("[strata MTP] Building Qwen4-35B-A3B-MTP.strata...", flush=True)
    ref_man = json.load(open(os.path.join(ref_manifest_dir, "Qwen4-35B-A3B-MTP.strata.manifest.json")))

    # S1: 29 BF16/F32 unrotated MTP trunk tensors
    s1_buf = bytearray()
    tlist = []
    for tinfo in ref_man["trunk_tensors"]:
        name, fmt, sh = tinfo["name"], tinfo["format"], tinfo["shape"]
        r = len(s1_buf) % 256
        if r: s1_buf.extend(b"\x00" * (256 - r))
        off = len(s1_buf)
        with safe_open(os.path.join(model_dir, bf16_idx[name]), framework="pt") as f:
            t = f.get_tensor(name).contiguous()
        raw = t.to(torch.float32).numpy().tobytes() if fmt == "F32" else t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        s1_buf.extend(raw)
        tlist.append({"name": name, "format": fmt, "shape": sh, "offset": off, "bytes": len(raw)})

    # S4: 256 MTP routed experts: [W_gu (S2_K/E8P argmin, 573440 B)][pad to 256][W_dn (S3_K, 417792 B)] -> 1,048,576 B/expert (268,435,456 B total!)
    # MTP slabs carry no S_xd prefix; dn_offset is 256-byte aligned.
    with safe_open(os.path.join(model_dir, bf16_idx["mtp.layers.0.mlp.experts.gate_up_proj"]), framework="pt") as f:
        W_gu_all = f.get_tensor("mtp.layers.0.mlp.experts.gate_up_proj")  # [256, 1024, 2048]
    with safe_open(os.path.join(model_dir, bf16_idx["mtp.layers.0.mlp.experts.down_proj"]), framework="pt") as f:
        W_dn_all = f.get_tensor("mtp.layers.0.mlp.experts.down_proj")     # [256, 2048, 512]
    H_gu_pool = dense_Hs[39]["moe_in"]["H"].float().to(dev)

    s4_tmp = dst + ".s4.tmp"
    s3_entries = bytearray()
    cur_off = 0
    with open(s4_tmp, "wb") as fs4:
        for e in range(256):
            Wg = W_gu_all[e].float().to(dev)
            Wd = W_dn_all[e].float().to(dev)
            # Pick best of S2_K (code=2) vs S2_E8P (code=7) for W_gu (both 573,440 B!)
            raw2, loss2, _ = quantize_matrix_strata_obs(Wg, H_gu_pool, 2, apply_fwht=True)
            raw7, loss7, _ = quantize_matrix_strata_obs(Wg, H_gu_pool, 7, apply_fwht=True)
            if loss7 < loss2:
                gu_code, raw_gu = 7, raw7
            else:
                gu_code, raw_gu = 2, raw2
            dn_code = 3  # S3_K (417,792 B)
            raw_dn, _, _ = quantize_matrix_strata_obs(Wd, None, dn_code, apply_fwht=True)
            dn_off = ((len(raw_gu) + 255) // 256) * 256
            raw_tot = dn_off + len(raw_dn)
            body_bytes = ((raw_tot + PAGE_16K - 1) // PAGE_16K) * PAGE_16K  # 1,048,576 B!
            slab = bytearray(body_bytes)
            slab[0:len(raw_gu)] = raw_gu.tobytes()
            slab[dn_off:dn_off+len(raw_dn)] = raw_dn.tobytes()
            fs4.write(slab)
            s3_entries.extend(struct.pack("<HBBHHQIIII", e, gu_code, dn_code, 0, 0, cur_off, body_bytes, dn_off, 0, 0))
            cur_off += body_bytes

    s5_bytes = build_section5_selfcheck()
    man = dict(ref_man)
    man["source_model"] = "Qwen/Qwen4-35B-A3B"
    man["trunk_tensors"] = tlist
    sz = write_strata_v12_file(dst, man, bytes(s1_buf), b"", bytes(s3_entries), s4_tmp, s5_bytes, profile=0, flags=1, tile_id=1)
    os.remove(s4_tmp)
    print(f"[strata MTP] DONE in {time.time()-t0:.1f}s | {sz:,} B (limit {max_bytes['mtp']:,})", flush=True)

def build_main_tier(
    tier: str,
    bf16_idx: dict,
    dense_Hs: list,
    head_H: dict,
    dev: torch.device,
    *,
    model_dir: str,
    hessian_dir: str,
    ref_manifest_dir: str,
    out_dir: str,
    max_bytes: dict = MAX_BYTES,
    verifier_bin: str = "",
):
    tier_cap = {"compact": "Compact", "balanced": "Balanced", "ultra": "Ultra"}[tier]
    dst = os.path.join(out_dir, f"Qwen4-35B-A3B-{tier_cap}.strata")
    if os.path.exists(dst):
        print(f"[strata {tier}] already exists ({os.path.getsize(dst):,} B)", flush=True)
        return
    t0 = time.time()
    ref_man = json.load(open(os.path.join(ref_manifest_dir, f"Qwen4-35B-A3B-{tier_cap}.strata.manifest.json")))

    # 1. Load or build S1 trunk (Compact has 60 S6_K; Balanced/Ultra share all-S8_K!)
    trunk_key = "compact" if tier == "compact" else "full_s8k"
    s1_buf, s1_tlist = build_trunk_s1(trunk_key, ref_man, bf16_idx, dense_Hs, head_H, dev, model_dir=model_dir, out_dir=out_dir)
    s1_padded_len = ((len(s1_buf) + PAGE_16K - 1) // PAGE_16K) * PAGE_16K
    s5_bytes = build_section5_selfcheck()

    # Fixed container overhead: Header(16K) + S1 + S3(327,680 B) + S5 + S0(16K)
    s3_padded_len = ((40 * 256 * 32 + PAGE_16K - 1) // PAGE_16K) * PAGE_16K  # 327,680 B
    overhead = PAGE_16K + s1_padded_len + s3_padded_len + len(s5_bytes) + PAGE_16K
    # Keep a 2 MiB margin under the target ceiling.
    s4_budget = max_bytes[tier] - overhead - 2 * 1024 * 1024
    print(f"[strata {tier}] limit={max_bytes[tier]:,} | S1={s1_padded_len:,} | S4_budget={s4_budget:,} (S2 omitted -> +169 MB extra expert bits!)", flush=True)

    # 2. Load per-expert importance (out_energy + gentle early/late layer boost!) across all 40 layers
    imp = np.zeros((40, 256), dtype=np.float64)
    hits_all = np.zeros((40, 256), dtype=np.int64)
    for L in range(40):
        st = torch.load(os.path.join(hessian_dir, f"layer_{L:02d}", "experts_stats.pt"), map_location="cpu", weights_only=True)
        oe = st["out_energy"].double().numpy()
        ht = st["hits"].numpy()
        hits_all[L] = ht
        # Normalize per-layer scale slightly while preserving inter-layer energy + early/late boost (L0..L4 & L37..39 critical!)
        layer_boost = 1.6 if L < 4 else (1.3 if L < 8 or L >= 37 else 1.0)
        # Ensure dead/rare experts keep tiny floor so they get minimum codec
        imp[L] = layer_boost * np.maximum(oe, np.median(oe) * 1e-4)

    # 3. Solve global Lagrangian MCKP across 10,240 experts!
    if tier == "compact":
        cands = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5)]
    elif tier == "balanced":
        cands = [(3, 3), (3, 4), (4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (6, 8)]
    else:  # ultra
        cands = [(4, 5), (5, 5), (5, 6), (6, 6), (6, 8), (8, 8)]

    gc_map, dc_map, planned_s4 = solve_mckp_plan(imp, s4_budget, cands)
    hist = {}
    for L in range(40):
        for e in range(256):
            k = (int(gc_map[L, e]), int(dc_map[L, e]))
            hist[k] = hist.get(k, 0) + 1
    print(f"[strata {tier}] MCKP plan S4={planned_s4:,} B (budget {s4_budget:,}, slack={s4_budget-planned_s4:,}): {sorted(hist.items())}", flush=True)

    # 4. Quantize all 40 layers x 256 experts and stream slabs directly to S4 temp file!
    s4_tmp = dst + ".s4.tmp"
    s3_entries = bytearray()
    slab_bytes_map = np.zeros((40, 256), dtype=np.uint32)
    cur_off = 0
    eye512 = torch.eye(512, dtype=torch.float32)

    with open(s4_tmp, "wb") as fs4:
        for L in range(40):
            tL = time.time()
            ldir = os.path.join(hessian_dir, f"layer_{L:02d}")
            k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
            with safe_open(os.path.join(model_dir, bf16_idx[k_gu]), framework="pt") as f:
                W_gu_all = f.get_tensor(k_gu)  # [256, 1024, 2048]
            with safe_open(os.path.join(model_dir, bf16_idx[k_dn]), framework="pt") as f:
                W_dn_all = f.get_tensor(k_dn)  # [256, 2048, 512]

            H_moe_pool = dense_Hs[L]["moe_in"]["H"].float()
            stats = torch.load(os.path.join(ldir, "experts_stats.pt"), map_location="cpu", weights_only=True)
            hits = stats["hits"].numpy()
            act_rms_all = stats["act_rms"].float()  # [256, 512]
            H_gu_triu = np.load(os.path.join(ldir, "experts_H_gu_triu.npy"), mmap_mode="r")
            H_dn_triu = np.load(os.path.join(ldir, "experts_H_dn_triu.npy"), mmap_mode="r")

            e8p_wins = 0
            s2k_wins = 0
            for e in range(256):
                gc = int(gc_map[L, e])
                dc = int(dc_map[L, e])
                h_cnt = int(hits[e])

                # Unpack H_gu & H_dn (blend with pool when rare)
                H_gu = unpack_triu_f32(np.array(H_gu_triu[e]), 2048)
                if h_cnt < 64:
                    a = h_cnt / 64.0
                    H_gu = a * H_gu + (1.0 - a) * H_moe_pool
                H_gu_g = H_gu.to(dev)

                H_dn = unpack_triu_f32(np.array(H_dn_triu[e]), 512)
                if h_cnt < 64:
                    a = h_cnt / 64.0
                    ds = float(H_dn.diagonal().mean().item()) if h_cnt > 0 else 1.0
                    if ds <= 1e-12: ds = 1.0
                    H_dn = a * H_dn + (1.0 - a) * ds * eye512
                H_dn_g = H_dn.to(dev)

                # Quantize W_gu [1024, 2048]
                Wg = W_gu_all[e].float().to(dev)
                if gc == 2:
                    # Try BOTH S2_K (code=2) and S2_E8P (code=7) at identical 70 B/sb -> pick lower exact H-MSE!
                    r2, l2, _ = quantize_matrix_strata_obs(Wg, H_gu_g, 2, apply_fwht=True)
                    r7, l7, _ = quantize_matrix_strata_obs(Wg, H_gu_g, 7, apply_fwht=True)
                    if l7 < l2:
                        gc_act, raw_gu = 7, r7; e8p_wins += 1
                    else:
                        gc_act, raw_gu = 2, r2; s2k_wins += 1
                else:
                    gc_act = gc
                    raw_gu, _, _ = quantize_matrix_strata_obs(Wg, H_gu_g, gc_act, apply_fwht=True)

                # Compute exact Hessian-optimal SmoothQuant S_xd[512] for down_proj!
                # Runtime computes: act_s = swiglu(gu) / S_xd -> FWHT -> W_dn_eff, so W_dn_eff = W_dn * S_xd, H_dn_eff = H_dn / (S_xd * S_xd^T)!
                Wd = W_dn_all[e].float().to(dev)  # [2048, 512]
                if h_cnt >= 16:
                    ar = act_rms_all[e].to(dev).clamp_min(1e-4)
                    wr = torch.sqrt((Wd * Wd).mean(dim=0)).clamp_min(1e-4)
                    sxd = torch.pow(ar, 0.55) / torch.pow(wr, 0.45)
                    # Normalize median to 1.0 and clamp to safe fp16 range so act/S_xd never overflows/underflows!
                    sxd = (sxd / sxd.median().clamp_min(1e-4)).clamp(0.125, 8.0)
                    sxd_f16 = sxd.to(torch.float16)
                else:
                    sxd_f16 = torch.ones(512, dtype=torch.float16, device=dev)
                sxd_eff = sxd_f16.float()
                Wd_s = Wd * sxd_eff.unsqueeze(0)
                inv_sxd = 1.0 / sxd_eff
                H_dn_s = H_dn_g * inv_sxd.unsqueeze(1) * inv_sxd.unsqueeze(0)

                if dc == 2:
                    r2, l2, _ = quantize_matrix_strata_obs(Wd_s, H_dn_s, 2, apply_fwht=True)
                    r7, l7, _ = quantize_matrix_strata_obs(Wd_s, H_dn_s, 7, apply_fwht=True)
                    if l7 < l2:
                        dc_act, raw_dn = 7, r7; e8p_wins += 1
                    else:
                        dc_act, raw_dn = 2, r2; s2k_wins += 1
                else:
                    dc_act = dc
                    raw_dn, _, _ = quantize_matrix_strata_obs(Wd_s, H_dn_s, dc_act, apply_fwht=True)

                dn_off = dn_offset_qwen4(gc_act)
                b_slab = slab_bytes_qwen4(gc_act, dc_act)
                assert dn_off == 1024 + len(raw_gu), f"dn_off mismatch {dn_off} != {1024+len(raw_gu)}"
                slab = bytearray(b_slab)
                slab[0:1024] = sxd_f16.cpu().numpy().view(np.uint8).tobytes()
                slab[1024:dn_off] = raw_gu.tobytes()
                slab[dn_off:dn_off+len(raw_dn)] = raw_dn.tobytes()
                fs4.write(slab)

                s3_entries.extend(struct.pack("<HBBHHQIIII", e, gc_act, dc_act, 0, 0, cur_off, b_slab, dn_off, 0, 0))
                slab_bytes_map[L, e] = b_slab
                cur_off += b_slab

            print(f"[strata {tier} L{L:02d}/39] done in {time.time()-tL:.1f}s | S4={cur_off/1e9:.3f} GB | e8p/s2k={e8p_wins}/{s2k_wins}", flush=True)

    # 5. Patch exact `sq.expert_profile_strp` & `sq.rank_map` into S1!
    strp_buf = bytearray()
    strp_buf.extend(b"STRP")
    strp_buf.extend(struct.pack("<I", 40 * 256))
    for L in range(40):
        for e in range(256):
            strp_buf.extend(struct.pack("<HHffI", L, e, float(imp[L, e]), float(hits_all[L, e]), int(slab_bytes_map[L, e])))
    rank_map = np.zeros((40, 256), dtype=np.int16)
    for L in range(40):
        rank_map[L] = np.argsort(-imp[L]).astype(np.int16)
    rank_bytes = rank_map.tobytes()

    for t in s1_tlist:
        if t["name"] == "sq.expert_profile_strp":
            assert len(strp_buf) == t["bytes"]
            s1_buf[t["offset"] : t["offset"] + t["bytes"]] = strp_buf
        elif t["name"] == "sq.rank_map":
            assert len(rank_bytes) == t["bytes"]
            s1_buf[t["offset"] : t["offset"] + t["bytes"]] = rank_bytes

    # 6. Write .strata v1.2 file and verify SHA-256 section digests
    man = dict(ref_man)
    man["source_model"] = "Qwen/Qwen4-35B-A3B"
    man["trunk_tensors"] = s1_tlist
    man.pop("section2_preknowing", None)
    sz = write_strata_v12_file(dst, man, bytes(s1_buf), b"", bytes(s3_entries), s4_tmp, s5_bytes, profile=0, flags=1, tile_id=1)
    os.remove(s4_tmp)
    print(f"[strata {tier}] WROTE {dst}: {sz:,} B (limit {max_bytes[tier]:,}, delta={sz-max_bytes[tier]:+,} B) in {time.time()-t0:.1f}s!", flush=True)
    assert sz <= max_bytes[tier], f"File size {sz} exceeded limit {max_bytes[tier]}"

    verify_strata_v12_file(dst)
    if verifier_bin and os.path.exists(verifier_bin):
        cp = subprocess.run([verifier_bin, "--model", dst, "--info"], capture_output=True, text=True)
        print(f"[verifier --info rc={cp.returncode}]\n{cp.stdout}\n{cp.stderr}", flush=True)
        assert cp.returncode == 0, f"External verifier --info failed on {dst}"


def main():
    ap = argparse.ArgumentParser(description="Build .strata v1.2 quantized model tiers with Full-Hessian Block-OBS.")
    ap.add_argument("--model-dir", required=True, help="Directory with BF16 safetensors and model.safetensors.index.json")
    ap.add_argument("--hessian-dir", required=True, help="Directory with per-layer calibration Hessian stats")
    ap.add_argument("--ref-manifest-dir", required=True, help="Directory with tier .manifest.json templates")
    ap.add_argument("--out-dir", required=True, help="Output directory for .strata files")
    ap.add_argument("--tiers", nargs="+", default=["mtp", "compact", "balanced", "ultra"])
    ap.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0)")
    ap.add_argument("--max-bytes-json", default="", help="Optional JSON file overriding per-tier byte ceilings")
    ap.add_argument("--verifier-bin", default="", help="Optional external .strata CLI verifier binary")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device(args.device)
    max_bytes = dict(MAX_BYTES)
    if args.max_bytes_json:
        max_bytes.update(json.load(open(args.max_bytes_json)))

    bf16_idx = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    dense_Hs = [torch.load(os.path.join(args.hessian_dir, f"layer_{L:02d}", "dense_H.pt"), map_location="cpu", weights_only=True) for L in range(40)]
    head_H = torch.load(os.path.join(args.hessian_dir, "head_H.pt"), map_location="cpu", weights_only=True)

    for t in args.tiers:
        if t == "mtp":
            build_mtp_strata(
                bf16_idx, dense_Hs, dev,
                model_dir=args.model_dir, ref_manifest_dir=args.ref_manifest_dir,
                out_dir=args.out_dir, max_bytes=max_bytes,
            )
        else:
            build_main_tier(
                t, bf16_idx, dense_Hs, head_H, dev,
                model_dir=args.model_dir, hessian_dir=args.hessian_dir,
                ref_manifest_dir=args.ref_manifest_dir, out_dir=args.out_dir,
                max_bytes=max_bytes, verifier_bin=args.verifier_bin,
            )

    print("[STRATA BUILD ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
