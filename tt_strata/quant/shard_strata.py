#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""
Sharded multi-GPU builder for Qwen4-35B-A3B Strata v1.2 tiers (`balanced`, `ultra`).
Allows multiple GPUs to quantize layers [layer_start..layer_end) in parallel into
_shards_{tier}/L{L:02d}.slabs + L{L:02d}.meta.json, then assemble into a .strata v1.2 file.
"""
import argparse, json, os, shutil, struct, subprocess, sys, time
import numpy as np
import torch
from safetensors import safe_open

from tt_strata.format.strata_core import (
    PAGE_16K,
    build_section5_selfcheck,
    quantize_matrix_strata_obs,
    unpack_triu_f32,
    verify_strata_v12_file,
    write_strata_v12_file,
)
from tt_strata.quant.build_strata import (
    MAX_BYTES,
    build_trunk_s1,
    dn_offset_qwen4,
    slab_bytes_qwen4,
    solve_mckp_plan,
)


def compute_plan_and_imp(tier: str, s1_padded_len: int, *, hessian_dir: str, max_bytes: dict = MAX_BYTES):
    s5_len = len(build_section5_selfcheck())
    s3_padded_len = ((40 * 256 * 32 + PAGE_16K - 1) // PAGE_16K) * PAGE_16K
    overhead = PAGE_16K + s1_padded_len + s3_padded_len + s5_len + PAGE_16K
    s4_budget = max_bytes[tier] - overhead - 2 * 1024 * 1024

    imp = np.zeros((40, 256), dtype=np.float64)
    hits_all = np.zeros((40, 256), dtype=np.int64)
    for L in range(40):
        st = torch.load(os.path.join(hessian_dir, f"layer_{L:02d}", "experts_stats.pt"), map_location="cpu", weights_only=True)
        oe = st["out_energy"].double().numpy()
        hits_all[L] = st["hits"].numpy()
        layer_boost = 1.6 if L < 4 else (1.3 if L < 8 or L >= 37 else 1.0)
        imp[L] = layer_boost * np.maximum(oe, np.median(oe) * 1e-4)

    if tier == "compact":
        cands = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5)]
    elif tier == "balanced":
        cands = [(3, 3), (3, 4), (4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (6, 8)]
    else:
        cands = [(4, 5), (5, 5), (5, 6), (6, 6), (6, 8), (8, 8)]

    gc_map, dc_map, planned_s4 = solve_mckp_plan(imp, s4_budget, cands)
    return gc_map, dc_map, planned_s4, s4_budget, imp, hits_all


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU sharded .strata v1.2 builder and assembler.")
    ap.add_argument("--model-dir", required=True, help="Directory with BF16 safetensors")
    ap.add_argument("--hessian-dir", required=True, help="Directory with per-layer Hessian stats")
    ap.add_argument("--ref-manifest-dir", required=True, help="Directory with tier .manifest.json templates")
    ap.add_argument("--out-dir", required=True, help="Output directory for shards and final .strata")
    ap.add_argument("--tier", required=True, choices=["balanced", "ultra"])
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--layer-end", type=int, default=40)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-bytes-json", default="")
    ap.add_argument("--verifier-bin", default="")
    ap.add_argument("--prep-trunk", action="store_true", help="Build cached S1 trunk first and exit")
    ap.add_argument("--assemble", action="store_true", help="Wait for all 40 shards and assemble .strata")
    args = ap.parse_args()
    max_bytes = dict(MAX_BYTES)
    if args.max_bytes_json:
        max_bytes.update(json.load(open(args.max_bytes_json)))

    tier = args.tier
    tier_cap = {"balanced": "Balanced", "ultra": "Ultra"}[tier]
    dst = os.path.join(args.out_dir, f"Qwen4-35B-A3B-{tier_cap}.strata")
    if os.path.exists(dst):
        print(f"[shard {tier}] {dst} already exists, exiting.", flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    shard_dir = os.path.join(args.out_dir, f"_shards_{tier}")
    os.makedirs(shard_dir, exist_ok=True)
    dev = torch.device(args.device)

    bf16_idx = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    ref_man = json.load(open(os.path.join(args.ref_manifest_dir, f"Qwen4-35B-A3B-{tier_cap}.strata.manifest.json")))

    if args.prep_trunk:
        dense_Hs = [torch.load(os.path.join(args.hessian_dir, f"layer_{L:02d}", "dense_H.pt"), map_location="cpu", weights_only=True) for L in range(40)]
        head_H = torch.load(os.path.join(args.hessian_dir, "head_H.pt"), map_location="cpu", weights_only=True)
        s1_buf, _ = build_trunk_s1("full_s8k", ref_man, bf16_idx, dense_Hs, head_H, dev, model_dir=args.model_dir, out_dir=args.out_dir)
        print(f"[shard {tier}] S1 full_s8k ready ({len(s1_buf):,} B)", flush=True)
        return

    # Wait for cached full_s8k S1 trunk to be ready!
    bin_path = os.path.join(args.out_dir, "_trunk_cache", "s1_full_s8k.bin")
    meta_path = os.path.join(args.out_dir, "_trunk_cache", "s1_full_s8k.json")
    while not (os.path.exists(bin_path) and os.path.exists(meta_path)):
        time.sleep(5)
    s1_len = os.path.getsize(bin_path)
    s1_padded_len = ((s1_len + PAGE_16K - 1) // PAGE_16K) * PAGE_16K

    gc_map, dc_map, planned_s4, s4_budget, imp, hits_all = compute_plan_and_imp(tier, s1_padded_len, hessian_dir=args.hessian_dir, max_bytes=max_bytes)
    if args.layer_start == 0:
        hist = {}
        for L in range(40):
            for e in range(256):
                k = (int(gc_map[L, e]), int(dc_map[L, e]))
                hist[k] = hist.get(k, 0) + 1
        print(f"[shard {tier}] MCKP S4={planned_s4:,} B (budget {s4_budget:,}, slack={s4_budget-planned_s4:,}): {sorted(hist.items())}", flush=True)

    eye512 = torch.eye(512, dtype=torch.float32)

    for L in range(args.layer_start, args.layer_end):
        slab_f = os.path.join(shard_dir, f"L{L:02d}.slabs")
        meta_f = os.path.join(shard_dir, f"L{L:02d}.meta.json")
        if os.path.exists(slab_f) and os.path.exists(meta_f):
            print(f"[shard {tier} L{L:02d}] already done, skipping.", flush=True)
            continue

        tL = time.time()
        ldir = os.path.join(args.hessian_dir, f"layer_{L:02d}")
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        with safe_open(os.path.join(args.model_dir, bf16_idx[k_gu]), framework="pt") as f:
            W_gu_all = f.get_tensor(k_gu)
        with safe_open(os.path.join(args.model_dir, bf16_idx[k_dn]), framework="pt") as f:
            W_dn_all = f.get_tensor(k_dn)

        dense_H = torch.load(os.path.join(ldir, "dense_H.pt"), map_location="cpu", weights_only=True)
        H_moe_pool = dense_H["moe_in"]["H"].float()
        stats = torch.load(os.path.join(ldir, "experts_stats.pt"), map_location="cpu", weights_only=True)
        hits = stats["hits"].numpy()
        act_rms_all = stats["act_rms"].float()
        H_gu_triu = np.load(os.path.join(ldir, "experts_H_gu_triu.npy"), mmap_mode="r")
        H_dn_triu = np.load(os.path.join(ldir, "experts_H_dn_triu.npy"), mmap_mode="r")

        tmp_slab = slab_f + f".tmp.{os.getpid()}"
        entries = []
        with open(tmp_slab, "wb") as fs:
            for e in range(256):
                gc = int(gc_map[L, e])
                dc = int(dc_map[L, e])
                h_cnt = int(hits[e])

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

                Wg = W_gu_all[e].float().to(dev)
                raw_gu, _, _ = quantize_matrix_strata_obs(Wg, H_gu_g, gc, apply_fwht=True)

                Wd = W_dn_all[e].float().to(dev)
                if h_cnt >= 16:
                    ar = act_rms_all[e].to(dev).clamp_min(1e-4)
                    wr = torch.sqrt((Wd * Wd).mean(dim=0)).clamp_min(1e-4)
                    sxd = torch.pow(ar, 0.55) / torch.pow(wr, 0.45)
                    sxd = (sxd / sxd.median().clamp_min(1e-4)).clamp(0.125, 8.0)
                    sxd_f16 = sxd.to(torch.float16)
                else:
                    sxd_f16 = torch.ones(512, dtype=torch.float16, device=dev)
                sxd_eff = sxd_f16.float()
                Wd_s = Wd * sxd_eff.unsqueeze(0)
                inv_sxd = 1.0 / sxd_eff
                H_dn_s = H_dn_g * inv_sxd.unsqueeze(1) * inv_sxd.unsqueeze(0)
                raw_dn, _, _ = quantize_matrix_strata_obs(Wd_s, H_dn_s, dc, apply_fwht=True)

                dn_off = dn_offset_qwen4(gc)
                b_slab = slab_bytes_qwen4(gc, dc)
                assert dn_off == 1024 + len(raw_gu)
                slab = bytearray(b_slab)
                slab[0:1024] = sxd_f16.cpu().numpy().view(np.uint8).tobytes()
                slab[1024:dn_off] = raw_gu.tobytes()
                slab[dn_off:dn_off+len(raw_dn)] = raw_dn.tobytes()
                fs.write(slab)
                entries.append([e, gc, dc, b_slab, dn_off])

        os.replace(tmp_slab, slab_f)
        tmp_meta = meta_f + f".tmp.{os.getpid()}"
        json.dump(entries, open(tmp_meta, "w"))
        os.replace(tmp_meta, meta_f)
        print(f"[shard {tier} L{L:02d}/39] done in {time.time()-tL:.1f}s | bytes={os.path.getsize(slab_f):,}", flush=True)

    if args.assemble:
        t0 = time.time()
        while sum(1 for L in range(40) if os.path.exists(os.path.join(shard_dir, f"L{L:02d}.meta.json"))) < 40:
            time.sleep(5)
        print(f"[assemble {tier}] All 40 layer shards ready; concatenating S4 + writing {dst}...", flush=True)
        s1_buf = bytearray(open(bin_path, "rb").read())
        s1_tlist = json.load(open(meta_path))
        s5_bytes = build_section5_selfcheck()

        s4_tmp = dst + ".s4.tmp"
        s3_entries = bytearray()
        slab_bytes_map = np.zeros((40, 256), dtype=np.uint32)
        cur_off = 0
        with open(s4_tmp, "wb") as fs4:
            for L in range(40):
                entries = json.load(open(os.path.join(shard_dir, f"L{L:02d}.meta.json")))
                with open(os.path.join(shard_dir, f"L{L:02d}.slabs"), "rb") as fsrc:
                    shutil.copyfileobj(fsrc, fs4, length=16 * 1024 * 1024)
                for e, gc, dc, b_slab, dn_off in entries:
                    s3_entries.extend(struct.pack("<HBBHHQIIII", e, gc, dc, 0, 0, cur_off, b_slab, dn_off, 0, 0))
                    slab_bytes_map[L, e] = b_slab
                    cur_off += b_slab

        # Patch sq.expert_profile_strp & sq.rank_map into S1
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

        man = dict(ref_man)
        man["source_model"] = "Qwen/Qwen4-35B-A3B"
        man["trunk_tensors"] = s1_tlist
        man.pop("section2_preknowing", None)
        sz = write_strata_v12_file(dst, man, bytes(s1_buf), b"", bytes(s3_entries), s4_tmp, s5_bytes, profile=0, flags=1, tile_id=1)
        print(f"[assemble {tier}] WROTE {dst}: {sz:,} B (limit {max_bytes[tier]:,}, delta={sz-max_bytes[tier]:+,} B) in {time.time()-t0:.1f}s!", flush=True)
        assert sz <= max_bytes[tier], f"File size {sz} exceeded limit {max_bytes[tier]}"

        verify_strata_v12_file(dst)
        if args.verifier_bin and os.path.exists(args.verifier_bin):
            cp = subprocess.run([args.verifier_bin, "--model", dst, "--info"], capture_output=True, text=True)
            print(f"[verifier --info rc={cp.returncode}]\n{cp.stdout}\n{cp.stderr}", flush=True)
            assert cp.returncode == 0, f"External verifier --info failed on {dst}"


if __name__ == "__main__":
    main()
