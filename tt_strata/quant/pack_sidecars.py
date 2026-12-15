#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""
Builds Strata sidecar files for Qwen4-35B-A3B on CPU:
  1. <out_dir>/tokenizer/*
  2. <out_dir>/Qwen4-35B-A3B-Vision.strata  (profile=3, 333 lossless BF16 vision tensors)
  3. <out_dir>/Qwen4-35B-A3B-PLE-Q8_0.gguf  (21.76 GB, exact Q8_0 1-tensor GGUF)
  4. <out_dir>/Qwen4-35B-A3B-PLE-Q4.gguf    (11.52 GB, exact IQ4_NL 1-tensor GGUF with LS scale refinement)
"""
import argparse, hashlib, json, os, shutil, struct, time
import numpy as np
import torch
from safetensors import safe_open

from tt_strata.format.strata_core import PAGE_16K, _zstd_compress, pad_zstd_to_16k

def build_tokenizer(model_dir: str, out_dir: str):
    tok_dir = os.path.join(out_dir, "tokenizer")
    os.makedirs(tok_dir, exist_ok=True)
    for fn in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]:
        src = os.path.join(model_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tok_dir, fn))
    for cand in [os.path.join(model_dir, "chat_template.jinja"), os.path.join(model_dir, "tokenizer-compat/chat_template.jinja")]:
        if os.path.exists(cand):
            shutil.copy2(cand, os.path.join(tok_dir, "chat_template.jinja"))
            break
    print("[tokenizer] copied tokenizer files", flush=True)

def build_vision_strata(model_dir: str, out_dir: str, vision_manifest: str):
    dst = os.path.join(out_dir, "Qwen4-35B-A3B-Vision.strata")
    if os.path.exists(dst):
        print(f"[vision] already exists ({os.path.getsize(dst):,} B)", flush=True)
        return
    t0 = time.time()
    ref_man = json.load(open(vision_manifest))
    bf16_idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    s3_buf = bytearray()
    tensors_meta = []
    for tinfo in ref_man["tensors"]:
        name = tinfo["name"]
        sf = bf16_idx[name]
        with safe_open(os.path.join(model_dir, sf), framework="pt") as f:
            t = f.get_tensor(name).contiguous()
        want_dt = tinfo["dtype"]
        if want_dt == "BF16":
            raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        elif want_dt == "F32":
            raw = t.to(torch.float32).numpy().tobytes()
        else:
            raise ValueError(want_dt)
        off = len(s3_buf)
        s3_buf.extend(raw)
        tensors_meta.append({
            "name": name, "dtype": want_dt, "shape": list(t.shape),
            "offset": off, "nbytes": len(raw),
        })
    rem = len(s3_buf) % PAGE_16K
    if rem:
        s3_buf.extend(b"\x00" * (PAGE_16K - rem))
    man = dict(ref_man)
    man["source_model"] = "Qwen/Qwen4-35B-A3B"
    man["tensors"] = tensors_meta
    man_zstd = _zstd_compress(json.dumps(man, separators=(",", ":")).encode("utf-8"))
    s0_p = pad_zstd_to_16k(man_zstd)

    s3_off = PAGE_16K
    s0_off = s3_off + len(s3_buf)
    hdr = bytearray(PAGE_16K)
    struct.pack_into("<8sIHH", hdr, 0, b"STRATA\x00\x01", 1, 3, 6)
    struct.pack_into("<H", hdr, 0x10, 1)
    secs = [
        (0, s0_off, len(s0_p), hashlib.sha256(s0_p).digest(), 0),
        (1, 0, 0, bytes(32), 0),
        (2, 0, 0, bytes(32), 0),
        (3, s3_off, len(s3_buf), hashlib.sha256(s3_buf).digest(), 0),
        (4, 0, 0, bytes(32), 0),
        (5, 0, 0, bytes(32), 0),
    ]
    for sid, soff, slen, ssha, sfl in secs:
        struct.pack_into("<QQ32sIIQ", hdr, 0x20 + sid * 64, soff, slen, ssha, sid, sfl, 0)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(s3_buf)
        f.write(s0_p)
    os.replace(tmp, dst)
    print(f"[vision] DONE in {time.time()-t0:.1f}s | {len(tensors_meta)} tensors | {os.path.getsize(dst):,} B", flush=True)

def write_gguf_header(f, name_str, ggml_type, total_rows, meta_vals):
    def pack_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    buf = bytearray()
    buf.extend(struct.pack("<4sIQQ", b"GGUF", 3, 1, 7))
    # 7 GGUF metadata KVs for the Strata PLE table
    # 1. general.architecture (str=8)
    buf.extend(pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("strata-ple"))
    # 2. general.name (str=8)
    buf.extend(pack_str("general.name") + struct.pack("<I", 8) + pack_str(name_str))
    # 3. general.alignment (u32=4)
    buf.extend(pack_str("general.alignment") + struct.pack("<II", 4, 4096))
    # 4. strata.ple.source (str=8)
    buf.extend(pack_str("strata.ple.source") + struct.pack("<I", 8) + pack_str("qwen4_bf16"))
    # 5. qwen4exp.ple.layer_multipliers (arr=9 of u64=10)
    lm = meta_vals["layer_multipliers"]
    buf.extend(pack_str("qwen4exp.ple.layer_multipliers") + struct.pack("<IIQ", 9, 10, len(lm)))
    for v in lm: buf.extend(struct.pack("<Q", int(v)))
    # 6. qwen4exp.ple.head_vocab_sizes (arr=9 of u64=10)
    vs = meta_vals["ngram_heads_vocab_sizes"]
    buf.extend(pack_str("qwen4exp.ple.head_vocab_sizes") + struct.pack("<IIQ", 9, 10, len(vs)))
    for v in vs: buf.extend(struct.pack("<Q", int(v)))
    # 7. qwen4exp.ple.head_offsets (arr=9 of u64=10)
    ho = meta_vals["ngram_heads_offsets"]
    buf.extend(pack_str("qwen4exp.ple.head_offsets") + struct.pack("<IIQ", 9, 10, len(ho)))
    for v in ho: buf.extend(struct.pack("<Q", int(v)))
    # Tensor info: per_layer_token_embd.weight dims=(128, total_rows)
    buf.extend(pack_str("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 128, total_rows, ggml_type, 0))
    # Pad to 4096 alignment
    rem = len(buf) % 4096
    if rem:
        buf.extend(b"\x00" * (4096 - rem))
    f.write(buf)

KIQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
# Precompute midpoints for O(1) vectorized bucket search (15 thresholds)
KIQ4_MIDS = 0.5 * (KIQ4NL[:-1] + KIQ4NL[1:])

def pack_ple_ggufs(model_dir: str, out_dir: str):
    p_q8 = os.path.join(out_dir, "Qwen4-35B-A3B-PLE-Q8_0.gguf")
    p_q4 = os.path.join(out_dir, "Qwen4-35B-A3B-PLE-Q4.gguf")
    do_q8 = not os.path.exists(p_q8)
    do_q4 = not os.path.exists(p_q4)
    if not do_q8 and not do_q4:
        print("[ple] both PLE GGUFs already exist", flush=True)
        return

    t0 = time.time()
    bf16_idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    p = "model.language_model.layers.1.ple.ple_embedding."
    meta = {}
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        k = p + name
        with safe_open(os.path.join(model_dir, bf16_idx[k]), framework="pt") as f:
            meta[name] = [int(x) for x in f.get_tensor(k).tolist()]
    total_rows = sum(meta["ngram_heads_vocab_sizes"])
    assert total_rows == 160003086, f"Unexpected total_rows={total_rows}"

    shard_keys = sorted(
        (int(k.split("shard_")[1].split(".")[0]), k)
        for k in bf16_idx
        if ".ple.ple_embedding.ngram_embedding.shard_" in k
    )
    print(f"[ple] Streaming {len(shard_keys)} shards ({total_rows:,} rows x 128) -> Q8_0={do_q8}, IQ4_NL={do_q4}...", flush=True)

    f8 = open(p_q8 + ".tmp", "wb") if do_q8 else None
    f4 = open(p_q4 + ".tmp", "wb") if do_q4 else None
    if f8: write_gguf_header(f8, "Qwen4-35B-A3B PLE (Q8_0)", 8, total_rows, meta)
    if f4: write_gguf_header(f4, "Qwen4-35B-A3B PLE (IQ4_NL)", 20, total_rows, meta)

    written = 0
    for si, (_, k) in enumerate(shard_keys):
        if written >= total_rows:
            break
        with safe_open(os.path.join(model_dir, bf16_idx[k]), framework="pt") as f:
            t = f.get_tensor(k)  # [R, 128] BF16
        rem = total_rows - written
        if t.shape[0] > rem:
            t = t[:rem]
        R = t.shape[0]
        # Process in 131072-row chunks to keep RAM tiny & L3 hot
        for r0 in range(0, R, 131072):
            sub = t[r0:r0+131072].float().numpy()  # [C, 128]
            C = sub.shape[0]
            blk = sub.reshape(C * 4, 32)  # [M, 32]
            M = blk.shape[0]

            if f8:
                amax = np.max(np.abs(blk), axis=1, keepdims=True)
                d = (amax / 127.0).astype(np.float16)
                df = d.astype(np.float32)
                inv = np.where(df > 1e-12, 1.0 / np.maximum(df, 1e-12), 0.0)
                qs = np.clip(np.rint(blk * inv), -127, 127).astype(np.int8)
                out8 = np.empty((M, 34), dtype=np.uint8)
                out8[:, 0:2] = d.view(np.uint8)
                out8[:, 2:34] = qs.view(np.uint8)
                f8.write(out8.tobytes())

            if f4:
                # IQ4_NL with 1-step LS scale refinement per 32-weight block!
                # Signed amax: ggml uses delta = -max_abs_signed / 127 (or max/127 -> wait: if max is positive, max/113 or max/127)
                # Use exact LS scale refinement initialized from amax / 118.0:
                amax = np.max(np.abs(blk), axis=1, keepdims=True)
                d_f = np.maximum(amax / 118.0, 1e-12)
                idx = np.searchsorted(KIQ4_MIDS, blk / d_f)  # [M, 32] in 0..15
                qv = KIQ4NL[idx]
                # 1 exact LS refinement step: d_opt = sum(w * qv) / sum(qv^2)
                num = np.sum(blk * qv, axis=1, keepdims=True)
                den = np.maximum(np.sum(qv * qv, axis=1, keepdims=True), 1e-12)
                d = (num / den).astype(np.float16)
                df = d.astype(np.float32)
                inv = np.where(np.abs(df) > 1e-12, 1.0 / np.where(np.abs(df) > 1e-12, df, 1.0), 0.0)
                idx = np.searchsorted(KIQ4_MIDS, blk * inv).astype(np.uint8)
                # SPLIT HALVES: qs[j] = idx[j] | (idx[j+16] << 4)
                qs = idx[:, :16] | (idx[:, 16:] << 4)
                out4 = np.empty((M, 18), dtype=np.uint8)
                out4[:, 0:2] = d.view(np.uint8)
                out4[:, 2:18] = qs
                f4.write(out4.tobytes())

        written += R
        if (si + 1) % 16 == 0 or written == total_rows:
            print(f"  [ple] shard {si+1:3d}/128 | rows={written:,}/{total_rows:,} ({time.time()-t0:.1f}s)", flush=True)

    if f8:
        f8.close(); os.replace(p_q8 + ".tmp", p_q8)
        print(f"[ple] wrote {p_q8}: {os.path.getsize(p_q8):,} B", flush=True)
    if f4:
        f4.close(); os.replace(p_q4 + ".tmp", p_q4)
        print(f"[ple] wrote {p_q4}: {os.path.getsize(p_q4):,} B", flush=True)

def main():
    ap = argparse.ArgumentParser(description="Build Strata tokenizer, Vision.strata, and PLE GGUF sidecars.")
    ap.add_argument("--model-dir", required=True, help="Directory with BF16 safetensors and tokenizer files")
    ap.add_argument("--out-dir", required=True, help="Output directory for sidecar files")
    ap.add_argument("--vision-manifest", default="", help="Path to Vision .strata manifest template JSON")
    ap.add_argument("--skip-tokenizer", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-ple", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.skip_tokenizer:
        build_tokenizer(args.model_dir, args.out_dir)
    if not args.skip_vision and args.vision_manifest:
        build_vision_strata(args.model_dir, args.out_dir, args.vision_manifest)
    if not args.skip_ple:
        pack_ple_ggufs(args.model_dir, args.out_dir)
    print("[SIDECARS ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
