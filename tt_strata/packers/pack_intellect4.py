#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pure-CPU (0-GPU, 0-TTNN) streaming `tt-strata` `.mckp.bin/.json` packer for `PrimeIntellect/INTELLECT-4`
(`05bf9276cb6d`, `deepseek_v4`, 284.3B, MIT, text-only).

Geometry: 43 MoE layers (`L0..L42`), `H=4096`, `I=2048`, `E=256`, `top-6`, `1` shared expert,
`L0..L2` hash-routed (`tid2eid`), `L3..L42` `sqrtsoftplus` `noaux_tc`, 4-stream Sinkhorn mHC,
shared-KV single-KV-head attention (`sliding`/`CSA`/`HCA`).

**100% compatible with stock `tt-strata` `strata_moe` (`H=4096, I=2048`, ZERO C++ kernel changes!)**:
  - Streams upstream ModelOpt MXFP8 shards (or reads `--local-dir`), dequantizes block-32 UE8M0 FP8 -> FP32,
  - Applies FWHT-128 and mixed Strata `S3_K`/`S2_K` quantization,
  - Writes layout-independent `experts/layer_{00..42}.mckp.{bin,json}` for EP4 and TP4_I.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.format import tensix_format as sf
from tt_strata.kernels import weight_sums
from tt_strata.packers import weight_sums as weight_sums_tool
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib

H = 4096
I_MOE = 2048
E_MOE = 256
N_LAYERS = 43


def dequant_mxfp8_block32_ue8m0(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    orig_shape = w_fp8.shape
    K = orig_shape[-1]
    wf = w_fp8.float().reshape(*orig_shape[:-1], K // 32, 32)
    su8 = scale_u8.view(torch.uint8).reshape(*orig_shape[:-1], K // 32)
    s_f32 = torch.where(
        su8 == 0,
        torch.tensor(2.0 ** -127, dtype=torch.float32, device=su8.device),
        (su8.to(torch.int32) << 23).view(torch.float32),
    )
    return (wf * s_f32.unsqueeze(-1)).reshape(orig_shape)


def layer_s3_quota(layer_id: int, global_s3_frac: float) -> int:
    """Prioritize hash-routed L0..2, early L3..6, and late L38..42 layers for S3_K; keep multiple of 4 for EP4."""
    ws = []
    for l in range(N_LAYERS):
        if l <= 6 or l >= 38:
            ws.append(1.45)
        elif l <= 11 or l >= 33:
            ws.append(1.10)
        else:
            ws.append(0.80)
    mean_w = sum(ws) / len(ws)
    frac = min(1.0, max(0.0, global_s3_frac * (ws[layer_id] / mean_w)))
    q = int(round(frac * E_MOE / 4.0)) * 4
    return min(E_MOE, max(0, q))


def select_ep4_s3_experts(norms: dict[int, float], quota: int) -> set[int]:
    per_rank = quota // 4
    s3_set: set[int] = set()
    for r in range(4):
        ranked = sorted((e for e in norms if e % 4 == r), key=lambda e: norms[e], reverse=True)
        s3_set.update(ranked[:per_rank])
    return s3_set


def _bitpack(q_u8: torch.Tensor, codec: int) -> bytes:
    arr = q_u8.to(torch.uint8).numpy().reshape(-1)
    if codec == sf.CODEC_S2K:
        a4 = arr.reshape(-1, 4)
        return (a4[:, 0] | (a4[:, 1] << 2) | (a4[:, 2] << 4) | (a4[:, 3] << 6)).astype(np.uint8).tobytes()
    lo = (arr & 3).reshape(-1, 4)
    lo_p = (lo[:, 0] | (lo[:, 1] << 2) | (lo[:, 2] << 4) | (lo[:, 3] << 6)).astype(np.uint8)
    hi = ((arr >> 2) & 1).reshape(-1, 8)
    hi_p = np.zeros(hi.shape[0], dtype=np.uint8)
    for b in range(8):
        hi_p |= (hi[:, b] << b).astype(np.uint8)
    return lo_p.tobytes() + hi_p.tobytes()


def pack_expert_codes_bytes(w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor, codec: int) -> tuple[bytes, bytes, bytes, bytes]:
    w_gu = torch.cat([w1.float(), w3.float()], dim=0).contiguous()
    w_dn = w2.float().contiguous()
    fn = sf.fwht128_and_quantize_strata if hasattr(sf, "fwht128_and_quantize_strata") else (lambda x, c: sf.quantize_to_strata_codes(sf.fwht128(x), c))
    q_gu, sc_gu = fn(w_gu, codec)
    q_dn, sc_dn = fn(w_dn, codec)
    sc_gu_b = sc_gu.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    sc_dn_b = sc_dn.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    return _bitpack(q_gu, codec), sc_gu_b, _bitpack(q_dn, codec), sc_dn_b


def pack_store(src_dir: Path, out_dir: Path, *, s3_frac: float = 0.70, workers: int = 16, experts_only: bool = False) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    cfg = json.loads((src_dir / "config.json").read_text())
    assert int(cfg["hidden_size"]) == H and int(cfg["moe_intermediate_size"]) == I_MOE and int(cfg["n_routed_experts"]) == E_MOE

    if not experts_only:
        (out_dir / "dense").mkdir(parents=True, exist_ok=True)
    (out_dir / "experts").mkdir(parents=True, exist_ok=True)
    for aux in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE"):
        if (src_dir / aux).is_file():
            shutil.copy2(src_dir / aux, out_dir / aux)

    wm: Dict[str, str] = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles: Dict[str, object] = {}

    def get_t(k: str) -> torch.Tensor:
        fn = wm[k]
        if fn not in handles:
            handles[fn] = safe_open(str(src_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(k)

    # 1. Global tensors
    if not experts_only:
        glob = {}
        for k in ("embed.weight", "norm.weight", "head.weight", "hc_head_base", "hc_head_fn", "hc_head_scale"):
            if k in wm:
                t = get_t(k)
                glob[k] = t.contiguous() if t.dtype == torch.float32 else t.to(torch.bfloat16).contiguous()
        save_file(glob, str(out_dir / "dense" / "global.safetensors"))

    total_exp_bytes = 0
    total_s3 = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for lid in range(N_LAYERS):
            tl = time.time()
            pfx = f"layers.{lid}."
            bin_p = out_dir / "experts" / f"layer_{lid:02d}.mckp.bin"
            meta_p = out_dir / "experts" / f"layer_{lid:02d}.mckp.json"
            if meta_p.is_file() and bin_p.is_file():
                prev = json.loads(meta_p.read_text())
                if int(prev.get("bytes", -1)) == bin_p.stat().st_size:
                    total_exp_bytes += int(prev["bytes"])
                    total_s3 += int(prev["s3_count"])
                    continue
            if not experts_only:
                dense_t: Dict[str, torch.Tensor] = {}
                for k in sorted(k for k in wm if k.startswith(pfx)):
                    if ".experts." in k or k.endswith(".weight_scale"):
                        continue
                    t = get_t(k)
                    sk = k[:-len(".weight")] + ".weight_scale" if k.endswith(".weight") else ""
                    if sk and sk in wm and t.dtype == torch.float8_e4m3fn:
                        t = dequant_mxfp8_block32_ue8m0(t, get_t(sk)).to(torch.bfloat16)
                    dense_t[k[len(pfx):]] = t.contiguous()
                save_file(dense_t, str(out_dir / "dense" / f"layer_{lid:02d}.safetensors"))
                del dense_t

            # Parallel dequantize 256 routed experts (MXFP8 -> FP32)
            raw_inputs = []
            for e in range(E_MOE):
                items = []
                for proj in ("w1", "w3", "w2"):
                    wk = f"{pfx}ffn.experts.{e}.{proj}.weight"
                    sk = f"{pfx}ffn.experts.{e}.{proj}.weight_scale"
                    wt = get_t(wk)
                    st = get_t(sk) if (sk in wm and wt.dtype == torch.float8_e4m3fn) else None
                    items.append((wt, st))
                raw_inputs.append((e, items))

            def _deq(arg):
                e, items = arg
                mats = [dequant_mxfp8_block32_ue8m0(wt, st) if st is not None else wt.float() for wt, st in items]
                return e, tuple(mats), float(mats[2].norm())

            experts_raw = {}
            norms = {}
            for e, mats_t, nm in pool.map(_deq, raw_inputs):
                experts_raw[e] = mats_t
                norms[e] = nm
            del raw_inputs

            quota = layer_s3_quota(lid, s3_frac)
            s3_set = select_ep4_s3_experts(norms, quota)
            codecs = [sf.CODEC_S3K if e in s3_set else sf.CODEC_S2K for e in range(E_MOE)]

            def _job(e: int):
                w1, w3, w2 = experts_raw[e]
                return e, codecs[e], pack_expert_codes_bytes(w1, w3, w2, codecs[e])

            cur = 0
            records = []
            digest = hashlib.sha256()
            tmp_bin = bin_p.with_suffix(".bin.part")
            with tmp_bin.open("wb") as fb:
                for e, c_id, (qgu, sgu, qdn, sdn) in pool.map(_job, range(E_MOE)):
                    rec = {"e": e, "codec": c_id, "off": cur, "lens": [len(qgu), len(sgu), len(qdn), len(sdn)]}
                    for data in (qgu, sgu, qdn, sdn):
                        fb.write(data)
                        digest.update(data)
                    cur += sum(rec["lens"])
                    records.append(rec)
            tmp_meta = meta_p.with_suffix(".json.part")
            tmp_meta.write_text(json.dumps({
                "layer": lid, "H": H, "I": I_MOE, "E": E_MOE,
                "s3_count": len(s3_set), "bytes": cur, "records": records,
                "codes_sha256": digest.hexdigest(),
            }))
            prefix = meta_p.with_suffix("")
            for layout in ("bh_ep1", "bh_ep2", "bh_ep4", "bh_tp4i"):
                for ext in ("json", "bin"):
                    Path(f"{prefix}.{layout}.{ext}").unlink(missing_ok=True)
                weight_sums.forget(f"{prefix}.{layout}.bin")
            meta_p.unlink(missing_ok=True)
            tmp_bin.replace(bin_p)
            tmp_meta.replace(meta_p)
            total_exp_bytes += cur
            total_s3 += len(s3_set)
            del experts_raw
            if (lid + 1) % 4 == 0 or lid == N_LAYERS - 1:
                print(
                    f"[pack_intellect4_mckp] L{lid+1:02d}/{N_LAYERS} s3={len(s3_set)}/{E_MOE} "
                    f"({time.time()-tl:.1f}s/L, total {time.time()-t0:.1f}s, exp={total_exp_bytes/1024**3:.2f} GiB)",
                    flush=True,
                )

    meta = {
        "model": "PrimeIntellect/INTELLECT-4",
        "revision": "05bf9276cb6d",
        "arch": "deepseek_v4",
        "s3_frac": round(total_s3 / (N_LAYERS * E_MOE), 4),
        "n_layers": N_LAYERS,
        "H": H,
        "I": I_MOE,
        "E": E_MOE,
        "total_expert_bytes": total_exp_bytes,
        "total_expert_gib": round(total_exp_bytes / 1024**3, 3),
        "calibrated": False,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    weight_sums_tool.write(out_dir)
    print("[pack_intellect4_mckp] DONE:", json.dumps(meta), flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=None, help="Local upstream HF snapshot directory")
    ap.add_argument("--repo", default="PrimeIntellect/INTELLECT-4", help="HF repo to download when --src is omitted")
    ap.add_argument("--revision", default="05bf9276cb6d")
    ap.add_argument("--out", "--out-dir", dest="out", type=Path, required=True)
    ap.add_argument("--s3-frac", type=float, default=0.70)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--experts-only", action="store_true")
    add_rtn_arg(ap)
    args = ap.parse_args(argv)
    require_rtn_or_calib(ap, args)
    src_dir = args.src
    if src_dir is None:
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(repo_id=args.repo, revision=args.revision))
    pack_store(src_dir, args.out, s3_frac=args.s3_frac, workers=args.workers, experts_only=args.experts_only)


if __name__ == "__main__":
    main()
