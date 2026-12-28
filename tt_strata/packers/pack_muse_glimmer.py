#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pure-CPU (0-GPU, 0-TTNN) `tt-strata` `.mckp.bin/.json` packer for `meta-models/Muse-Glimmer-1.5-30B`.

Maps the 52 dense SwiGLU MLP layers (`H=6656`, `I=19968`) onto `E=16` virtual experts of `I_v=1280`
(`16 * 1280 = 20480`, 512 zero-padded tail channels -> exact `IT=40`, `PAIRS=40=8*5`, `KW=10`, `4` experts/chip
on QuietBox 2 4-chip `P300x2` TP4, AND `16 <= 16` runnable on a single Blackhole `p300c` chip!).

Outputs bit-exact `.mckp.bin/.json` files directly loadable by `strata_moe.pack_layer_from_mixed_store()`!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from tt_strata.packers import weight_sums as weight_sums_tool
from tt_strata.packers._rtn import add_rtn_arg, require_rtn_or_calib

P = "model.language_model."
H = 6656
I_REAL = 19968
E_VIRT = 16
I_VIRT = 1280  # 16 * 1280 = 20480 (exact IT=40, PAIRS=40=8*5, KW=10, 4 experts/chip TP4)
I_PAD = E_VIRT * I_VIRT


def _bitpack_codes(q_u8: torch.Tensor, codec: int) -> bytes:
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


def _pack_one_virtual_expert(wg_e: torch.Tensor, wu_e: torch.Tensor, wd_e: torch.Tensor, codec: int) -> tuple[bytes, bytes, bytes, bytes]:
    w_gu = torch.cat([wg_e.float(), wu_e.float()], dim=0).contiguous()  # [2*I_v, H]
    w_dn = wd_e.float().contiguous()                                    # [H, I_v]
    fn = sf.fwht128_and_quantize_strata if hasattr(sf, "fwht128_and_quantize_strata") else (lambda x, c: sf.quantize_to_strata_codes(sf.fwht128(x), c))
    q_gu, sc_gu = fn(w_gu, codec)
    q_dn, sc_dn = fn(w_dn, codec)
    sc_gu_b = sc_gu.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    sc_dn_b = sc_dn.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    return _bitpack_codes(q_gu, codec), sc_gu_b, _bitpack_codes(q_dn, codec), sc_dn_b


def pack_store(src_dir: Path, out_dir: Path, *, codec_name: str = "s3_k", workers: int = 16) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    codec = sf.CODEC_S3K if codec_name == "s3_k" else sf.CODEC_S2K
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    assert int(tc["hidden_size"]) == H and int(tc["intermediate_size"]) == I_REAL

    (out_dir / "dense").mkdir(parents=True, exist_ok=True)
    (out_dir / "experts").mkdir(parents=True, exist_ok=True)

    for aux in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "generation_config.json", "LICENSE", "USAGE_POLICY.md"):
        if (src_dir / aux).is_file():
            shutil.copy2(src_dir / aux, out_dir / aux)

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text())
    wm: Dict[str, str] = idx["weight_map"]
    handles: Dict[str, object] = {}

    def get_t(k: str) -> torch.Tensor:
        fn = wm[k]
        if fn not in handles:
            handles[fn] = safe_open(str(src_dir / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(k)

    # 1. Global tensors
    save_file(
        {
            "embed_tokens.weight": get_t(f"{P}embed_tokens.weight").to(torch.bfloat16).contiguous(),
            "norm.weight": get_t(f"{P}norm.weight").to(torch.bfloat16).contiguous(),
            "lm_head.weight": get_t("lm_head.weight").to(torch.bfloat16).contiguous(),
        },
        str(out_dir / "dense" / "global.safetensors"),
    )

    attn_keys = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.gate_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
    )

    total_exp_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for l in range(n_layers):
            tl = time.time()
            lp = f"{P}layers.{l}."
            dense_l = {k: get_t(lp + k).to(torch.bfloat16).contiguous() for k in attn_keys}
            save_file(dense_l, str(out_dir / "dense" / f"layer_{l:02d}.safetensors"))
            del dense_l

            # Slice dense MLP [19968, 6656] -> zero-padded [16, 1280, 6656]
            wg = get_t(lp + "mlp.gate_proj.weight").float()
            wu = get_t(lp + "mlp.up_proj.weight").float()
            wd = get_t(lp + "mlp.down_proj.weight").float()
            wg_p = torch.zeros((I_PAD, H), dtype=torch.float32); wg_p[:I_REAL] = wg
            wu_p = torch.zeros((I_PAD, H), dtype=torch.float32); wu_p[:I_REAL] = wu
            wd_p = torch.zeros((H, I_PAD), dtype=torch.float32); wd_p[:, :I_REAL] = wd
            wg_e = wg_p.reshape(E_VIRT, I_VIRT, H)
            wu_e = wu_p.reshape(E_VIRT, I_VIRT, H)
            wd_e = wd_p.reshape(H, E_VIRT, I_VIRT).permute(1, 0, 2).contiguous()

            def _job(e: int):
                return e, _pack_one_virtual_expert(wg_e[e], wu_e[e], wd_e[e], codec)

            bin_p = out_dir / "experts" / f"layer_{l:02d}.mckp.bin"
            meta_p = out_dir / "experts" / f"layer_{l:02d}.mckp.json"
            cur = 0
            records = []
            with open(bin_p, "wb") as fb:
                for e, (qgu, sgu, qdn, sdn) in pool.map(_job, range(E_VIRT)):
                    rec = {"e": e, "codec": codec, "off": cur, "lens": [len(qgu), len(sgu), len(qdn), len(sdn)]}
                    fb.write(qgu); fb.write(sgu); fb.write(qdn); fb.write(sdn)
                    cur += sum(rec["lens"])
                    records.append(rec)
            meta_p.write_text(json.dumps({
                "layer": l, "H": H, "I": I_VIRT, "E": E_VIRT,
                "s3_count": E_VIRT if codec == sf.CODEC_S3K else 0,
                "bytes": cur, "records": records,
            }))
            total_exp_bytes += cur
            del wg, wu, wd, wg_p, wu_p, wd_p, wg_e, wu_e, wd_e
            if (l + 1) % 8 == 0 or l == n_layers - 1:
                print(
                    f"[pack_glimmer_mckp] L{l+1:02d}/{n_layers} ({codec_name}) "
                    f"{time.time()-tl:.1f}s/L, total {time.time()-t0:.1f}s, exp={total_exp_bytes/1024**3:.2f} GiB",
                    flush=True,
                )

    meta = {
        "model": "meta-models/Muse-Glimmer-1.5-30B",
        "revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "arch": "muse_glimmer",
        "codec": codec_name,
        "codec_id": codec,
        "n_layers": n_layers,
        "H": H,
        "I_real": I_REAL,
        "E_virtual": E_VIRT,
        "I_virtual": I_VIRT,
        "total_expert_bytes": total_exp_bytes,
        "total_expert_gib": round(total_exp_bytes / 1024**3, 3),
        "calibrated": False,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    weight_sums_tool.write(out_dir)
    print("[pack_glimmer_mckp] DONE:", json.dumps(meta), flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=None, help="Local upstream HF snapshot directory")
    ap.add_argument("--repo", default="meta-models/Muse-Glimmer-1.5-30B", help="HF repo to download when --src is omitted")
    ap.add_argument("--revision", default="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
    ap.add_argument("--out", "--out-dir", dest="out", type=Path, required=True)
    ap.add_argument("--codec", choices=("s3_k", "s2_k"), default="s3_k")
    ap.add_argument("--workers", type=int, default=16)
    add_rtn_arg(ap)
    args = ap.parse_args(argv)
    require_rtn_or_calib(ap, args)
    src_dir = args.src
    if src_dir is None:
        from huggingface_hub import snapshot_download
        src_dir = Path(snapshot_download(repo_id=args.repo, revision=args.revision))
    pack_store(src_dir, args.out, codec_name=args.codec, workers=args.workers)


if __name__ == "__main__":
    main()
