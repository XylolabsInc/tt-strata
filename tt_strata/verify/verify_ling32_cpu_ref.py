#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 42-Layer Pure-PyTorch FP32 Reference Parity Verifier for inclusionAI/Ling-3.2-air (0 chips)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from tt_strata.runners import paths as _paths
from tt_strata.runners.bh_kda_mla import (
    absorbed_mla_forward_ref,
    kda_forward_ref,
    rms_norm_ref,
    sigmoid_group_router_ref,
    swiglu_clamped_ref,
)
from tt_strata.runners.ling32_runner import Ling32Store
from tt_strata.packers.transcode_ling32_strata import BFP4_TB, E_MOE, EXP_BYTES, GU_EXP_BYTES, H, I_MOE, IT, KT, PAIRS, fwht128_last


def bfp4_dequant_tiles(bfp4_bytes: torch.Tensor) -> torch.Tensor:
    kt, nt, _ = bfp4_bytes.shape
    head = bfp4_bytes[..., :64].float()
    body = bfp4_bytes[..., 64:]
    lo = body & 0x0F
    hi = (body >> 4) & 0x0F
    nib = torch.stack([lo, hi], dim=-1).reshape(kt, nt, 64, 16)
    mag = (nib & 0x07).float()
    sgn = torch.where((nib & 0x08) != 0, -1.0, 1.0)
    step = torch.pow(2.0, head.unsqueeze(-1) - 129.0)
    vals = torch.where(head.unsqueeze(-1) > 0, sgn * mag * step, torch.zeros_like(mag))
    return vals.reshape(kt, nt, 2, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(kt * 32, nt * 32)


def dequant_ling_expert(mm: np.ndarray, e: int):
    raw = np.array(mm[e], copy=True)
    gu_b = torch.from_numpy(raw[:GU_EXP_BYTES].reshape(KT, 2 * PAIRS, BFP4_TB))
    dn_b = torch.from_numpy(raw[GU_EXP_BYTES:].reshape(IT, KT, BFP4_TB))
    wg_r = bfp4_dequant_tiles(gu_b[:, 0::2, :].contiguous()).T.contiguous()
    wu_r = bfp4_dequant_tiles(gu_b[:, 1::2, :].contiguous()).T.contiguous()
    wd_r = bfp4_dequant_tiles(dn_b).T.contiguous()
    return fwht128_last(wg_r), fwht128_last(wu_r), fwht128_last(wd_r)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.float().reshape(-1), b.float().reshape(-1)
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("ling32_store"))
    ap.add_argument("--checkpoints", default=_paths.default_results_path("bh_ling32_checkpoints.pt"))
    ap.add_argument("--out-json", default=_paths.default_results_path("ling32_42L_parity.json"))
    args = ap.parse_args()

    t0 = time.time()
    ckpt = torch.load(args.checkpoints, map_location="cpu", weights_only=False)
    prompt_ids = list(ckpt["prompt_ids"])
    bh = ckpt["checkpoints"]

    st = Ling32Store(args.store)
    c = st.cfg
    eps = float(c["rms_norm_eps"])
    grp = int(c.get("layer_group_size", 6))
    first_moe = int(c.get("first_k_dense_replace", 2))
    exp_lims = c.get("expert_swiglu_limit_list") or []
    sh_lims = c.get("share_expert_swiglu_limit_list") or []

    x = st.get("model.word_embeddings.weight")[torch.tensor(prompt_ids, dtype=torch.long)].float()
    layer_m = {}
    for i in range(int(c["num_hidden_layers"])):
        p = f"model.layers.{i}."
        h = rms_norm_ref(x, st.get(p + "input_layernorm.weight"), eps)
        ap_p = p + "attention."
        if (i + 1) % grp == 0:
            ya = absorbed_mla_forward_ref(
                h, 0,
                w_q=st.get(ap_p + "q_proj.weight"),
                w_kv_a=st.get(ap_p + "kv_a_proj_with_mqa.weight"),
                kv_a_norm_w=st.get(ap_p + "kv_a_layernorm.weight"),
                w_kv_b=st.get(ap_p + "kv_b_proj.weight"),
                w_g_head=st.get(ap_p + "g_proj.weight"),
                w_o=st.get(ap_p + "dense.weight"),
                n_heads=int(c["num_attention_heads"]),
                kv_lora_rank=int(c["kv_lora_rank"]),
                qk_nope_dim=int(c["qk_nope_head_dim"]),
                qk_rope_dim=int(c["qk_rope_head_dim"]),
                v_dim=int(c["v_head_dim"]),
                rope_theta=float(c.get("rope_theta", 6000000.0)),
                rope_interleave=bool(c.get("rope_interleave", True)),
                eps=eps,
            )
        else:
            ya, _, _ = kda_forward_ref(
                h,
                w_q=st.get(ap_p + "q_proj.weight"), w_k=st.get(ap_p + "k_proj.weight"), w_v=st.get(ap_p + "v_proj.weight"),
                q_conv_w=st.get(ap_p + "q_conv1d.weight"), k_conv_w=st.get(ap_p + "k_conv1d.weight"), v_conv_w=st.get(ap_p + "v_conv1d.weight"),
                w_f=st.get(ap_p + "f_proj.weight"), w_g=st.get(ap_p + "g_proj.weight"), w_b=st.get(ap_p + "b_proj.weight"),
                a_log=st.get(ap_p + "A_log"), dt_bias=st.get(ap_p + "dt_bias"), o_norm_w=st.get(ap_p + "o_norm.weight"),
                w_o=st.get(ap_p + "o_proj.weight"),
                num_heads=int(c["num_attention_heads"]), head_dim=int(c["head_dim"]),
                conv_k=int(c.get("short_conv_kernel_size", 4)), lower_bound=c.get("kda_lower_bound", -5.0), eps=eps,
            )
        x = x + ya

        h2 = rms_norm_ref(x, st.get(p + "post_attention_layernorm.weight"), eps)
        mp_p = p + "mlp."
        if i < first_moe:
            ym = swiglu_clamped_ref(h2, st.get(mp_p + "gate_proj.weight"), st.get(mp_p + "up_proj.weight"), st.get(mp_p + "down_proj.weight"))
        else:
            e_lim = float(exp_lims[i]) if i < len(exp_lims) and exp_lims[i] else None
            s_lim = float(sh_lims[i]) if i < len(sh_lims) and sh_lims[i] else None
            ids, ws = sigmoid_group_router_ref(
                h2, st.get(mp_p + "gate.weight"), st.get(mp_p + "gate.expert_bias"),
                top_k=int(c["num_experts_per_tok"]), n_group=int(c.get("n_group", 8)),
                topk_group=int(c.get("topk_group", 4)), routed_scaling_factor=float(c.get("routed_scaling_factor", 2.5)),
            )
            mm = np.memmap(str(st.expert_path(i)), dtype=np.uint8, mode="r", shape=(E_MOE, EXP_BYTES))
            ec = {}
            yr = torch.zeros_like(h2)
            for t in range(h2.shape[0]):
                for j in range(ids.shape[1]):
                    e = int(ids[t, j].item())
                    if e not in ec:
                        ec[e] = dequant_ling_expert(mm, e)
                    wg, wu, wd = ec[e]
                    yr[t] += swiglu_clamped_ref(h2[t : t + 1], wg, wu, wd, e_lim, clamp_after_silu=True)[0] * float(ws[t, j].item())
            ys = swiglu_clamped_ref(
                h2, st.get(mp_p + "shared_experts.gate_proj.weight"), st.get(mp_p + "shared_experts.up_proj.weight"),
                st.get(mp_p + "shared_experts.down_proj.weight"), s_lim, clamp_after_silu=True,
            )
            ym = yr + ys
        x = x + ym

        k = f"L{i:02d}"
        if k in bh:
            layer_m[k] = {"pcc": round(pcc(bh[k], x), 6), "max_abs": round(float((bh[k].float() - x).abs().max()), 5)}
            print(f"  [LING32 PARITY {k}] PCC={layer_m[k]['pcc']:.6f} ({time.time()-t0:.1f}s)", flush=True)

    hn = rms_norm_ref(x[-1:], st.get("model.norm.weight"), eps)
    ref_logits = F.linear(hn, st.get("lm_head.weight").float()).squeeze(0)
    rtv, rti = torch.topk(ref_logits, 5)
    res = {"model": "inclusionAI/Ling-3.2-air", "layers": 42, "layer_metrics": layer_m, "ref_top5_ids": rti.tolist(), "top1_match": int(ckpt["generated_ids"][0]) == int(rti[0].item())}
    if "logits" in bh:
        btv, bti = torch.topk(bh["logits"].float(), 5)
        res["logits_pcc"] = round(pcc(bh["logits"], ref_logits), 6)
        res["bh_top5_ids"] = bti.tolist()
        res["top5_overlap"] = len(set(bti.tolist()) & set(rti.tolist()))
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
