#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 45-Layer Pure-PyTorch FP32 Reference Parity Verifier for zai-org/GLM-5.3-Flash (0 chips)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

from tt_strata.format import tensix_format as sf
from tt_strata.runners import paths as _paths
from tt_strata.runners.bh_kda_mla import (
    absorbed_mla_forward_ref,
    kda_forward_ref,
    rms_norm_ref,
    sigmoid_group_router_ref,
    sinkhorn_mhc_inject_ref,
    sinkhorn_mhc_ref,
    swiglu_clamped_ref,
)
from tt_strata.runners.glm53_runner import Glm53Store, PREFIX
from tt_strata.packers.pack_glm53_mckp import unpack_expert_codes_bytes


def dequant_glm_mckp_expert(bin_fh, rec: dict, H: int, I: int):
    codec = rec["codec"]
    l0, l1, l2, l3 = rec["lens"]
    bin_fh.seek(rec["off"])
    raw = bin_fh.read(l0 + l1 + l2 + l3)
    q_gu, sc_gu, q_dn, sc_dn = unpack_expert_codes_bytes(
        raw[:l0], raw[l0 : l0 + l1], raw[l0 + l1 : l0 + l1 + l2], raw[l0 + l1 + l2 :], codec, H_dim=H, I_dim=I
    )
    w_gu_r = sf.dequantize_strata_codes(q_gu, sc_gu, codec)
    w_dn_r = sf.dequantize_strata_codes(q_dn, sc_dn, codec)
    w_gu = sf.fwht128(w_gu_r)
    w_dn = sf.fwht128(w_dn_r)
    return w_gu[:I], w_gu[I:], w_dn


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.float().reshape(-1), b.float().reshape(-1)
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("glm53_store"))
    ap.add_argument("--checkpoints", default=_paths.default_results_path("bh_glm53_checkpoints.pt"))
    ap.add_argument("--out-json", default=_paths.default_results_path("glm53_45L_parity.json"))
    args = ap.parse_args()

    t0 = time.time()
    ckpt = torch.load(args.checkpoints, map_location="cpu", weights_only=False)
    prompt_ids = list(ckpt["prompt_ids"])
    bh = ckpt["checkpoints"]

    st = Glm53Store(args.store)
    c = st.cfg
    eps = float(c["rms_norm_eps"])
    hc = int(c.get("hc_mult", 4))
    iters = int(c.get("hc_sinkhorn_iters", 20))
    hc_eps = float(c.get("hc_eps", 1e-6))
    lim = float(c.get("swiglu_limit", 10.0))
    H_dim, I_dim = int(c["hidden_size"]), int(c["moe_intermediate_size"])
    lac = c["linear_attn_config"]

    e = st.get(PREFIX + "embed_tokens.weight")[torch.tensor(prompt_ids, dtype=torch.long)].float()  # [S, H]
    streams = e.unsqueeze(1).expand(-1, hc, -1).clone()  # [S, hc, H]

    layer_m = {}
    for i in range(int(c["num_hidden_layers"])):
        p = f"{PREFIX}layers.{i}."
        post_a, comb_a, col_a = sinkhorn_mhc_ref(
            streams, st.get(p + "hc_attn_fn"), st.get(p + "hc_attn_base"), st.get(p + "hc_attn_scale"),
            hc_mult=hc, sinkhorn_iters=iters, hc_eps=hc_eps, rms_eps=eps,
        )
        ha = rms_norm_ref(col_a, st.get(p + "input_layernorm.weight"), eps)
        ap_p = p + "self_attn."
        if c["layer_types"][i] != "linear_attention":
            ya = absorbed_mla_forward_ref(
                ha, 0,
                w_qa=st.get(ap_p + "q_a_proj.weight"), qa_norm_w=st.get(ap_p + "q_a_layernorm.weight"),
                w_qb=st.get(ap_p + "q_b_proj.weight"),
                w_kv_a=st.get(ap_p + "kv_a_proj_with_mqa.weight"), kv_a_norm_w=st.get(ap_p + "kv_a_layernorm.weight"),
                w_kv_b=st.get(ap_p + "kv_b_proj.weight"), w_o=st.get(ap_p + "o_proj.weight"),
                n_heads=int(c["num_attention_heads"]), kv_lora_rank=int(c["kv_lora_rank"]),
                qk_nope_dim=int(c["qk_nope_head_dim"]), qk_rope_dim=int(c["qk_rope_head_dim"]),
                v_dim=int(c["v_head_dim"]), eps=eps,
            )
        else:
            ya, _, _ = kda_forward_ref(
                ha,
                w_q=st.get(ap_p + "q_proj.weight"), w_k=st.get(ap_p + "k_proj.weight"), w_v=st.get(ap_p + "v_proj.weight"),
                q_conv_w=st.get(ap_p + "q_conv1d.weight"), k_conv_w=st.get(ap_p + "k_conv1d.weight"), v_conv_w=st.get(ap_p + "v_conv1d.weight"),
                w_fa=st.get(ap_p + "f_a_proj.weight"), w_fb=st.get(ap_p + "f_b_proj.weight"),
                w_ga=st.get(ap_p + "g_a_proj.weight"), w_gb=st.get(ap_p + "g_b_proj.weight"),
                w_b=st.get(ap_p + "b_proj.weight"), a_log=st.get(ap_p + "A_log"), dt_bias=st.get(ap_p + "dt_bias"),
                o_norm_w=st.get(ap_p + "o_norm.weight"), w_o=st.get(ap_p + "o_proj.weight"),
                num_heads=int(lac["num_heads"]), head_dim=int(lac["head_dim"]),
                conv_k=int(lac.get("short_conv_kernel_size", 4)), lower_bound=lac.get("gate_lower_bound", -5.0), eps=eps,
            )
        streams = sinkhorn_mhc_inject_ref(streams, ya, post_a, comb_a)

        post_m, comb_m, col_m = sinkhorn_mhc_ref(
            streams, st.get(p + "hc_ffn_fn"), st.get(p + "hc_ffn_base"), st.get(p + "hc_ffn_scale"),
            hc_mult=hc, sinkhorn_iters=iters, hc_eps=hc_eps, rms_eps=eps,
        )
        hm = rms_norm_ref(col_m, st.get(p + "post_attention_layernorm.weight"), eps)
        mp_p = p + "mlp."
        if c["mlp_layer_types"][i] == "dense":
            ym = swiglu_clamped_ref(hm, st.get(mp_p + "gate_proj.weight"), st.get(mp_p + "up_proj.weight"), st.get(mp_p + "down_proj.weight"), lim)
        else:
            ids, ws = sigmoid_group_router_ref(
                hm, st.get(mp_p + "gate.weight"), st.get(mp_p + "gate.e_score_correction_bias"),
                top_k=int(c["num_experts_per_tok"]), n_group=int(c.get("n_group", 1)),
                topk_group=int(c.get("topk_group", 1)), routed_scaling_factor=float(c.get("routed_scaling_factor", 2.5)),
            )
            pref = st.expert_prefix(i)
            meta = json.loads(Path(f"{pref}.json").read_text())
            recs = {r["e"]: r for r in meta["records"]}
            ec = {}
            yr = torch.zeros_like(hm)
            with open(f"{pref}.bin", "rb") as fb:
                for t in range(hm.shape[0]):
                    for j in range(ids.shape[1]):
                        eid = int(ids[t, j].item())
                        if eid not in ec:
                            ec[eid] = dequant_glm_mckp_expert(fb, recs[eid], H_dim, I_dim)
                        wg, wu, wd = ec[eid]
                        yr[t] += swiglu_clamped_ref(hm[t : t + 1], wg, wu, wd, lim)[0] * float(ws[t, j].item())
            ys = swiglu_clamped_ref(
                hm, st.get(mp_p + "shared_experts.gate_proj.weight"), st.get(mp_p + "shared_experts.up_proj.weight"),
                st.get(mp_p + "shared_experts.down_proj.weight"), lim,
            )
            ym = yr + ys
        streams = sinkhorn_mhc_inject_ref(streams, ym, post_m, comb_m)

        k = f"L{i:02d}"
        if k in bh:
            layer_m[k] = {"pcc": round(pcc(bh[k], streams[-1]), 6)}
            print(f"  [GLM53 PARITY {k}] PCC={layer_m[k]['pcc']:.6f} ({time.time()-t0:.1f}s)", flush=True)

    mean_h = streams[-1:].mean(dim=1)  # [1, H]
    hn = rms_norm_ref(mean_h, st.get(PREFIX + "norm.weight"), eps)
    ref_logits = F.linear(hn, st.get("lm_head.weight").float()).squeeze(0)
    rtv, rti = torch.topk(ref_logits, 5)
    res = {"model": ckpt.get("model", "zai-org/GLM-5.3-Flash"), "layers": 45, "layer_metrics": layer_m, "ref_top5_ids": rti.tolist(), "top1_match": int(ckpt["generated_ids"][0]) == int(rti[0].item())}
    if "logits" in bh:
        btv, bti = torch.topk(bh["logits"].float(), 5)
        res["logits_pcc"] = round(pcc(bh["logits"], ref_logits), 6)
        res["bh_top5_ids"] = bti.tolist()
        res["top5_overlap"] = len(set(bti.tolist()) & set(rti.tolist()))
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
