#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Full 48-Layer Pure-PyTorch FP32 Reference Parity Verifier (0 Blackhole chips).

Streams 1 layer at a time from --store (using exact BFP4_R dequantized
experts + INT4/INT2 PLE table + BF16 dense weights) over the exact prompt in
bh_48L_checkpoints.pt and reports per-layer hidden-state PCC, 248,320-vocab logits PCC,
and exact greedy token parity vs 4x Blackhole silicon!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from tt_strata.runners import paths as _paths

def bfp4_dequant_ref(bfp4_bytes: torch.Tensor) -> torch.Tensor:
    kt, nt, _ = bfp4_bytes.shape
    head = bfp4_bytes[..., :64].to(torch.int32)
    body = bfp4_bytes[..., 64:]
    lo = body & 0x0F
    hi = body >> 4
    nibs = torch.stack([lo, hi], dim=-1).reshape(kt, nt, 64, 16)
    sgn = torch.where((nibs & 8) != 0, -1.0, 1.0)
    mag = (nibs & 7).float()
    scale = torch.where(head > 0, torch.pow(2.0, head.float() - 129.0), torch.zeros_like(head.float()))
    vals = sgn * mag * scale.unsqueeze(-1)
    return (
        vals.reshape(kt, nt, 2, 2, 16, 16)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(kt * 32, nt * 32)
        .contiguous()
    )

assert "ttnn" not in sys.modules, "CPU verifier must never import ttnn"
from tt_strata.format.tensix_format import fwht128
from tt_strata.runners.qwen38_runner import Qwen38Store, make_qwen38_config

H = 2560
I_MOE = 640
E_MOE = 512
KT = H // 32
IT = I_MOE // 32
PAIRS = IT
BFP4_TB = 576
GU_EXP_B = KT * (2 * PAIRS) * BFP4_TB
DN_EXP_B = IT * KT * BFP4_TB
EXP_B = GU_EXP_B + DN_EXP_B


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.float().reshape(-1)
    y = b.float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    den = x.norm() * y.norm()
    if den == 0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((x @ y) / den)


def metrics(got: torch.Tensor, ref: torch.Tensor) -> dict:
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = (g - r).abs()
    return {
        "pcc": round(pcc(g, r), 6),
        "rel_l2": round(float(diff.norm() / r.norm().clamp_min(1e-12)), 6),
        "max_abs": round(float(diff.max()), 5),
        "got_norm": round(float(g.norm()), 4),
        "ref_norm": round(float(r.norm()), 4),
    }


def decode_ple_rows(ple_dir: Path, row_ids: torch.Tensor, is_int4: bool = True) -> torch.Tensor:
    """Exact INT4-b32 or INT2-b32 PLE lookup for row_ids [S, 16] -> [S, 2560] float32."""
    tag = "int4" if is_int4 else "int2"
    cb_row = 80 if is_int4 else 40
    c_path = ple_dir / f"ple_{tag}_codes.bin"
    s_path = ple_dir / f"ple_{tag}_scales.bin"
    total_rows = c_path.stat().st_size // cb_row
    mm_c = np.memmap(c_path, dtype=np.uint8, mode="r", shape=(total_rows, cb_row))
    mm_s = np.memmap(s_path, dtype=np.uint16, mode="r", shape=(total_rows, 5))

    S, H_heads = row_ids.shape
    flat_ids = row_ids.reshape(-1).numpy()
    c_raw = np.array(mm_c[flat_ids], copy=True)  # [S*16, cb_row]
    s_u16 = np.array(mm_s[flat_ids], copy=True)  # [S*16, 5]
    s_f32 = torch.from_numpy(s_u16.view(np.int16)).view(torch.bfloat16).float()  # [S*16, 5]

    if is_int4:
        lo = (c_raw & 0x0F).astype(np.int32) - 8
        hi = ((c_raw >> 4) & 0x0F).astype(np.int32) - 8
        q = np.empty((flat_ids.size, 160), dtype=np.float32)
        q[:, 0::2] = lo
        q[:, 1::2] = hi
    else:
        q = np.empty((flat_ids.size, 160), dtype=np.float32)
        for j in range(4):
            q[:, j::4] = (((c_raw >> (2 * j)) & 0x03).astype(np.float32) - 1.5)

    out = torch.from_numpy(q).reshape(flat_ids.size, 5, 32) * s_f32.unsqueeze(-1)
    return out.reshape(S, H_heads * 160).contiguous()


def dequant_bfp4_expert(mm_layer: np.ndarray, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode expert e from experts/layer_XX.bfp4.bin -> (wg [640,2560], wu [640,2560], wd [2560,640]) FP32."""
    raw = np.array(mm_layer[e], copy=True)
    gu_b = torch.from_numpy(raw[:GU_EXP_B].reshape(KT, 2 * PAIRS, BFP4_TB))
    dn_b = torch.from_numpy(raw[GU_EXP_B:].reshape(IT, KT, BFP4_TB))
    # t_gu interleaved [gate_pair, up_pair]
    tg = gu_b[:, 0::2, :].contiguous()
    tu = gu_b[:, 1::2, :].contiguous()
    wg_r = bfp4_dequant_ref(tg).T.contiguous()  # [640, 2560] in FWHT-128 space
    wu_r = bfp4_dequant_ref(tu).T.contiguous()  # [640, 2560] in FWHT-128 space
    wd_r = bfp4_dequant_ref(dn_b).T.contiguous()  # [2560, 640] in FWHT-128 space
    # H128 is orthogonal symmetric (H128^T = H128, H128^2 = I): inverse = fwht128!
    return fwht128(wg_r), fwht128(wu_r), fwht128(wd_r)


def gdn_prefill_ref(x_sxh: torch.Tensor, store: Qwen38Store, layer: int, c) -> torch.Tensor:
    p = f"{store.prefix}layers.{layer}.linear_attn."
    S = x_sxh.shape[0]
    w_qkv = store.get(p + "in_proj_qkv.weight").float()
    w_z = store.get(p + "in_proj_z.weight").float()
    w_a = store.get(p + "in_proj_a.weight").float()
    w_b = store.get(p + "in_proj_b.weight").float()
    conv_w = store.get(p + "conv1d.weight").float().reshape(-1, c.conv)
    a_log = store.get(p + "A_log").float()
    dt_bias = store.get(p + "dt_bias").float()
    nw = store.get(p + "norm.weight").float()
    w_out = store.get(p + "out_proj.weight").float()

    kd, vd = c.k_heads * c.k_dim, c.v_heads * c.v_dim
    conv_dim = 2 * kd + vd
    state = torch.zeros(c.v_heads, c.k_dim, c.v_dim, dtype=torch.float32)
    conv_buf = torch.zeros(c.conv, conv_dim, dtype=torch.float32)
    rep = c.v_heads // c.k_heads

    qkv_all = F.linear(x_sxh, w_qkv)
    z_all = F.linear(x_sxh, w_z)
    a_all = F.linear(x_sxh, w_a)
    b_all = F.linear(x_sxh, w_b)

    outs = []
    for t in range(S):
        conv_buf = torch.cat([conv_buf[1:], qkv_all[t : t + 1]], dim=0)
        qkv_c = F.silu((conv_buf * conv_w.T).sum(dim=0, keepdim=True))
        q = qkv_c[:, :kd].reshape(c.k_heads, c.k_dim)
        k = qkv_c[:, kd : 2 * kd].reshape(c.k_heads, c.k_dim)
        v = qkv_c[:, 2 * kd :].reshape(c.v_heads, c.v_dim)
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        q = q.repeat_interleave(rep, dim=0) * (c.k_dim ** -0.5)
        k = k.repeat_interleave(rep, dim=0)

        g = -torch.exp(a_log) * F.softplus(a_all[t] + dt_bias)
        beta = torch.sigmoid(b_all[t])
        state = state * torch.exp(g)[:, None, None]
        pred_v = torch.einsum("hd,hdm->hm", k, state)
        delta = beta[:, None] * (v - pred_v)
        state = state + torch.einsum("hd,hm->hdm", k, delta)
        o = torch.einsum("hd,hdm->hm", q, state)
        o_norm = o * torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + c.eps) * nw
        y = (o_norm * torch.sigmoid(z_all[t].reshape(c.v_heads, c.v_dim))).reshape(1, vd)
        outs.append(F.linear(y, w_out))
    return torch.cat(outs, dim=0)


def full_attn_prefill_ref(x_sxh: torch.Tensor, store: Qwen38Store, layer: int, c) -> torch.Tensor:
    p = f"{store.prefix}layers.{layer}.self_attn."
    S = x_sxh.shape[0]
    qg = F.linear(x_sxh, store.get(p + "q_proj.weight").float()).reshape(S, c.heads, 2, c.head_dim)
    q, gate = qg[:, :, 0], qg[:, :, 1]
    k = F.linear(x_sxh, store.get(p + "k_proj.weight").float()).reshape(S, c.kv_heads, c.head_dim)
    v = F.linear(x_sxh, store.get(p + "v_proj.weight").float()).reshape(S, c.kv_heads, c.head_dim)

    qn = 1.0 + store.get(p + "q_norm.weight").float()
    kn = 1.0 + store.get(p + "k_norm.weight").float()
    q = q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + c.eps) * qn
    k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + c.eps) * kn

    r = c.rotary
    inv_freq = 1.0 / (c.theta ** (torch.arange(0, r, 2, dtype=torch.float32) / r))
    pos = torch.arange(S, dtype=torch.float32)[:, None]
    ang = pos * inv_freq[None, :]
    cos_r = torch.cos(ang)[:, None, :]
    sin_r = torch.sin(ang)[:, None, :]

    def apply_rope(t):
        t_r, t_p = t[:, :, :r], t[:, :, r:]
        x1, x2 = t_r[:, :, : r // 2], t_r[:, :, r // 2 :]
        return torch.cat([x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r, t_p], dim=-1)

    q = apply_rope(q)
    k = apply_rope(k)
    rep = c.heads // c.kv_heads
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)

    scores = torch.einsum("qhd,khd->hqk", q, k_rep) / math.sqrt(c.head_dim)
    mask = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)
    probs = F.softmax(scores + mask[None, :, :], dim=-1)
    ctx = torch.einsum("hqk,khd->qhd", probs, v_rep)
    gated = (ctx * torch.sigmoid(gate)).reshape(S, c.heads * c.head_dim)
    return F.linear(gated, store.get(p + "o_proj.weight").float())


def moe_prefill_ref(x_sxh: torch.Tensor, store: Qwen38Store, layer: int, c) -> torch.Tensor:
    p = f"{store.prefix}layers.{layer}.mlp."
    S = x_sxh.shape[0]
    logits = F.linear(x_sxh, store.get(p + "gate.weight").float())
    probs = F.softmax(logits, dim=-1)
    top_w, top_ids = torch.topk(probs, k=c.moe.k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    mm = np.memmap(str(store.expert_path(layer)), dtype=np.uint8, mode="r", shape=(E_MOE, EXP_B))
    exp_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    y_routed = torch.zeros_like(x_sxh)
    for t in range(S):
        xt = x_sxh[t : t + 1]
        acc = torch.zeros_like(xt)
        for j in range(c.moe.k):
            e = int(top_ids[t, j].item())
            w_s = float(top_w[t, j].item())
            if e not in exp_cache:
                exp_cache[e] = dequant_bfp4_expert(mm, e)
            wg, wu, wd = exp_cache[e]
            h = F.silu(F.linear(xt, wg)) * F.linear(xt, wu) * w_s
            acc = acc + F.linear(h, wd)
        y_routed[t] = acc[0]

    sg_gate = torch.sigmoid(F.linear(x_sxh, store.get(p + "shared_expert_gate.weight").float()))
    sg = F.linear(x_sxh, store.get(p + "shared_expert.gate_proj.weight").float())
    su = F.linear(x_sxh, store.get(p + "shared_expert.up_proj.weight").float())
    y_shared = sg_gate * F.linear(F.silu(sg) * su, store.get(p + "shared_expert.down_proj.weight").float())
    return y_routed + y_shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=_paths.default_store_dir("qwen38_store"))
    ap.add_argument("--checkpoints", default=_paths.default_results_path("bh_48L_checkpoints.pt"))
    ap.add_argument("--is-int4-ple", action="store_true", default=True)
    ap.add_argument("--out-json", default=_paths.default_results_path("qwen38_48L_parity.json"))
    args = ap.parse_args()

    t0 = time.time()
    ckpt = torch.load(args.checkpoints, map_location="cpu", weights_only=False)
    prompt_ids = list(ckpt["prompt_ids"])
    bh_dumps = ckpt["checkpoints"]
    print(f"[48L CPU REF] prompt_tokens={len(prompt_ids)}, checkpoints={sorted(bh_dumps.keys())}", flush=True)

    from tensix_runner.models import qwen4_moe

    store = Qwen38Store(args.store)
    c = make_qwen38_config(store)

    ew = store.get(store.embed_name)
    e = ew[torch.tensor(prompt_ids, dtype=torch.long)].float()  # [S, H]
    hyper = e.unsqueeze(1).expand(-1, c.hc_count, -1).reshape(len(prompt_ids), c.hc_count * c.dim).contiguous()

    layer_metrics = {}
    for i in range(c.layers):
        p = f"{store.prefix}layers.{i}."
        if i in c.ple_layers:
            ep = p + "ple.ple_embedding."
            row_ids, _ = qwen4_moe.ngram_row_ids(
                prompt_ids,
                store.get(ep + "layer_multipliers").to(torch.int64),
                store.get(ep + "ngram_heads_vocab_sizes").to(torch.int64),
                store.get(ep + "ngram_heads_offsets").to(torch.int64),
                eos_token_id=c.eos_token_id,
                ngram_size=c.ngram_size,
                heads_per_ngram=c.heads_per_ngram,
                prev_context=None,
            )
            ple_emb = decode_ple_rows(store.ple_dir(), row_ids, is_int4=args.is_int4_ple)
            hyper, _ = qwen4_moe.ple_forward_ref(
                hyper,
                ple_emb,
                store.get(p + "ple.key_proj.weight"),
                store.get(p + "ple.value_proj.weight"),
                store.get(p + "ple.norm_key.weight"),
                store.get(p + "ple.norm_query.weight"),
                store.get(p + "ple.norm_conv.weight"),
                store.get(p + "ple.conv1d.weight"),
                hc_count=c.hc_count,
                eps=c.eps,
                dilation=c.ple_dilation,
            )

        # Attention HC + mixer + inject
        ap_p = p + "attn_hyper_connection."
        mixed_a, inj_a = qwen4_moe.mhc_forward_ref(
            hyper,
            store.get(ap_p + "hc_norm.weight"),
            store.get(ap_p + "input_mix_weight_down.weight"),
            store.get(ap_p + "input_mix_weight_up.weight"),
            store.get(ap_p + "block_inject_weight.weight"),
            hc_count=c.hc_count,
            eps=c.eps,
        )
        y_a = gdn_prefill_ref(mixed_a, store, i, c) if c.types[i] == "linear_attention" else full_attn_prefill_ref(mixed_a, store, i, c)
        hyper = hyper + (inj_a.unsqueeze(-1) * y_a.unsqueeze(-2)).flatten(-2)

        # MLP HC + MoE + inject
        mp_p = p + "mlp_hyper_connection."
        mixed_m, inj_m = qwen4_moe.mhc_forward_ref(
            hyper,
            store.get(mp_p + "hc_norm.weight"),
            store.get(mp_p + "input_mix_weight_down.weight"),
            store.get(mp_p + "input_mix_weight_up.weight"),
            store.get(mp_p + "block_inject_weight.weight"),
            hc_count=c.hc_count,
            eps=c.eps,
        )
        y_m = moe_prefill_ref(mixed_m, store, i, c)
        hyper = hyper + (inj_m.unsqueeze(-1) * y_m.unsqueeze(-2)).flatten(-2)

        key = f"L{i:02d}"
        if key in bh_dumps:
            # bh_dumps[key] has shape [4, S, H]; ref hyper has [S, 4*H] -> permute to [4, S, H]
            ref_4sh = hyper.reshape(len(prompt_ids), c.hc_count, c.dim).permute(1, 0, 2).contiguous()
            m = metrics(bh_dumps[key], ref_4sh)
            layer_metrics[key] = m
            print(f"  [PARITY {key}] PCC={m['pcc']:.6f} rel_l2={m['rel_l2']:.6f} max_abs={m['max_abs']:.4f} (elapsed={time.time()-t0:.1f}s)", flush=True)

    # Final hc_mixer + lm_head
    hp = f"{store.prefix}hyper_connection_mixer."
    mixed_final = qwen4_moe.mhc_forward_ref(
        hyper,
        store.get(hp + "hc_norm.weight"),
        store.get(hp + "input_mix_weight_down.weight"),
        store.get(hp + "input_mix_weight_up.weight"),
        None,
        hc_count=c.hc_count,
        eps=c.eps,
    )
    last_h = mixed_final[-1:]  # [1, H]
    ref_logits = F.linear(last_h, store.get(store.head_name).float()).squeeze(0)  # [248320]
    ref_topv, ref_topi = torch.topk(ref_logits, k=5)

    res = {
        "model": "Qwen/Qwen3.8-Flash-Next",
        "layers": 48,
        "prompt_tokens": len(prompt_ids),
        "elapsed_s": round(time.time() - t0, 2),
        "layer_metrics": layer_metrics,
        "ref_top5_ids": ref_topi.tolist(),
        "ref_top5_vals": [round(float(v), 4) for v in ref_topv.tolist()],
        "bh_first_tok": int(ckpt["generated_ids"][0]),
        "ref_first_tok": int(ref_topi[0].item()),
        "top1_match": int(ckpt["generated_ids"][0]) == int(ref_topi[0].item()),
    }
    if "logits" in bh_dumps:
        bh_logits = bh_dumps["logits"].float()
        bh_topv, bh_topi = torch.topk(bh_logits, k=5)
        lm = metrics(bh_logits, ref_logits)
        res["logits_metrics"] = lm
        res["bh_top5_ids"] = bh_topi.tolist()
        res["bh_top5_vals"] = [round(float(v), 4) for v in bh_topv.tolist()]
        res["top5_overlap"] = len(set(bh_topi.tolist()) & set(ref_topi.tolist()))
        print(f"  [PARITY LOGITS (248,320)] PCC={lm['pcc']:.6f} rel_l2={lm['rel_l2']:.6f} | top1_match={res['top1_match']} (bh={res['bh_first_tok']} vs ref={res['ref_first_tok']}) | top5_overlap={res['top5_overlap']}/5", flush=True)

    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
