# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-layer EP4 vs TP4_I Blackhole MoE microbenchmark (NemoChonk-Flash & GLM-5.3-Flash).

Compares expert-parallel EP4 (e % 4 sharding, with random k-expert multinomial straggler load)
against width-sharded TP4_I (every chip owns I_loc = I_full // 4 for all E experts, 1.00x balanced,
1 launch/layer instead of 4 on NemoChonk-Flash) using the existing `strata_moe.py` kernels on a 1x4
Blackhole mesh.

Example:
  python3 -m tt_strata.bench.bench_tp4i_1layer --mesh 1x4 --iters 128 --trace \\
    --cases flash_s2k:1536:7168:512:10,glm53_s3k:4096:2048:288:8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S2K,
    CODEC_S3K,
    GROUP_G,
    bfp4_tiles_bytes,
    dequantize_strata_codes,
    fwht128,
    quantize_to_strata_codes,
)
from tt_strata.kernels.strata_moe_tp4i import (
    build_ep_slice_rank_buffers,
    build_tp4i_rank_buffers,
    optimal_tp4i_gu_exp_cpb,
    tp4i_plan_table,
    validate_tp4i_shape,
)

_CODEC_ALIASES = {
    "bfp4": CODEC_BFP4_R,
    "bfp4_r": CODEC_BFP4_R,
    "s2k": CODEC_S2K,
    "s2_k": CODEC_S2K,
    "s3k": CODEC_S3K,
    "s3_k": CODEC_S3K,
}


@dataclass(frozen=True)
class CaseSpec:
    name: str
    H: int
    I_full: int
    E: int
    k: int
    codec: int
    act_mode: str
    n_ep_slices: int
    swiglu_limit: float | None
    dn_cpb: int
    gu_exp_cpb_ep: int
    gu_exp_cpb_tp4i: int
    n_model_moe_layers: int
    go_us: float | None
    stop_us: float | None


def parse_mesh_arg(mesh_str: str) -> tuple[int, int]:
    parts = mesh_str.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected --mesh RxC (e.g. 1x4), got {mesh_str!r}")
    r, c = int(parts[0]), int(parts[1])
    if r != 1 or c not in (1, 2, 4):
        raise ValueError(f"Expected 1x1, 1x2, or 1x4 mesh, got {mesh_str!r}")
    return r, c


def parse_case_spec(text: str, *, chips: int = 4, banks: int = 8) -> CaseSpec:
    """Parse `name:H:I_full:E:k[:codec[:act_mode[:n_ep_slices]]]` into a validated CaseSpec."""
    parts = [p.strip() for p in text.split(":") if p.strip()]
    if len(parts) < 5 or len(parts) > 8:
        raise ValueError(
            f"Bad case spec {text!r}; expected name:H:I_full:E:k[:codec[:act_mode[:n_ep_slices]]]"
        )
    name = parts[0]
    H, I_full, E, k = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
    lname = name.lower()

    if len(parts) >= 6:
        c_key = parts[5].lower()
        if c_key not in _CODEC_ALIASES:
            raise ValueError(f"Unknown codec {parts[5]!r}; expected one of {sorted(_CODEC_ALIASES)}")
        codec = _CODEC_ALIASES[c_key]
    elif "s3k" in lname or "s3_k" in lname:
        codec = CODEC_S3K
    elif "bfp4" in lname:
        codec = CODEC_BFP4_R
    else:
        codec = CODEC_S2K

    is_flash = ("flash" in lname) or (H == 1536 and I_full == 7168)
    is_glm53 = ("glm53" in lname) or (H == 4096 and I_full == 2048)

    if len(parts) >= 7:
        act_mode = parts[6].lower()
    else:
        act_mode = "clamped_relu2" if is_flash else "swiglu"

    if len(parts) >= 8:
        n_ep_slices = int(parts[7])
    else:
        n_ep_slices = 4 if is_flash else 1

    if not 1 <= k <= min(16, E):
        raise ValueError(f"k={k} must be in 1..min(16, E={E})")
    if n_ep_slices < 1:
        raise ValueError(f"n_ep_slices={n_ep_slices} must be positive")
    if I_full % n_ep_slices != 0:
        raise ValueError(f"I_full={I_full} not divisible by n_ep_slices={n_ep_slices}")

    min_bnc = (H // 32) // banks
    dn_cpb = min(6 if H == 1536 else (10 if H >= 2560 else 6), min_bnc)
    shape = validate_tp4i_shape(H, I_full, E, chips, act_mode=act_mode, banks=banks, dn_cpb=dn_cpb)
    gu_exp_cpb_tp4i = optimal_tp4i_gu_exp_cpb(k, banks, shape["gu_ps"])
    if is_flash:
        gu_exp_cpb_ep = 5
        swiglu_limit: float | None = 16.0
        n_model_moe_layers = 36
        go_us: float | None = 480.0
        stop_us: float | None = 560.0
    elif is_glm53:
        gu_exp_cpb_ep = 4
        swiglu_limit = 10.0
        n_model_moe_layers = 42
        go_us = 255.0
        stop_us = 290.0
    else:
        gu_exp_cpb_ep = 5
        swiglu_limit = 16.0 if act_mode == "clamped_relu2" else None
        n_model_moe_layers = 1
        go_us = None
        stop_us = None

    return CaseSpec(
        name=name,
        H=H,
        I_full=I_full,
        E=E,
        k=k,
        codec=codec,
        act_mode=act_mode,
        n_ep_slices=n_ep_slices,
        swiglu_limit=swiglu_limit,
        dn_cpb=shape["dn_cpb"],
        gu_exp_cpb_ep=gu_exp_cpb_ep,
        gu_exp_cpb_tp4i=gu_exp_cpb_tp4i,
        n_model_moe_layers=n_model_moe_layers,
        go_us=go_us,
        stop_us=stop_us,
    )


def resolve_store_sublayer(store_dir: Path, case: CaseSpec, sublayer: int | None) -> int:
    """Resolve MoE sublayer index for `--store` (reads `params.json` when omitted)."""
    if sublayer is not None:
        return int(sublayer)
    params_path = store_dir / "params.json"
    if params_path.is_file():
        params = json.loads(params_path.read_text())
        if "hybrid_layer_pattern" in params:
            from tt_strata.packers.pack_nemochonk_flash import parse_blocks

            for blk in parse_blocks(params):
                if blk["ffn_type"] == "moe":
                    return int(blk["mixer_idx"])
    return 5 if case.n_ep_slices > 1 else 3


def validate_e_unique(e_unique: int, *, E: int, chips: int, banks: int) -> int:
    """Validate synthetic `--e-unique` count and return effective expert count to generate."""
    if e_unique < 1:
        raise ValueError(f"--e-unique must be >= 1, got {e_unique}")
    e_use = min(E, e_unique)
    if e_use < E and (e_use % banks != 0 or e_use % chips != 0):
        raise ValueError(
            f"--e-unique={e_use} must be divisible by banks={banks} and chips={chips} when < E={E}"
        )
    return e_use


def generate_routing_draws(
    E: int,
    k: int,
    n_draws: int,
    *,
    chips: int = 4,
    mode: str = "random",
    seed: int = 0,
    routed_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(ids_u16 [n_draws, 32], w_f32 [n_draws, 32], max_rank_load [n_draws])`."""
    if mode not in ("random", "worst", "balanced"):
        raise ValueError(f"Unknown routing mode={mode!r}")
    if not (1 <= k <= 16 and k <= E):
        raise ValueError(f"Expected 1 <= k <= min(16, E), got k={k}, E={E}")
    if mode == "worst" and (E // chips) < k:
        raise ValueError(
            f"routing mode='worst' requires E // chips >= k, got E={E}, chips={chips}, k={k}"
        )
    rng = np.random.default_rng(seed)
    ids = np.full((n_draws, 32), 0xFFFF, dtype=np.uint16)
    weights = np.zeros((n_draws, 32), dtype=np.float32)
    max_load = np.zeros(n_draws, dtype=np.int32)

    for i in range(n_draws):
        if mode == "random":
            chosen = rng.choice(E, size=k, replace=False)
        elif mode == "worst":
            target_rank = i % chips
            pool = np.arange(target_rank, E, chips)
            chosen = rng.choice(pool, size=k, replace=False)
        else:
            chosen_list = []
            for s in range(k):
                r = s % chips
                pool = np.arange(r, E, chips)
                pick = int(rng.choice(pool))
                while pick in chosen_list:
                    pick = int(rng.choice(pool))
                chosen_list.append(pick)
            chosen = np.array(chosen_list, dtype=np.int64)
        ids[i, :k] = chosen.astype(np.uint16)
        raw_w = rng.uniform(0.2, 1.0, size=k).astype(np.float32)
        weights[i, :k] = (raw_w / raw_w.sum()) * float(routed_scale)
        counts = np.bincount(chosen % chips, minlength=chips)
        max_load[i] = int(counts.max())
    return ids, weights, max_load


def generate_synthetic_experts(
    case: CaseSpec,
    *,
    e_unique: int = 16,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate `e_unique` distinct quantized experts (full width `I_full`) for EP4/TP4_I parity."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    gu_rows = case.I_full if case.act_mode == "clamped_relu2" else (2 * case.I_full)
    experts_gu: list[dict[str, Any]] = []
    experts_dn: list[dict[str, Any]] = []
    scale_gu = 1.0 / (case.H ** 0.5)
    scale_dn = 1.0 / (case.I_full ** 0.5)

    for _ in range(e_unique):
        w_gu = torch.randn((gu_rows, case.H), generator=g, dtype=torch.float32) * scale_gu
        w_dn = torch.randn((case.H, case.I_full), generator=g, dtype=torch.float32) * scale_dn
        w_gu_rot = fwht128(w_gu)
        w_dn_rot = fwht128(w_dn)
        if case.codec == CODEC_BFP4_R:
            experts_gu.append({"codec": CODEC_BFP4_R, "w": w_gu_rot})
            experts_dn.append({"codec": CODEC_BFP4_R, "w": w_dn_rot})
        else:
            q_gu, s_gu = quantize_to_strata_codes(w_gu_rot, case.codec, group_size=GROUP_G)
            q_dn, s_dn = quantize_to_strata_codes(w_dn_rot, case.codec, group_size=GROUP_G)
            experts_gu.append({"codec": case.codec, "q": q_gu, "scales": s_gu.to(torch.bfloat16).float()})
            experts_dn.append({"codec": case.codec, "q": q_dn, "scales": s_dn.to(torch.bfloat16).float()})
    return experts_gu, experts_dn


def _bfp4_dequant_ref(bfp4_bytes: torch.Tensor) -> torch.Tensor:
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


def _dequant_expert(ed: dict[str, Any]) -> torch.Tensor:
    codec = int(ed["codec"])
    if codec == CODEC_BFP4_R:
        return _bfp4_dequant_ref(bfp4_tiles_bytes(ed["w"].T.contiguous())).T.contiguous()
    return dequantize_strata_codes(ed["q"], ed["scales"], codec, group_size=GROUP_G)


def cpu_reference_moe_layer(
    x: torch.Tensor,
    experts_gu: Sequence[dict[str, Any]],
    experts_dn: Sequence[dict[str, Any]],
    ids: Sequence[int],
    weights: Sequence[float],
    case: CaseSpec,
) -> torch.Tensor:
    """Exact unsharded FP32 reference for one Strata MoE layer (`clamped_relu2` or `swiglu`)."""
    e_unique = len(experts_gu)
    x_rot = fwht128(x.to(torch.bfloat16).float().reshape(1, case.H))
    y = torch.zeros((1, case.H), dtype=torch.float32)
    for s in range(case.k):
        e = int(ids[s]) % e_unique
        ws = float(weights[s])
        w_gu = _dequant_expert(experts_gu[e])
        w_dn = _dequant_expert(experts_dn[e])
        gu = x_rot @ w_gu.T
        if case.act_mode == "clamped_relu2":
            if case.swiglu_limit is not None and case.swiglu_limit > 0.0:
                lim = float(case.swiglu_limit)
                c = lim * torch.tanh(gu / lim)
            else:
                c = gu
            h = F.relu(c).square() * ws
        else:
            g, u = gu[:, : case.I_full], gu[:, case.I_full :]
            if case.swiglu_limit is not None and case.swiglu_limit > 0.0:
                lim = float(case.swiglu_limit)
                g = g.clamp(max=lim)
                u = u.clamp(min=-lim, max=lim)
            h = F.silu(g) * u * ws
        h_rot = fwht128(h)
        y = y + h_rot @ w_dn.T
    return y.reshape(case.H)


def evaluate_gate(
    case: CaseSpec,
    *,
    ep_us: float,
    tp4i_us: float,
    max_abs_diff: float,
    min_pcc: float,
    parity_tol: float = 1e-2,
) -> dict[str, Any]:
    """Apply `read-qb-llm/REPORT.md` go-on / stop thresholds to measured 1-layer results."""
    speedup = ep_us / max(tp4i_us, 1e-9)
    saved_us = ep_us - tp4i_us
    projected_saved_ms = (saved_us * case.n_model_moe_layers) / 1000.0
    parity_ok = max_abs_diff <= parity_tol and min_pcc >= 0.999
    if not parity_ok:
        verdict = "STOP"
        reason = f"parity max_abs_diff={max_abs_diff:.6f} (limit {parity_tol}), min_pcc={min_pcc:.6f} (limit 0.999)"
    elif case.go_us is not None and case.stop_us is not None:
        if tp4i_us <= case.go_us:
            verdict = "GO"
            reason = f"tp4i {tp4i_us:.1f} us <= go threshold {case.go_us:.1f} us"
        elif tp4i_us > case.stop_us:
            verdict = "STOP"
            reason = f"tp4i {tp4i_us:.1f} us > stop threshold {case.stop_us:.1f} us"
        else:
            verdict = "BORDERLINE"
            reason = (
                f"tp4i {tp4i_us:.1f} us between go ({case.go_us:.1f} us) "
                f"and stop ({case.stop_us:.1f} us)"
            )
    else:
        verdict = "GO" if speedup >= 1.25 else "STOP"
        reason = f"speedup={speedup:.3f}x"
    return {
        "verdict": verdict,
        "reason": reason,
        "parity_ok": parity_ok,
        "speedup": round(speedup, 4),
        "saved_us_per_layer": round(saved_us, 2),
        "projected_saved_ms_per_tok": round(projected_saved_ms, 2),
        "go_us": case.go_us,
        "stop_us": case.stop_us,
        "parity_tol": parity_tol,
    }


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float((af.norm() * bf.norm()).item())
    return float((af * bf).sum().item() / max(denom, 1e-12))


def _dealloc_layer_dict(P: dict[str, Any]) -> None:
    import ttnn

    for key in ("gu", "gu_meta", "dn", "dn_meta", "inv_sxd"):
        t = P.get(key)
        if t is not None:
            with suppress(RuntimeError):
                ttnn.deallocate(t)


def _layer_bytes_with_meta(p_slices: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Return `(total_per_chip_bytes, meta_bytes_per_chip)` consistently across EP4 and TP4_I dicts."""
    meta_bytes = sum(int(P["E"]) * int(P["banks"]) * 128 for P in p_slices)
    total_bytes = sum(
        int(P["per_chip_bytes"])
        + (0 if "meta_bytes" in P else int(P["E"]) * int(P["banks"]) * 128)
        for P in p_slices
    )
    return total_bytes, meta_bytes


def _run_mode_on_device(
    dev,
    case: CaseSpec,
    p_slices: list[dict[str, Any]],
    h128,
    x_torch: torch.Tensor,
    ids_np: np.ndarray,
    w_np: np.ndarray,
    max_load_np: np.ndarray,
    *,
    chips: int,
    gu_exp_cpb: int,
    use_trace: bool,
    warmup: int,
    parity_draws: int,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    import ttnn

    from tt_strata.kernels import strata_moe as sm
    from tt_strata.runners.bh_tp4_ops import rep_kw

    rkw = rep_kw(dev, chips)
    iters = int(ids_np.shape[0])

    x_dev = ttnn.from_torch(
        x_torch.to(torch.bfloat16).reshape(1, 1, 1, case.H).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **rkw,
    )
    ids_hosts = [
        ttnn.from_torch(
            torch.from_numpy(ids_np[i].astype(np.int32)).reshape(1, 1, 1, 32).contiguous(),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            **rkw,
        )
        for i in range(iters)
    ]
    w_hosts = [
        ttnn.from_torch(
            torch.from_numpy(w_np[i]).to(torch.bfloat16).reshape(1, 1, 1, 32).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            **rkw,
        )
        for i in range(iters)
    ]
    ids_dev = ttnn.from_torch(
        torch.from_numpy(ids_np[0].astype(np.int32)).reshape(1, 1, 1, 32).contiguous(),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **rkw,
    )
    w_dev = ttnn.from_torch(
        torch.from_numpy(w_np[0]).to(torch.bfloat16).reshape(1, 1, 1, 32).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **rkw,
    )

    def _body():
        # Unified path: keep per-chip `down` partials in L1 for all cases and return trace output in DRAM.
        x_l1 = ttnn.to_memory_config(x_dev, ttnn.L1_MEMORY_CONFIG)
        x_rot = sm.fwht128(x_l1, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x_l1)
        yr_loc = None
        for P in p_slices:
            y_s = sm.moe_layer_ep(
                None,
                P,
                ids_dev,
                w_dev,
                case.k,
                h128,
                gu_exp_cpb=gu_exp_cpb,
                swiglu_limit=case.swiglu_limit,
                act_mode=case.act_mode,
                x_rot=x_rot,
                reduce=False,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            if yr_loc is None:
                yr_loc = y_s
            else:
                nxt = ttnn.add(yr_loc, y_s, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(yr_loc)
                ttnn.deallocate(y_s)
                yr_loc = nxt
        ttnn.deallocate(x_rot)
        if chips > 1:
            return sm.reduce_sum_mesh(yr_loc, chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        y_dram = ttnn.to_memory_config(yr_loc, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(yr_loc)
        return y_dram

    def _read_out(y_dev) -> torch.Tensor:
        t0 = ttnn.get_device_tensors(y_dev)[0] if chips > 1 else y_dev
        return ttnn.to_torch(t0).float().reshape(-1)[: case.H].contiguous()

    parity_outs: list[torch.Tensor] = []
    tid = None
    out_trace = None
    try:
        # Eager parity pass (also compiles all kernels before trace capture)
        for i in range(min(parity_draws, iters)):
            ttnn.copy_host_to_device_tensor(ids_hosts[i], ids_dev)
            ttnn.copy_host_to_device_tensor(w_hosts[i], w_dev)
            y_e = _body()
            parity_outs.append(_read_out(y_e))
            ttnn.deallocate(y_e)
        ttnn.synchronize_device(dev)

        if use_trace:
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            try:
                out_trace = _body()
            finally:
                ttnn.end_trace_capture(dev, tid, cq_id=0)

            for i in range(warmup):
                idx = i % iters
                ttnn.copy_host_to_device_tensor(ids_hosts[idx], ids_dev)
                ttnn.copy_host_to_device_tensor(w_hosts[idx], w_dev)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)

            # 1) Pipelined async replay burst across all `iters` random routing draws
            t0 = time.perf_counter()
            for i in range(iters):
                ttnn.copy_host_to_device_tensor(ids_hosts[i], ids_dev)
                ttnn.copy_host_to_device_tensor(w_hosts[i], w_dev)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            pipelined_mean_us = (t1 - t0) * 1e6 / iters

            # 2) Per-draw synchronized latency (isolates EP4 straggler scaling by max_rank_load)
            per_draw_us: list[float] = []
            for i in range(iters):
                ttnn.copy_host_to_device_tensor(ids_hosts[i], ids_dev)
                ttnn.copy_host_to_device_tensor(w_hosts[i], w_dev)
                ttnn.synchronize_device(dev)
                ta = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                tb = time.perf_counter()
                per_draw_us.append((tb - ta) * 1e6)
        else:
            for i in range(warmup):
                idx = i % iters
                ttnn.copy_host_to_device_tensor(ids_hosts[idx], ids_dev)
                ttnn.copy_host_to_device_tensor(w_hosts[idx], w_dev)
                y_w = _body()
                ttnn.deallocate(y_w)
            ttnn.synchronize_device(dev)
            per_draw_us = []
            t0 = time.perf_counter()
            for i in range(iters):
                ttnn.copy_host_to_device_tensor(ids_hosts[i], ids_dev)
                ttnn.copy_host_to_device_tensor(w_hosts[i], w_dev)
                ta = time.perf_counter()
                y_r = _body()
                ttnn.synchronize_device(dev)
                tb = time.perf_counter()
                ttnn.deallocate(y_r)
                per_draw_us.append((tb - ta) * 1e6)
            t1 = time.perf_counter()
            pipelined_mean_us = (t1 - t0) * 1e6 / iters

        by_load: dict[str, dict[str, Any]] = {}
        for load_val in sorted({int(x) for x in max_load_np}):
            vals = [per_draw_us[i] for i in range(iters) if int(max_load_np[i]) == load_val]
            by_load[str(load_val)] = {
                "count": len(vals),
                "median_us": round(statistics.median(vals), 2),
                "mean_us": round(statistics.mean(vals), 2),
            }

        sorted_us = sorted(per_draw_us)
        p90_idx = min(len(sorted_us) - 1, int(0.90 * len(sorted_us)))
        per_chip_bytes, meta_bytes = _layer_bytes_with_meta(p_slices)
        stats = {
            "pipelined_mean_us": round(pipelined_mean_us, 2),
            "per_draw_median_us": round(statistics.median(per_draw_us), 2),
            "per_draw_mean_us": round(statistics.mean(per_draw_us), 2),
            "per_draw_p90_us": round(sorted_us[p90_idx], 2),
            "per_chip_bytes": per_chip_bytes,
            "meta_bytes_per_chip": meta_bytes,
            "gu_exp_cpb": gu_exp_cpb,
            "n_slices": len(p_slices),
            "by_max_rank_load": by_load,
        }
        return parity_outs, stats
    finally:
        if tid is not None:
            with suppress(RuntimeError):
                ttnn.release_trace(dev, tid)
        for t in (out_trace, x_dev, ids_dev, w_dev):
            if t is not None:
                with suppress(RuntimeError):
                    ttnn.deallocate(t)


def run_case_on_device(
    dev,
    case: CaseSpec,
    *,
    chips: int,
    iters: int,
    warmup: int,
    use_trace: bool,
    routing: str,
    seed: int,
    e_unique: int,
    store_dir: Path | None,
    sublayer: int | None,
    parity_draws: int,
) -> dict[str, Any]:
    import ttnn

    from tt_strata.kernels import strata_moe as sm
    from tt_strata.kernels.strata_moe_tp4i import upload_packed_layer

    banks = sm._dram_banks(dev)
    h128 = sm.fwht128_matrix(dev)
    plan = tp4i_plan_table(
        case.H,
        case.I_full,
        case.E,
        case.k,
        chips=chips,
        banks=banks,
        act_mode=case.act_mode,
        dn_cpb=case.dn_cpb,
        gu_exp_cpb=case.gu_exp_cpb_tp4i,
        codec=case.codec,
        n_ep_slices=case.n_ep_slices,
    )
    ids_np, w_np, max_load_np = generate_routing_draws(
        case.E, case.k, iters, chips=chips, mode=routing, seed=seed
    )
    g_x = torch.Generator(device="cpu").manual_seed(seed + 1001)
    x_torch = torch.randn(case.H, generator=g_x, dtype=torch.float32) * 0.5

    experts_gu = experts_dn = None
    cpu_refs: list[torch.Tensor] = []
    sub_use: int | None = None
    if store_dir is None:
        e_use = validate_e_unique(e_unique, E=case.E, chips=chips, banks=banks)
        experts_gu, experts_dn = generate_synthetic_experts(case, e_unique=e_use, seed=seed)
        for i in range(min(parity_draws, iters)):
            cpu_refs.append(cpu_reference_moe_layer(x_torch, experts_gu, experts_dn, ids_np[i], w_np[i], case))
    else:
        sub_use = resolve_store_sublayer(store_dir, case, sublayer)

    # --- 1) EP4 baseline ---
    if store_dir is not None:
        assert sub_use is not None
        if case.n_ep_slices == 1:
            ep_prefixes = [store_dir / f"experts/layer_{sub_use:02d}.mckp"]
        else:
            ep_prefixes = [
                store_dir / f"experts/layer_{sub_use:02d}_s{s}.mckp" for s in range(case.n_ep_slices)
            ]
        p_ep = [
            sm.pack_layer_from_mixed_store(
                dev,
                pref,
                H=case.H,
                I=case.I_full // case.n_ep_slices,
                E=case.E,
                chips=chips,
                dn_cpb=case.dn_cpb,
                act_mode=case.act_mode,
                alloc_inv_sxd=False,
            )
            for pref in ep_prefixes
        ]
    else:
        assert experts_gu is not None and experts_dn is not None
        ep_host_slices = build_ep_slice_rank_buffers(
            experts_gu,
            experts_dn,
            H=case.H,
            I_full=case.I_full,
            n_slices=case.n_ep_slices,
            chips=chips,
            banks=banks,
            dn_cpb=case.dn_cpb,
            act_mode=case.act_mode,
            replicate_to=case.E,
        )
        p_ep = [upload_packed_layer(dev, sl, alloc_inv_sxd=False) for sl in ep_host_slices]
        del ep_host_slices

    try:
        ep_outs, ep_stats = _run_mode_on_device(
            dev,
            case,
            p_ep,
            h128,
            x_torch,
            ids_np,
            w_np,
            max_load_np,
            chips=chips,
            gu_exp_cpb=case.gu_exp_cpb_ep,
            use_trace=use_trace,
            warmup=warmup,
            parity_draws=parity_draws,
        )
    finally:
        for P in p_ep:
            _dealloc_layer_dict(P)
        ttnn.synchronize_device(dev)

    # --- 2) TP4_I candidate ---
    if store_dir is not None:
        assert sub_use is not None
        tp_prefix = store_dir / f"experts/layer_{sub_use:02d}.mckp"
        p_tp4i = [
            sm.pack_layer_tp4i_from_mixed_store(
                dev,
                tp_prefix,
                ep4_slice_prefixes=(
                    [store_dir / f"experts/layer_{sub_use:02d}_s{s}.mckp" for s in range(chips)]
                    if case.n_ep_slices > 1
                    else None
                ),
                mckp_prefix=(tp_prefix if case.n_ep_slices == 1 else None),
                H=case.H,
                I_full=case.I_full,
                E=case.E,
                chips=chips,
                dn_cpb=case.dn_cpb,
                act_mode=case.act_mode,
                alloc_inv_sxd=False,
            )
        ]
    else:
        assert experts_gu is not None and experts_dn is not None
        tp_host = build_tp4i_rank_buffers(
            experts_gu,
            experts_dn,
            H=case.H,
            I_full=case.I_full,
            chips=chips,
            banks=banks,
            dn_cpb=case.dn_cpb,
            act_mode=case.act_mode,
            replicate_to=case.E,
        )
        p_tp4i = [upload_packed_layer(dev, tp_host, alloc_inv_sxd=False)]
        del tp_host

    try:
        tp_outs, tp_stats = _run_mode_on_device(
            dev,
            case,
            p_tp4i,
            h128,
            x_torch,
            ids_np,
            w_np,
            max_load_np,
            chips=chips,
            gu_exp_cpb=case.gu_exp_cpb_tp4i,
            use_trace=use_trace,
            warmup=warmup,
            parity_draws=parity_draws,
        )
    finally:
        for P in p_tp4i:
            _dealloc_layer_dict(P)
        ttnn.synchronize_device(dev)

    diffs = [float((a - b).abs().max().item()) for a, b in zip(tp_outs, ep_outs)]
    pccs = [_pcc(a, b) for a, b in zip(tp_outs, ep_outs)]
    if not diffs or not all(math.isfinite(v) for v in (*diffs, *pccs)):
        raise ValueError("Missing or non-finite EP4/TP4_I parity measurements")
    max_abs_diff = max(diffs)
    min_pcc = min(pccs)
    parity: dict[str, Any] = {
        "draws_checked": len(diffs),
        "tp4i_vs_ep4_max_abs_diff": round(max_abs_diff, 6),
        "tp4i_vs_ep4_min_pcc": round(min_pcc, 6),
    }
    if cpu_refs:
        parity["ep4_vs_cpu_min_pcc"] = round(min(_pcc(a, r) for a, r in zip(ep_outs, cpu_refs)), 6)
        parity["tp4i_vs_cpu_min_pcc"] = round(min(_pcc(a, r) for a, r in zip(tp_outs, cpu_refs)), 6)

    gate = evaluate_gate(
        case,
        ep_us=ep_stats["pipelined_mean_us"],
        tp4i_us=tp_stats["pipelined_mean_us"],
        max_abs_diff=max_abs_diff,
        min_pcc=min_pcc,
    )
    return {
        "case": case.name,
        "dims": {
            "H": case.H,
            "I_full": case.I_full,
            "I_loc": case.I_full // chips,
            "E": case.E,
            "k": case.k,
            "codec": case.codec,
            "act_mode": case.act_mode,
            "n_ep_slices": case.n_ep_slices,
        },
        "routing": {
            "mode": routing,
            "iters": iters,
            "mean_max_rank_load": round(float(max_load_np.mean()), 3),
            "ideal_mean_load": round(case.k / chips, 3),
        },
        "plan": {
            "gu_ps": plan["gu_ps"],
            "gu_exp_cpb_tp4i": plan["gu_exp_cpb"],
            "gu_waves_tp4i": plan["gu_waves"],
            "dn_cpb": plan["dn_cpb"],
            "dn_kw": plan["dn_kw"],
            "has_half16": plan["has_half16"],
            "rem16": plan["rem16"],
            "meta_savings_bytes_per_layer": plan["meta_savings_bytes_per_layer"],
        },
        "ep4": ep_stats,
        "tp4_i": tp_stats,
        "parity": parity,
        "gate": gate,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="One-layer EP4 vs TP4_I Blackhole Strata MoE microbenchmark.")
    ap.add_argument("--mesh", type=str, default="1x4", help="Mesh shape (default: 1x4)")
    ap.add_argument("--iters", type=int, default=128, help="Timed routing draws (default: 128)")
    ap.add_argument("--warmup", type=int, default=8, help="Warmup draws before timing (default: 8)")
    ap.add_argument("--trace", action="store_true", help="Capture and replay TT-NN trace")
    ap.add_argument(
        "--cases",
        type=str,
        default="flash_s2k:1536:7168:512:10,glm53_s3k:4096:2048:288:8",
        help="Comma-separated case specs name:H:I_full:E:k[:codec[:act_mode[:n_ep_slices]]]",
    )
    ap.add_argument("--routing", type=str, default="random", choices=("random", "worst", "balanced"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--e-unique", type=int, default=16, help="Distinct synthetic experts tiled to E (multiple of 8)")
    ap.add_argument("--parity-draws", type=int, default=4, help="Draws checked for EP4 vs TP4_I parity")
    ap.add_argument("--store", type=Path, default=None, help="Optional real EP4/TP4_I store")
    ap.add_argument(
        "--sublayer",
        type=int,
        default=None,
        help="MoE sublayer index when --store is passed (default: auto from params.json, else 5/3)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()
    if args.iters < 1 or args.parity_draws < 1:
        ap.error("--iters and --parity-draws must be positive")

    _, chips = parse_mesh_arg(args.mesh)
    cases = [parse_case_spec(c, chips=chips) for c in args.cases.split(",") if c.strip()]
    if not cases:
        ap.error("--cases must specify at least one case")
    if args.store is not None and len(cases) != 1:
        ap.error("--store requires a single matching case in --cases")
    if args.store is None:
        for case in cases:
            try:
                validate_e_unique(args.e_unique, E=case.E, chips=chips, banks=8)
            except ValueError as exc:
                ap.error(str(exc))

    # Apply 4-chip QuietBox 2 decode CCL defaults (matching nemochonk_runner.py)
    os.environ.setdefault("STRATA_FABRIC", "FABRIC_1D_RING")
    os.environ.setdefault("STRATA_FABRIC_PKT", "8192")
    os.environ.setdefault("STRATA_CCL_MODE", "ag_r4")
    os.environ.setdefault("STRATA_CCL_L1", "1")
    os.environ.setdefault("STRATA_PACK_DECODE_CCL", "1")
    os.environ.setdefault("STRATA_FIDELITY", "hifi3")
    if chips == 4:
        os.environ.setdefault("STRATA_CCL_LINKS", "2")
        os.environ.setdefault("STRATA_CCL_TOPO", "linear")
        # Keep production EP4 baseline for NemoChonk-Flash; strata_moe.py disables it for TP4_I.
        os.environ.setdefault("STRATA_BALANCE_MCKP_GU", "1")

    import ttnn

    from tt_strata.runners import bh_tp4_ops as tp4

    dev = tp4.open_mesh(chips=chips, trace_region_size=(64 << 20 if args.trace else 0))
    results: list[dict[str, Any]] = []
    try:
        for case in cases:
            res = run_case_on_device(
                dev,
                case,
                chips=chips,
                iters=args.iters,
                warmup=args.warmup,
                use_trace=args.trace,
                routing=args.routing,
                seed=args.seed,
                e_unique=args.e_unique,
                store_dir=args.store,
                sublayer=args.sublayer,
                parity_draws=args.parity_draws,
            )
            results.append(res)
            print(
                f"[{res['case']}] EP4={res['ep4']['pipelined_mean_us']:.1f} us "
                f"| TP4_I={res['tp4_i']['pipelined_mean_us']:.1f} us "
                f"| speedup={res['gate']['speedup']:.2f}x "
                f"| max_diff={res['parity']['tp4i_vs_ep4_max_abs_diff']:.6f} "
                f"| proj_saved={res['gate']['projected_saved_ms_per_tok']:.2f} ms/tok "
                f"| verdict={res['gate']['verdict']} ({res['gate']['reason']})",
                flush=True,
            )
    finally:
        if chips > 1:
            ttnn.close_mesh_device(dev)
        else:
            ttnn.close_device(dev)

    payload = {
        "mesh": args.mesh,
        "trace": bool(args.trace),
        "iters": args.iters,
        "routing": args.routing,
        "cases": results,
    }
    print(json.dumps(payload, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
