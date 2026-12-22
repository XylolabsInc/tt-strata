# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Generalized Strata v1.2 format, FWHT-128, Fix A compact G=64 scale packing,
and zero-waste shared tail code-tile packing for Blackhole Tensix."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_FAST_LIB = None
_FAST_LIB_TRIED = False
_FAST_LIB_LOCK = threading.Lock()


def _get_fast_lib():
    global _FAST_LIB, _FAST_LIB_TRIED
    if not _FAST_LIB_TRIED:
        with _FAST_LIB_LOCK:
            if not _FAST_LIB_TRIED:
                so = Path(__file__).resolve().parent / "libstrata_fast.so"
                if so.is_file():
                    try:
                        lib = ctypes.CDLL(str(so))
                        lib.fwht128_quant_strata_f32.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                        ]
                        lib.fwht128_quant_strata_f32.restype = None
                        lib.mxfp4_fwht128_quant_strata.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                        ]
                        lib.mxfp4_fwht128_quant_strata.restype = None
                        lib.unpack_mxfp4_f32.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_void_p,
                        ]
                        lib.unpack_mxfp4_f32.restype = None
                        _FAST_LIB = lib
                    except OSError:
                        _FAST_LIB = None
                _FAST_LIB_TRIED = True
    return _FAST_LIB


def mxfp4_fwht128_and_quantize_strata(
    w_u8: torch.Tensor, sc_u8: torch.Tensor, code: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Direct OCP MXFP4 -> FWHT-128 -> Strata S2_K/S3_K codes via cache-resident C .so (returns None if unavailable)."""
    if code not in (CODEC_S2K, CODEC_S3K) or w_u8.device.type != "cpu":
        return None
    lib = _get_fast_lib()
    if lib is None:
        return None
    wc = w_u8.contiguous()
    sc = sc_u8.contiguous()
    rows, half_cols = wc.shape
    cols = half_cols * 2
    assert cols % FWHT_BLOCK == 0 and sc.shape == (rows, cols // 32), (wc.shape, sc.shape)
    q = torch.empty((rows, cols), dtype=torch.int8)
    s_out = torch.empty((rows, cols // GROUP_G), dtype=torch.float32)
    lib.mxfp4_fwht128_quant_strata(wc.data_ptr(), sc.data_ptr(), rows, cols, int(code), q.data_ptr(), s_out.data_ptr())
    return q, s_out


def unpack_mxfp4_fast_f32(w_u8: torch.Tensor, sc_u8: torch.Tensor) -> Optional[torch.Tensor]:
    """Direct OCP MXFP4 -> float32 via cache-resident C .so (returns None if unavailable)."""
    if w_u8.device.type != "cpu":
        return None
    lib = _get_fast_lib()
    if lib is None:
        return None
    wc = w_u8.contiguous()
    sc = sc_u8.contiguous()
    rows, half_cols = wc.shape
    cols = half_cols * 2
    out = torch.empty((rows, cols), dtype=torch.float32)
    lib.unpack_mxfp4_f32(wc.data_ptr(), sc.data_ptr(), rows, cols, out.data_ptr())
    return out


def fwht128_and_quantize_strata(W: torch.Tensor, code: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused FWHT-128 + 4-iteration Strata S2_K/S3_K quantizer (uses cache-resident C .so when built)."""
    if code in (CODEC_S2K, CODEC_S3K) and W.device.type == "cpu":
        lib = _get_fast_lib()
        if lib is not None:
            wf = W.float().contiguous()
            rows, cols = wf.shape
            assert cols % FWHT_BLOCK == 0, wf.shape
            q = torch.empty((rows, cols), dtype=torch.int8)
            sc = torch.empty((rows, cols // GROUP_G), dtype=torch.float32)
            lib.fwht128_quant_strata_f32(wf.data_ptr(), rows, cols, int(code), q.data_ptr(), sc.data_ptr())
            return q, sc
    return quantize_to_strata_codes(fwht128(W), code)

TILE = 32
GROUP_G = 64
GT = GROUP_G // TILE
FWHT_BLOCK = 128

CODEC_BFP4_R = 0
CODEC_S15 = 1
CODEC_S2K = 2
CODEC_S3K = 3
CODEC_S15_5TRIT = 4

CODEC_NAME = {
    CODEC_BFP4_R: "BFP4_R",
    CODEC_S15: "S1.5",
    CODEC_S2K: "S2_K",
    CODEC_S3K: "S3_K",
    CODEC_S15_5TRIT: "S1.5_5TRIT",
}

NPU_TILE_BYTES = {
    CODEC_BFP4_R: 576,
    CODEC_S15: 256,
    CODEC_S2K: 256,
    CODEC_S3K: 384,
    CODEC_S15_5TRIT: 208,
}

_H128_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def sylvester(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


def get_h128(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    if key not in _H128_CACHE:
        h = sylvester(FWHT_BLOCK) / math.sqrt(float(FWHT_BLOCK))
        _H128_CACHE[key] = h.to(device=device, dtype=dtype).contiguous()
    return _H128_CACHE[key]


def fwht128(x: torch.Tensor) -> torch.Tensor:
    *lead, k = x.shape
    assert k % FWHT_BLOCK == 0, f"K={k} must be divisible by {FWHT_BLOCK}"
    h = get_h128(x.device, x.dtype)
    return torch.matmul(x.reshape(*lead, k // FWHT_BLOCK, FWHT_BLOCK), h).reshape(*lead, k)


def bfp4_tiles_bytes(w_kn: torch.Tensor) -> torch.Tensor:
    """Pack a [K, N] matrix into 576-byte Blackhole BFP4_B tiles on the host."""
    k, n = w_kn.shape
    assert k % TILE == 0 and n % TILE == 0, w_kn.shape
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
    e_raw = torch.where(nz, torch.floor(torch.log2(amax.clamp_min(1e-38))) + 127.0, torch.zeros_like(amax))
    e_raw = e_raw.clamp(0.0, 255.0)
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


def dequantize_strata_codes(q: torch.Tensor, scales: torch.Tensor, code: int, group_size: int = GROUP_G) -> torch.Tensor:
    s = scales.float().repeat_interleave(group_size, dim=1)
    if code in (CODEC_S15, CODEC_S15_5TRIT):
        return q.float() * s
    if code == CODEC_S2K:
        return (2.0 * q.float() - 3.0) * s
    if code == CODEC_S3K:
        return (2.0 * q.float() - 7.0) * s
    raise ValueError(f"Unsupported code: {code}")


def quantize_to_strata_codes(W_rot: torch.Tensor, code: int, group_size: int = GROUP_G) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = W_rot.shape
    g = group_size
    assert cols % g == 0, (W_rot.shape, g)
    # Each scale depends on one group within a row. In single-threaded
    # packing workers, keep the four fitting passes on a small set of rows.
    if (code in (CODEC_S2K, CODEC_S3K) and W_rot.device.type == "cpu"
            and W_rot.numel() > 65536 and torch.get_num_threads() == 1):
        parts = [_quantize_groups(block, code, g) for block in W_rot.split(max(1, 65536 // cols))]
        codes, scales = zip(*parts)
        return torch.cat(codes), torch.cat(scales)
    return _quantize_groups(W_rot, code, g)


def _quantize_groups(W_rot: torch.Tensor, code: int, g: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = W_rot.shape
    w = W_rot.float().reshape(rows, cols // g, g)

    if code in (CODEC_S15, CODEC_S15_5TRIT):
        s = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8) * 1.45
        for _ in range(5):
            q = torch.where(w.abs() > 0.5 * s, torch.sign(w), torch.zeros_like(w))
            num = (w * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            s = torch.where(den > 0.5, (num / den).clamp_min(1e-8), s)
        s_bf16 = s.squeeze(-1).to(torch.bfloat16)
        s_eff = s_bf16.float().unsqueeze(-1)
        q = torch.where(w.abs() > 0.5 * s_eff, torch.sign(w), torch.zeros_like(w)).to(torch.int8)
        return q.reshape(rows, cols), s_bf16.contiguous()

    if code in (CODEC_S2K, CODEC_S3K):
        bits = 2 if code == CODEC_S2K else 3
        levels = (1 << bits) - 1
        half = 0.5 * levels
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        eff = amax / half
        for _ in range(4):
            b = torch.clamp(torch.round(w / eff + half), 0.0, float(levels))
            v = b - half
            num = (w * v).sum(dim=-1, keepdim=True)
            den = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            eff = (num / den).clamp_min(1e-8)
        b = torch.clamp(torch.round(w / eff + half), 0.0, float(levels)).to(torch.int8)
        return b.reshape(rows, cols), (0.5 * eff).squeeze(-1).contiguous()

    raise ValueError(f"Unsupported quantize code: {code}")


def _to_faces(mat_kn: torch.Tensor) -> torch.Tensor:
    k, n = mat_kn.shape
    assert k % TILE == 0 and n % TILE == 0, mat_kn.shape
    return (
        mat_kn.reshape(k // 32, 32, n // 32, 32)
        .permute(0, 2, 1, 3)
        .reshape(k // 32, n // 32, 2, 16, 2, 16)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(k // 32, n // 32, 1024)
    )


def pack_bfp2c_tiles(trits_kn: torch.Tensor) -> torch.Tensor:
    v = _to_faces(trits_kn.to(torch.int16))
    c = ((v < 0).to(torch.int16) * 2 + (v != 0).to(torch.int16)).to(torch.uint8)
    return c[..., 0::4] | (c[..., 1::4] << 2) | (c[..., 2::4] << 4) | (c[..., 3::4] << 6)


def pack_s15_5trit_tiles(trits_kn: torch.Tensor) -> torch.Tensor:
    """Pack ternary matrix trits_kn [K, N] in {-1,0,+1} into 16B-aligned 5-trit face-order tiles [K//32, N//32, 208] uint8."""
    v = _to_faces(trits_kn.to(torch.int64)) + 1  # [kt, nt, 1024] in {0, 1, 2}
    kt, nt, _ = v.shape
    pad1 = torch.ones((kt, nt, 1), dtype=torch.int64, device=v.device)
    g5 = torch.cat([v, pad1], dim=-1).reshape(kt, nt, 205, 5)
    pow3 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int64, device=v.device)
    p205 = (g5 * pow3).sum(dim=-1).to(torch.uint8)
    out = torch.zeros((kt, nt, 208), dtype=torch.uint8, device=v.device)
    out[:, :, :205] = p205
    return out.contiguous()


def check_s15_5trit_layout(prefix: str | Path, experts_per_chip: int = 4) -> int:
    """Stop if a prepacked layer has ternary tiles that the kernels cannot read. Returns the number of tiles checked.

    The kernels read 205 consecutive bytes of each 208-byte tile and the packer writes three zero bytes behind them. A
    store in the earlier layout, four runs of 52 bytes, loads without an error and gives wrong weights.
    """
    meta = json.loads(Path(f"{prefix}.bh_ep4.json").read_text())
    chips, experts, banks = meta["chips"], meta["E"], meta["banks"]
    raw = np.memmap(f"{prefix}.bh_ep4.bin", dtype=np.uint8, mode="r")
    checked = 0
    for part in ("gu", "dn"):
        t, tm = meta["tensors"][part], meta["tensors"][f"{part}_meta"]
        width = int(meta[f"{part}_wrow"])
        rows = raw[t["off"] : t["off"] + t["nbytes"]].reshape(chips, -1, banks, width)
        pages = np.frombuffer(raw[tm["off"] : tm["off"] + tm["nbytes"]].tobytes(), dtype=np.uint32).reshape(chips, experts, banks, 16)
        for chip in range(chips):
            ternary = np.flatnonzero(pages[chip, :, 0, 0] == CODEC_S15_5TRIT)
            for e in ternary[:: max(1, len(ternary) // experts_per_chip)][:experts_per_chip]:
                start = int(pages[chip, e, 0, 1])
                tail = [rows[chip, pos // width, 0, pos % width] for pos in range(start + 205, start + 208)]
                if any(tail):
                    raise ValueError(f"{prefix}: expert {e} has ternary tiles in the old 4 x 52 byte layout; download this layer again")
                checked += 1
    return checked


def pack_scales_compact_bank(scales_n_g: torch.Tensor) -> torch.Tensor:
    """Fix A: Pack G=64 scales [bnc*32, G_cnt] with ZERO padding waste across NP passes.

    Pass p has R_act = min(32, G_cnt - 32*p) active rows, stored as [bnc, R_act * 64] uint8:
      - R_act <= 16: [Face0 (R_act*32 B), Face1 (R_act*32 B)]
      - 16 < R_act <= 32: [Face0 (512 B), Face1 (512 B), Face2 ((R_act-16)*32 B), Face3 ((R_act-16)*32 B)]
    """
    n_out, g_cnt = scales_n_g.shape
    assert n_out % TILE == 0
    bnc = n_out // TILE
    s_gn = scales_n_g.T.contiguous().to(torch.bfloat16)  # [g_cnt, n_out]
    np_cnt = (g_cnt + 31) // 32
    chunks = []
    for p in range(np_cnt):
        r0 = p * 32
        r1 = min(g_cnt, r0 + 32)
        r_act = r1 - r0
        sub = s_gn[r0:r1].reshape(r_act, bnc, 32).permute(1, 0, 2).contiguous()  # [bnc, r_act, 32]
        if r_act <= 16:
            f0 = sub[:, :, :16].reshape(bnc, -1)
            f1 = sub[:, :, 16:].reshape(bnc, -1)
            pb = torch.cat([f0, f1], dim=1).contiguous().view(torch.uint8).reshape(-1)
        else:
            f0 = sub[:, :16, :16].reshape(bnc, -1)
            f1 = sub[:, :16, 16:].reshape(bnc, -1)
            f2 = sub[:, 16:, :16].reshape(bnc, -1)
            f3 = sub[:, 16:, 16:].reshape(bnc, -1)
            pb = torch.cat([f0, f1, f2, f3], dim=1).contiguous().view(torch.uint8).reshape(-1)
        chunks.append(pb)
    return torch.cat(chunks) if len(chunks) > 1 else chunks[0]


def pack_strata_bank_codes(bits_kn_bank: torch.Tensor, codec: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pack one bank slice [K, bnc*32] for S2_K or S3_K with zero-waste shared tail tiles.

    Supports any KT = K // 32 divisible by 4 (e.g. 16, 20, 24, 64, 80, 128)!
    Returns (w_bytes_u8, h_bytes_u8_or_None).
    """
    k, n = bits_kn_bank.shape
    kt, bnc = k // TILE, n // TILE
    assert kt % 4 == 0, f"KT={kt} must be a multiple of 4"
    f = _to_faces(bits_kn_bank.to(torch.int64))  # [KT, bnc, 1024]
    n_full16 = kt // 16
    rem16 = kt % 16
    assert rem16 in (0, 4, 8), f"Unsupported REM16={rem16} for KT={kt}"
    n_full32 = kt // 32
    has_half16 = (n_full16 & 1) != 0

    lo = f & 3
    w_parts = []
    if n_full16 > 0:
        lo16 = lo[: n_full16 * 16].reshape(n_full16, 16, bnc, 1024).permute(0, 2, 3, 1)
        lo_w = torch.zeros((n_full16, bnc, 1024), dtype=torch.int64)
        for j in range(16):
            lo_w |= lo16[..., j] << (2 * j)
        w_parts.append(lo_w.to(torch.uint32).contiguous().view(torch.uint8).reshape(-1))

    if rem16 > 0:
        c_per_lo = 16 // rem16
        n_lo_tail = (bnc + c_per_lo - 1) // c_per_lo
        lo_tail = torch.zeros((n_lo_tail, 1024), dtype=torch.int64)
        k_base = n_full16 * 16
        for c in range(bnc):
            t = c // c_per_lo
            k0 = (c % c_per_lo) * rem16
            for j in range(rem16):
                lo_tail[t] |= lo[k_base + j, c] << (2 * (k0 + j))
        w_parts.append(lo_tail.to(torch.uint32).contiguous().view(torch.uint8).reshape(-1))

    w_bytes = torch.cat(w_parts) if len(w_parts) > 1 else w_parts[0]
    if codec == CODEC_S2K:
        return w_bytes, None

    assert codec == CODEC_S3K
    hi = (f >> 2) & 1
    h_parts = []
    if n_full32 > 0:
        hi32 = hi[: n_full32 * 32].reshape(n_full32, 32, bnc, 1024).permute(0, 2, 3, 1)
        hi_w = torch.zeros((n_full32, bnc, 1024), dtype=torch.int64)
        for j in range(32):
            hi_w |= hi32[..., j] << j
        h_parts.append(hi_w.to(torch.uint32).contiguous().view(torch.uint8).reshape(-1))

    if has_half16:
        n_half = (bnc + 1) // 2
        hi_half = torch.zeros((n_half, 1024), dtype=torch.int64)
        k_base = n_full32 * 32
        for c in range(bnc):
            t = c >> 1
            h0 = (c & 1) * 16
            for j in range(16):
                hi_half[t] |= hi[k_base + j, c] << (h0 + j)
        h_parts.append(hi_half.to(torch.uint32).contiguous().view(torch.uint8).reshape(-1))

    if rem16 > 0:
        c_per_hi = 32 // rem16
        n_hi_tail = (bnc + c_per_hi - 1) // c_per_hi
        hi_tail = torch.zeros((n_hi_tail, 1024), dtype=torch.int64)
        k_base = n_full16 * 16
        for c in range(bnc):
            t = c // c_per_hi
            h0 = (c % c_per_hi) * rem16
            for j in range(rem16):
                hi_tail[t] |= hi[k_base + j, c] << (h0 + j)
        h_parts.append(hi_tail.to(torch.uint32).contiguous().view(torch.uint8).reshape(-1))

    h_bytes = torch.cat(h_parts) if len(h_parts) > 1 else h_parts[0]
    return w_bytes, h_bytes


def strata_moe_layer_ref(
    x: torch.Tensor,
    w_gu_deq: torch.Tensor,
    w_dn_deq: torch.Tensor,
    inv_sxd: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_f = x.to(torch.bfloat16).float().reshape(1, -1)
    x_rot = fwht128(x_f)
    k = ids.numel()
    H = x_f.shape[-1]
    I = w_dn_deq.shape[-1]
    h_rot_list = []
    y = torch.zeros((1, H), dtype=torch.float32)
    for s in range(k):
        e = int(ids[s].item())
        ws = float(weights[s].item())
        gu = x_rot @ w_gu_deq[e].float().T
        g, u = gu[:, :I], gu[:, I:]
        h = F.silu(g) * u * ws
        h_s = h * inv_sxd[e].to(torch.bfloat16).float().unsqueeze(0)
        h_r = fwht128(h_s)
        h_rot_list.append(h_r.squeeze(0))
        y = y + h_r @ w_dn_deq[e].float().T
    return y, x_rot, torch.stack(h_rot_list, dim=0)
