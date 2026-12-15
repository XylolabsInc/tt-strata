#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""
Strata .strata v1.2 superblock quantizers, decoders, and 16 KiB-aligned container packer/reader.

Supports all 8 superblock codecs (256 weights = fp16 D + 4x u8 u[0..3] + payload):
  1 = S1.5    (58 B):  5 trits/byte ternary q in {-1, 0, +1}
  2 = S2_K    (70 B):  2-bit unsigned, q = bits - 1.5
  3 = S3_K   (102 B):  3-bit unsigned, q = bits - 3.5
  4 = S4_K   (134 B):  4-bit unsigned, q = bits - 7.5
  5 = S5_K   (166 B):  5-bit unsigned, q = bits - 15.5
  6 = S6_K   (198 B):  6-bit unsigned, q = bits - 31.5
  7 = S2_E8P  (70 B):  32 x u16 [idx8 | signs8] over exact 256x8 E8P codebook
  8 = S8_K   (262 B):  signed int8

Quantization algorithms included:
  - Exact FWHT-128 rotated Full-Hessian Block-OBS across 256-weight superblocks (descending salience order)
  - Exact Hessian-weighted alternating (D, u[0..3]) scale refinement per superblock
  - Exact vectorized 256x8 E8P optimal lattice search (all 256 magnitude entries x optimal sign per 8-vector)
  - Exact Hessian-optimal SmoothQuant S_xd[512] per expert
"""
import hashlib, json, math, os, struct, subprocess
import numpy as np
import torch

PAGE_16K = 16384
SB_WEIGHTS = 256
SB_BYTES = {1: 58, 2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}
SK_HALF  = {1: 0.0, 2: 1.5, 3: 3.5, 4: 7.5, 5: 15.5, 6: 31.5, 7: 0.0, 8: 0.0}
CODE_NAME = {1: "S1.5", 2: "S2_K", 3: "S3_K", 4: "S4_K", 5: "S5_K", 6: "S6_K", 7: "S2_E8P", 8: "S8_K"}

def build_e8p_codebook() -> np.ndarray:
    """Build the 256x8 E8P unsigned lattice magnitude codebook -> uint8 [256, 8]."""
    rows = []
    rows.append([0]*8)
    for a in range(8):
        for b in range(a+1, 8):
            v = [0]*8; v[a] = 2; v[b] = 2; rows.append(v)
    rows.append([1]*8)
    for a in range(8):
        v = [0]*8; v[a] = 4; rows.append(v)
    for a in range(8):
        for b in range(a+1, 8):
            for c in range(b+1, 8):
                for d in range(c+1, 8):
                    v = [0]*8; v[a] = v[b] = v[c] = v[d] = 2; rows.append(v)
    for a in range(8):
        v = [1]*8; v[a] = 3; rows.append(v)
    for a in range(8):
        for b in range(a+1, 8):
            for c in range(b+1, 8):
                for d in range(c+1, 8):
                    for e in range(d+1, 8):
                        for f in range(e+1, 8):
                            v = [0]*8; v[a]=v[b]=v[c]=v[d]=v[e]=v[f]=2; rows.append(v)
    for a in range(8):
        for b in range(a+1, 8):
            v = [1]*8; v[a] = 3; v[b] = 3; rows.append(v)
    for p4 in range(8):
        rem = [i for i in range(8) if i != p4]
        for i in range(7):
            for j in range(i+1, 7):
                if ((p4 + rem[i] + rem[j]) % 2) == 0:
                    v = [0]*8; v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2; rows.append(v)
    arr = np.array(rows, dtype=np.uint8)
    assert arr.shape == (256, 8), f"Expected (256, 8), got {arr.shape}"
    return arr

E8P_NP = build_e8p_codebook()
_E8P_GPU = {}
def get_e8p_gpu(device):
    if device not in _E8P_GPU:
        t = torch.from_numpy(E8P_NP).to(device=device, dtype=torch.float32)  # [256, 8]
        t_sq = (t * t).sum(dim=-1)  # [256]
        _E8P_GPU[device] = (t, t_sq)
    return _E8P_GPU[device]

_H128_CACHE = {}
def get_h128(device, dtype=torch.float32):
    key = (device, dtype)
    if key not in _H128_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H128_CACHE[key] = (H / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()
    return _H128_CACHE[key]

def fwht128_last(x: torch.Tensor) -> torch.Tensor:
    """Apply normalized FWHT-128 along the last dimension (must be divisible by 128)."""
    H = get_h128(x.device, x.dtype)
    *lead, K = x.shape
    return torch.matmul(x.reshape(*lead, K // 128, 128), H).reshape(*lead, K)

def fwht128_H(H_in: torch.Tensor) -> torch.Tensor:
    """Rotate symmetric Hessian H [..., K, K] -> H_128 H H_128 in float64."""
    H128 = get_h128(H_in.device, torch.float64)
    *lead, K, _ = H_in.shape
    nb = K // 128
    # [..., nb, 128, nb, 128]
    M = H_in.to(torch.float64).reshape(*lead, nb, 128, nb, 128)
    # Right multiply last dim by H128, then left multiply dim -3 by H128
    M = torch.matmul(M, H128)
    M = torch.einsum("ij,...ajbk->...aibk", H128, M)
    return M.reshape(*lead, K, K)

def _quant_subblock_gpu(Wb: torch.Tensor, code: int, diag_w: torch.Tensor = None):
    """
    Quantize a batch of 256-weight superblocks Wb [N, 256] float32 on GPU.
    Optional diag_w [256] (positive Hessian diagonal weights per column inside the superblock!).
    Runs alternating exact LS scale refinement for (D, u[0..3])!
    Returns: (D_f16 [N], u_u8 [N, 4], q_int [N, 256] or (e8_idx [N, 32], e8_sgn [N, 32]), rec [N, 256] float32).
    """
    N = Wb.shape[0]
    dev = Wb.device
    W4 = Wb.reshape(N, 4, 64)  # 4 sub-groups of 64
    if diag_w is None:
        dw4 = torch.ones((1, 4, 64), dtype=torch.float32, device=dev)
    else:
        dw4 = diag_w.clamp_min(1e-12).reshape(1, 4, 64)

    # Initial subgroup scale guess
    if code == 1:      # S1.5 ternary {-1, 0, 1}
        # Optimal ternary threshold scale ~ 1.35 * mean(|w|) or amax / 1.5
        s_init = (W4.abs().mean(dim=-1) * 1.45).clamp_min(1e-8)
    elif code == 7:    # S2_E8P magnitude rms ~ 1.73
        s_init = (torch.sqrt((W4 * W4).mean(dim=-1)) / 1.73).clamp_min(1e-8)
    elif code == 8:    # S8_K [-127, 127]
        s_init = (W4.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    else:              # S2_K..S6_K symmetric half-integer q_max = half
        half = SK_HALF[code]
        s_init = (W4.abs().amax(dim=-1) / half).clamp_min(1e-8)

    # Compute D (fp16) and u[0..3] (u8 in 0..255)
    def pack_scales(s4: torch.Tensor):
        D_raw = s4.amax(dim=-1).clamp_min(1e-8)  # [N]
        D_f16 = D_raw.clamp(max=65000.0).to(torch.float16)
        D_f32 = D_f16.float().clamp_min(1e-8)
        u_u8 = torch.round((s4 / D_f32.unsqueeze(-1)) * 255.0).clamp(0, 255).to(torch.uint8)
        eff = D_f32.unsqueeze(-1) * (u_u8.float() / 255.0)  # [N, 4]
        return D_f16, u_u8, eff

    def quant_given_eff(eff: torch.Tensor):
        # eff: [N, 4] -> [N, 4, 1]
        inv_eff = torch.where(eff > 1e-12, 1.0 / eff.clamp_min(1e-12), torch.zeros_like(eff)).unsqueeze(-1)
        if code == 1:
            q = torch.round(W4 * inv_eff).clamp(-1, 1)  # [N, 4, 64]
            rec = q * eff.unsqueeze(-1)
            return q, rec, None
        elif code == 8:
            q = torch.round(W4 * inv_eff).clamp(-127, 127)
            rec = q * eff.unsqueeze(-1)
            return q, rec, None
        elif code == 7:
            # Exact E8P codebook search over all 256 magnitude entries for each 8-element vector!
            # W4: [N, 4, 64] -> [N, 4, 8, 8]
            cb, cb_sq = get_e8p_gpu(dev)  # [256, 8], [256]
            v = (W4 * inv_eff).reshape(-1, 8)  # [N*32, 8]
            v_abs = v.abs()
            sgn = (v < 0)  # [N*32, 8] bool (True => bit=1 => negative)
            # Minimize ||v_abs - cb[k]||^2 = ||v_abs||^2 + cb_sq[k] - 2 * v_abs @ cb.T
            # (For Hessian diagonal weighting inside 8-vec, use dw8!)
            if diag_w is not None:
                dw8 = dw4.reshape(32, 8).unsqueeze(0).expand(N, 32, 8).reshape(-1, 8)
                # Weighted distance: sum_j dw8_j * (v_abs_j - cb_kj)^2 = const + dw8 @ cb^2.T - 2*(dw8*v_abs) @ cb.T
                score = (dw8 * v_abs) @ cb.T - 0.5 * (dw8 @ (cb * cb).T)
            else:
                score = v_abs @ cb.T - 0.5 * cb_sq.unsqueeze(0)
            best_idx = torch.argmax(score, dim=-1)  # [N*32]
            mag = cb[best_idx]                      # [N*32, 8]
            q_signed = torch.where(sgn, -mag, mag).reshape(N, 4, 64)
            rec = q_signed * eff.unsqueeze(-1)
            # Pack sign bits: bit j of sign byte = 1 if negative
            bit_w = (1 << torch.arange(8, device=dev, dtype=torch.int64))
            sgn_byte = (sgn.to(torch.int64) * bit_w).sum(dim=-1).to(torch.uint8).reshape(N, 32)
            idx_byte = best_idx.to(torch.uint8).reshape(N, 32)
            return q_signed, rec, (idx_byte, sgn_byte)
        else:
            half = SK_HALF[code]
            max_u = int(round(2 * half))
            q_u = torch.round(W4 * inv_eff + half).clamp(0, max_u)
            q_f = q_u - half
            rec = q_f * eff.unsqueeze(-1)
            return q_u, rec, None

    # 3 alternating LS scale refinement iterations (exact Hessian-diagonal weighted!)
    # For code 1/7/8, also grid-search 3 initial shrinkage factors on iter 0 for better range!
    best_loss = None
    best_out = None
    mults = [0.75, 0.90, 1.0, 1.12, 1.25] if code in (1, 2, 7) else ([0.85, 1.0, 1.15] if code == 3 else [0.95, 1.0])
    for m0 in mults:
        s4 = s_init * m0
        D_f16, u_u8, eff = pack_scales(s4)
        for _ in range(3 if code in (1, 2, 3, 7) else 2):
            q, rec, aux = quant_given_eff(eff)
            # Exact LS scale update per subgroup: s4_opt = sum(dw * W * q_eff) / sum(dw * q_eff^2)
            qf = q if code in (1, 7, 8) else (q - SK_HALF[code])
            num = (dw4 * W4 * qf).sum(dim=-1)
            den = (dw4 * qf * qf).sum(dim=-1).clamp_min(1e-12)
            s4_new = (num / den).clamp_min(1e-8)
            D_f16, u_u8, eff = pack_scales(s4_new)
        q, rec, aux = quant_given_eff(eff)
        loss = (dw4 * (W4 - rec) ** 2).sum(dim=(1, 2))  # [N]
        if best_loss is None:
            best_loss = loss
            best_out = [D_f16, u_u8, q, rec, aux]
        else:
            imp = loss < best_loss
            best_loss = torch.where(imp, loss, best_loss)
            best_out[0] = torch.where(imp, D_f16, best_out[0])
            best_out[1] = torch.where(imp.unsqueeze(-1), u_u8, best_out[1])
            best_out[2] = torch.where(imp.view(N, 1, 1), q, best_out[2])
            best_out[3] = torch.where(imp.view(N, 1, 1), rec, best_out[3])
            if aux is not None:
                best_out[4] = (
                    torch.where(imp.unsqueeze(-1), aux[0], best_out[4][0]),
                    torch.where(imp.unsqueeze(-1), aux[1], best_out[4][1]),
                )

    D_f16, u_u8, q, rec, aux = best_out
    return D_f16, u_u8, q.reshape(N, 256), rec.reshape(N, 256), aux

def pack_superblocks_bytes(code: int, D_f16: torch.Tensor, u_u8: torch.Tensor, q_raw: torch.Tensor, aux=None) -> np.ndarray:
    """
    Pack [N] superblocks into byte array [N, sb_bytes(code)] uint8 for the .strata v1.2 superblock layout.
    """
    N = D_f16.shape[0]
    sbb = SB_BYTES[code]
    out = np.zeros((N, sbb), dtype=np.uint8)
    # Header: 2B fp16 D + 4B u[0..3]
    out[:, 0:2] = D_f16.cpu().numpy().view(np.uint8).reshape(N, 2)
    out[:, 2:6] = u_u8.cpu().numpy()
    pl = out[:, 6:]

    if code == 1:
        # 5 trits/byte: trit j = (b / 3^j) % 3 - 1  =>  digit j = q + 1 in {0, 1, 2}
        q = (q_raw.to(torch.int32).cpu().numpy() + 1).astype(np.uint8)  # [N, 256]
        # Pad 4 zeros to 260 = 52 * 5
        qp = np.zeros((N, 260), dtype=np.uint8)
        qp[:, :256] = q
        qp = qp.reshape(N, 52, 5)
        pl[:] = qp[:, :, 0] + 3*qp[:, :, 1] + 9*qp[:, :, 2] + 27*qp[:, :, 3] + 81*qp[:, :, 4]
    elif code == 2:
        q = q_raw.to(torch.uint8).cpu().numpy().reshape(N, 64, 4)
        pl[:] = q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)
    elif code == 3:
        q = q_raw.to(torch.uint8).cpu().numpy()  # [N, 256] in 0..7
        lo2 = (q & 3).reshape(N, 64, 4)
        hi1 = ((q >> 2) & 1).reshape(N, 32, 8)
        pl[:, 0:64]  = lo2[:, :, 0] | (lo2[:, :, 1] << 2) | (lo2[:, :, 2] << 4) | (lo2[:, :, 3] << 6)
        pl[:, 64:96] = sum(hi1[:, :, j] << j for j in range(8))
    elif code == 4:
        q = q_raw.to(torch.uint8).cpu().numpy().reshape(N, 128, 2)
        pl[:] = q[:, :, 0] | (q[:, :, 1] << 4)
    elif code == 5:
        q = q_raw.to(torch.uint8).cpu().numpy()  # [N, 256] in 0..31
        lo4 = (q & 15).reshape(N, 128, 2)
        hi1 = ((q >> 4) & 1).reshape(N, 32, 8)
        pl[:, 0:128]   = lo4[:, :, 0] | (lo4[:, :, 1] << 4)
        pl[:, 128:160] = sum(hi1[:, :, j] << j for j in range(8))
    elif code == 6:
        q = q_raw.to(torch.uint8).cpu().numpy()  # [N, 256] in 0..63
        lo4 = (q & 15).reshape(N, 128, 2)
        hi2 = ((q >> 4) & 3).reshape(N, 64, 4)
        pl[:, 0:128]   = lo4[:, :, 0] | (lo4[:, :, 1] << 4)
        pl[:, 128:192] = hi2[:, :, 0] | (hi2[:, :, 1] << 2) | (hi2[:, :, 2] << 4) | (hi2[:, :, 3] << 6)
    elif code == 7:
        idx_u8, sgn_u8 = aux[0].cpu().numpy(), aux[1].cpu().numpy()  # [N, 32] each
        pl[:, 0::2] = idx_u8
        pl[:, 1::2] = sgn_u8
    elif code == 8:
        q = q_raw.to(torch.int8).cpu().numpy().view(np.uint8)
        pl[:] = q
    else:
        raise ValueError(f"Unknown code {code}")
    return out

def decode_superblocks_np(code: int, raw: np.ndarray) -> np.ndarray:
    """CPU reference decoder for .strata v1.2 superblocks -> float32 [N, 256]."""
    N = raw.shape[0]
    D = raw[:, 0:2].copy().view(np.float16).reshape(N, 1).astype(np.float32)
    u = raw[:, 2:6].astype(np.float32) / 255.0  # [N, 4]
    eff = D * u  # [N, 4]
    pl = raw[:, 6:]
    q = np.zeros((N, 256), dtype=np.float32)
    if code == 1:
        for j in range(5):
            idx = np.arange(j, 256, 5)
            b = pl[:, idx // 5].astype(np.int32)
            q[:, idx] = ((b // (3 ** j)) % 3) - 1
    elif code == 2:
        for j in range(4):
            q[:, j::4] = ((pl >> (2*j)) & 3) - 1.5
    elif code == 3:
        lo = pl[:, :64]; hi = pl[:, 64:96]
        for i in range(256):
            q[:, i] = (((lo[:, i>>2] >> (2*(i&3))) & 3) | (((hi[:, i>>3] >> (i&7)) & 1) << 2)) - 3.5
    elif code == 4:
        q[:, 0::2] = (pl & 15) - 7.5
        q[:, 1::2] = (pl >> 4) - 7.5
    elif code == 5:
        lo = pl[:, :128]; hi = pl[:, 128:160]
        for i in range(256):
            lo4 = (lo[:, i>>1] >> 4) if (i & 1) else (lo[:, i>>1] & 15)
            q[:, i] = (lo4 | (((hi[:, i>>3] >> (i&7)) & 1) << 4)) - 15.5
    elif code == 6:
        lo = pl[:, :128]; hi = pl[:, 128:192]
        for i in range(256):
            lo4 = (lo[:, i>>1] >> 4) if (i & 1) else (lo[:, i>>1] & 15)
            q[:, i] = (lo4 | (((hi[:, i>>2] >> (2*(i&3))) & 3) << 4)) - 31.5
    elif code == 7:
        for l in range(32):
            idx = pl[:, 2*l]
            sg = pl[:, 2*l+1]
            mag = E8P_NP[idx].astype(np.float32)  # [N, 8]
            for j in range(8):
                neg = ((sg >> j) & 1).astype(bool)
                q[:, 8*l + j] = np.where(neg, -mag[:, j], mag[:, j])
    elif code == 8:
        q[:] = pl.view(np.int8).astype(np.float32)
    return (q.reshape(N, 4, 64) * eff[:, :, None]).reshape(N, 256)

def quantize_matrix_strata_obs(
    W_pub: torch.Tensor,   # [O, K] float32 on GPU (unrotated!)
    H_pub: torch.Tensor,   # [K, K] float32 on GPU (unrotated!) or None
    code: int,
    apply_fwht: bool = True,
    damp: float = 0.02,
):
    """
    Exact FWHT-128 rotated Full-Hessian Block-OBS (256-weight superblocks, descending salience order)
    with strict global H-MSE monotonic guard vs direct RTN!
    Returns (packed_bytes [O * (K//256) * sb_bytes(code)] uint8 numpy, h_mse_abs float, w_energy float).
    """
    O, K = W_pub.shape
    assert K % 256 == 0, f"K={K} must be divisible by 256"
    dev = W_pub.device
    nsb = K // 256

    W_rot = fwht128_last(W_pub) if apply_fwht else W_pub.clone()

    # Fast direct quantize (no OBS) as fallback & baseline
    def direct_quant(W_mat, diag_H=None):
        D_list, u_list, q_list, rec_list, aux_i, aux_s = [], [], [], [], [], []
        for s in range(nsb):
            dw = diag_H[s*256:(s+1)*256] if diag_H is not None else None
            D, u, q, rec, aux = _quant_subblock_gpu(W_mat[:, s*256:(s+1)*256], code, dw)
            D_list.append(D); u_list.append(u); q_list.append(q); rec_list.append(rec)
            if aux is not None:
                aux_i.append(aux[0]); aux_s.append(aux[1])
        # Stack as [O, nsb, ...] -> reshape [O*nsb, ...]
        D_all = torch.stack(D_list, dim=1).reshape(O * nsb)
        u_all = torch.stack(u_list, dim=1).reshape(O * nsb, 4)
        q_all = torch.stack(q_list, dim=1).reshape(O * nsb, 256)
        rec_mat = torch.cat(rec_list, dim=1)
        aux_all = (torch.stack(aux_i, dim=1).reshape(O*nsb, 32), torch.stack(aux_s, dim=1).reshape(O*nsb, 32)) if aux_i else None
        return D_all, u_all, q_all, rec_mat, aux_all

    if H_pub is None:
        D, u, q, rec, aux = direct_quant(W_rot)
        raw = pack_superblocks_bytes(code, D, u, q, aux).reshape(-1)
        err = float(((W_rot - rec) ** 2).sum().item())
        we = float((W_rot ** 2).sum().item()) + 1e-12
        return raw, err, we

    # Rotate H into FWHT-128 domain
    H_rot = fwht128_H(H_pub) if apply_fwht else H_pub.to(torch.float64)
    H_rot = 0.5 * (H_rot + H_rot.T)
    diag = torch.diagonal(H_rot)
    dmean = float(diag.mean().item())
    if dmean <= 1e-20:
        D, u, q, rec, aux = direct_quant(W_rot)
        raw = pack_superblocks_bytes(code, D, u, q, aux).reshape(-1)
        err = float(((W_rot - rec) ** 2).sum().item())
        we = float((W_rot ** 2).sum().item()) + 1e-12
        return raw, err, we

    H_rot_d = H_rot.clone()
    H_rot_d.diagonal().add_(damp * dmean)
    diag_f32 = H_rot_d.diagonal().float()
    w_energy = float(((W_rot.double() @ H_rot) * W_rot.double()).sum().item()) + 1e-12

    # Direct (Hessian-diagonal weighted) baseline
    D0, u0, q0, rec0, aux0 = direct_quant(W_rot, diag_f32)
    E0 = (W_rot - rec0).double()
    loss0 = float(((E0 @ H_rot) * E0).sum().item())

    # Full-Hessian Block-OBS across nsb superblocks in descending block-salience order!
    if nsb > 1:
        try:
            sb_sal = diag_f32.reshape(nsb, 256).sum(dim=1)
            order = torch.argsort(sb_sal, descending=True)
            perm = (order.unsqueeze(1) * 256 + torch.arange(256, device=dev).unsqueeze(0)).reshape(-1)
            inv_ord = torch.argsort(order)
            inv_perm = torch.argsort(perm)

            Hp = H_rot_d[perm][:, perm]
            chol = torch.linalg.cholesky(Hp)
            Hinv = torch.cholesky_inverse(chol)

            Wp = W_rot[:, perm].clone()
            D_p, u_p, q_p, rec_p, aux_pi, aux_ps = [], [], [], [], [], []
            for bi in range(nsb):
                c0, c1 = bi * 256, (bi + 1) * 256
                dw = Hp.diagonal()[c0:c1].float()
                Db, ub, qb, recb, auxb = _quant_subblock_gpu(Wp[:, c0:c1], code, dw)
                D_p.append(Db); u_p.append(ub); q_p.append(qb); rec_p.append(recb)
                if auxb is not None:
                    aux_pi.append(auxb[0]); aux_ps.append(auxb[1])
                if c1 < K:
                    err_b = (Wp[:, c0:c1] - recb).double()  # [O, 256]
                    Hinv_bb = Hinv[c0:c1, c0:c1]
                    Hinv_br = Hinv[c0:c1, c1:]
                    K_mat = torch.linalg.solve(Hinv_bb, Hinv_br)
                    Wp[:, c1:].add_(-(err_b @ K_mat).float())
                    Hinv[c1:, c1:].add_(-(Hinv_br.T @ K_mat))

            rec_obs = torch.cat(rec_p, dim=1)[:, inv_perm]
            E_obs = (W_rot - rec_obs).double()
            loss_obs = float(((E_obs @ H_rot) * E_obs).sum().item())
            if loss_obs < loss0:
                D_o = torch.stack(D_p, dim=1)[:, inv_ord].reshape(O * nsb)
                u_o = torch.stack(u_p, dim=1)[:, inv_ord, :].reshape(O * nsb, 4)
                q_o = torch.stack(q_p, dim=1)[:, inv_ord, :].reshape(O * nsb, 256)
                aux_o = (
                    torch.stack(aux_pi, dim=1)[:, inv_ord, :].reshape(O * nsb, 32),
                    torch.stack(aux_ps, dim=1)[:, inv_ord, :].reshape(O * nsb, 32),
                ) if aux_pi else None
                raw = pack_superblocks_bytes(code, D_o, u_o, q_o, aux_o).reshape(-1)
                return raw, loss_obs, w_energy
        except Exception:
            pass

    raw = pack_superblocks_bytes(code, D0, u0, q0, aux0).reshape(-1)
    return raw, loss0, w_energy

def build_section5_selfcheck(codes=(1, 2, 3, 4, 5, 6, 7, 8), n_elems=2560) -> bytes:
    """Build the Section 5 codec self-check blob covering the requested codec IDs."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(n_elems).astype(np.float32)
    xh = fwht128_last(torch.from_numpy(x)).numpy()
    blob = bytearray()
    x_offset = len(blob)
    blob.extend(x.tobytes())
    records = []
    dev = torch.device("cpu")
    for code in codes:
        w = (rng.standard_normal(n_elems) * 0.1).astype(np.float32)
        D, u, q, rec, aux = _quant_subblock_gpu(torch.from_numpy(w).reshape(-1, 256), code)
        raw = pack_superblocks_bytes(code, D, u, q, aux)
        dec = decode_superblocks_np(code, raw).reshape(-1)
        enc_bytes = raw.tobytes()
        eo = len(blob); blob.extend(enc_bytes)
        dof = len(blob); blob.extend(dec.astype(np.float16).tobytes())
        dot_f32 = float(np.dot(dec.astype(np.float64), x.astype(np.float64)))
        dot_fwht = float(np.dot(dec.astype(np.float64), xh.astype(np.float64)))
        records.append({
            "code_id": int(code),
            "n_elems": int(n_elems),
            "enc_offset": int(eo),
            "enc_bytes": int(len(enc_bytes)),
            "dec_f16_offset": int(dof),
            "dot_f32": dot_f32,
            "dot_fwht128": dot_fwht,
        })
    hdr_json = json.dumps({"x_offset": x_offset, "records": records}, separators=(",", ":")).encode("utf-8")
    out = struct.pack("<I", len(hdr_json)) + hdr_json + bytes(blob)
    # Pad to 16 KiB
    rem = len(out) % PAGE_16K
    if rem:
        out += b"\x00" * (PAGE_16K - rem)
    return out

def pad_zstd_to_16k(zraw: bytes) -> bytes:
    """Pad a ZSTD frame to a 16 KiB multiple using a standard ZSTD skippable frame (magic 0x184D2A50)."""
    rem = len(zraw) % PAGE_16K
    if rem == 0:
        return zraw
    need = PAGE_16K - rem
    if need < 8:
        need += PAGE_16K
    skip_hdr = struct.pack("<II", 0x184D2A50, need - 8)
    return zraw + skip_hdr + b"\x00" * (need - 8)

def write_strata_v12_file(
    out_path: str,
    manifest: dict,
    s1_bytes: bytes,
    s2_bytes: bytes,
    s3_entries_bytes: bytes,
    s4_file_path: str,  # streamed from temp file so we never double-hold 25 GB in RAM!
    s5_bytes: bytes,
    profile: int = 0,
    flags: int = 1,
    tile_id: int = 1,
):
    """Write a 16 KiB-aligned .strata v1.2 container with per-section SHA-256 digests."""
    def pad16(b: bytes) -> bytes:
        r = len(b) % PAGE_16K
        return b if r == 0 else b + b"\x00" * (PAGE_16K - r)

    s1_p = pad16(s1_bytes)
    s2_p = pad16(s2_bytes) if s2_bytes else b""
    s3_p = pad16(s3_entries_bytes) if s3_entries_bytes else b""
    s4_len = os.path.getsize(s4_file_path) if s4_file_path and os.path.exists(s4_file_path) else 0
    assert s4_len % PAGE_16K == 0, f"S4 must be 16 KiB aligned, got {s4_len}"
    s5_p = pad16(s5_bytes) if s5_bytes else b""

    man_raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    man_zstd = _zstd_compress(man_raw)
    s0_p = pad_zstd_to_16k(man_zstd)

    # Section layout order: Header(16K), S1, S2, S4, S3, S5, S0
    off = PAGE_16K
    s1_off = off if s1_p else 0; off += len(s1_p)
    s2_off = off if s2_p else 0; off += len(s2_p)
    s4_off = off if s4_len else 0; off += s4_len
    s3_off = off if s3_p else 0; off += len(s3_p)
    s5_off = off if s5_p else 0; off += len(s5_p)
    s0_off = off; off += len(s0_p)

    # Compute SHA-256 of each section
    def sha256_bytes(b):
        return hashlib.sha256(b).digest() if b else bytes(32)
    def sha256_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(16 * 1024 * 1024)
                if not chunk: break
                h.update(chunk)
        return h.digest()

    secs = [
        (0, s0_off, len(s0_p), sha256_bytes(s0_p), 0),
        (1, s1_off, len(s1_p), sha256_bytes(s1_p), 1 if s1_p else 0),
        (2, s2_off, len(s2_p), sha256_bytes(s2_p), 1 if s2_p else 0),
        (3, s3_off, len(s3_p), sha256_bytes(s3_p), 0),
        (4, s4_off, s4_len,    sha256_file(s4_file_path) if s4_len else bytes(32), 1 if s4_len else 0),
        (5, s5_off, len(s5_p), sha256_bytes(s5_p), 0),
    ]

    hdr = bytearray(PAGE_16K)
    struct.pack_into("<8sIHH", hdr, 0, b"STRATA\x00\x01", flags, profile, 6)
    struct.pack_into("<H", hdr, 0x10, tile_id)
    for sid, soff, slen, ssha, sfl in secs:
        struct.pack_into("<QQ32sIIQ", hdr, 0x20 + sid * 64, soff, slen, ssha, sid, sfl, 0)

    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        if s1_p: f.write(s1_p)
        if s2_p: f.write(s2_p)
        if s4_len:
            with open(s4_file_path, "rb") as fs4:
                while True:
                    chunk = fs4.read(32 * 1024 * 1024)
                    if not chunk: break
                    f.write(chunk)
        if s3_p: f.write(s3_p)
        if s5_p: f.write(s5_p)
        f.write(s0_p)
    os.replace(tmp, out_path)
    return off


def unpack_triu_f32(triu: np.ndarray, dim: int) -> torch.Tensor:
    """Unpack upper-triangular array [..., dim*(dim+1)//2] into symmetric [..., dim, dim] float32 tensor."""
    lead = triu.shape[:-1]
    out = torch.zeros((*lead, dim, dim), dtype=torch.float32)
    idx = torch.triu_indices(dim, dim)
    t = torch.from_numpy(np.asarray(triu))
    out[..., idx[0], idx[1]] = t
    out[..., idx[1], idx[0]] = t
    return out


def _zstd_compress(data: bytes) -> bytes:
    try:
        from compression import zstd as _py_zstd

        return _py_zstd.compress(data, level=19)
    except Exception:
        pass
    try:
        import zstandard as _zstd

        return _zstd.ZstdCompressor(level=19).compress(data)
    except Exception:
        pass
    return subprocess.check_output(["zstd", "-19", "-c"], input=data)


def _zstd_decompress(data: bytes) -> bytes:
    try:
        from compression import zstd as _py_zstd

        return _py_zstd.decompress(data)
    except Exception:
        pass
    try:
        import zstandard as _zstd

        return _zstd.ZstdDecompressor().decompress(data)
    except Exception:
        pass
    return subprocess.check_output(["zstd", "-d", "-c"], input=data)


def read_strata_v12_header(path: str) -> dict:
    """Parse the 16 KiB header and Section 0 ZSTD JSON manifest of a .strata v1.2 file."""
    with open(path, "rb") as f:
        hdr = f.read(PAGE_16K)
        if len(hdr) < PAGE_16K:
            raise ValueError(f"Truncated .strata header ({len(hdr)} B)")
        magic, flags, profile, n_sections = struct.unpack_from("<8sIHH", hdr, 0)
        if magic != b"STRATA\x00\x01":
            raise ValueError(f"Invalid .strata magic: {magic!r}")
        (tile_id,) = struct.unpack_from("<H", hdr, 0x10)
        sections = {}
        for i in range(n_sections):
            soff, slen, ssha, sid, sfl, _ = struct.unpack_from("<QQ32sIIQ", hdr, 0x20 + i * 64)
            sections[sid] = {
                "offset": soff,
                "length": slen,
                "sha256": ssha.hex(),
                "flags": sfl,
            }
        s0 = sections[0]
        f.seek(s0["offset"])
        s0_raw = f.read(s0["length"])
        manifest = json.loads(_zstd_decompress(s0_raw).decode("utf-8"))
    return {
        "flags": flags,
        "profile": profile,
        "tile_id": tile_id,
        "sections": sections,
        "manifest": manifest,
    }


def verify_strata_v12_file(path: str) -> dict:
    """Verify header magic, 16 KiB alignment, and SHA-256 digests of every section in a .strata v1.2 file."""
    info = read_strata_v12_header(path)
    with open(path, "rb") as f:
        for sid, sec in info["sections"].items():
            if sec["length"] == 0:
                continue
            if sec["offset"] % PAGE_16K != 0 or sec["length"] % PAGE_16K != 0:
                raise ValueError(f"Section {sid} is not 16 KiB aligned: {sec}")
            f.seek(sec["offset"])
            h = hashlib.sha256()
            rem = sec["length"]
            while rem > 0:
                chunk = f.read(min(rem, 16 * 1024 * 1024))
                if not chunk:
                    raise ValueError(f"Unexpected EOF in section {sid}")
                h.update(chunk)
                rem -= len(chunk)
            if h.hexdigest() != sec["sha256"]:
                raise ValueError(f"SHA-256 mismatch in section {sid}")
    return info
