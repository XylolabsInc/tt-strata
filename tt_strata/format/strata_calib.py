# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Hessian-aware codes and scales for the Blackhole Strata S2_K / S3_K tile codecs.

The wire format does not change. A weight matrix is rotated along K with FWHT-128, every weight gets a code
b in [0, 2^bits - 1], and every 64 weights along K share one bf16 scale s. The device reconstructs
(2b - (2^bits - 1)) * s, exactly as `tensix_format.dequantize_strata_codes` does. This module only picks better
codes and scales for that grid, given a Hessian H = E[x x^T] of the rotated inputs.

Steps for a batch of matrices that share a shape (one H per matrix, e.g. one per routed expert):

1. Group-salience-ordered GPTQ on the codec grid. Groups of 64 columns are visited in descending order of
   their Hessian diagonal mass, columns inside a group in descending diagonal order. Each group's scale is
   chosen when the group is reached, from the error-compensated weights, by a weighted search over
   bf16-representable candidates.
2. Exact full-Hessian Gauss-Seidel refit of every group scale, rounded to bf16 and kept only when the exact
   loss drops.
3. Full-Hessian coordinate polish of the codes on the codec's own grid (every level of the group's grid is
   tried for every weight; a move is kept only when the exact loss drops).
4. A second GPTQ pass with the refit scales held fixed, then refit and polish again.
5. Per row, the result with the lowest loss tr((W - Q) H (W - Q)^T) among plain RTN (the packer's fast path)
   and the passes above is returned, so the output never loses to RTN under the same H.

Every returned scale is bf16-exact, so the codes were chosen against the scale the device reads.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, GROUP_G, quantize_to_strata_codes

CODE_LEVELS = {CODEC_S2K: 3, CODEC_S3K: 7}
_TINY_SCALE = 1e-30


def bf16_exact(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest bf16 value and return it in the input dtype."""
    return x.to(torch.bfloat16).to(x.dtype)


def _levels(code: int) -> int:
    if code not in CODE_LEVELS:
        raise ValueError(f"calibrated packing supports S2_K and S3_K only, got codec {code}")
    return CODE_LEVELS[code]


def _codes(w: torch.Tensor, s: torch.Tensor, lv: int) -> torch.Tensor:
    return torch.round(w / (2.0 * s) + 0.5 * lv).clamp_(0.0, float(lv))


def _deq(b: torch.Tensor, s: torch.Tensor, lv: int) -> torch.Tensor:
    return (2.0 * b - float(lv)) * s


def expand_groups(s: torch.Tensor, group: int = GROUP_G) -> torch.Tensor:
    return s.repeat_interleave(group, dim=-1)


def dequant(b: torch.Tensor, s: torch.Tensor, code: int, group: int = GROUP_G) -> torch.Tensor:
    """Reconstruct [..., N, K] weights from codes [..., N, K] and group scales [..., N, K/group]."""
    return _deq(b.float(), expand_groups(s.float(), group), _levels(code))


def row_loss(e: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Per-row tr(e H e^T) for e [B, N, K], h [B, K, K]: FP32 products, FP64 row sums, one matrix at a time."""
    out = torch.empty(e.shape[:2], dtype=torch.float64, device=e.device)
    for i in range(e.shape[0]):
        out[i] = ((e[i].float() @ h[i].float()) * e[i].float()).sum(dim=-1, dtype=torch.float64)
    return out


def rtn_packer_codes(w: torch.Tensor, code: int, group: int = GROUP_G) -> Tuple[torch.Tensor, torch.Tensor]:
    """The packer's fast path on rotated weights: 4-iteration LS scale fit, codes from the FP32 scale,
    scale stored as bf16 (what `pack_scales_compact_bank` writes). Accepts [B, N, K] or [N, K]."""
    lead = w.shape[:-2]
    n, k = w.shape[-2:]
    q, s = quantize_to_strata_codes(w.reshape(-1, k).float(), code, group)
    return q.reshape(*lead, n, k), bf16_exact(s.float()).reshape(*lead, n, k // group)


def _search_scale(wg: torch.Tensor, dg: torch.Tensor, lv: int, mults: torch.Tensor) -> torch.Tensor:
    """Weighted MSE scale search per (batch, row) group. wg [B, N, G], dg [B, 1, G] -> s [B, N] (bf16-exact)."""
    amax = wg.abs().amax(dim=-1).clamp_min(1e-20)
    base = amax / float(lv)
    best_s = bf16_exact(base).clamp_min(_TINY_SCALE)
    best_e = None
    for m in mults.tolist():
        s = bf16_exact(base * m).clamp_min(_TINY_SCALE)
        r = wg - _deq(_codes(wg, s.unsqueeze(-1), lv), s.unsqueeze(-1), lv)
        e = (dg * r * r).sum(dim=-1)
        if best_e is None:
            best_s, best_e = s, e
        else:
            take = e < best_e
            best_s = torch.where(take, s, best_s)
            best_e = torch.where(take, e, best_e)
    # Two weighted least-squares steps from the best candidate.
    for _ in range(2):
        b = _codes(wg, best_s.unsqueeze(-1), lv)
        v = 2.0 * b - float(lv)
        num = (dg * wg * v).sum(dim=-1)
        den = (dg * v * v).sum(dim=-1)
        s = bf16_exact(torch.where(den > 0, num / den.clamp_min(1e-30), best_s).clamp_min(_TINY_SCALE))
        r = wg - _deq(_codes(wg, s.unsqueeze(-1), lv), s.unsqueeze(-1), lv)
        e = (dg * r * r).sum(dim=-1)
        take = e < best_e
        best_s = torch.where(take, s, best_s)
        best_e = torch.where(take, e, best_e)
    return best_s


def _prep_hessian(h: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Symmetrize and repair dead diagonals (no samples) so every matrix has a usable objective."""
    if inplace:
        for i in range(h.shape[0]):
            h[i] = 0.5 * (h[i] + h[i].T)
    else:
        h = 0.5 * (h + h.transpose(-1, -2))
    d = torch.diagonal(h, dim1=-2, dim2=-1)
    live = d > 0
    mean_d = torch.where(live, d, torch.zeros_like(d)).sum(-1) / live.sum(-1).clamp_min(1)
    mean_d = torch.where(mean_d > 0, mean_d, torch.ones_like(mean_d))
    dead = ~live
    if bool(dead.any()):
        keep = (~dead).to(h.dtype)
        h.mul_(keep.unsqueeze(-1)).mul_(keep.unsqueeze(-2))
        idx = torch.arange(h.shape[-1], device=h.device)
        h[:, idx, idx] = torch.where(dead, mean_d.unsqueeze(-1).expand_as(d), torch.diagonal(h, dim1=-2, dim2=-1))
    return h


def _inv_chol_upper(h_perm: torch.Tensor, damp: float, sub_batch: int = 8) -> torch.Tensor:
    """Upper Cholesky factor of (H + damp * mean(diag) I)^-1, FP32 result computed in FP64 sub-batches."""
    out = torch.empty_like(h_perm, dtype=torch.float32)
    for i in range(0, h_perm.shape[0], sub_batch):
        out[i : i + sub_batch] = _inv_chol_upper64(h_perm[i : i + sub_batch], damp).float()
    return out


def _inv_chol_upper64(h_perm: torch.Tensor, damp: float) -> torch.Tensor:
    """Upper Cholesky factor of (H + damp * mean(diag) I)^-1 in FP64, re-damping any matrix that fails."""
    b, k, _ = h_perm.shape
    h64 = h_perm.double()
    mean_d = torch.diagonal(h64, dim1=-2, dim2=-1).mean(-1)
    idx = torch.arange(k, device=h64.device)
    out = torch.empty_like(h64)
    todo = torch.arange(b, device=h64.device)
    for mult in (1.0, 3.0, 10.0, 30.0, 100.0, 1000.0):
        hd = h64[todo].clone()
        hd[:, idx, idx] += (damp * mult * mean_d[todo]).unsqueeze(-1)
        lo, info = torch.linalg.cholesky_ex(hd)
        ok = info == 0
        if bool(ok.any()):
            hinv = torch.cholesky_inverse(lo[ok])
            up, info2 = torch.linalg.cholesky_ex(hinv, upper=True)
            ok2 = info2 == 0
            sel = todo[ok][ok2]
            out[sel] = up[ok2]
            done = torch.zeros(b, dtype=torch.bool, device=h64.device)
            done[sel] = True
            todo = todo[~done[todo]]
        if todo.numel() == 0:
            return out
    # Diagonal fallback for anything still failing.
    dg = torch.diagonal(h64[todo], dim1=-2, dim2=-1).clamp_min(1e-30)
    out[todo] = torch.diag_embed(torch.rsqrt(dg + damp * 1000.0 * mean_d[todo].unsqueeze(-1)))
    return out


def _gptq_pass(
    w_p: torch.Tensor,
    u_p: torch.Tensor,
    dg_p: torch.Tensor,
    lv: int,
    group: int,
    mults: torch.Tensor,
    fixed_s_p: Optional[torch.Tensor],
    block: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One GPTQ pass over permuted columns (groups contiguous). Returns codes [B,N,K] and scales [B,N,G]."""
    b, n, k = w_p.shape
    w = w_p.clone()
    codes = torch.empty_like(w)
    scales = torch.empty((b, n, k // group), dtype=w.dtype, device=w.device)
    s_cur = None
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        cnt = i2 - i1
        w1 = w[:, :, i1:i2].clone()
        e1 = torch.zeros_like(w1)
        u1 = u_p[:, i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            if col % group == 0:
                g = col // group
                if fixed_s_p is None:
                    s_cur = _search_scale(w1[:, :, j : j + group], dg_p[:, None, col : col + group], lv, mults)
                else:
                    s_cur = fixed_s_p[:, :, g]
                scales[:, :, g] = s_cur
            wc = w1[:, :, j]
            bc = _codes(wc, s_cur, lv)
            err = (wc - _deq(bc, s_cur, lv)) / u1[:, j, j].unsqueeze(-1)
            w1[:, :, j:] -= err.unsqueeze(-1) * u1[:, j, j:].unsqueeze(1)
            e1[:, :, j] = err
            codes[:, :, col] = bc
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(e1, u_p[:, i1:i2, i2:])
    return codes, scales


def _refit_scales(
    w: torch.Tensor, h: torch.Tensor, codes: torch.Tensor, s: torch.Tensor, lv: int, group: int, sweeps: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-H Gauss-Seidel refit of every group scale (bf16-exact). Returns (s, E, HE)."""
    v = 2.0 * codes - float(lv)
    e = w - v * expand_groups(s, group)
    he = torch.bmm(e, h)
    k = w.shape[-1]
    for _ in range(sweeps):
        for g in range(k // group):
            c0, c1 = g * group, (g + 1) * group
            vg = v[:, :, c0:c1]
            a = (vg * torch.bmm(vg, h[:, c0:c1, c0:c1])).sum(-1)
            r = (vg * he[:, :, c0:c1]).sum(-1)
            s_old = s[:, :, g]
            s_new = bf16_exact((s_old + r / a.clamp_min(1e-30)).clamp_min(_TINY_SCALE))
            ds = s_new - s_old
            dl = ds * (ds * a - 2.0 * r)
            ok = (a > 0) & torch.isfinite(dl) & (dl < 0)
            ds = torch.where(ok, ds, torch.zeros_like(ds))
            s[:, :, g] = torch.where(ok, s_new, s_old)
            dw = ds.unsqueeze(-1) * vg
            e[:, :, c0:c1] -= dw
            he -= torch.bmm(dw, h[:, c0:c1, :])
    return s, e, he


def _cd_polish(
    h: torch.Tensor,
    codes: torch.Tensor,
    s: torch.Tensor,
    e: torch.Tensor,
    he: torch.Tensor,
    lv: int,
    group: int,
    sweeps: int,
    block: int,
) -> int:
    """Full-H coordinate polish of the codes on the codec grid, in place. Returns the number of moves."""
    b, n, k = codes.shape
    hdiag = torch.diagonal(h, dim1=-2, dim2=-1)
    lev = torch.arange(lv + 1, dtype=codes.dtype, device=codes.device)
    moves = 0
    for _ in range(sweeps):
        sweep_moves = 0
        for i1 in range(0, k, block):
            i2 = min(i1 + block, k)
            cnt = i2 - i1
            hb = h[:, i1:i2, i1:i2]
            heb = he[:, :, i1:i2].clone()
            de = torch.zeros((b, n, cnt), dtype=e.dtype, device=e.device)
            for j in range(cnt):
                col = i1 + j
                sc = s[:, :, col // group]
                bc = codes[:, :, col]
                dv = 2.0 * (lev.view(1, 1, -1) - bc.unsqueeze(-1)) * sc.unsqueeze(-1)
                dl = dv * (dv * hdiag[:, col].view(b, 1, 1) - 2.0 * heb[:, :, j].unsqueeze(-1))
                best_dl, best = dl.min(dim=-1)
                take = best_dl < 0
                nb = torch.where(take, best.to(codes.dtype), bc)
                dwh = 2.0 * (nb - bc) * sc
                codes[:, :, col] = nb
                e[:, :, col] -= dwh
                de[:, :, j] = -dwh
                heb -= dwh.unsqueeze(-1) * hb[:, j, :].unsqueeze(1)
            nmov = int((de != 0).sum().item())
            if nmov:
                sweep_moves += nmov
                if i1 > 0:
                    he[:, :, :i1] += torch.bmm(de, h[:, i1:i2, :i1])
                if i2 < k:
                    he[:, :, i2:] += torch.bmm(de, h[:, i1:i2, i2:])
                he[:, :, i1:i2] = heb
        moves += sweep_moves
        if sweep_moves == 0:
            break
    return moves


def calibrate_strata_codes(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    code: int,
    *,
    group: int = GROUP_G,
    damp: float = 0.01,
    passes: int = 2,
    refit_sweeps: int = 2,
    cd_sweeps: int = 2,
    block: int = 128,
    mults: Optional[torch.Tensor] = None,
    inplace_hessian: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Calibrated S2_K / S3_K codes for a batch of rotated matrices.

    Args:
      w_rot: [B, N, K] FWHT-128-rotated weights (rotation along K), or [N, K].
      h_rot: [B, K, K] Hessians of the rotated inputs (E[x_rot x_rot^T]), or [K, K].
      code: CODEC_S2K or CODEC_S3K.
      inplace_hessian: symmetrize and repair h_rot in place (saves one [B, K, K] copy; h_rot is modified).

    Returns (codes int8 [B, N, K] in [0, levels], scales float32 [B, N, K/group] bf16-exact, info), where info
    holds per-row FP64 losses `rtn` (the packer's fast path) and `final`, both under h_rot.
    """
    squeeze = w_rot.dim() == 2
    if squeeze:
        w_rot = w_rot.unsqueeze(0)
        h_rot = h_rot.unsqueeze(0)
    lv = _levels(code)
    b, n, k = w_rot.shape
    assert h_rot.shape == (b, k, k), (w_rot.shape, h_rot.shape)
    assert k % group == 0 and block % group == 0 and k % block == 0, (k, group, block)
    dev = w_rot.device
    w = w_rot.float().contiguous()
    h = _prep_hessian(h_rot if (inplace_hessian and h_rot.dtype == torch.float32) else h_rot.float(), inplace=inplace_hessian)
    if mults is None:
        mults = torch.linspace(0.45, 1.25, 11)

    # Baseline: the packer's fast path, scored under the same Hessian.
    q0, s0 = rtn_packer_codes(w, code, group)
    q0 = q0.float()
    best_codes, best_s = q0.clone(), s0.clone()
    best_loss = row_loss(w - _deq(q0, expand_groups(s0, group), lv), h)
    loss_rtn = best_loss.clone()

    def _keep(c: torch.Tensor, sc: torch.Tensor, loss: torch.Tensor) -> None:
        nonlocal best_codes, best_s, best_loss
        take = loss < best_loss
        best_codes = torch.where(take.unsqueeze(-1), c, best_codes)
        best_s = torch.where(take.unsqueeze(-1), sc, best_s)
        best_loss = torch.where(take, loss, best_loss)

    # Salience order: groups by diagonal mass, columns inside each group by diagonal.
    hd = torch.diagonal(h, dim1=-2, dim2=-1)
    gsal = hd.reshape(b, k // group, group).sum(-1)
    gperm = torch.argsort(gsal, dim=-1, descending=True)
    inner = torch.argsort(hd.reshape(b, k // group, group), dim=-1, descending=True)
    inner_sorted = torch.gather(inner, 1, gperm.unsqueeze(-1).expand(-1, -1, group))
    perm = (gperm.unsqueeze(-1) * group + inner_sorted).reshape(b, k)
    inv_perm = torch.argsort(perm, dim=-1)
    inv_g = torch.argsort(gperm, dim=-1)

    def _cols(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return torch.gather(x, 2, p.unsqueeze(1).expand(-1, x.shape[1], -1))

    u_p = torch.empty_like(h)
    for i in range(b):
        hp_i = h[i][perm[i]][:, perm[i]]
        u_p[i] = _inv_chol_upper64(hp_i.unsqueeze(0), damp)[0].float()
        del hp_i
    dg_p = torch.gather(hd, 1, perm)
    w_p = _cols(w, perm)

    import time as _time

    tm = {"gptq": 0.0, "refit": 0.0, "polish": 0.0}

    def _tick() -> float:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return _time.perf_counter()

    fixed_s_p = None
    for _p in range(max(1, passes)):
        t0 = _tick()
        c_p, s_p = _gptq_pass(w_p, u_p, dg_p, lv, group, mults, fixed_s_p, block)
        codes = _cols(c_p, inv_perm)
        s = torch.gather(s_p, 2, inv_g.unsqueeze(1).expand(-1, n, -1)).contiguous()
        t1 = _tick()
        s, e, he = _refit_scales(w, h, codes, s, lv, group, refit_sweeps)
        _keep(codes, s, (e * he).sum(-1, dtype=torch.float64))
        t2 = _tick()
        tm["gptq"] += t1 - t0
        tm["refit"] += t2 - t1
        if cd_sweeps > 0:
            _cd_polish(h, codes, s, e, he, lv, group, cd_sweeps, block)
            t3 = _tick()
            s, e, he = _refit_scales(w, h, codes, s, lv, group, refit_sweeps)
            _keep(codes, s, row_loss(e, h))
            tm["polish"] += t3 - t2
            tm["refit"] += _tick() - t3
        fixed_s_p = torch.gather(best_s, 2, gperm.unsqueeze(1).expand(-1, n, -1)).contiguous()

    out_q = best_codes.round().to(torch.int8)
    info = {"rtn": loss_rtn, "final": best_loss, "seconds": tm}
    if squeeze:
        return out_q[0], best_s[0], {kk: (vv[0] if torch.is_tensor(vv) else vv) for kk, vv in info.items()}
    return out_q, best_s, info


# ---------------------------------------------------------------------------------------------------------
# Calibrated code stores: one file per MoE sublayer, written by an offline calibration run and read by the
# packers in place of the RTN fast path. Layout of `codes_s{sub:02d}.pt` (torch.save):
#   {"format": "strata-calib-codes/1", "mixer_sub": int,
#    "w1": {"shape": (N, K), CODEC_S2K: {"q": u8 [E, N*K/4], "s": bf16 [E, N, K/64]}, CODEC_S3K: {"q": u8 [E, N*K/2], ...}},
#    "w2": {...}}
# Codes are those of the FWHT-128-rotated matrix in natural (N, K) order; S2_K packs 4 codes per byte, S3_K 2.
# A codec entry may hold a subset of experts: then it also has "experts" (int64 ids, row i of q/s is expert
# experts[i]), and asking for an expert outside the subset is an error.

CALIB_STORE_FORMAT = "strata-calib-codes/1"


def pack_codes(q: torch.Tensor, code: int) -> torch.Tensor:
    """Pack codes (any shape, values in the codec range) into bytes: 4 per byte for S2_K, 2 for S3_K."""
    q = q.to(torch.uint8).reshape(-1)
    if code == CODEC_S2K:
        q = q.reshape(-1, 4)
        return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).contiguous()
    _levels(code)
    q = q.reshape(-1, 2)
    return (q[:, 0] | (q[:, 1] << 4)).contiguous()


def unpack_codes(p: torch.Tensor, code: int, shape) -> torch.Tensor:
    """Inverse of pack_codes, returning uint8 codes of `shape`."""
    if code == CODEC_S2K:
        out = torch.stack([(p >> s) & 3 for s in (0, 2, 4, 6)], dim=-1)
    else:
        _levels(code)
        out = torch.stack([p & 15, p >> 4], dim=-1)
    return out.reshape(shape)


def load_calib_store(directory, mixer_sub: int, *, repo=None, n_slices=None, mmap: bool = False):
    """Load the calibrated code store of one MoE sublayer, or None when the directory has none for it.

    A store may name its upstream weights in "source" ("repo@revision"); with `repo`, another repo is an error.
    With `n_slices`, so is a store that records another slice count: its down codes were fitted per slice."""
    from pathlib import Path

    p = Path(directory) / f"codes_s{mixer_sub:02d}.pt"
    if not p.is_file():
        return None
    st = torch.load(str(p), map_location="cpu", weights_only=False, mmap=mmap)
    if st.get("format") != CALIB_STORE_FORMAT or int(st.get("mixer_sub", -1)) != mixer_sub:
        raise ValueError(f"{p}: not a {CALIB_STORE_FORMAT} store for sublayer {mixer_sub}")
    if repo and st.get("source") and st["source"].split("@")[0] != repo:
        raise ValueError(f"{p}: calibrated from {st['source']}, not {repo}")
    have = st.get("calib", {}).get("n_slices")
    if n_slices is not None and have is not None and int(have) != n_slices:
        raise ValueError(f"{p}: calibrated with --n-slices {have}, not {n_slices}")
    return st


def calib_expert_codes(store, proj: str, code: int, e: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(codes int8 [N, K], scales float32 [N, K/64]) of expert e, projection proj ('w1' or 'w2')."""
    n, k = store[proj]["shape"]
    st = store[proj][code]
    row = e
    if "experts" in st:
        hit = (st["experts"] == e).nonzero()
        if hit.numel() == 0:
            raise KeyError(f"calibrated store has no {proj} codec {code} codes for expert {e}")
        row = int(hit[0, 0])
    q = unpack_codes(st["q"][row], code, (n, k)).to(torch.int8)
    return q, st["s"][row].float()
