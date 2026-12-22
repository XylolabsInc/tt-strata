# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build the calibrated code store of one MoE sublayer (the file `pack_nemochonk_flash.py --calib-codes` reads).

Inputs are the expert weights and the Hessians of their (unrotated) inputs, e.g. H = sum_t w_t^2 x_t x_t^T over the
calibration tokens routed to each expert. The function rotates both with FWHT-128, runs `calibrate_strata_codes`
and returns the store dict. A model-specific driver supplies the Hessians (for NemoChonk-Nano see
`scripts/sota-quant/strata-calib/strata_calib_nano.py` in the Xylolabs robotics repo).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch

from tt_strata.format.strata_calib import CALIB_STORE_FORMAT, calibrate_strata_codes, pack_codes
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, GROUP_G, fwht128


def rotate_hessian(h: torch.Tensor) -> torch.Tensor:
    """Hb H Hb for symmetric H [..., K, K] (Hb = block-diagonal normalized FWHT-128, symmetric and orthogonal)."""
    return fwht128(fwht128(h.float()).transpose(-1, -2)).transpose(-1, -2).contiguous()


def _calibrate(w: torch.Tensor, h: torch.Tensor, code: int, k_slice: Optional[int], **kw):
    """Calibrate rotated w [B, N, K] with rotated h [B, K, K]; with k_slice, per K-slice on the block diagonal."""
    b, n, k = w.shape
    ks = k if not k_slice else k_slice
    nsl = k // ks
    if nsl == 1:
        q, s, _ = calibrate_strata_codes(w, h, code, **kw)
        return q, s
    ws = w.reshape(b, n, nsl, ks).permute(0, 2, 1, 3).reshape(b * nsl, n, ks).contiguous()
    hs = torch.stack([h[:, t * ks : (t + 1) * ks, t * ks : (t + 1) * ks] for t in range(nsl)], dim=1).reshape(b * nsl, ks, ks)
    q, s, _ = calibrate_strata_codes(ws, hs.contiguous(), code, **kw)
    q = q.reshape(b, nsl, n, ks).permute(0, 2, 1, 3).reshape(b, n, k)
    s = s.reshape(b, nsl, n, ks // GROUP_G).permute(0, 2, 1, 3).reshape(b, n, k // GROUP_G)
    return q, s


def build_calib_store(
    mixer_sub: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    h1: torch.Tensor,
    h2: torch.Tensor,
    s3_experts: Optional[Dict[str, Iterable[int]]] = None,
    *,
    chunk: int = 32,
    w2_slice: Optional[int] = 1024,
    source: Optional[str] = None,
    **calib_kw,
) -> dict:
    """Store for one sublayer: S2_K codes for every expert, S3_K for `s3_experts[proj]`.

    w1 [E, I, H] (gate/up, input H), w2 [E, H, I] (down, input I), h1 [E, H, H], h2 [E, I, I], all unrotated.
    """
    E = w1.shape[0]
    s3_experts = s3_experts or {"w1": [], "w2": []}
    store: dict = {"format": CALIB_STORE_FORMAT, "mixer_sub": int(mixer_sub)}
    if source:
        store["source"] = source  # "repo@revision"; the packers refuse a store from another repo
    for proj, w, h, ksl in (("w1", w1, h1, None), ("w2", w2, h2, w2_slice)):
        n, k = w.shape[1:]
        if ksl and (k % ksl or k <= ksl):
            ksl = None
        ent = {"shape": (n, k)}
        for code, experts in ((CODEC_S2K, list(range(E))), (CODEC_S3K, sorted(int(e) for e in s3_experts.get(proj, [])))):
            qs, ss = [], []
            for i in range(0, len(experts), chunk):
                idx = experts[i : i + chunk]
                wr = fwht128(w[idx].float())
                hr = rotate_hessian(h[idx])
                q, s = _calibrate(wr, hr, code, ksl, **calib_kw)
                qs.append(pack_codes(q, code).reshape(len(idx), -1).cpu())
                ss.append(s.to(torch.bfloat16).cpu())
            per = 4 if code == CODEC_S2K else 2
            q_all = torch.cat(qs) if qs else torch.empty((0, n * k // per), dtype=torch.uint8)
            s_all = torch.cat(ss) if ss else torch.empty((0, n, k // GROUP_G), dtype=torch.bfloat16)
            rec = {"q": q_all, "s": s_all}
            if code == CODEC_S3K:
                rec["experts"] = torch.tensor(experts, dtype=torch.int64)
            ent[code] = rec
        store[proj] = ent
    return store
