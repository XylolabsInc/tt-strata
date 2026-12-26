# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Standalone NumPy model of the Blackhole Strata MoE decode kernels (`S2_K` / `S3_K`) vs reference.

Decodes the ACTUAL packed DRAM bank bytes (`gu`, `gu_meta`, `dn`, `dn_meta`) produced by
`build_tp4i_rank_buffers` and `build_ep_slice_rank_buffers` — exercising every Blackhole
bitplane/scale path (`N_FULL16`, `REM16=8`, `N_FULL32`, `HAS_HALF16`, Fix-A compact scales for
both `R_ACT <= 16` and `16 < R_ACT <= 32`, multi-pass `NP=2`, bank rotation `rank_of(b, e)`,
`clamped_relu2`, `swiglu`, and 4-chip `reduce_sum_mesh`) without requiring TT-NN or hardware.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tt_strata.bench.bench_tp4i_1layer import (
    CaseSpec,
    cpu_reference_moe_layer,
    generate_routing_draws,
)
from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    FWHT_BLOCK,
    GROUP_G,
    TILE,
    dequantize_strata_codes,
    fwht128,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
    quantize_to_strata_codes,
)
from tt_strata.kernels.strata_moe_tp4i import (
    CODEC_SKIP,
    U32_TILE,
    build_ep_slice_rank_buffers,
    build_tp4i_rank_buffers,
    dn_bank_cols,
)


def _bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Round float32 NumPy array to IEEE bfloat16 (round-to-nearest-even) returned as float32."""
    u = x.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _u16_bf16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sylvester_h128_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < FWHT_BLOCK:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(FWHT_BLOCK))).astype(np.float32)


_H128_NP = _sylvester_h128_np()


def fwht128_np(x: np.ndarray) -> np.ndarray:
    lead = x.shape[:-1]
    k = x.shape[-1]
    assert k % FWHT_BLOCK == 0
    return (x.reshape(*lead, k // FWHT_BLOCK, FWHT_BLOCK) @ _H128_NP).reshape(*lead, k)


def _from_faces_np(faces: np.ndarray) -> np.ndarray:
    """Inverse of `tensix_format._to_faces`: `[KT, bnc, 1024]` -> `[KT * 32, bnc * 32]`."""
    kt, bnc, _ = faces.shape
    return (
        faces.reshape(kt, bnc, 2, 2, 16, 16)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(kt * 32, bnc * 32)
    )


def unpack_compact_scales_np(raw_bank: np.ndarray, soff: int, bnc: int, g_cnt: int) -> np.ndarray:
    """NumPy model of `smdn::unpack_compact_scales` / inverse of `pack_scales_compact_bank`.

    Returns float32 scales of shape `[bnc * 32, g_cnt]`.
    """
    np_cnt = (g_cnt + 31) // 32
    cur = soff
    pass_chunks = []
    for p in range(np_cnt):
        r_act = min(32, g_cnt - 32 * p)
        nbytes = bnc * r_act * 64
        u16 = np.frombuffer(raw_bank[cur : cur + nbytes].tobytes(), dtype=np.uint16)
        cur += nbytes
        if r_act <= 16:
            u16 = u16.reshape(bnc, 2, r_act, 16)
            f0, f1 = u16[:, 0], u16[:, 1]
            sub = np.concatenate([f0, f1], axis=2)  # [bnc, r_act, 32]
        else:
            rem = r_act - 16
            tile_u16 = u16.reshape(bnc, r_act * 32)
            f0 = tile_u16[:, :256].reshape(bnc, 16, 16)
            f1 = tile_u16[:, 256:512].reshape(bnc, 16, 16)
            f2 = tile_u16[:, 512 : 512 + rem * 16].reshape(bnc, rem, 16)
            f3 = tile_u16[:, 512 + rem * 16 :].reshape(bnc, rem, 16)
            top = np.concatenate([f0, f1], axis=2)
            bot = np.concatenate([f2, f3], axis=2)
            sub = np.concatenate([top, bot], axis=1)  # [bnc, r_act, 32]
        # sub: [bnc, r_act, 32] -> [r_act, bnc * 32]
        pass_chunks.append(_u16_bf16_to_f32_np(sub).transpose(1, 0, 2).reshape(r_act, bnc * 32))
    s_gn = np.concatenate(pass_chunks, axis=0)  # [g_cnt, bnc * 32]
    return s_gn.T.copy()  # [bnc * 32, g_cnt]


def unpack_strata_bank_codes_np(
    raw_bank: np.ndarray,
    woff: int,
    hoff: int,
    k_tiles: int,
    bnc: int,
    codec: int,
) -> np.ndarray:
    """Bit-accurate NumPy model of `strata_moe_gu.cpp` / `strata_moe_dn.cpp` S2_K & S3_K bitplane reader.

    Returns integer codes `[k_tiles * 32, bnc * 32]` in `{0..3}` (S2_K) or `{0..7}` (S3_K).
    """
    n_full16 = k_tiles // 16
    rem16 = k_tiles % 16
    n_full32 = k_tiles // 32
    has_half16 = (n_full16 & 1) != 0
    c_per_lo = (16 // rem16) if rem16 > 0 else 1
    c_per_hi = (32 // rem16) if rem16 > 0 else 1

    def _read_u32_tile(byte_off: int) -> np.ndarray:
        return np.frombuffer(raw_bank[byte_off : byte_off + U32_TILE].tobytes(), dtype=np.uint32)

    faces = np.zeros((k_tiles, bnc, 1024), dtype=np.int32)

    # Low 2-bit planes (N_FULL16 full tiles + optional REM16 shared tail tiles)
    lo_tail_base = woff + n_full16 * bnc * U32_TILE
    for c in range(bnc):
        for q in range(n_full16):
            w = _read_u32_tile(woff + (q * bnc + c) * U32_TILE)
            for j in range(16):
                faces[q * 16 + j, c] = (w >> np.uint32(2 * j)) & np.uint32(3)
        if rem16 > 0:
            w = _read_u32_tile(lo_tail_base + (c // c_per_lo) * U32_TILE)
            k0 = (c % c_per_lo) * rem16
            for j in range(rem16):
                faces[n_full16 * 16 + j, c] = (w >> np.uint32(2 * (k0 + j))) & np.uint32(3)

    if codec == CODEC_S3K:
        h_half_base = hoff + n_full32 * bnc * U32_TILE
        h_tail_base = h_half_base + (((bnc + 1) // 2) if has_half16 else 0) * U32_TILE
        for c in range(bnc):
            for h in range(n_full32):
                hw = _read_u32_tile(hoff + (h * bnc + c) * U32_TILE)
                for j in range(32):
                    faces[h * 32 + j, c] |= (
                        ((hw >> np.uint32(j)) & np.uint32(1)) << np.uint32(2)
                    ).astype(np.int32)
            if has_half16:
                hw = _read_u32_tile(h_half_base + (c >> 1) * U32_TILE)
                h0 = (c & 1) * 16
                q_odd = 2 * n_full32
                for j in range(16):
                    faces[q_odd * 16 + j, c] |= (
                        ((hw >> np.uint32(h0 + j)) & np.uint32(1)) << np.uint32(2)
                    ).astype(np.int32)
            if rem16 > 0:
                hw = _read_u32_tile(h_tail_base + (c // c_per_hi) * U32_TILE)
                h0 = (c % c_per_hi) * rem16
                for j in range(rem16):
                    faces[n_full16 * 16 + j, c] |= (
                        ((hw >> np.uint32(h0 + j)) & np.uint32(1)) << np.uint32(2)
                    ).astype(np.int32)

    return _from_faces_np(faces)


def _dequant_bank_np(q_kn: np.ndarray, scales_ng: np.ndarray, codec: int, group_size: int = GROUP_G) -> np.ndarray:
    """Reconstruct dequantized `[K, N]` float32 bank weight matrix."""
    s_kn = np.repeat(scales_ng, group_size, axis=1).T  # [K, N]
    if codec == CODEC_S2K:
        return (2.0 * q_kn.astype(np.float32) - 3.0) * s_kn
    if codec == CODEC_S3K:
        return (2.0 * q_kn.astype(np.float32) - 7.0) * s_kn
    raise ValueError(f"Unsupported codec={codec}")


def run_packed_moe_4chip_np(
    x_f32: np.ndarray,
    packed_slices: list[dict],
    ids: np.ndarray,
    weights: np.ndarray,
    *,
    k: int,
    swiglu_limit: float | None = None,
    bf16_io: bool = False,
) -> np.ndarray:
    """Simulate 4-chip Blackhole Strata `gate_up -> fwht128 -> down -> reduce_sum_mesh` from raw DRAM bytes."""
    m0 = packed_slices[0]["meta"]
    H = int(m0["H"])
    E = int(m0["E"])
    chips = int(m0["chips"])
    banks = int(m0["banks"])
    act_mode = str(m0["act_mode"])
    group_size = int(m0.get("group_size", GROUP_G))
    gt = group_size // TILE
    kt = H // TILE
    bank_cols = dn_bank_cols(H, banks)

    x_in = _bf16_round_np(x_f32.reshape(1, H)) if bf16_io else x_f32.astype(np.float32).reshape(1, H)
    x_rot = fwht128_np(x_in)
    if bf16_io:
        x_rot = _bf16_round_np(x_rot)

    chip_partials = np.zeros((chips, H), dtype=np.float32)
    for sl in packed_slices:
        m = sl["meta"]
        I_sub = int(m["I"])
        it = I_sub // TILE
        pairs = (it // 2) if act_mode == "clamped_relu2" else it
        q_p, r_p = divmod(pairs, banks)
        gu_r, gu_w = int(m["gu_r"]), int(m["gu_wrow"])
        dn_r, dn_w = int(m["dn_r"]), int(m["dn_wrow"])

        gu_lin = sl["gu"].reshape(chips, gu_r, banks, gu_w).transpose(0, 2, 1, 3).reshape(chips, banks, gu_r * gu_w)
        dn_lin = sl["dn"].reshape(chips, dn_r, banks, dn_w).transpose(0, 2, 1, 3).reshape(chips, banks, dn_r * dn_w)
        gum_u32 = sl["gu_meta"].view(np.uint32).reshape(chips, E, banks, 16)
        dnm_u32 = sl["dn_meta"].view(np.uint32).reshape(chips, E, banks, 16)

        for chip in range(chips):
            y_slice = np.zeros(H, dtype=np.float32)
            for s_idx in range(k):
                e = int(ids[s_idx])
                if e == 0xFFFF:
                    continue
                ws = float(
                    _bf16_round_np(np.array([weights[s_idx]], dtype=np.float32))[0]
                    if bf16_io
                    else weights[s_idx]
                )
                if int(gum_u32[chip, e, 0, 0]) == CODEC_SKIP:
                    continue

                # 1) gate_up across all 8 DRAM banks (respecting bank rotation rank_of(b, e))
                gu_inter_out = np.zeros(2 * pairs * TILE, dtype=np.float32)
                for b in range(banks):
                    cd = int(gum_u32[chip, e, b, 0])
                    woff = int(gum_u32[chip, e, b, 1])
                    soff = int(gum_u32[chip, e, b, 2])
                    hoff = int(gum_u32[chip, e, b, 3])
                    rk = (b + banks - (e % banks)) % banks
                    bp = q_p + (1 if rk < r_p else 0)
                    bp0 = rk * q_p + min(rk, r_p)
                    bnc = 2 * bp
                    q_kn = unpack_strata_bank_codes_np(gu_lin[chip, b], woff, hoff, kt, bnc, cd)
                    sc_ng = unpack_compact_scales_np(gu_lin[chip, b], soff, bnc, kt // gt)
                    w_kn = _dequant_bank_np(q_kn, sc_ng, cd, group_size=group_size)
                    c0 = 2 * bp0 * TILE
                    gu_inter_out[c0 : c0 + bnc * TILE] = (x_rot @ w_kn).reshape(-1)

                # 2) Activation + router weight
                if act_mode == "clamped_relu2":
                    if swiglu_limit is not None and swiglu_limit > 0.0:
                        lim = float(swiglu_limit)
                        c_val = lim * np.tanh(gu_inter_out / lim)
                    else:
                        c_val = gu_inter_out
                    h = np.maximum(c_val, 0.0) ** 2 * ws
                else:
                    # Un-interleave pairs of [gate_tile(32), up_tile(32)]
                    gu_pairs = gu_inter_out.reshape(pairs, 2, TILE)
                    g = gu_pairs[:, 0, :].reshape(I_sub)
                    u = gu_pairs[:, 1, :].reshape(I_sub)
                    if swiglu_limit is not None and swiglu_limit > 0.0:
                        lim = float(swiglu_limit)
                        g = np.minimum(g, lim)
                        u = np.clip(u, -lim, lim)
                    h = (g / (1.0 + np.exp(-g))) * u * ws
                if bf16_io:
                    h = _bf16_round_np(h)

                # 3) FWHT-128 on h
                h_rot = fwht128_np(h.reshape(1, I_sub))
                if bf16_io:
                    h_rot = _bf16_round_np(h_rot)

                # 4) down across all 8 DRAM banks
                for b, (gc0, bnc) in enumerate(bank_cols):
                    cd = int(dnm_u32[chip, e, b, 0])
                    woff = int(dnm_u32[chip, e, b, 1])
                    soff = int(dnm_u32[chip, e, b, 2])
                    hoff = int(dnm_u32[chip, e, b, 3])
                    q_kn = unpack_strata_bank_codes_np(dn_lin[chip, b], woff, hoff, it, bnc, cd)
                    sc_ng = unpack_compact_scales_np(dn_lin[chip, b], soff, bnc, it // gt)
                    w_kn = _dequant_bank_np(q_kn, sc_ng, cd, group_size=group_size)
                    col0 = gc0 * TILE
                    y_slice[col0 : col0 + bnc * TILE] += (h_rot @ w_kn).reshape(-1)

            if bf16_io:
                y_slice = _bf16_round_np(y_slice)
                chip_partials[chip] = _bf16_round_np(chip_partials[chip] + y_slice)
            else:
                chip_partials[chip] += y_slice

    # 5) 4-chip reduce_sum_mesh (FP32 accumulate inside bh_fast_aux.reduce4, output BF16)
    y_sum = chip_partials.sum(axis=0)
    return _bf16_round_np(y_sum) if bf16_io else y_sum


def _make_experts(E: int, H: int, I_full: int, codecs: list[int], act_mode: str, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    gu_rows = I_full if act_mode == "clamped_relu2" else (2 * I_full)
    experts_gu, experts_dn = [], []
    for e in range(E):
        cd = codecs[e]
        w1 = fwht128(torch.randn((gu_rows, H), generator=g) * (H ** -0.5))
        w2 = fwht128(torch.randn((H, I_full), generator=g) * (I_full ** -0.5))
        q1, s1 = quantize_to_strata_codes(w1, cd, group_size=GROUP_G)
        q2, s2 = quantize_to_strata_codes(w2, cd, group_size=GROUP_G)
        experts_gu.append({"codec": cd, "q": q1, "scales": s1.to(torch.bfloat16).float()})
        experts_dn.append({"codec": cd, "q": q2, "scales": s2.to(torch.bfloat16).float()})
    return experts_gu, experts_dn


@pytest.mark.parametrize(
    "k_tiles,bnc,codec",
    [
        (48, 8, CODEC_S2K),   # Flash gu: HAS_HALF16=True, R_ACT=24 > 16
        (48, 6, CODEC_S3K),   # Flash gu S3_K
        (56, 6, CODEC_S2K),   # Flash dn: REM16=8, HAS_HALF16=True, R_ACT=28 > 16
        (56, 6, CODEC_S3K),   # Flash dn S3_K: REM16=8, HAS_HALF16=True, R_ACT=28 > 16
        (16, 16, CODEC_S2K),  # GLM-5.3 dn TP4_I: IT=16, HAS_HALF16=True, R_ACT=8 <= 16
        (16, 16, CODEC_S3K),  # GLM-5.3 dn TP4_I S3_K
        (128, 4, CODEC_S3K),  # GLM-5.3 gu TP4_I: KT=128, NP=2 multi-pass scales
    ],
)
def test_numpy_unpacker_recovers_exact_codes_and_scales_all_regimes(k_tiles: int, bnc: int, codec: int):
    k, n = k_tiles * TILE, bnc * TILE
    g = torch.Generator(device="cpu").manual_seed(k_tiles * 100 + bnc * 10 + codec)
    bits = torch.randint(0, 4 if codec == CODEC_S2K else 8, (k, n), generator=g, dtype=torch.int8)
    scales_bf16 = (torch.randn((n, k // GROUP_G), generator=g) * 0.1).to(torch.bfloat16)

    wb, hb = pack_strata_bank_codes(bits, codec)
    sb = pack_scales_compact_bank(scales_bf16.float())

    buf = np.concatenate(
        [wb.numpy(), sb.numpy()] + ([hb.numpy()] if hb is not None else [])
    )
    woff = 0
    soff = wb.numel()
    hoff = soff + sb.numel() if hb is not None else 0

    q_rec = unpack_strata_bank_codes_np(buf, woff, hoff, k_tiles, bnc, codec)
    s_rec = unpack_compact_scales_np(buf, soff, bnc, k // GROUP_G)

    assert np.array_equal(q_rec, bits.numpy().astype(np.int32))
    assert np.array_equal(s_rec, scales_bf16.float().numpy())

    w_rec = _dequant_bank_np(q_rec, s_rec, codec)
    w_ref = dequantize_strata_codes(bits.T.contiguous(), scales_bf16.float(), codec).T.numpy()
    assert np.allclose(w_rec, w_ref, atol=1e-6)


@pytest.mark.parametrize(
    "H,I_full,E,k,dn_cpb",
    [
        (512, 3072, 16, 10, 2),  # I_loc=768 (IT=24, REM16=8, HAS_HALF16=True, R_ACT=12), mixed S2_K + S3_K
        (512, 7168, 8, 6, 2),    # Exact NemoChonk-Flash I_loc=1792 (IT=56, REM16=8, HAS_HALF16, R_ACT=28)
    ],
)
def test_numpy_model_flash_clamped_relu2_tp4i_vs_ep4_and_ref(H: int, I_full: int, E: int, k: int, dn_cpb: int):
    chips, banks = 4, 8
    codecs = [CODEC_S3K if (e % 4 == 0) else CODEC_S2K for e in range(E)]
    experts_gu, experts_dn = _make_experts(E, H, I_full, codecs, "clamped_relu2", seed=17 + I_full)

    tp4i_packed = build_tp4i_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_full,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="clamped_relu2",
        workers=2,
    )
    ep4_slices = build_ep_slice_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_full,
        n_slices=4,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="clamped_relu2",
        workers=2,
    )

    ids_all, w_all, _ = generate_routing_draws(E, k, 4, chips=chips, mode="random", seed=31, routed_scale=3.16)
    g_x = torch.Generator(device="cpu").manual_seed(55)
    x_t = (torch.randn(H, generator=g_x) * 0.25).to(torch.bfloat16).float()
    case = CaseSpec(
        name="flash_test",
        H=H,
        I_full=I_full,
        E=E,
        k=k,
        codec=CODEC_S2K,
        act_mode="clamped_relu2",
        n_ep_slices=4,
        swiglu_limit=16.0,
        dn_cpb=dn_cpb,
        gu_exp_cpb_ep=5,
        gu_exp_cpb_tp4i=5,
        n_model_moe_layers=36,
        go_us=480.0,
        stop_us=560.0,
    )

    for draw in range(4):
        ref = cpu_reference_moe_layer(x_t, experts_gu, experts_dn, ids_all[draw], w_all[draw], case).numpy()
        y_tp4i = run_packed_moe_4chip_np(
            x_t.numpy(), [tp4i_packed], ids_all[draw], w_all[draw], k=k, swiglu_limit=16.0, bf16_io=False
        )
        y_ep4 = run_packed_moe_4chip_np(
            x_t.numpy(), ep4_slices, ids_all[draw], w_all[draw], k=k, swiglu_limit=16.0, bf16_io=False
        )
        assert float(np.max(np.abs(y_tp4i - ref))) < 1e-4
        assert float(np.max(np.abs(y_ep4 - ref))) < 1e-4
        assert float(np.max(np.abs(y_tp4i - y_ep4))) < 1e-5

        # BF16 accumulation-order parity (device simulation)
        y_tp4i_bf = run_packed_moe_4chip_np(
            x_t.numpy(), [tp4i_packed], ids_all[draw], w_all[draw], k=k, swiglu_limit=16.0, bf16_io=True
        )
        y_ep4_bf = run_packed_moe_4chip_np(
            x_t.numpy(), ep4_slices, ids_all[draw], w_all[draw], k=k, swiglu_limit=16.0, bf16_io=True
        )
        assert float(np.max(np.abs(y_tp4i_bf - y_ep4_bf))) <= 1e-2
        pcc_bf = float(np.corrcoef(y_tp4i_bf, y_ep4_bf)[0, 1])
        assert pcc_bf >= 0.999


def test_numpy_model_glm53_swiglu_s3k_tp4i_vs_ep4_and_ref():
    # Exact GLM-5.3 intermediate width I_full=2048 -> I_loc=512 (IT=16, HAS_HALF16=True, R_ACT=8, S3_K)
    H, I_full, E, k, chips, banks, dn_cpb = 512, 2048, 16, 8, 4, 8, 2
    codecs = [CODEC_S3K] * E
    experts_gu, experts_dn = _make_experts(E, H, I_full, codecs, "swiglu", seed=77)

    tp4i_packed = build_tp4i_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_full,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="swiglu",
        workers=2,
    )
    ep4_slices = build_ep_slice_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_full,
        n_slices=1,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="swiglu",
        workers=2,
    )

    ids_all, w_all, _ = generate_routing_draws(E, k, 4, chips=chips, mode="random", seed=88, routed_scale=2.5)
    g_x = torch.Generator(device="cpu").manual_seed(99)
    x_t = (torch.randn(H, generator=g_x) * 0.35).to(torch.bfloat16).float()
    case = CaseSpec(
        name="glm53_test",
        H=H,
        I_full=I_full,
        E=E,
        k=k,
        codec=CODEC_S3K,
        act_mode="swiglu",
        n_ep_slices=1,
        swiglu_limit=10.0,
        dn_cpb=dn_cpb,
        gu_exp_cpb_ep=4,
        gu_exp_cpb_tp4i=8,
        n_model_moe_layers=42,
        go_us=255.0,
        stop_us=290.0,
    )

    for draw in range(4):
        ref = cpu_reference_moe_layer(x_t, experts_gu, experts_dn, ids_all[draw], w_all[draw], case).numpy()
        y_tp4i = run_packed_moe_4chip_np(
            x_t.numpy(), [tp4i_packed], ids_all[draw], w_all[draw], k=k, swiglu_limit=10.0, bf16_io=False
        )
        y_ep4 = run_packed_moe_4chip_np(
            x_t.numpy(), ep4_slices, ids_all[draw], w_all[draw], k=k, swiglu_limit=10.0, bf16_io=False
        )
        assert float(np.max(np.abs(y_tp4i - ref))) < 1e-4
        assert float(np.max(np.abs(y_ep4 - ref))) < 1e-4
        assert float(np.max(np.abs(y_tp4i - y_ep4))) < 1e-5

        y_tp4i_bf = run_packed_moe_4chip_np(
            x_t.numpy(), [tp4i_packed], ids_all[draw], w_all[draw], k=k, swiglu_limit=10.0, bf16_io=True
        )
        y_ep4_bf = run_packed_moe_4chip_np(
            x_t.numpy(), ep4_slices, ids_all[draw], w_all[draw], k=k, swiglu_limit=10.0, bf16_io=True
        )
        assert float(np.max(np.abs(y_tp4i_bf - y_ep4_bf))) <= 1e-2
        pcc_bf = float(np.corrcoef(y_tp4i_bf, y_ep4_bf)[0, 1])
        assert pcc_bf >= 0.999


def test_prefill_bucketing_model_stays_within_768_under_tp4i():
    """Model `bh_moe_bucket.cpp` for NemoChonk-Flash TP4_I (E_loc=512, T=512, k=10)."""
    E, T, k = 512, 512, 10

    def _count_buckets(counts: np.ndarray) -> int:
        active = counts[counts > 0]
        return int(np.sum((active + TILE - 1) // TILE))

    # 1) Uniform random routing
    rng = np.random.default_rng(0)
    ids = np.array([rng.choice(E, size=k, replace=False) for _ in range(T)])
    assert _count_buckets(np.bincount(ids.reshape(-1), minlength=E)) <= 768

    # 2) Skewed Zipf routing
    probs = 1.0 / (np.arange(1, E + 1, dtype=np.float64) ** 1.1)
    probs /= probs.sum()
    ids_zipf = np.array([rng.choice(E, size=k, replace=False, p=probs) for _ in range(T)])
    assert _count_buckets(np.bincount(ids_zipf.reshape(-1), minlength=E)) <= 768

    # 3) Adversarial worst-case bucket count: maximize sum ceil(c_e / 32) subject to sum c_e = 5120, E = 512
    # Giving 1 token to as many experts as possible maximizes remainder waste (512 experts -> 1 + 32*q).
    # Max achieved by putting 1 token on 368 experts and 33 tokens on 144 experts:
    # 368 * 1 + 144 * 33 = 5120 -> buckets = 368 * 1 + 144 * 2 = 656.
    adv_counts = np.array([1] * 368 + [33] * 144, dtype=np.int64)
    assert int(adv_counts.sum()) == T * k
    assert _count_buckets(adv_counts) == 656


def test_random_routing_max_rank_load():
    # Exact means for sampling without replacement, from the multivariate
    # hypergeometric distribution with E/4 experts on each rank.
    for E, k, expected_mean in ((512, 10, 4.1790207835), (288, 8, 3.5151217673)):
        _, _, max_load = generate_routing_draws(E, k, 20_000, chips=4, mode="random", seed=42)
        assert abs(float(max_load.mean()) - expected_mean) / (k / 4.0) < 0.03
