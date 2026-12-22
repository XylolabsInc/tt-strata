# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host round-trip tests for packing calibrated S2_K / S3_K code stores into Blackhole EP images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_strata.format.strata_calib import (
    CALIB_STORE_FORMAT,
    calib_expert_codes,
    load_calib_store,
    pack_codes,
)
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K
from tt_strata.packers.pack_nemochonk_flash import pack_moe_sublayer_ep4

_SUBLAYER = 3
_E = 6
_H = 640
_I_FULL = 2560
_N_SLICES = 2
_BANKS = 8
_DN_CPB = 2
_TILE = 32
_GROUP_G = 64
_CODEC_SKIP = 255

# Different S3_K subsets for w1 and w2, spanning all four (w1, w2) codec pairs and both ranks for chips=2.
_S3_W1 = [0, 3, 4]
_S3_W2 = [1, 2, 4]


def _codec_lists(e_count: int, s3_w1: list[int], s3_w2: list[int]) -> tuple[list[int], list[int]]:
    s3_w1_set, s3_w2_set = set(s3_w1), set(s3_w2)
    codecs_w1 = [CODEC_S3K if e in s3_w1_set else CODEC_S2K for e in range(e_count)]
    codecs_w2 = [CODEC_S3K if e in s3_w2_set else CODEC_S2K for e in range(e_count)]
    return codecs_w1, codecs_w2


def _build_random_calib_store(
    sub: int,
    e_count: int,
    h_dim: int,
    i_full: int,
    s3_w1: list[int],
    s3_w2: list[int],
    *,
    n_slices: int,
    seed: int = 1234,
) -> dict:
    """Build a valid strata-calib-codes/1 store with random codes and positive bf16 scales."""
    gen = torch.Generator().manual_seed(seed)
    store: dict = {
        "format": CALIB_STORE_FORMAT,
        "mixer_sub": sub,
        "calib": {"n_slices": n_slices},
    }
    for proj, (n_dim, k_dim), s3_list in (
        ("w1", (i_full, h_dim), s3_w1),
        ("w2", (h_dim, i_full), s3_w2),
    ):
        g_cnt = k_dim // _GROUP_G
        q2 = torch.randint(0, 4, (e_count, n_dim, k_dim), dtype=torch.int8, generator=gen)
        s2 = (torch.rand((e_count, n_dim, g_cnt), generator=gen) * 0.9 + 0.05).to(torch.bfloat16)
        q2_packed = torch.stack([pack_codes(q2[e], CODEC_S2K) for e in range(e_count)])

        s3_sorted = sorted(s3_list)
        q3 = torch.randint(0, 8, (len(s3_sorted), n_dim, k_dim), dtype=torch.int8, generator=gen)
        s3 = (torch.rand((len(s3_sorted), n_dim, g_cnt), generator=gen) * 0.9 + 0.05).to(torch.bfloat16)
        q3_packed = torch.stack([pack_codes(q3[i], CODEC_S3K) for i in range(len(s3_sorted))])

        store[proj] = {
            "shape": (n_dim, k_dim),
            CODEC_S2K: {"q": q2_packed, "s": s2},
            CODEC_S3K: {
                "q": q3_packed,
                "s": s3,
                "experts": torch.tensor(s3_sorted, dtype=torch.int64),
            },
        }
    return store


def _code_stream_nbytes(k: int, bnc: int, codec: int) -> tuple[int, int]:
    """Byte sizes (w_nbytes, h_nbytes) for one bank slice from the packed tile layout."""
    kt = k // _TILE
    n_full16, rem16 = divmod(kt, 16)
    n_lo_tail = (bnc + (16 // rem16) - 1) // (16 // rem16) if rem16 else 0
    w_nbytes = (n_full16 * bnc + n_lo_tail) * 4096
    if codec == CODEC_S2K:
        return w_nbytes, 0
    assert codec == CODEC_S3K
    n_full32 = kt // 32
    has_half16 = (n_full16 & 1) != 0
    n_half = (bnc + 1) // 2 if has_half16 else 0
    n_hi_tail = (bnc + (32 // rem16) - 1) // (32 // rem16) if rem16 else 0
    h_nbytes = (n_full32 * bnc + n_half + n_hi_tail) * 4096
    return w_nbytes, h_nbytes


def _decode_bank_codes(
    w_bytes: np.ndarray,
    h_bytes: np.ndarray | None,
    k: int,
    bnc: int,
    codec: int,
) -> torch.Tensor:
    """Decode one bank's packed S2_K / S3_K code streams into [K, bnc * 32] int8 codes."""
    kt = k // _TILE
    n_full16, rem16 = divmod(kt, 16)
    n_full32 = kt // 32
    has_half16 = (n_full16 & 1) != 0
    exp_w, exp_h = _code_stream_nbytes(k, bnc, codec)
    assert w_bytes.size == exp_w

    words = np.ascontiguousarray(w_bytes).view(np.uint32)
    lo = np.zeros((kt, bnc, 1024), dtype=np.uint8)
    pos = 0
    if n_full16 > 0:
        span = n_full16 * bnc * 1024
        full_w = words[:span].reshape(n_full16, bnc, 1024)
        pos = span
        for j in range(16):
            lo[j : n_full16 * 16 : 16] = ((full_w >> np.uint32(2 * j)) & np.uint32(3)).astype(np.uint8)
    if rem16 > 0:
        c_per_lo = 16 // rem16
        n_lo_tail = (bnc + c_per_lo - 1) // c_per_lo
        tail_w = words[pos : pos + n_lo_tail * 1024].reshape(n_lo_tail, 1024)
        pos += n_lo_tail * 1024
        k_base = n_full16 * 16
        for c in range(bnc):
            t = c // c_per_lo
            k0 = (c % c_per_lo) * rem16
            wd = tail_w[t]
            for j in range(rem16):
                lo[k_base + j, c] = ((wd >> np.uint32(2 * (k0 + j))) & np.uint32(3)).astype(np.uint8)
    assert pos == words.size

    if codec == CODEC_S2K:
        assert h_bytes is None
        faces = lo
    else:
        assert codec == CODEC_S3K and h_bytes is not None and h_bytes.size == exp_h
        hwords = np.ascontiguousarray(h_bytes).view(np.uint32)
        hi = np.zeros((kt, bnc, 1024), dtype=np.uint8)
        hpos = 0
        if n_full32 > 0:
            span = n_full32 * bnc * 1024
            full_h = hwords[:span].reshape(n_full32, bnc, 1024)
            hpos = span
            for j in range(32):
                hi[j : n_full32 * 32 : 32] = ((full_h >> np.uint32(j)) & np.uint32(1)).astype(np.uint8)
        if has_half16:
            n_half = (bnc + 1) // 2
            half_h = hwords[hpos : hpos + n_half * 1024].reshape(n_half, 1024)
            hpos += n_half * 1024
            k_base = n_full32 * 32
            for c in range(bnc):
                t = c >> 1
                h0 = (c & 1) * 16
                wd = half_h[t]
                for j in range(16):
                    hi[k_base + j, c] = ((wd >> np.uint32(h0 + j)) & np.uint32(1)).astype(np.uint8)
        if rem16 > 0:
            c_per_hi = 32 // rem16
            n_hi_tail = (bnc + c_per_hi - 1) // c_per_hi
            tail_h = hwords[hpos : hpos + n_hi_tail * 1024].reshape(n_hi_tail, 1024)
            hpos += n_hi_tail * 1024
            k_base = n_full16 * 16
            for c in range(bnc):
                t = c // c_per_hi
                h0 = (c % c_per_hi) * rem16
                wd = tail_h[t]
                for j in range(rem16):
                    hi[k_base + j, c] = ((wd >> np.uint32(h0 + j)) & np.uint32(1)).astype(np.uint8)
        assert hpos == hwords.size
        faces = lo | (hi << np.uint8(2))

    # Undo 16x16 four-face tile order: [KT, bnc, 1024] -> [K, bnc * 32].
    mat_kn = (
        faces.reshape(kt, bnc, 2, 2, 16, 16)
        .transpose(0, 1, 2, 4, 3, 5)
        .reshape(kt, bnc, 32, 32)
        .transpose(0, 2, 1, 3)
        .reshape(k, bnc * _TILE)
    )
    return torch.from_numpy(np.ascontiguousarray(mat_kn)).to(torch.int8)


def _decode_bank_scales(s_bytes: np.ndarray, bnc: int, g_cnt: int) -> torch.Tensor:
    """Decode compact G=64 face-packed bf16 scales into [bnc * 32, g_cnt] bfloat16."""
    assert s_bytes.size == bnc * g_cnt * 64
    raw_bf16 = torch.from_numpy(np.ascontiguousarray(s_bytes)).view(torch.bfloat16)
    np_cnt = (g_cnt + 31) // 32
    passes = []
    pos = 0
    for p in range(np_cnt):
        r0 = p * 32
        r_act = min(g_cnt, r0 + 32) - r0
        n_elem = bnc * r_act * _TILE
        block = raw_bf16[pos : pos + n_elem].reshape(bnc, r_act * _TILE)
        pos += n_elem
        if r_act <= 16:
            half = r_act * 16
            f0 = block[:, :half].reshape(bnc, r_act, 16)
            f1 = block[:, half:].reshape(bnc, r_act, 16)
            sub = torch.cat([f0, f1], dim=2)
        else:
            r_lo = r_act - 16
            f0 = block[:, :256].reshape(bnc, 16, 16)
            f1 = block[:, 256:512].reshape(bnc, 16, 16)
            top = torch.cat([f0, f1], dim=2)
            rem = r_lo * 16
            f2 = block[:, 512 : 512 + rem].reshape(bnc, r_lo, 16)
            f3 = block[:, 512 + rem : 512 + 2 * rem].reshape(bnc, r_lo, 16)
            bot = torch.cat([f2, f3], dim=2)
            sub = torch.cat([top, bot], dim=1)
        passes.append(sub.permute(1, 0, 2).reshape(r_act, bnc * _TILE))
    assert pos == raw_bf16.numel()
    return torch.cat(passes, dim=0).T.contiguous()


def _decode_packed_sublayer(
    out_dir: Path,
    sub: int,
    *,
    chips: int,
    n_slices: int,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], list[int], list[int]]:
    """Decode every expert, projection, slice, and bank from the written .bin and .json files."""
    exp_dir = out_dir / "experts"
    w1_q = w1_s = w2_q = w2_s = None
    w1_q_seen = w1_s_seen = w2_q_seen = w2_s_seen = None
    codecs_meta: list[int] | None = None
    codecs_dn_meta: list[int] | None = None

    for s in range(n_slices):
        ep_json = exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.json"
        ep_bin = exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep{chips}.bin"
        mckp_json = exp_dir / f"layer_{sub:02d}_s{s}.mckp.json"
        ep_meta = json.loads(ep_json.read_text())
        mckp_meta = json.loads(mckp_json.read_text())

        h_dim = int(ep_meta["H"])
        i_sub = int(ep_meta["I"])
        e_count = int(ep_meta["E"])
        banks = int(ep_meta["banks"])
        gu_r = int(ep_meta["gu_r"])
        dn_r = int(ep_meta["dn_r"])
        gu_wrow = int(ep_meta["gu_wrow"])
        dn_wrow = int(ep_meta["dn_wrow"])
        assert int(ep_meta["chips"]) == chips
        assert ep_meta["calibrated"] is True and mckp_meta["calibrated"] is True
        assert mckp_meta["codecs"] == ep_meta["codecs"]
        assert mckp_meta["codecs_dn"] == ep_meta["codecs_dn"]

        if w1_q is None:
            i_full = i_sub * n_slices
            codecs_meta = [int(c) for c in ep_meta["codecs"]]
            codecs_dn_meta = [int(c) for c in ep_meta["codecs_dn"]]
            w1_q = torch.empty((e_count, i_full, h_dim), dtype=torch.int8)
            w1_s = torch.empty((e_count, i_full, h_dim // _GROUP_G), dtype=torch.bfloat16)
            w2_q = torch.empty((e_count, h_dim, i_full), dtype=torch.int8)
            w2_s = torch.empty((e_count, h_dim, i_full // _GROUP_G), dtype=torch.bfloat16)
            w1_q_seen = torch.zeros_like(w1_q, dtype=torch.uint8)
            w1_s_seen = torch.zeros_like(w1_s, dtype=torch.uint8)
            w2_q_seen = torch.zeros_like(w2_q, dtype=torch.uint8)
            w2_s_seen = torch.zeros_like(w2_s, dtype=torch.uint8)
        else:
            assert [int(c) for c in ep_meta["codecs"]] == codecs_meta
            assert [int(c) for c in ep_meta["codecs_dn"]] == codecs_dn_meta

        raw_bin = np.frombuffer(ep_bin.read_bytes(), dtype=np.uint8).copy()
        tensors = ep_meta["tensors"]
        assert raw_bin.size == sum(int(t["nbytes"]) for t in tensors.values())

        def _slice_tensor(name: str, tensors: dict = tensors, raw_bin: np.ndarray = raw_bin) -> np.ndarray:
            info = tensors[name]
            assert info["dtype"] == "uint8"
            off, nbytes = int(info["off"]), int(info["nbytes"])
            shape = tuple(int(x) for x in info["shape"])
            assert nbytes == int(np.prod(shape))
            return raw_bin[off : off + nbytes].reshape(shape)

        gu = _slice_tensor("gu")
        gu_meta = np.ascontiguousarray(_slice_tensor("gu_meta")).view(np.uint32).reshape(chips, e_count, banks, 16)
        dn = _slice_tensor("dn")
        dn_meta = np.ascontiguousarray(_slice_tensor("dn_meta")).view(np.uint32).reshape(chips, e_count, banks, 16)

        gu_banks = [
            [np.ascontiguousarray(gu[r].reshape(gu_r, banks, gu_wrow)[:, b, :]).reshape(-1) for b in range(banks)]
            for r in range(chips)
        ]
        dn_banks = [
            [np.ascontiguousarray(dn[r].reshape(dn_r, banks, dn_wrow)[:, b, :]).reshape(-1) for b in range(banks)]
            for r in range(chips)
        ]

        pairs = (i_sub // _TILE) // 2
        q_p, r_p = divmod(pairs, banks)
        q_dn, r_dn = divmod(h_dim // _TILE, banks)

        for e in range(e_count):
            rank = e % chips
            for b in range(banks):
                for other_r in range(chips):
                    if other_r != rank:
                        assert int(gu_meta[other_r, e, b, 0]) == _CODEC_SKIP
                        assert bool(np.all(gu_meta[other_r, e, b, 1:4] == 0))
                        assert int(dn_meta[other_r, e, b, 0]) == _CODEC_SKIP
                        assert bool(np.all(dn_meta[other_r, e, b, 1:4] == 0))

                # Gate/up (w1): N = I_sub partitioned into tile-pairs rotated by e % banks; K = H.
                cd, woff, soff, hoff = (int(x) for x in gu_meta[rank, e, b, :4])
                assert cd == codecs_meta[e]
                assert woff % 64 == 0 and soff % 64 == 0 and hoff % 64 == 0
                assert (hoff == 0) == (cd == CODEC_S2K)

                rk = (b + banks - (e % banks)) % banks
                b_pairs = q_p + (1 if rk < r_p else 0)
                b_p0 = rk * q_p + min(rk, r_p)
                c0, c1 = 2 * b_p0, 2 * (b_p0 + b_pairs)
                bnc = c1 - c0
                w_nb, h_nb = _code_stream_nbytes(h_dim, bnc, cd)
                s_nb = bnc * (h_dim // _GROUP_G) * 64
                bank = gu_banks[rank][b]
                assert woff + w_nb <= bank.size and soff + s_nb <= bank.size
                hb = None
                if cd == CODEC_S3K:
                    assert hoff + h_nb <= bank.size
                    hb = bank[hoff : hoff + h_nb]
                q_kn = _decode_bank_codes(bank[woff : woff + w_nb], hb, h_dim, bnc, cd)
                s_ng = _decode_bank_scales(bank[soff : soff + s_nb], bnc, h_dim // _GROUP_G)

                row0, row1 = s * i_sub + c0 * _TILE, s * i_sub + c1 * _TILE
                w1_q[e, row0:row1, :] = q_kn.T
                w1_s[e, row0:row1, :] = s_ng
                w1_q_seen[e, row0:row1, :] += 1
                w1_s_seen[e, row0:row1, :] += 1

                # Down (w2): N = H partitioned sequentially across banks; K = I_sub per slice.
                cd2, woff2, soff2, hoff2 = (int(x) for x in dn_meta[rank, e, b, :4])
                assert cd2 == codecs_dn_meta[e]
                assert woff2 % 64 == 0 and soff2 % 64 == 0 and hoff2 % 64 == 0
                assert (hoff2 == 0) == (cd2 == CODEC_S2K)

                bnc_dn = q_dn + (1 if b < r_dn else 0)
                gc0 = b * q_dn + min(b, r_dn)
                w_nb2, h_nb2 = _code_stream_nbytes(i_sub, bnc_dn, cd2)
                s_nb2 = bnc_dn * (i_sub // _GROUP_G) * 64
                bank2 = dn_banks[rank][b]
                assert woff2 + w_nb2 <= bank2.size and soff2 + s_nb2 <= bank2.size
                hb2 = None
                if cd2 == CODEC_S3K:
                    assert hoff2 + h_nb2 <= bank2.size
                    hb2 = bank2[hoff2 : hoff2 + h_nb2]
                q_kn2 = _decode_bank_codes(bank2[woff2 : woff2 + w_nb2], hb2, i_sub, bnc_dn, cd2)
                s_ng2 = _decode_bank_scales(bank2[soff2 : soff2 + s_nb2], bnc_dn, i_sub // _GROUP_G)

                drow0, drow1 = gc0 * _TILE, (gc0 + bnc_dn) * _TILE
                col0, col1 = s * i_sub, (s + 1) * i_sub
                g0, g1 = col0 // _GROUP_G, col1 // _GROUP_G
                w2_q[e, drow0:drow1, col0:col1] = q_kn2.T
                w2_s[e, drow0:drow1, g0:g1] = s_ng2
                w2_q_seen[e, drow0:drow1, col0:col1] += 1
                w2_s_seen[e, drow0:drow1, g0:g1] += 1

    assert w1_q is not None and codecs_meta is not None and codecs_dn_meta is not None
    assert bool((w1_q_seen == 1).all()) and bool((w1_s_seen == 1).all())
    assert bool((w2_q_seen == 1).all()) and bool((w2_s_seen == 1).all())
    return {"w1": (w1_q, w1_s), "w2": (w2_q, w2_s)}, codecs_meta, codecs_dn_meta


def _compare_decoded_to_store(
    decoded: dict[str, tuple[torch.Tensor, torch.Tensor]],
    store: dict,
    codecs: list[int],
    codecs_dn: list[int],
) -> list[tuple[int, str]]:
    """Return all (expert, proj) pairs whose decoded codes or bf16 scales differ from `store`."""
    mismatches: list[tuple[int, str]] = []
    for e in range(len(codecs)):
        for proj, cd in (("w1", codecs[e]), ("w2", codecs_dn[e])):
            dec_q, dec_s = decoded[proj][0][e], decoded[proj][1][e]
            ref_q, ref_s_f32 = calib_expert_codes(store, proj, cd, e)
            ref_s_bf16 = ref_s_f32.to(torch.bfloat16)
            codes_match = torch.equal(dec_q, ref_q)
            scales_match = torch.equal(dec_s.view(torch.int16), ref_s_bf16.view(torch.int16))
            if not (codes_match and scales_match):
                mismatches.append((e, proj))
    return mismatches


def _clone_store(store: dict) -> dict:
    out = {}
    for k, v in store.items():
        if isinstance(v, dict):
            out[k] = _clone_store(v)
        elif torch.is_tensor(v):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


def _flip_one_code(store: dict, proj: str, code: int, e: int, row: int, col: int, xor_mask: int) -> dict:
    """Return a deep copy of `store` with one code at (e, proj, row, col) XOR-flipped."""
    mutated = _clone_store(store)
    q, _ = calib_expert_codes(mutated, proj, code, e)
    q = q.clone()
    old_val = int(q[row, col].item())
    new_val = old_val ^ xor_mask
    assert new_val != old_val
    q[row, col] = new_val
    entry = mutated[proj][code]
    idx = int((entry["experts"] == e).nonzero()[0, 0]) if "experts" in entry else e
    entry["q"][idx] = pack_codes(q, code)
    return mutated


@pytest.mark.parametrize("chips", [1, 2])
def test_calib_pack_roundtrip_every_expert_slice_and_bank(tmp_path: Path, chips: int) -> None:
    """Every expert, projection, slice, and bank decodes bit-identically to the calibrated store."""
    codecs, codecs_dn = _codec_lists(_E, _S3_W1, _S3_W2)
    store = _build_random_calib_store(_SUBLAYER, _E, _H, _I_FULL, _S3_W1, _S3_W2, n_slices=_N_SLICES, seed=100 + chips)

    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    torch.save(store, calib_dir / f"codes_s{_SUBLAYER:02d}.pt")
    loaded = load_calib_store(calib_dir, _SUBLAYER, n_slices=_N_SLICES)
    assert loaded is not None

    out_dir = tmp_path / f"out_ep{chips}"
    pack_moe_sublayer_ep4(
        None,
        _SUBLAYER,
        codecs,
        out_dir,
        H=_H,
        I_full=_I_FULL,
        n_slices=_N_SLICES,
        E=_E,
        chips=chips,
        banks=_BANKS,
        dn_cpb=_DN_CPB,
        workers=2,
        resume=False,
        calib_store=loaded,
        codecs_dn=codecs_dn,
    )

    decoded, codecs_meta, codecs_dn_meta = _decode_packed_sublayer(out_dir, _SUBLAYER, chips=chips, n_slices=_N_SLICES)
    assert codecs_meta == codecs and codecs_dn_meta == codecs_dn
    assert _compare_decoded_to_store(decoded, loaded, codecs, codecs_dn) == []


def test_negative_control_single_code_flip_pinpoints_expert_and_proj(tmp_path: Path) -> None:
    """Flipping one code in a copy of the store is caught at exactly that expert and projection."""
    chips = 2
    codecs, codecs_dn = _codec_lists(_E, _S3_W1, _S3_W2)
    store = _build_random_calib_store(_SUBLAYER, _E, _H, _I_FULL, _S3_W1, _S3_W2, n_slices=_N_SLICES, seed=2026)

    out_dir = tmp_path / "orig"
    pack_moe_sublayer_ep4(
        None,
        _SUBLAYER,
        codecs,
        out_dir,
        H=_H,
        I_full=_I_FULL,
        n_slices=_N_SLICES,
        E=_E,
        chips=chips,
        banks=_BANKS,
        dn_cpb=_DN_CPB,
        workers=2,
        resume=False,
        calib_store=store,
        codecs_dn=codecs_dn,
    )
    decoded, _, _ = _decode_packed_sublayer(out_dir, _SUBLAYER, chips=chips, n_slices=_N_SLICES)
    assert _compare_decoded_to_store(decoded, store, codecs, codecs_dn) == []

    # Cover S3_K high-bit (hb) in the rem16 tail of w1, S3_K low-bit in w2, and S2_K in w2.
    flip_cases = [
        (3, "w1", 1711, 517, 4),
        (2, "w2", 421, 2113, 1),
        (5, "w2", 77, 1300, 2),
    ]
    for target_e, target_proj, row, col, xor_mask in flip_cases:
        target_code = codecs[target_e] if target_proj == "w1" else codecs_dn[target_e]
        mutated = _flip_one_code(store, target_proj, target_code, target_e, row, col, xor_mask)
        assert _compare_decoded_to_store(decoded, mutated, codecs, codecs_dn) == [(target_e, target_proj)]

        dec_q, dec_s = decoded[target_proj][0][target_e], decoded[target_proj][1][target_e]
        ref_q, ref_s_f32 = calib_expert_codes(mutated, target_proj, target_code, target_e)
        diff = dec_q != ref_q
        assert int(diff.sum().item()) == 1 and bool(diff[row, col])
        assert torch.equal(dec_s.view(torch.int16), ref_s_f32.to(torch.bfloat16).view(torch.int16))

    # Also pack one mutated copy and verify only that expert and projection differ against the original store.
    mut_e, mut_proj, mut_row, mut_col, mut_xor = flip_cases[0]
    mut_store = _flip_one_code(store, mut_proj, codecs[mut_e], mut_e, mut_row, mut_col, mut_xor)
    mut_dir = tmp_path / "mutated"
    pack_moe_sublayer_ep4(
        None,
        _SUBLAYER,
        codecs,
        mut_dir,
        H=_H,
        I_full=_I_FULL,
        n_slices=_N_SLICES,
        E=_E,
        chips=chips,
        banks=_BANKS,
        dn_cpb=_DN_CPB,
        workers=2,
        resume=False,
        calib_store=mut_store,
        codecs_dn=codecs_dn,
    )
    decoded_mut, _, _ = _decode_packed_sublayer(mut_dir, _SUBLAYER, chips=chips, n_slices=_N_SLICES)
    assert _compare_decoded_to_store(decoded_mut, store, codecs, codecs_dn) == [(mut_e, mut_proj)]
    assert _compare_decoded_to_store(decoded_mut, mut_store, codecs, codecs_dn) == []
