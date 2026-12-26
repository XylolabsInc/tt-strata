# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only tests (no device / no `ttnn`) for TP4_I shape arithmetic, plan tables, transcoding, and wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tt_strata.bench.bench_tp4i_1layer import (
    _layer_bytes_with_meta,
    evaluate_gate,
    generate_routing_draws,
    parse_case_spec,
    parse_mesh_arg,
    resolve_store_sublayer,
    validate_e_unique,
)
from tt_strata.format.tensix_format import (
    CODEC_BFP4_R,
    CODEC_S2K,
    CODEC_S3K,
    GROUP_G,
    TILE,
    bfp4_tiles_bytes,
    fwht128,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
    quantize_to_strata_codes,
)
from tt_strata.kernels.strata_moe_tp4i import (
    CODEC_SKIP,
    append_shared_bfp4_expert,
    bank_blob_lengths,
    build_ep_slice_rank_buffers,
    build_tp4i_rank_buffers,
    optimal_tp4i_gu_exp_cpb,
    read_tp4i_sidecar,
    small_page_sharded_layout,
    tp4i_plan_table,
    transcode_ep4_layer_files,
    upload_packed_layer,
    validate_tp4i_shape,
    write_tp4i_sidecar,
)
from tt_strata.runners.nemochonk_memory import ContextLimitError, validate_expert_sharding
from tt_strata.runners.nemochonk_runner import NemoChonkStore, _resolve_expert_sharding


def _make_random_strata_experts(
    E: int,
    H: int,
    I_full: int,
    codecs: list[int],
    *,
    act_mode: str = "clamped_relu2",
    seed: int = 123,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    gu_rows = I_full if act_mode == "clamped_relu2" else (2 * I_full)
    experts_gu = []
    experts_dn = []
    for e in range(E):
        cd = codecs[e]
        w1 = fwht128(torch.randn((gu_rows, H), generator=g) * (H ** -0.5))
        w2 = fwht128(torch.randn((H, I_full), generator=g) * (I_full ** -0.5))
        q1, s1 = quantize_to_strata_codes(w1, cd, group_size=GROUP_G)
        q2, s2 = quantize_to_strata_codes(w2, cd, group_size=GROUP_G)
        experts_gu.append({"codec": cd, "q": q1, "scales": s1.to(torch.bfloat16).float()})
        experts_dn.append({"codec": cd, "q": q2, "scales": s2.to(torch.bfloat16).float()})
    return experts_gu, experts_dn


def _fake_packed_meta(
    *,
    H: int,
    I_loc: int,
    E: int = 16,
    chips: int = 4,
    banks: int = 8,
    gu_ps: int = 2,
    dn_cpb: int = 6,
    act_mode: str = "clamped_relu2",
    group_size: int = GROUP_G,
) -> dict:
    return {
        "meta": {
            "sharding": "tp4_i",
            "H": H,
            "I": I_loc,
            "I_full": I_loc * chips,
            "E": E,
            "E_loc": E,
            "chips": chips,
            "banks": banks,
            "gu_ps": gu_ps,
            "dn_cpb": dn_cpb,
            "act_mode": act_mode,
            "group_size": group_size,
            "gu_r": 256,
            "dn_r": 256,
            "gu_wrow": 64,
            "dn_wrow": 64,
        }
    }


def test_tp4i_shared_matches_full_width_bfp4_tiles():
    H, I, E = 4096, 2048, 2
    experts = _make_random_strata_experts(E, H, I, [CODEC_S2K, CODEC_S3K], act_mode="swiglu")
    base = build_tp4i_rank_buffers(*experts, H=H, I_full=I, dn_cpb=13, act_mode="swiglu", workers=1)
    del base["meta"]["act_mode"], base["meta"]["group_size"]
    rng = torch.Generator().manual_seed(612)
    gate = torch.randn((I, H), generator=rng).bfloat16()
    up = torch.randn((I, H), generator=rng).bfloat16()
    down = torch.randn((H, I), generator=rng).bfloat16()
    out = append_shared_bfp4_expert(base, gate, up, down)
    assert base["meta"]["codecs"] == [CODEC_S2K, CODEC_S3K]
    assert out["meta"]["codecs"] == out["meta"]["codecs_dn"] == [CODEC_S2K, CODEC_S3K, CODEC_BFP4_R]

    tg, tu, td = [bfp4_tiles_bytes(fwht128(w.float()).T.contiguous()).numpy() for w in (gate, up, down)]
    for name in ("gu", "dn"):
        rows, width = (base["meta"][f"{name}_{key}"] for key in ("r", "wrow"))
        np.testing.assert_array_equal(out[name][:, :rows], base[name])
        np.testing.assert_array_equal(out[f"{name}_meta"][:, :E * 8], base[f"{name}_meta"])
        entry = np.zeros((4, 8, 16), dtype=np.uint32)
        entry[:, :, 0] = CODEC_BFP4_R
        entry[:, :, 1] = rows * width
        np.testing.assert_array_equal(out[f"{name}_meta"][:, E * 8:], entry.view(np.uint8))
        pages, new_rows, new_width = small_page_sharded_layout(out[name], out["meta"][f"{name}_r"], width, 8)
        banks = pages.reshape(4, new_rows, 8, new_width).transpose(0, 2, 1, 3).reshape(4, 8, -1)
        for rank in range(4):
            for bank in range(8):
                if name == "gu":
                    p0 = rank * 16 + (bank - E) % 8 * 2
                    ref = np.stack((tg[:, p0:p0 + 2], tu[:, p0:p0 + 2]), axis=2).ravel()
                else:
                    cols = iter(range(bank * 16, (bank + 1) * 16))
                    chunks = [[next(cols) for _ in range(n)] for n in [2] * 3 + [1] * 10]
                    ref = np.concatenate([td[rank * 16:(rank + 1) * 16][:, cols].ravel() for cols in chunks])
                tail = banks[rank, bank, rows * width:]
                np.testing.assert_array_equal(tail[:ref.size], ref)
                assert not tail[ref.size:].any()


def test_validate_tp4i_shape_supported_models():
    flash = validate_tp4i_shape(1536, 7168, 512, chips=4, act_mode="clamped_relu2", dn_cpb=6)
    assert flash["I_loc"] == 1792
    assert flash["kt"] == 48
    assert flash["it"] == 56
    assert flash["pairs"] == 28
    assert flash["gu_ps"] == 2
    assert flash["dn_kw"] == 4
    assert flash["dn_nch"] == 14
    assert flash["r_act"] == 28
    assert flash["n_full16"] == 3
    assert flash["rem16"] == 8
    assert flash["n_full32"] == 1
    assert flash["has_half16"] is True
    assert flash["prefill_it_mod8_ok"] is True

    glm53 = validate_tp4i_shape(4096, 2048, 288, chips=4, act_mode="swiglu", dn_cpb=10)
    assert glm53["I_loc"] == 512
    assert glm53["kt"] == 128
    assert glm53["it"] == 16
    assert glm53["pairs"] == 16
    assert glm53["gu_ps"] == 1
    assert glm53["dn_kw"] == 8
    assert glm53["dn_nch"] == 2
    assert glm53["r_act"] == 8
    assert glm53["n_full16"] == 1
    assert glm53["rem16"] == 0
    assert glm53["n_full32"] == 0
    assert glm53["has_half16"] is True
    assert glm53["prefill_it_mod8_ok"] is True


def test_validate_tp4i_shape_rejects_qwen38_and_invalid_shapes():
    # Qwen3.8-Flash-Next (I_full=640): fails FWHT-128 divisibility under both TP4_I (160) and TP2_I (320)
    with pytest.raises(ValueError, match="FWHT_BLOCK=128"):
        validate_tp4i_shape(2560, 640, 512, chips=4, act_mode="swiglu")
    with pytest.raises(ValueError, match="FWHT_BLOCK=128"):
        validate_tp4i_shape(2560, 640, 512, chips=2, act_mode="swiglu")

    # Qwen3-235B (I_full=1536, chips=4 -> I_loc=384, IT=12 < 16 and REM16=12)
    with pytest.raises(ValueError, match="IT >= 16"):
        validate_tp4i_shape(4096, 1536, 128, chips=4, act_mode="swiglu")

    # I_loc=896 (IT=28, N_FULL16=1, REM16=12) unsupported by pack_strata_bank_codes
    with pytest.raises(ValueError, match="REM16=12"):
        validate_tp4i_shape(4096, 3584, 128, chips=4, act_mode="swiglu")

    # Unsupported chip count and H not divisible by 512
    with pytest.raises(ValueError, match="chips in"):
        validate_tp4i_shape(1536, 7168, 512, chips=3, act_mode="clamped_relu2")
    with pytest.raises(ValueError, match="KT % 16"):
        validate_tp4i_shape(1280, 2048, 288, chips=4, act_mode="swiglu")


def test_p0_1_rejects_it_lt_16_uninitialized_l1_acc():
    # Ling-3.2 TP4_I: I_full=1024 -> I_loc=256 (IT=8, N_FULL16=0) would hit hardcoded
    # pack_reconfig_l1_acc(1) in strata_moe_dn.cpp REM16 tail blocks on uninitialized L1.
    with pytest.raises(ValueError, match="IT >= 16"):
        validate_tp4i_shape(2560, 1024, 512, chips=4, act_mode="swiglu", dn_cpb=10)
    with pytest.raises(ValueError, match="IT >= 16"):
        validate_tp4i_shape(512, 1024, 16, chips=4, act_mode="clamped_relu2", dn_cpb=2)

    # Same fault in upload_packed_layer and build_ep_slice_rank_buffers must also be blocked.
    with pytest.raises(ValueError, match="IT >= 16"):
        upload_packed_layer(None, _fake_packed_meta(H=2560, I_loc=256, dn_cpb=10, act_mode="swiglu"))

    gu, dn = _make_random_strata_experts(8, 512, 1024, [CODEC_S2K] * 8, act_mode="swiglu", seed=1)
    with pytest.raises(ValueError, match="IT >= 16"):
        build_ep_slice_rank_buffers(
            gu, dn, H=512, I_full=1024, n_slices=4, chips=4, banks=8, dn_cpb=2, act_mode="swiglu", workers=1
        )


def test_p0_2_rejects_scale_stg_l1_overflow():
    # Flash I_loc=1792 (R_ACT=28 < 32), H=1536 (6 tiles/bank): dn_cpb=1 -> nc_max=6 ->
    # 6 * 28 * 64 = 10,752 B > 6,144 B reserved for scale_stg_l1 in strata_moe_dn.cpp.
    with pytest.raises(ValueError, match="scale_stg_l1 overflow"):
        validate_tp4i_shape(1536, 7168, 512, chips=4, act_mode="clamped_relu2", dn_cpb=1)

    # Boundary: dn_cpb=2 -> nc_max=3 -> 3 * 28 * 64 = 5,376 B <= 6,144 B is safe.
    ok_b = validate_tp4i_shape(1536, 7168, 512, chips=4, act_mode="clamped_relu2", dn_cpb=2)
    assert ok_b["nc_max"] == 3 and ok_b["r_act"] == 28

    # R_ACT == 32 (I_loc=2048) bypasses scale_stg_l1 in strata_moe_dn.cpp -> nc_max=6 is safe.
    ok_r32 = validate_tp4i_shape(1536, 8192, 512, chips=4, act_mode="clamped_relu2", dn_cpb=1)
    assert ok_r32["nc_max"] == 6 and ok_r32["r_act"] == 32

    # Same fault in upload_packed_layer and build_ep_slice_rank_buffers must also be blocked.
    with pytest.raises(ValueError, match="scale_stg_l1 overflow"):
        upload_packed_layer(None, _fake_packed_meta(H=1536, I_loc=1792, dn_cpb=1))

    gu, dn = _make_random_strata_experts(4, 1536, 7168, [CODEC_S2K] * 4, act_mode="clamped_relu2", seed=2)
    with pytest.raises(ValueError, match="scale_stg_l1 overflow"):
        build_ep_slice_rank_buffers(
            gu, dn, H=1536, I_full=7168, n_slices=4, chips=4, banks=8, dn_cpb=1, act_mode="clamped_relu2", workers=1
        )


def test_tp4i_rejects_down_lcm_ring_outside_l1():
    with pytest.raises(ValueError, match="down circular buffers require 1612800 B"):
        validate_tp4i_shape(8192, 5120, 512, group_size=128, dn_cpb=6)


def test_tp4i_gate_up_rejects_oversized_cb_and_pair_split():
    with pytest.raises(ValueError, match="circular buffers exceed Blackhole worker L1"):
        validate_tp4i_shape(8704, 2048, 512, group_size=128)
    packed = _fake_packed_meta(H=1536, I_loc=1792, dn_cpb=6)
    packed["meta"]["gu_ps"] = 1
    with pytest.raises(ValueError, match=">3 pairs/core"):
        upload_packed_layer(None, packed)


def test_p0_3_rejects_dn_cpb_exceeding_min_bnc():
    # Flash H=1536, banks=8 -> min_bnc=6. dn_cpb=7 would launch ncols=0 cores into strata_moe_dn.cpp.
    with pytest.raises(ValueError, match="empty down cores"):
        validate_tp4i_shape(1536, 7168, 512, chips=4, act_mode="clamped_relu2", dn_cpb=7)

    # upload_packed_layer must reject dn_cpb_override=7 even though dn_layout_width(7)==dn_layout_width(6)==6.
    with pytest.raises(ValueError, match="empty down cores"):
        upload_packed_layer(None, _fake_packed_meta(H=1536, I_loc=1792, dn_cpb=6), dn_cpb_override=7)

    gu, dn = _make_random_strata_experts(4, 512, 2048, [CODEC_S2K] * 4, act_mode="clamped_relu2", seed=3)
    with pytest.raises(ValueError, match="empty down cores"):
        build_ep_slice_rank_buffers(
            gu, dn, H=512, I_full=2048, n_slices=4, chips=4, banks=8, dn_cpb=3, act_mode="clamped_relu2", workers=1
        )


def test_plan_tables_and_exact_dram_metadata_savings():
    flash_plan = tp4i_plan_table(
        1536,
        7168,
        512,
        10,
        chips=4,
        banks=8,
        act_mode="clamped_relu2",
        dn_cpb=6,
        codec=CODEC_S2K,
        n_ep_slices=4,
    )
    assert flash_plan["E_loc"] == 512
    assert flash_plan["gu_exp_cpb"] == 5
    assert flash_plan["gu_waves"] == 2
    assert flash_plan["gu_cores"] == 80
    assert flash_plan["dn_cores"] == 48
    assert flash_plan["fwht_h_blocks"] == 140
    assert flash_plan["fwht_h_cores"] == 110
    assert flash_plan["prefill_worst_buckets"] == 656
    assert flash_plan["prefill_bucket_cap"] == 768
    assert flash_plan["prefill_supported"] is True

    # Exact per-layer per-chip byte accounting:
    # Weights: 49,545,216 B/bank for gu + 49,545,216 B/bank for dn = 792,723,456 B = 756.0 MiB/layer
    assert flash_plan["tp4i_layer_bytes"]["gu_bytes"] == 8 * 49_545_216
    assert flash_plan["tp4i_layer_bytes"]["dn_bytes"] == 8 * 49_545_216
    assert flash_plan["ep_layer_bytes"]["gu_bytes"] == 8 * 49_545_216
    assert flash_plan["ep_layer_bytes"]["dn_bytes"] == 8 * 49_545_216
    # Metadata: EP4 has 4 slices * 2 tables * 512 * 8 * 64 = 2.0 MiB; TP4_I has 0.5 MiB -> saves 1.5 MiB/layer
    assert flash_plan["ep_layer_bytes"]["meta_bytes"] == 2 * 1024 * 1024
    assert flash_plan["tp4i_layer_bytes"]["meta_bytes"] == 512 * 1024
    assert flash_plan["meta_savings_bytes_per_layer"] == 1_572_864
    # Across 36 MoE layers: EP4 = 26.6484 GiB (published 26.65 GiB/chip), TP4_I saves exact 54.0 MiB/chip
    ep4_36_gib = (36 * flash_plan["ep_layer_bytes"]["total_bytes"]) / (1024**3)
    assert round(ep4_36_gib, 2) == 26.65
    assert 36 * flash_plan["meta_savings_bytes_per_layer"] == 54 * 1024 * 1024

    glm_plan = tp4i_plan_table(
        4096,
        2048,
        288,
        8,
        chips=4,
        banks=8,
        act_mode="swiglu",
        dn_cpb=10,
        codec=CODEC_S3K,
        n_ep_slices=1,
    )
    assert glm_plan["gu_ps"] == 1
    assert glm_plan["gu_exp_cpb"] == 8
    assert glm_plan["gu_waves"] == 1
    assert glm_plan["gu_cores"] == 64
    assert glm_plan["dn_cores"] == 80
    assert glm_plan["has_half16"] is True
    assert glm_plan["prefill_supported"] is True
    assert glm_plan["meta_savings_bytes_per_layer"] == 0
    assert optimal_tp4i_gu_exp_cpb(10, 8, 2) == 5
    assert optimal_tp4i_gu_exp_cpb(8, 8, 1) == 8

    # P1-5: _down_mckp_batch requires nc_max <= 4. With dn_cpb=3 on H=4096 (16 tiles/bank),
    # nc_max=6 (safe for decode since 6*8*64=3072 <= 6144) must report prefill_supported=False.
    glm_nc6 = tp4i_plan_table(
        4096,
        2048,
        288,
        8,
        chips=4,
        banks=8,
        act_mode="swiglu",
        dn_cpb=3,
        codec=CODEC_S3K,
        n_ep_slices=1,
    )
    assert glm_nc6["nc_max"] == 6
    assert glm_nc6["prefill_supported"] is False


@pytest.mark.parametrize(
    "k_tiles,bnc,codec",
    [
        (48, 8, CODEC_S2K),
        (48, 6, CODEC_S3K),
        (56, 6, CODEC_S2K),   # Flash dn: REM16=8, HAS_HALF16=True
        (56, 6, CODEC_S3K),   # Flash dn S3_K: REM16=8, HAS_HALF16=True
        (16, 16, CODEC_S2K),  # GLM-5.3 dn TP4_I: IT=16, HAS_HALF16=True
        (16, 16, CODEC_S3K),  # GLM-5.3 dn TP4_I S3_K: IT=16, HAS_HALF16=True
        (128, 4, CODEC_S3K),  # GLM-5.3 gu TP4_I: KT=128, NP=2
        (8, 10, CODEC_S3K),   # Format-level packer supports k_tiles=8 (used by batched prefill)
    ],
)
def test_bank_blob_lengths_match_tensix_format_packers(k_tiles: int, bnc: int, codec: int):
    k = k_tiles * TILE
    n = bnc * TILE
    bits = torch.randint(0, 4 if codec == CODEC_S2K else 8, (k, n), dtype=torch.int8)
    scales = torch.randn((n, k // GROUP_G), dtype=torch.float32)
    wb, hb = pack_strata_bank_codes(bits, codec)
    sb = pack_scales_compact_bank(scales)
    exp_w, exp_s, exp_h = bank_blob_lengths(k_tiles, bnc, codec, gt=2)
    assert wb.numel() == exp_w
    assert sb.numel() == exp_s
    assert (hb.numel() if hb is not None else 0) == exp_h


@pytest.mark.parametrize("w0", [4096, 16384, 65536, 193536, 33088, 246976, 127680])
def test_small_page_sharded_layout_preserves_every_bank_byte(w0: int):
    chips, banks, r0_small = 4, 8, 16
    rng = np.random.default_rng(w0)
    arr = rng.integers(0, 256, size=(chips, r0_small, banks * w0), dtype=np.uint8)
    re, r2, w2 = small_page_sharded_layout(arr, r0_small, w0, banks, max_page_bytes=32768)
    assert w2 <= 32768
    assert w2 % 64 == 0
    assert re.shape == (chips, r2, banks * w2)

    orig_lin = arr.reshape(chips, r0_small, banks, w0).transpose(0, 2, 1, 3).reshape(chips, banks, r0_small * w0)
    new_lin = re.reshape(chips, r2, banks, w2).transpose(0, 2, 1, 3).reshape(chips, banks, r2 * w2)
    assert np.array_equal(new_lin[:, :, : r0_small * w0], orig_lin)
    if r2 * w2 > r0_small * w0:
        assert np.all(new_lin[:, :, r0_small * w0 :] == 0)

    # Also verify 2D single-chip path
    re_2d, r2_s, w2_s = small_page_sharded_layout(arr[0], r0_small, w0, banks, max_page_bytes=32768)
    assert (r2_s, w2_s) == (r2, w2)
    assert np.array_equal(re_2d, re[0])


def test_small_page_repack_uses_at_most_one_bank_of_scratch():
    import tracemalloc

    chips, banks, rows, width = 4, 8, 16, 33088
    source = np.zeros((chips, rows, banks * width), dtype=np.uint8)
    tracemalloc.start()
    try:
        pages, _, _ = small_page_sharded_layout(source, rows, width, banks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak <= pages.nbytes + rows * width + 16384


@pytest.mark.parametrize("I_full", [2048, 3072])
def test_ep4_slices_to_tp4i_zero_requant_transcode_is_byte_exact(tmp_path: Path, monkeypatch, capsys, I_full: int):
    H, E, chips, banks, dn_cpb = 512, 16, 4, 8, 2
    codecs = [CODEC_S3K if (e % 3 == 0) else CODEC_S2K for e in range(E)]
    experts_gu, experts_dn = _make_random_strata_experts(E, H, I_full, codecs, act_mode="clamped_relu2", seed=7 + I_full)

    direct = build_tp4i_rank_buffers(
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
    ep_slices = build_ep_slice_rank_buffers(
        experts_gu,
        experts_dn,
        H=H,
        I_full=I_full,
        n_slices=chips,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="clamped_relu2",
        workers=2,
    )

    # Write EP4 slice sidecars in exact pack_nemochonk_flash format and transcode on disk
    slice_prefixes = []
    for s, sl in enumerate(ep_slices):
        pref = tmp_path / f"layer_00_s{s}.mckp"
        slice_prefixes.append(pref)
        bin_p = Path(f"{pref}.bh_ep4.bin")
        json_p = Path(f"{pref}.bh_ep4.json")
        tensors_meta = {}
        off = 0
        with bin_p.open("wb") as fb:
            for name in ("gu", "gu_meta", "dn", "dn_meta"):
                arr = np.ascontiguousarray(sl[name], dtype=np.uint8)
                mv = memoryview(arr).cast("B")
                tensors_meta[name] = {"off": off, "nbytes": mv.nbytes, "shape": list(arr.shape), "dtype": "uint8"}
                fb.write(mv)
                off += mv.nbytes
        json_p.write_text(json.dumps({**sl["meta"], "tensors": tensors_meta}) + "\n")

    out_pref = tmp_path / "layer_00.mckp"
    transcode_ep4_layer_files(slice_prefixes, out_pref, chips=chips, sublayer=0)
    transcoded = read_tp4i_sidecar(out_pref)

    # Verify zero CODEC_SKIP anywhere in TP4_I metadata
    gum_u32 = transcoded["gu_meta"].view(np.uint32).reshape(chips, E, banks, 16)
    dnm_u32 = transcoded["dn_meta"].view(np.uint32).reshape(chips, E, banks, 16)
    assert not np.any(gum_u32[:, :, :, 0] == CODEC_SKIP)
    assert not np.any(dnm_u32[:, :, :, 0] == CODEC_SKIP)

    # Verify byte-for-byte identity against directly packed TP4_I buffers
    assert np.array_equal(transcoded["gu_meta"], direct["gu_meta"])
    assert np.array_equal(transcoded["dn_meta"], direct["dn_meta"])
    assert np.array_equal(transcoded["gu"], direct["gu"])
    assert np.array_equal(transcoded["dn"], direct["dn"])

    # Verify every offset is 64-byte aligned
    for meta_arr in (gum_u32, dnm_u32):
        for col in (1, 2, 3):
            assert np.all((meta_arr[:, :, :, col] % 64) == 0)

    # A half-written image doesn't hide the whole EP4 files beside it; without them the error names the file.
    import tt_strata.kernels.strata_moe_tp4i as tp4i

    monkeypatch.setattr(tp4i, "upload_packed_layer", lambda device, packed, **kw: packed)
    from tt_strata import kernels

    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(_dram_banks=lambda device, most: banks), raising=False)
    load = dict(H=H, I_full=I_full, E=E, chips=chips, dn_cpb=dn_cpb, act_mode="clamped_relu2", tp4i_prefix=out_pref)
    image = Path(f"{out_pref}.bh_tp4i.bin")
    whole = image.read_bytes()
    image.write_bytes(whole[: len(whole) // 2])
    loaded = tp4i.pack_layer_tp4i_from_mixed_store(None, ep4_slice_prefixes=slice_prefixes, **load)
    assert all(np.array_equal(loaded[k], direct[k]) for k in ("gu", "gu_meta", "dn", "dn_meta"))
    assert "using EP4" in capsys.readouterr().out
    with pytest.raises(ValueError, match="expected .* bytes, found"):
        tp4i.pack_layer_tp4i_from_mixed_store(None, ep4_slice_prefixes=None, **load)
    image.write_bytes(whole + bytes(64))  # padding at the end is no damage
    assert np.array_equal(tp4i.pack_layer_tp4i_from_mixed_store(None, ep4_slice_prefixes=None, **load)["gu"], direct["gu"])


def test_sidecar_write_read_roundtrip_and_replication_exact(tmp_path: Path):
    H, I_full, E_src, E_full, chips, banks, dn_cpb = 512, 2048, 8, 24, 4, 8, 2
    codecs_src = [CODEC_S2K if e % 2 == 0 else CODEC_S3K for e in range(E_src)]
    gu_src, dn_src = _make_random_strata_experts(E_src, H, I_full, codecs_src, act_mode="clamped_relu2", seed=99)

    rep_tp = build_tp4i_rank_buffers(
        gu_src,
        dn_src,
        H=H,
        I_full=I_full,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="clamped_relu2",
        replicate_to=E_full,
        workers=1,
    )
    full_tp = build_tp4i_rank_buffers(
        gu_src * 3,
        dn_src * 3,
        H=H,
        I_full=I_full,
        chips=chips,
        banks=banks,
        dn_cpb=dn_cpb,
        act_mode="clamped_relu2",
        workers=1,
    )
    assert np.array_equal(rep_tp["gu"], full_tp["gu"])
    assert np.array_equal(rep_tp["gu_meta"], full_tp["gu_meta"])
    assert np.array_equal(rep_tp["dn"], full_tp["dn"])
    assert np.array_equal(rep_tp["dn_meta"], full_tp["dn_meta"])

    pref = tmp_path / "layer_rep.mckp"
    write_tp4i_sidecar(pref, rep_tp)
    loaded = read_tp4i_sidecar(pref)
    assert np.array_equal(loaded["gu"], rep_tp["gu"])
    assert np.array_equal(loaded["dn"], rep_tp["dn"])
    assert loaded["meta"]["sharding"] == "tp4_i"
    assert loaded["meta"]["E_loc"] == E_full


def test_strata_moe_disables_mckp_balance_for_tp4i():
    root = Path(__file__).resolve().parents[1]
    cand_a = root / "tt-strata/tt_strata/kernels/strata_moe.py"
    cand_b = root / "tt_strata/kernels/strata_moe.py"
    strata_moe_path = cand_a if cand_a.is_file() else cand_b
    src = strata_moe_path.read_text()
    assert 'P.get("sharding", "ep") != "tp4_i"' in src
    assert "def pack_layer_tp4i_from_mixed_store(" in src


def test_bench_case_parser_routing_and_gates(tmp_path: Path):
    assert parse_mesh_arg("1x4") == (1, 4)
    with pytest.raises(ValueError):
        parse_mesh_arg("2x2")

    flash = parse_case_spec("flash_s2k:1536:7168:512:10", chips=4)
    assert (flash.H, flash.I_full, flash.E, flash.k) == (1536, 7168, 512, 10)
    assert flash.codec == CODEC_S2K
    assert flash.act_mode == "clamped_relu2"
    assert flash.n_ep_slices == 4
    assert flash.gu_exp_cpb_tp4i == 5
    assert flash.dn_cpb == 6
    assert (flash.go_us, flash.stop_us) == (480.0, 560.0)

    glm53 = parse_case_spec("glm53_s3k:4096:2048:288:8", chips=4)
    assert (glm53.H, glm53.I_full, glm53.E, glm53.k) == (4096, 2048, 288, 8)
    assert glm53.codec == CODEC_S3K
    assert glm53.act_mode == "swiglu"
    assert glm53.n_ep_slices == 1
    assert glm53.gu_exp_cpb_ep == 4
    assert glm53.gu_exp_cpb_tp4i == 8
    assert glm53.dn_cpb == 10
    assert (glm53.go_us, glm53.stop_us) == (255.0, 290.0)

    # Sublayer auto-resolution and CLI edge guards (P1-6, P2-1, P2-3)
    assert resolve_store_sublayer(tmp_path, flash, None) == 5
    assert resolve_store_sublayer(tmp_path, glm53, None) == 3
    assert resolve_store_sublayer(tmp_path, flash, 9) == 9
    (tmp_path / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "M-M-M*EM"}))
    assert resolve_store_sublayer(tmp_path, flash, None) == 5

    assert validate_e_unique(16, E=512, chips=4, banks=8) == 16
    with pytest.raises(ValueError, match="divisible"):
        validate_e_unique(10, E=512, chips=4, banks=8)
    with pytest.raises(ValueError, match="E // chips >= k"):
        generate_routing_draws(16, 8, 4, chips=4, mode="worst", seed=0)

    with pytest.raises(ValueError, match="must be in 1..min"):
        parse_case_spec("flash_s2k:1536:7168:512:17")
    with pytest.raises(ValueError, match="n_ep_slices=0"):
        parse_case_spec("flash_s2k:1536:7168:512:10:s2k:clamped_relu2:0")

    ep_like = [{"E": 512, "banks": 8, "per_chip_bytes": 1000} for _ in range(4)]
    tp_like = [{"E": 512, "banks": 8, "meta_bytes": 512 * 8 * 128, "per_chip_bytes": 4000 + 512 * 8 * 128}]
    ep_tot, ep_meta = _layer_bytes_with_meta(ep_like)
    tp_tot, tp_meta = _layer_bytes_with_meta(tp_like)
    assert ep_meta == 4 * 512 * 8 * 128 and tp_meta == 512 * 8 * 128
    assert ep_tot - tp_tot == 3 * 512 * 8 * 128

    ids_bal, w_bal, load_bal = generate_routing_draws(512, 10, 32, chips=4, mode="balanced", seed=1)
    assert np.all(load_bal == 3)  # ceil(10 / 4) = 3
    assert np.all(ids_bal[:, 10:] == 0xFFFF)
    assert np.allclose(w_bal[:, :10].sum(axis=1), 1.0, atol=1e-5)

    _, _, load_worst = generate_routing_draws(512, 10, 16, chips=4, mode="worst", seed=2)
    assert np.all(load_worst == 10)

    assert evaluate_gate(flash, ep_us=740.0, tp4i_us=450.0, max_abs_diff=1e-3, min_pcc=1.0)["verdict"] == "GO"
    assert evaluate_gate(flash, ep_us=740.0, tp4i_us=510.0, max_abs_diff=1e-3, min_pcc=1.0)["verdict"] == "BORDERLINE"
    assert evaluate_gate(flash, ep_us=740.0, tp4i_us=580.0, max_abs_diff=1e-3, min_pcc=1.0)["verdict"] == "STOP"
    assert evaluate_gate(flash, ep_us=740.0, tp4i_us=400.0, max_abs_diff=5e-2, min_pcc=1.0)["verdict"] == "STOP"
    assert evaluate_gate(flash, ep_us=740.0, tp4i_us=400.0, max_abs_diff=1e-3, min_pcc=0.99)["verdict"] == "STOP"


def test_nemochonk_sharding_switch_default_and_validation(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STRATA_MOE_SHARDING", raising=False)
    assert _resolve_expert_sharding(None) == "ep"
    assert _resolve_expert_sharding(None, moe_mode="strata", chips=4) == "tp4_i"
    assert _resolve_expert_sharding(None, moe_mode="strata", chips=1) == _resolve_expert_sharding(None, moe_mode="nano_bfp8", chips=4) == "ep"
    assert _resolve_expert_sharding("ep", moe_mode="strata", chips=4) == "ep"
    monkeypatch.setenv("STRATA_MOE_SHARDING", "tp4_i")
    assert _resolve_expert_sharding(None) == "tp4_i"
    assert _resolve_expert_sharding("ep") == "ep"

    exp_dir = tmp_path / "experts"
    exp_dir.mkdir()
    (tmp_path / "params.json").write_text(
        json.dumps(
            {
                "hybrid_layer_pattern": "M-ME",
                "moe": {
                    "expert_latent_dim": 1536,
                    "expert_hidden_dim": 7168,
                    "num_experts": 512,
                },
            }
        )
    )
    store = NemoChonkStore(tmp_path)
    sub = store.blocks[1]["mixer_idx"]
    assert sub == 2
    assert store.has_tp4i(sub) is False

    # Default EP does nothing even if no expert files exist
    validate_expert_sharding(store, chips=4, expert_sharding="ep", moe_mode="strata")

    # TP4_I rejects chips != 4, nano_bfp8, or missing sidecars
    with pytest.raises(ContextLimitError, match="--chips 4"):
        validate_expert_sharding(store, chips=1, expert_sharding="tp4_i", moe_mode="strata")
    with pytest.raises(ContextLimitError, match="strata"):
        validate_expert_sharding(store, chips=4, expert_sharding="tp4_i", moe_mode="nano_bfp8")
    with pytest.raises(ContextLimitError, match="neither"):
        validate_expert_sharding(store, chips=4, expert_sharding="tp4_i", moe_mode="strata")

    # Accepts when 4 EP4 slice files exist (auto-transcode path)
    for s in range(4):
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep4.json").write_text("{}")
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep4.bin").write_bytes(b"\x00")
    validate_expert_sharding(store, chips=4, expert_sharding="tp4_i", moe_mode="strata")

    # Also accepts when prepacked .bh_tp4i files exist (exercising NemoChonkStore.has_tp4i)
    for s in range(4):
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep4.json").unlink()
        (exp_dir / f"layer_{sub:02d}_s{s}.mckp.bh_ep4.bin").unlink()
    (exp_dir / f"layer_{sub:02d}.mckp.bh_tp4i.json").write_text("{}")
    (exp_dir / f"layer_{sub:02d}.mckp.bh_tp4i.bin").write_bytes(b"\x00")
    assert store.has_tp4i(sub) is True
    validate_expert_sharding(store, chips=4, expert_sharding="tp4_i", moe_mode="strata")
