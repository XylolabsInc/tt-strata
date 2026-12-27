# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for the calibrated S2_K / S3_K packer path: codec range, bf16-exact scales, the RTN guard,
and bit-exact round trips through the unchanged Blackhole bank layout."""

import pytest
import torch

from tt_strata.format.strata_calib import (
    CODE_LEVELS,
    bf16_exact,
    calibrate_strata_codes,
    dequant,
    row_loss,
    rtn_packer_codes,
)
from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    TILE,
    _to_faces,
    dequantize_strata_codes,
    fwht128,
    pack_scales_compact_bank,
    pack_strata_bank_codes,
    quantize_to_strata_codes,
)


def _unpack_strata_bank_codes(w_bytes, h_bytes, k, n, codec):
    """Inverse of pack_strata_bank_codes, written from its loop structure (test oracle)."""
    kt, bnc = k // TILE, n // TILE
    n_full16, rem16 = kt // 16, kt % 16
    n_full32, has_half16 = kt // 32, (kt // 16) & 1
    words = w_bytes.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    lo = torch.zeros((kt, bnc, 1024), dtype=torch.int64)
    pos = 0
    for t in range(n_full16):
        for c in range(bnc):
            wd = words[pos : pos + 1024]
            pos += 1024
            for j in range(16):
                lo[t * 16 + j, c] = (wd >> (2 * j)) & 3
    if rem16:
        c_per = 16 // rem16
        for c in range(bnc):
            t, k0 = c // c_per, (c % c_per) * rem16
            wd = words[pos + t * 1024 : pos + (t + 1) * 1024]
            for j in range(rem16):
                lo[n_full16 * 16 + j, c] = (wd >> (2 * (k0 + j))) & 3
    f = lo
    if codec == CODEC_S3K:
        hw = h_bytes.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        hi = torch.zeros_like(lo)
        pos = 0
        for t in range(n_full32):
            for c in range(bnc):
                wd = hw[pos : pos + 1024]
                pos += 1024
                for j in range(32):
                    hi[t * 32 + j, c] = (wd >> j) & 1
        if has_half16:
            n_half = (bnc + 1) // 2
            for c in range(bnc):
                wd = hw[pos + (c >> 1) * 1024 : pos + ((c >> 1) + 1) * 1024]
                for j in range(16):
                    hi[n_full32 * 32 + j, c] = (wd >> ((c & 1) * 16 + j)) & 1
            pos += n_half * 1024
        if rem16:
            c_per = 32 // rem16
            for c in range(bnc):
                t, h0 = c // c_per, (c % c_per) * rem16
                wd = hw[pos + t * 1024 : pos + (t + 1) * 1024]
                for j in range(rem16):
                    hi[n_full16 * 16 + j, c] = (wd >> (h0 + j)) & 1
        f = lo | (hi << 2)
    # Undo _to_faces: [KT, bnc, 1024] -> [K, N]
    return (
        f.reshape(kt, bnc, 2, 2, 16, 16)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(kt, bnc, 32, 32)
        .permute(0, 2, 1, 3)
        .reshape(k, n)
    )


def _problem(b, n, k, seed=0, n_tok=None):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((b, n, k), generator=g) * 0.02
    n_tok = n_tok or 4 * k
    # Correlated, anisotropic inputs, like real activations after the latent projection.
    mix = torch.randn((b, k, k), generator=g) / k**0.5
    gain = torch.exp(torch.randn((b, 1, k), generator=g))
    x = torch.randn((b, n_tok, k), generator=g) @ mix * gain
    x = fwht128(x)
    h = torch.bmm(x.transpose(1, 2), x) / n_tok
    return fwht128(w), h


@pytest.mark.parametrize("code", [CODEC_S2K, CODEC_S3K])
def test_calibrated_codes_are_wire_valid_and_beat_rtn(code):
    w, h = _problem(3, 64, 256, seed=1)
    q, s, info = calibrate_strata_codes(w, h, code, cd_sweeps=2)
    lv = CODE_LEVELS[code]
    assert q.dtype == torch.int8 and q.shape == w.shape
    assert int(q.min()) >= 0 and int(q.max()) <= lv
    assert s.shape == (3, 64, 256 // 64)
    assert torch.equal(s, bf16_exact(s)) and bool((s > 0).all())
    # Guard: never worse than the packer's RTN under the same Hessian, and clearly better on average.
    assert bool((info["final"] <= info["rtn"] * (1 + 1e-9)).all())
    assert float(info["final"].sum() / info["rtn"].sum()) < 0.8
    # The reported loss is the loss of what is returned.
    rec = dequant(q, s, code)
    assert torch.allclose(row_loss(w - rec, h), info["final"], rtol=1e-4, atol=1e-12)
    # The device-side reference dequantizer agrees exactly with the reconstruction.
    for i in range(q.shape[0]):
        assert torch.equal(dequantize_strata_codes(q[i], s[i], code), rec[i])


@pytest.mark.parametrize("code", [CODEC_S2K, CODEC_S3K])
@pytest.mark.parametrize("k", [768, 1024])
def test_bank_layout_round_trip_is_bit_exact(code, k):
    n = 64
    w, h = _problem(1, n, k, seed=2, n_tok=2 * k)
    q, s, _ = calibrate_strata_codes(w, h, code, passes=1, refit_sweeps=1, cd_sweeps=1)
    q_kn = q[0].T.contiguous()
    wb, hb = pack_strata_bank_codes(q_kn, code)
    assert (hb is None) == (code == CODEC_S2K)
    back = _unpack_strata_bank_codes(wb, hb, k, n, code)
    assert torch.equal(back, q_kn.to(torch.int64))
    sb = pack_scales_compact_bank(s[0])
    assert sb.numel() == n * (k // 64) * 2
    # Compact scales are bf16; bf16-exact inputs survive the cast bit for bit.
    assert torch.equal(s[0].to(torch.bfloat16).float(), s[0])


def test_rtn_packer_codes_matches_fast_path_rounding():
    w, _ = _problem(2, 32, 256, seed=3)
    for code in (CODEC_S2K, CODEC_S3K):
        q, s = rtn_packer_codes(w, code)
        assert torch.equal(s, bf16_exact(s))
        assert int(q.max()) <= CODE_LEVELS[code]
        for i in range(w.shape[0]):
            q_ref, s_ref = quantize_to_strata_codes(w[i], code)
            assert torch.equal(q[i].to(torch.int64), q_ref.to(torch.int64))
            assert torch.equal(s[i], s_ref.to(torch.bfloat16).float())


def test_identity_hessian_never_loses_to_rtn_mse():
    torch.manual_seed(4)
    w = fwht128(torch.randn(2, 48, 384) * 0.05)
    h = torch.eye(384).expand(2, -1, -1).contiguous()
    q, s, info = calibrate_strata_codes(w, h, CODEC_S2K)
    q0, s0 = rtn_packer_codes(w, CODEC_S2K)
    mse_rtn = (w - dequant(q0, s0, CODEC_S2K)).square().sum(-1)
    mse = (w - dequant(q, s, CODEC_S2K)).square().sum(-1)
    assert bool((mse <= mse_rtn * (1 + 1e-6)).all())


def test_dead_columns_and_empty_hessians_are_handled():
    w, h = _problem(2, 32, 256, seed=5)
    h[0, :, :64] = 0
    h[0, :64, :] = 0
    h[1] = 0
    q, s, info = calibrate_strata_codes(w, h, CODEC_S3K, passes=1, cd_sweeps=1)
    assert bool(torch.isfinite(info["final"]).all())
    assert int(q.max()) <= 7 and bool((s > 0).all())


def _mxfp4_random(rows, cols, gen):
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(118, 124, (rows, cols // 32), dtype=torch.uint8, generator=gen)
    return w, s


def _store_from(fn, raw, E, I_full, H):
    """Build a strata-calib store for one sublayer from fn(w_float [N, K], code) -> (q, s)."""
    from tt_strata.format.strata_calib import CALIB_STORE_FORMAT, pack_codes
    from tt_strata.packers.pack_nemochonk_flash import unpack_mxfp4

    st = {"format": CALIB_STORE_FORMAT, "mixer_sub": 3, "w1": {"shape": (I_full, H)}, "w2": {"shape": (H, I_full)}}
    for proj, (n, k) in (("w1", (I_full, H)), ("w2", (H, I_full))):
        for code in (CODEC_S2K, CODEC_S3K):
            qs, ss = [], []
            for e in range(E):
                w = unpack_mxfp4(raw[f"layers.3.experts.{e}.{proj}.weight"], raw[f"layers.3.experts.{e}.{proj}.weight_scale"])
                q, s = fn(w, code)
                qs.append(pack_codes(q, code))
                ss.append(s.to(torch.bfloat16))
            st[proj][code] = {"q": torch.stack(qs), "s": torch.stack(ss)}
    return st


def test_packer_calib_store_is_layout_identical_to_fast_path(tmp_path):
    """A store holding the fast path's own codes must give byte-identical bank files: the calibrated path
    changes codes and scales only, never the layout or metadata."""
    from tt_strata.packers.pack_nemochonk_flash import pack_moe_sublayer_ep4
    from tt_strata.format.tensix_format import fwht128_and_quantize_strata

    E, H, I_full, n_slices = 8, 256, 1024, 2
    gen = torch.Generator().manual_seed(7)
    raw = {}
    for e in range(E):
        raw[f"layers.3.experts.{e}.w1.weight"], raw[f"layers.3.experts.{e}.w1.weight_scale"] = _mxfp4_random(I_full, H, gen)
        raw[f"layers.3.experts.{e}.w2.weight"], raw[f"layers.3.experts.{e}.w2.weight_scale"] = _mxfp4_random(H, I_full, gen)
    codecs = [CODEC_S2K, CODEC_S3K] * (E // 2)
    codecs_dn = [CODEC_S3K, CODEC_S2K] * (E // 2)
    kw = dict(H=H, I_full=I_full, n_slices=n_slices, E=E, chips=1, banks=8, dn_cpb=1, workers=2, resume=False)

    a = tmp_path / "rtn"
    pack_moe_sublayer_ep4(None, 3, codecs, a, prefetched=dict(raw), codecs_dn=codecs_dn, **kw)
    store = _store_from(lambda w, c: fwht128_and_quantize_strata(w, c), raw, E, I_full, H)
    b = tmp_path / "store"
    pack_moe_sublayer_ep4(None, 3, codecs, b, prefetched=dict(raw), codecs_dn=codecs_dn, calib_store=store, **kw)
    for s in range(n_slices):
        fa = (a / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        fb = (b / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        assert fa == fb, f"slice {s} differs"


def test_packer_writes_calibrated_codes(tmp_path):
    """Calibrated codes reach the bank files: same size as RTN, different bytes, valid metadata codecs."""
    import json

    from tt_strata.packers.pack_nemochonk_flash import pack_moe_sublayer_ep4

    E, H, I_full, n_slices = 4, 256, 1024, 2
    gen = torch.Generator().manual_seed(8)
    raw = {}
    for e in range(E):
        raw[f"layers.3.experts.{e}.w1.weight"], raw[f"layers.3.experts.{e}.w1.weight_scale"] = _mxfp4_random(I_full, H, gen)
        raw[f"layers.3.experts.{e}.w2.weight"], raw[f"layers.3.experts.{e}.w2.weight_scale"] = _mxfp4_random(H, I_full, gen)

    def cal(w, c):
        x = torch.randn((4 * w.shape[1], w.shape[1]), generator=gen)
        xr = fwht128(x)
        q, s, _ = calibrate_strata_codes(fwht128(w), xr.T @ xr / x.shape[0], c, passes=1, cd_sweeps=1)
        return q, s

    codecs = [CODEC_S2K] * E
    kw = dict(H=H, I_full=I_full, n_slices=n_slices, E=E, chips=1, banks=8, dn_cpb=1, workers=2, resume=False)
    a = tmp_path / "rtn"
    pack_moe_sublayer_ep4(None, 3, codecs, a, prefetched=dict(raw), **kw)
    b = tmp_path / "cal"
    pack_moe_sublayer_ep4(None, 3, codecs, b, prefetched=dict(raw), calib_store=_store_from(cal, raw, E, I_full, H), **kw)
    for s in range(n_slices):
        fa = (a / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        fb = (b / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        assert len(fa) == len(fb) and fa != fb
        ja = json.loads((a / "experts" / f"layer_03_s{s}.mckp.bh_ep1.json").read_text())
        jb = json.loads((b / "experts" / f"layer_03_s{s}.mckp.bh_ep1.json").read_text())
        assert (ja.pop("calibrated"), jb.pop("calibrated")) == (False, True)
        ja.pop("calib_sha256"), jb.pop("calib_sha256")
        assert ja == jb
        mj = json.loads((b / "experts" / f"layer_03_s{s}.mckp.json").read_text())
        assert mj["calibrated"] is True and mj["codecs_dn"] == codecs


def test_budget_plan_fits_and_is_near_optimal():
    import itertools

    import numpy as np

    from tt_strata.quant.strata_alloc import solve_budget_plan

    rng = np.random.default_rng(0)
    for trial in range(20):
        n, k = 6, 4
        costs = np.sort(rng.integers(1, 10, size=(n, k)), axis=1).astype(float)
        errs = np.sort(rng.random((n, k)), axis=1)[:, ::-1].copy()
        budget = float(costs[:, 0].sum() + rng.integers(0, 20))
        choice, info = solve_budget_plan(costs, errs, budget)
        assert info["bytes"] <= budget + 1e-9
        best = min(
            sum(errs[i, c[i]] for i in range(n))
            for c in itertools.product(range(k), repeat=n)
            if sum(costs[i, c[i]] for i in range(n)) <= budget
        )
        assert info["err"] <= best + errs.max() + 1e-12


def test_calib_store_subset_lookup():
    from tt_strata.format.strata_calib import CALIB_STORE_FORMAT, calib_expert_codes, pack_codes

    gen = torch.Generator().manual_seed(9)
    n, k = 32, 128
    q = torch.randint(0, 8, (3, n, k), generator=gen)
    s = bf16_exact(torch.rand((3, n, k // 64), generator=gen) + 0.1)
    st = {
        "format": CALIB_STORE_FORMAT, "mixer_sub": 0, "w1": {"shape": (n, k),
        CODEC_S3K: {"q": torch.stack([pack_codes(x, CODEC_S3K) for x in q]), "s": s.to(torch.bfloat16),
                    "experts": torch.tensor([2, 5, 9])}},
    }
    qq, ss = calib_expert_codes(st, "w1", CODEC_S3K, 5)
    assert torch.equal(qq.long(), q[1]) and torch.equal(ss, s[1])
    with pytest.raises(KeyError):
        calib_expert_codes(st, "w1", CODEC_S3K, 4)


def test_calibrated_store_end_to_end_beats_rtn_pack(tmp_path):
    """Hessians -> build_calib_store -> pack_moe_sublayer_ep4: the packed experts carry the calibrated codes, with
    the same file sizes as the RTN pack and a lower Hessian loss than the RTN fast path for every expert."""
    from tt_strata.format.strata_calib import calib_expert_codes
    from tt_strata.format.tensix_format import fwht128_and_quantize_strata
    from tt_strata.packers.pack_nemochonk_flash import pack_moe_sublayer_ep4, unpack_mxfp4
    from tt_strata.quant.calib_store import build_calib_store, rotate_hessian

    E, H, I_full, n_slices = 4, 256, 1024, 2
    gen = torch.Generator().manual_seed(11)
    raw = {}
    for e in range(E):
        raw[f"layers.3.experts.{e}.w1.weight"], raw[f"layers.3.experts.{e}.w1.weight_scale"] = _mxfp4_random(I_full, H, gen)
        raw[f"layers.3.experts.{e}.w2.weight"], raw[f"layers.3.experts.{e}.w2.weight_scale"] = _mxfp4_random(H, I_full, gen)
    w1 = torch.stack([unpack_mxfp4(raw[f"layers.3.experts.{e}.w1.weight"], raw[f"layers.3.experts.{e}.w1.weight_scale"]) for e in range(E)])
    w2 = torch.stack([unpack_mxfp4(raw[f"layers.3.experts.{e}.w2.weight"], raw[f"layers.3.experts.{e}.w2.weight_scale"]) for e in range(E)])

    def hess(k):
        x = torch.randn((E, 3 * k, k), generator=gen) * torch.exp(torch.randn((E, 1, k), generator=gen))
        return torch.bmm(x.transpose(1, 2), x) / x.shape[1]

    h1, h2 = hess(H), hess(I_full)
    codecs = [CODEC_S2K, CODEC_S3K, CODEC_S2K, CODEC_S2K]
    codecs_dn = [CODEC_S2K, CODEC_S2K, CODEC_S3K, CODEC_S2K]
    store = build_calib_store(3, w1, w2, h1, h2, {"w1": [1], "w2": [2]}, chunk=2, w2_slice=512, passes=1, cd_sweeps=1)
    kw = dict(H=H, I_full=I_full, n_slices=n_slices, E=E, chips=1, banks=8, dn_cpb=1, workers=2, resume=False)
    a, b = tmp_path / "rtn", tmp_path / "cal"
    pack_moe_sublayer_ep4(None, 3, codecs, a, prefetched=dict(raw), codecs_dn=codecs_dn, **kw)
    pack_moe_sublayer_ep4(None, 3, codecs, b, prefetched=dict(raw), codecs_dn=codecs_dn, calib_store=store, **kw)
    for s in range(n_slices):
        fa = (a / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        fb = (b / "experts" / f"layer_03_s{s}.mckp.bh_ep1.bin").read_bytes()
        assert len(fa) == len(fb) and fa != fb
    for e in range(E):
        for proj, w, h, cd in (("w1", w1, h1, codecs[e]), ("w2", w2, h2, codecs_dn[e])):
            wr, hr = fwht128(w[e]), rotate_hessian(h[e : e + 1])
            q, sc = calib_expert_codes(store, proj, cd, e)
            q0, s0 = fwht128_and_quantize_strata(w[e], cd)
            lc = row_loss((wr - dequant(q, sc, cd)).unsqueeze(0), hr).sum()
            l0 = row_loss((wr - dequant(q0, bf16_exact(s0), cd)).unsqueeze(0), hr).sum()
            assert float(lc) < float(l0), (e, proj, float(lc), float(l0))


def test_resume_refuses_layers_packed_from_other_codes(tmp_path, monkeypatch, capsys):
    """--calib-codes on a finished RTN pack must not skip its layers and call them calibrated."""
    import json
    import sys

    from tt_strata.format.tensix_format import fwht128_and_quantize_strata
    from tt_strata.packers import pack_nemochonk_flash as pk

    E, H, I_full = 4, 256, 1024
    gen = torch.Generator().manual_seed(9)
    raw = {}
    for e in range(E):
        raw[f"layers.3.experts.{e}.w1.weight"], raw[f"layers.3.experts.{e}.w1.weight_scale"] = _mxfp4_random(I_full, H, gen)
        raw[f"layers.3.experts.{e}.w2.weight"], raw[f"layers.3.experts.{e}.w2.weight_scale"] = _mxfp4_random(H, I_full, gen)
    out, codes = tmp_path / "out", tmp_path / "codes"
    kw = dict(H=H, I_full=I_full, n_slices=2, E=E, chips=1, banks=8, dn_cpb=1, workers=2, resume=False)
    pk.pack_moe_sublayer_ep4(None, 3, [CODEC_S2K] * E, out, prefetched=dict(raw), **kw)
    params = {"hybrid_layer_pattern": "M-MME", "moe": {"num_experts": E, "expert_latent_dim": H, "expert_hidden_dim": I_full}}
    for name, text in (("params.json", json.dumps(params)), ("tekken.json", "{}"), ("LICENSE.md", "")):
        (out / name).write_text(text)
    codes.mkdir()
    store = _store_from(lambda w, c: fwht128_and_quantize_strata(w, c), raw, E, I_full, H)
    torch.save(store, codes / "codes_s03.pt")
    monkeypatch.setattr(pk, "ShardSource", lambda **_: None)
    monkeypatch.setattr(pk.shutil, "disk_usage", lambda _: type("U", (), {"free": 1 << 40})())

    def run(*extra):
        argv = ["pack", "--out-dir", str(out), "--skip-dense", "--chips", "1", "--n-slices", "2", "--dn-cpb", "1", "--workers", "2"]
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        pk.main()
        return json.loads((out / "experts/layer_03_s0.mckp.json").read_text())

    for bad in ((), ("--rtn", "--calib-codes", str(codes)), ("--calib-codes", str(tmp_path / "typo"))):
        with pytest.raises(SystemExit) as stop:
            run(*bad)
        assert stop.value.code == 2 and "--calib-codes" in capsys.readouterr().err
    assert run("--rtn")["calibrated"] is False  # the same request resumes
    with pytest.raises(ValueError, match="other codes"):
        run("--calib-codes", str(codes))
    image = out / "experts/layer_03_s0.mckp.bh_ep1.json"
    new = image.read_text()
    image.write_text(json.dumps({k: v for k, v in json.loads(new).items() if k != "codecs"}))
    with pytest.raises(ValueError, match="does not record"):
        run("--calib-codes", str(codes))
    assert run("--rtn")["calibrated"] is False  # an old RTN pack still resumes
    image.write_text(new)
    first = run("--calib-codes", str(codes), "--no-resume")
    assert first["calibrated"] and first["calib_sha256"]
    assert run("--calib-codes", str(codes)) == first
    # A second chip count shares the manifest, but its image still holds the RTN codes.
    pk.pack_moe_sublayer_ep4(None, 3, [CODEC_S2K] * E, tmp_path / "two", prefetched=dict(raw), **{**kw, "chips": 2})
    for f in (tmp_path / "two/experts").glob("*.bh_ep2.*"):
        (out / "experts" / f.name).write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match="other codes"):
        run("--calib-codes", str(codes), "--chips", "2")
    with pytest.raises(ValueError, match="other codes"):
        run("--rtn")
    torch.save({**store, "source": "org/other@1"}, codes / "codes_s03.pt")
    with pytest.raises(ValueError, match="calibrated from"):
        run("--calib-codes", str(codes), "--no-resume")


def test_expert_choice_is_checked_before_any_download_or_write(tmp_path, monkeypatch):
    """No expert mode: stop before the download. A missing store: stop before the dense store is packed."""
    import json
    import sys

    import huggingface_hub

    from tt_strata.packers import pack_nemochonk_flash as pk

    def fail(*_, **__):
        raise AssertionError("reached too early")

    out, codes = tmp_path / "out", tmp_path / "codes"
    codes.mkdir()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    monkeypatch.setattr(sys, "argv", ["pack", "--repo", "org/a", "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        pk.main()
    assert not out.exists()

    params = {"hybrid_layer_pattern": "M-MME", "moe": {"num_experts": 4, "expert_latent_dim": 256, "expert_hidden_dim": 1024}}
    files = {"params.json": json.dumps(params).encode(), "tekken.json": b"{}", "LICENSE.md": b""}
    monkeypatch.setattr(pk, "ShardSource", lambda **_: type("S", (), {"read_bytes": staticmethod(files.__getitem__)})())
    monkeypatch.setattr(pk, "pack_dense_store", fail)
    monkeypatch.setattr(sys, "argv", ["pack", "--src-dir", str(tmp_path), "--out-dir", str(out), "--calib-codes", str(codes)])
    with pytest.raises(FileNotFoundError, match=r"sublayers \[3\]"):
        pk.main()

    dense = []
    monkeypatch.setattr(pk, "pack_dense_store", lambda *a, **k: dense.append(1))
    monkeypatch.setattr(sys, "argv", ["pack", "--src-dir", str(tmp_path), "--out-dir", str(out), "--only-dense"])
    pk.main()  # the dense part alone needs no expert mode
    assert dense == [1] and not (out / "experts").exists()


def _wave2_qwen3_meta(meta):
    import json

    meta.mkdir()
    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 32,
        "num_experts_per_tok": 2,
        "vocab_size": 128,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "norm_topk_prob": True,
        "rope_theta": 10000,
    }
    names = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]
    for layer in range(2):
        pre = f"model.layers.{layer}."
        names += [pre + n for n in ("input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight")]
        names += [pre + f"self_attn.{p}_proj.weight" for p in "qkvo"]
        names += [pre + f"self_attn.{p}_norm.weight" for p in "qk"]
        names += [pre + f"mlp.experts.{e}.{p}_proj.weight" for e in range(32) for p in ("gate", "up", "down")]
    (meta / "config.json").write_text(json.dumps(cfg))
    (meta / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, "part0.safetensors")})
    )
    return meta


@pytest.mark.parametrize(
    "module_name, make_argv, dry_run_flag, calib_flag",
    [
        (
            "tt_strata.packers.pack_glm53_mckp",
            lambda out, tmp: ["--out-store", str(out), "--dl-tmp", str(tmp / "dl")],
            "--dry-run",
            "--calib-codes",
        ),
        ("tt_strata.packers.pack_intellect4", lambda out, tmp: ["--out", str(out)], None, None),
        (
            "tt_strata.packers.pack_ling32_flash",
            lambda out, tmp: ["--out-dir", str(out), "--dl-dir", str(tmp / "dl"), "--so", str(tmp / "missing.so")],
            None,
            None,
        ),
        ("tt_strata.packers.pack_ling32_air", lambda out, tmp: ["--out-store", str(out)], None, None),
        ("tt_strata.packers.pack_muse_glimmer", lambda out, tmp: ["--out", str(out)], None, None),
        (
            "tt_strata.packers.pack_qwen38_full",
            lambda out, tmp: ["--store", str(out), "--reuse-dir", str(tmp / "reuse"), "--dl-tmp", str(tmp / "dl")],
            None,
            None,
        ),
        ("tt_strata.packers.transcode_ling32_strata", lambda out, tmp: ["--out-store", str(out)], "--dry-run", None),
        (
            "tt_strata.wave2.run_stream_pack",
            lambda out, tmp: ["--model", "qwen3_235b", "--out", str(out), "--delete-raw-shards"],
            "--plan",
            None,
        ),
    ],
)
def test_packers_require_rtn_before_writing(
    tmp_path, monkeypatch, capsys, module_name, make_argv, dry_run_flag, calib_flag
):
    """Every changed packer refuses uncalibrated runs before writing, and allows dry-run modes without --rtn."""
    import importlib
    import sys

    mod = importlib.import_module(module_name)
    out = tmp_path / "out"
    base = make_argv(out, tmp_path)

    def run(*extra):
        monkeypatch.setattr(sys, "argv", [module_name, *base, *extra])
        return mod.main()

    with pytest.raises(SystemExit) as stop:
        run()
    assert stop.value.code == 2 and "--rtn" in capsys.readouterr().err
    assert not out.exists()

    if calib_flag is not None:
        codes = tmp_path / "codes"
        codes.mkdir()
        for bad in (("--rtn", calib_flag, str(codes)), (calib_flag, str(tmp_path / "typo"))):
            with pytest.raises(SystemExit) as stop:
                run(*bad)
            assert stop.value.code == 2 and calib_flag in capsys.readouterr().err
            assert not out.exists()

    if dry_run_flag is not None:
        extra = [dry_run_flag]
        if dry_run_flag == "--plan":
            extra = ["--meta", str(_wave2_qwen3_meta(tmp_path / "meta")), "--plan"]
        assert run(*extra) in (None, 0)
        assert capsys.readouterr().out.strip().startswith("{")
        assert not out.exists()
