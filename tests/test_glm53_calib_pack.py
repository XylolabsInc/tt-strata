# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A glm5_next layer packed from a store that holds the RTN codes is byte-identical to the direct RTN pack."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors.torch import save_file

from tt_strata.format.strata_calib import CALIB_STORE_FORMAT, pack_codes
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K, fwht128, quantize_to_strata_codes
from tt_strata.packers import pack_glm53_mckp as pk


def _store(experts, codecs, layer):
    st = {"format": CALIB_STORE_FORMAT, "mixer_sub": layer, "source": "org/a@1"}
    for proj in ("w1", "w2"):
        ws = [torch.cat(x[:2]) if proj == "w1" else x[2] for x in experts.values()]
        ent = {"shape": tuple(ws[0].shape)}
        for c in (CODEC_S2K, CODEC_S3K):
            ids = [e for e, cc in enumerate(codecs) if cc == c]
            qs = [quantize_to_strata_codes(fwht128(ws[e].float()), c) for e in ids]
            ent[c] = {
                "q": torch.stack([pack_codes(q[None], c).reshape(-1) for q, _ in qs]),
                "s": torch.stack([s.to(torch.bfloat16) for _, s in qs]),
                "experts": torch.tensor(ids),
            }
        st[proj] = ent
    return st


def test_calib_pack_matches_rtn_pack(tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "H", 256)
    monkeypatch.setattr(pk, "I_MOE", 128)
    monkeypatch.setattr(pk, "E_MOE", 8)
    torch.manual_seed(0)
    experts = {e: (torch.randn(128, 256), torch.randn(128, 256), torch.randn(256, 128) * (1 + e)) for e in range(8)}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with ThreadPoolExecutor(2) as pool:
        n3, nb = pk.save_layer_mckp_pack(tmp_path / "a", 10, experts, 0.5, pool)
        meta = json.loads((tmp_path / "a/layer_10.mckp.json").read_text())
        codecs = [r["codec"] for r in meta["records"]]
        assert 0 < n3 < 8
        st = _store(experts, codecs, 10)
        assert pk.save_layer_calib_pack(tmp_path / "b", 10, st, pool) == (n3, nb)
        cal = json.loads((tmp_path / "b/layer_10.mckp.json").read_text())
        assert cal.pop("calibrated") is True and cal.pop("source") == "org/a@1" and cal == meta
        assert (tmp_path / "a/layer_10.mckp.bin").read_bytes() == (tmp_path / "b/layer_10.mckp.bin").read_bytes()
        # A prepacked image of the old codes must not survive a repack: the runner would load it.
        stale = tmp_path / "b/layer_10.mckp.bh_ep4.bin"
        stale.write_bytes(b"old")
        pk.save_layer_calib_pack(tmp_path / "b", 10, st, pool)
        assert not stale.exists()
        st["w2"][CODEC_S3K]["experts"] = st["w2"][CODEC_S3K]["experts"][:-1]
        with pytest.raises(ValueError):
            pk.save_layer_calib_pack(tmp_path / "b", 10, st, pool)


def test_calib_main_checks_every_store_before_writing(tmp_path, monkeypatch):
    for k, v in (("H", 256), ("I_MOE", 128), ("E_MOE", 8), ("FIRST_MOE_LAYER", 3), ("N_LAYERS", 5)):
        monkeypatch.setattr(pk, k, v)
    experts = {e: (torch.randn(128, 256), torch.randn(128, 256), torch.randn(256, 128)) for e in range(8)}
    codes, out = tmp_path / "codes", tmp_path / "store"
    codes.mkdir()
    codecs = [CODEC_S2K] * 4 + [CODEC_S3K] * 4
    argv = ["--calib-codes", str(codes), "--out-store", str(out), "--workers", "2", "--repo"]
    torch.save(_store(experts, codecs, 3), codes / "codes_s03.pt")
    with pytest.raises(FileNotFoundError):
        pk.main([*argv, "org/a"])
    assert not out.exists()
    torch.save(_store(experts, codecs, 4), codes / "codes_s04.pt")
    with pytest.raises(ValueError, match="calibrated from"):
        pk.main([*argv, "org/b"])
    assert not out.exists()
    pk.main([*argv, "org/a"])
    packed = {p: p.read_bytes() for p in (out / "experts").glob("*.mckp.bin")}
    assert len(packed) == 2

    # The upstream run that adds the dense layers must leave the calibrated experts alone.
    src, pre = tmp_path / "src", pk.PREFIX
    src.mkdir()
    tensors = {f"{pre}embed_tokens.weight": torch.zeros(4, 256), "lm_head.weight": torch.zeros(4, 256)}
    for lay in range(5):
        tensors[f"{pre}layers.{lay}.input_layernorm.weight"] = torch.full((256,), float(lay))
    for e in range(8):
        for proj, shape in (("gate_proj", (128, 256)), ("up_proj", (128, 256)), ("down_proj", (256, 128))):
            name = f"{pre}layers.3.mlp.experts.{e}.{proj}.weight"
            tensors[name] = torch.ones(shape).to(torch.float8_e4m3fn)
            tensors[name + "_scale_inv"] = torch.ones(shape[0] // 128, shape[1] // 128)
    save_file(tensors, str(src / "a.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in tensors}}))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        (src / name).write_text("{}")
    rtn = ["--local-dir", str(src), "--out-store", str(out), "--workers", "2"]
    with pytest.raises(ValueError, match="was packed from org/a"):
        pk.main(rtn)
    assert not (out / "config.json").exists()  # refused before it copied the other model's metadata
    with pytest.raises(ValueError, match="calibrated experts"):
        pk.main([*rtn, "--repo", "org/a", "--experts-only"])
    pk.main([*rtn, "--repo", "org/a"])
    assert {p: p.read_bytes() for p in (out / "experts").glob("*.mckp.bin")} == packed
    assert (out / "dense/layer_04.safetensors").is_file() and (out / "dense/global.safetensors").is_file()


def test_calibrated_pack_into_a_finished_rtn_pack(tmp_path, monkeypatch):
    """No RTN byte survives: neither the layer files nor the prepacked images that the runner prefers."""
    for k, v in (("H", 256), ("I_MOE", 128), ("E_MOE", 8), ("FIRST_MOE_LAYER", 3), ("N_LAYERS", 5)):
        monkeypatch.setattr(pk, k, v)
    torch.manual_seed(1)
    rtn = {e: (torch.randn(128, 256), torch.randn(128, 256), torch.randn(256, 128)) for e in range(8)}
    cal = {e: tuple(1.5 * x.flip(0) for x in ws) for e, ws in rtn.items()}
    codes, out = tmp_path / "codes", tmp_path / "store"
    (out / "experts").mkdir(parents=True)
    codes.mkdir()
    with ThreadPoolExecutor(2) as pool:
        for lay in (3, 4):
            pk.save_layer_mckp_pack(out / "experts", lay, rtn, 0.5, pool)
            for chips in (2, 4):
                (out / f"experts/layer_{lay:02d}.mckp.bh_ep{chips}.bin").write_bytes(b"rtn")
                (out / f"experts/layer_{lay:02d}.mckp.bh_ep{chips}.json").write_text("{}")
            torch.save(_store(cal, [CODEC_S2K] * 4 + [CODEC_S3K] * 4, lay), codes / f"codes_s{lay:02d}.pt")
    (out / "pack_state.json").write_text(json.dumps({"repo": "org/a", "done_shards": [], "done_layers_exp": [3, 4]}))
    old = {p.name: p.read_bytes() for p in (out / "experts").glob("*.mckp.bin")}
    pk.main(["--calib-codes", str(codes), "--out-store", str(out), "--repo", "org/a", "--workers", "2"])
    assert not list((out / "experts").glob("*.bh_ep*"))
    for name, data in old.items():
        assert (out / "experts" / name).read_bytes() != data
        assert json.loads((out / "experts" / name.replace(".bin", ".json")).read_text())["calibrated"] is True
