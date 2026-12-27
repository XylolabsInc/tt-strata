# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3.8-Flash-Next packer on a tiny checkpoint: prediction layer, interruption between shards, completeness."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open
from safetensors.torch import save_file

from tt_strata.packers import pack_qwen38_full as P

LM = "model.language_model."
SCALE = "model-00005-of-00131.safetensors"


@pytest.fixture
def small(tmp_path, monkeypatch):
    """Two decoder layers and the prediction layer, two experts each, spread so that every layer spans shards."""
    H, I, E = 256, 128, 2
    gu, dn = (H // 32) * (2 * I // 32) * 576, (I // 32) * (H // 32) * 576
    for k, v in dict(H=H, I=I, E=E, L=2, MTP_LAYER=2, KT=H // 32, IT=I // 32, PAIRS=I // 32, GU_EXP_BYTES=gu,
                     DN_EXP_BYTES=dn, EXP_BYTES=gu + dn, LAYER_EXP_BYTES=E * (gu + dn), PLE_SHARD_ROWS=64,
                     PLE_NUM_SHARDS=2, PLE_TOTAL_ROWS=128).items():
        monkeypatch.setattr(P, k, v)
    g = torch.Generator().manual_seed(1)
    t = {}
    for pre, n in ((LM, 2), ("mtp.", 1)):
        for lay in range(n):
            for e in range(E):
                for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                    k = f"{pre}layers.{lay}.mlp.experts.{e}.{proj}.weight"
                    t[k] = torch.randn(shape, generator=g).to(torch.float8_e4m3fn)
                    t[k + "_scale_inv"] = torch.full((shape[0] // 128, shape[1] // 128), 0.5 + lay, dtype=torch.bfloat16)
            t[f"{pre}layers.{lay}.mlp.gate.weight"] = torch.randn((E, H), generator=g)
    t["mtp.fc_hidden.weight"] = torch.randn((H, H), generator=g)
    t[LM + "embed_tokens.weight"] = torch.randn((8, H), generator=g)
    t["lm_head.weight"] = torch.randn((8, H), generator=g)
    for n in range(2):
        t[f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{n}.weight"] = torch.randn((64, 160), generator=g).to(torch.float8_e4m3fn)
    t[LM + "layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = torch.tensor([0.25])
    t["model.visual.x"] = torch.zeros(2)
    reuse = tmp_path / "reuse"
    reuse.mkdir()
    names = [f"model-{i:05d}-of-00131.safetensors" for i in range(1, 8)]
    weight_map = {k: names[i % 7] for i, k in enumerate(t)}
    weight_map[LM + "layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = SCALE
    for n in names:
        save_file({k: t[k] for k, f in weight_map.items() if f == n}, str(reuse / n))
    (reuse / "config.json").write_text("{}")
    (reuse / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    monkeypatch.setattr(P, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    return t, reuse, names


def pack(store, reuse, *extra):
    P.main(["--store", str(store), "--reuse-dir", str(reuse), "--dl-tmp", str(store) + "-dl", "--workers", "2", "--rtn", *extra])


def contents(store):
    return {str(f.relative_to(store)): f.read_bytes() for d in ("dense", "experts", "ple") for f in sorted((store / d).iterdir())}


def test_prediction_layer_is_packed_like_the_others(small, tmp_path):
    t, reuse, _ = small
    store = tmp_path / "store"
    pack(store, reuse)
    for pre, lay, out in ((LM, 0, 0), (LM, 1, 1), ("mtp.", 0, 2)):
        got = np.fromfile(store / f"experts/layer_{out:02d}.bfp4.bin", dtype=np.uint8).reshape(P.E, -1)
        for e in range(P.E):
            w = [P.deq_fp8_block128(t[k], t[k + "_scale_inv"]) for k in
                 (f"{pre}layers.{lay}.mlp.experts.{e}.{p}_proj.weight" for p in ("gate", "up", "down"))]
            assert got[e].tobytes() == P.pack_one_expert_bfp4(*w), (pre, lay, e)
    with safe_open(str(store / "dense/mtp.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {k for k in t if k.startswith("mtp.") and ".experts." not in k}
        assert all(torch.equal(f.get_tensor(k), t[k]) for k in f.keys())
    with safe_open(str(store / "dense/global.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {LM + "embed_tokens.weight", "lm_head.weight"}


@pytest.mark.parametrize("lost", range(1, 8))
def test_restart_after_any_shard_gives_the_same_store(small, tmp_path, lost):
    _, reuse, names = small
    whole, again = tmp_path / "whole", tmp_path / "again"
    pack(whole, reuse)
    if names[lost - 1] == SCALE:
        pack(again, reuse, "--max-shards", str(lost))
    else:
        kept = (reuse / names[lost - 1]).rename(tmp_path / "kept")
        with pytest.raises(RuntimeError, match="Download errors"):
            pack(again, reuse)
        kept.rename(reuse / names[lost - 1])
    pack(again, reuse)
    assert contents(again) == contents(whole)


def test_incomplete_checkpoint_is_refused(small, tmp_path):
    _, reuse, _ = small
    index = reuse / "model.safetensors.index.json"
    m = json.loads(index.read_text())
    del m["weight_map"]["mtp.layers.0.mlp.experts.1.up_proj.weight"]
    index.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match=r"incomplete store.*experts.*2"):
        pack(tmp_path / "store", reuse)
