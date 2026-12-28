# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Load tiny expert images written by the production packers."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tests.test_wave2_cpu import image_array, undo_upload_pages, upstream_loader
from tt_strata import kernels
from tt_strata.format.tensix_format import CODEC_S15_5TRIT
from tt_strata.generic.arch_adapters import MODELS
from tt_strata.kernels import strata_moe_tp4i as tp4i
from tt_strata.packers import pack_deepseek_v41 as deepseek, pack_ling32_flash as ling
from tt_strata.packers import pack_glm53_mckp, pack_intellect4, pack_muse_glimmer
from tt_strata.packers import pack_nemochonk_flash, pack_nemochonk_nano, pack_qwen38_full
from tt_strata.packers import prepack_bfp4_bh_ep4, prepack_glm53_bh_ep4, transcode_ling32_strata
from tt_strata.runners import bh_tp4_ops
from tt_strata.wave2.bh_store import BankImage
from tt_strata.wave2.device_runtime import StrataMoE
from tt_strata.wave2.model_specs import PROFILES


@pytest.fixture(scope="module")
def packing_library(tmp_path_factory):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler required by the DeepSeek and Ling packers")
    source = Path(deepseek.__file__).with_name("_strata_fast_ldlq.c")
    library = tmp_path_factory.mktemp("g128-packer") / "packer.so"
    subprocess.run([cc, "-O2", "-std=c11", "-shared", "-fPIC", str(source), "-lm", "-o", str(library)], check=True)
    return library


def read_header(prefix, suffix="bh_ep4"):
    return json.loads(Path(f"{prefix}.{suffix}.json").read_text())


def bank_metadata(binary, header, name):
    item = header["tensors"][name]
    return np.memmap(binary, mode="r", dtype=np.uint8, shape=tuple(item["shape"]), offset=item["off"])


def assert_ep_load(prefix, header, *, group_size):
    with upstream_loader() as (loader, device, _):
        packed = loader.pack_layer_from_mixed_store(device, prefix, H=header["H"], I=header["I"], E=header["E"],
                                                   chips=header["chips"], gu_ps=header.get("gu_ps"),
                                                   dn_cpb=header.get("dn_cpb", 2), alloc_inv_sxd=False)
    assert packed["group_size"] == group_size
    if CODEC_S15_5TRIT not in packed["routed_codecs"]:
        assert "trit_fallback" not in packed  # no notice without five-trit experts
    for part in ("gu_meta", "dn_meta"):
        expected = bank_metadata(Path(f"{prefix}.bh_ep{header['chips']}.bin"), header, part)
        actual = packed[part].numpy()
        np.testing.assert_array_equal(actual, expected[0] if header["chips"] == 1 else expected)
    return packed


def assert_tp4i_load(prefix, expected, monkeypatch):
    host = tp4i.read_tp4i_sidecar(prefix)
    with upstream_loader() as (loader, device, _), monkeypatch.context() as m:
        m.setattr(kernels, "strata_moe", loader, raising=False)
        packed = tp4i.upload_packed_layer(device, host)
    assert packed["routed_codecs"] == expected
    for part in ("gu_meta", "dn_meta"):
        np.testing.assert_array_equal(packed[part].numpy(), host[part])
    return host["meta"]


def write_snapshot(dst, tensors, config=None):
    dst.mkdir()
    shard = "tiny.safetensors"
    save_file(tensors, dst / shard)
    if config is not None:
        (dst / "config.json").write_text(json.dumps(config))
    weight_map = dict.fromkeys(tensors, shard)
    (dst / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return weight_map


def test_ling_count_sidecar_from_packer(tmp_path, monkeypatch, caplog, packing_library):
    h, i, experts, layer = 512, 512, 4, 5  # Ling uses different codecs on GU and DN in layer 5.
    for name, value in (("H_DIM", h), ("I_MOE", i), ("E_TOT", experts), ("DN_CPB", 2)):
        monkeypatch.setattr(ling, name, value)
    tensors = {}
    for e in range(experts):
        root = f"model.layers.{layer}.mlp.experts.{e}."
        for projection, rows, cols in (("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)):
            tensors[root + projection + ".weight"] = torch.full((rows, cols), 56, dtype=torch.uint8)
            tensors[root + projection + ".weight_scale_inv"] = torch.ones(rows // 128, cols // 128)
    shard = tmp_path / "tiny.safetensors"
    save_file(tensors, str(shard))
    ling.pack_moe_layer(layer, {shard.name: shard}, dict.fromkeys(tensors, shard.name), tmp_path,
                        ling._load_lib(packing_library), ling._fp8_e4m3_lut(), workers=1)
    prefix = tmp_path / "experts/layer_05.mckp"
    header = read_header(prefix)
    assert header["codecs"] == {"gu": {"4": experts}, "dn": {"2": experts}}
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert not caplog.records


def test_deepseek_count_sidecar_from_packer(tmp_path, caplog, packing_library):
    h, i, experts, layer = 512, 512, 12, 0
    tensors = {}
    for e in range(experts):
        root = f"layers.{layer}.ffn.experts.{e}."
        for projection, rows, cols in (("w1", i, h), ("w3", i, h), ("w2", h, i)):
            tensors[root + projection + ".weight"] = torch.full((rows, cols // 2), 0x42, dtype=torch.uint8)
            tensors[root + projection + ".scale"] = torch.full((rows, cols // 32), 127, dtype=torch.uint8)
    shard = tmp_path / "tiny.safetensors"
    save_file(tensors, str(shard))

    class IMatrix:
        def read(self, key):
            if key.endswith(".counts"):
                return np.full((experts, 1), 128, dtype=np.float32)
            if key.endswith(".in_sum2"):
                return np.full((experts, h), 128, dtype=np.float32)
            return np.zeros((experts, h), dtype=np.float32)

    (tmp_path / "experts").mkdir()
    deepseek.pack_layer_v2(layer, shard, tmp_path, deepseek._load_ldlq_lib(packing_library), IMatrix(),
                           np.repeat([2, 3, 4], 4), np.repeat([4, 2], [4, 8]),
                           H=h, I=i, E=experts, gu_ps=2, dn_cpb=2, workers=1)
    prefix = tmp_path / "experts/layer_00.mckp"
    header = read_header(prefix)
    assert header["codecs"] == {"gu": {"2": 4, "3": 4, "4": 4}, "dn": {"2": 8, "3": 0, "4": 4}}
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert not caplog.records

    # Optional declarations cannot invalidate an otherwise usable EP image.
    header.pop("codecs")
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(header))
    manifest = Path(f"{prefix}.json")
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "records": [{"e": 0, "codec": "legacy"}]}))
    assert not assert_ep_load(prefix, header, group_size=128)["is_bfp4_only"]
    assert "unrecognized expert record list" in caplog.text


@pytest.mark.parametrize("slug", [slug for slug, profile in PROFILES.items() if profile.mode == "mckp"])
def test_wave2_loads_packed_anchors_and_splits_batch_views(tmp_path, monkeypatch, slug):
    profile = PROFILES[slug]
    h, i, e = 256, 256, 12
    plan = ["bfp4_r"] * 4 + ["s2_k"] * 4 + ["s3_k"] * 4
    image = BankImage(tmp_path / "layer_00.mckp", h, i, e, plan, cpb=1)
    image.create()
    rng = np.random.default_rng(124)
    for expert in range(e):
        for part, shape in (("gate", (i, h)), ("up", (i, h)), ("down", (h, i))):
            image.write_projection(expert, part, rng.normal(0, 0.04, shape).astype(np.float32))

    spec = SimpleNamespace(family=MODELS[profile.meta].family, prefix="model.", router="softmax",
                           latent=h, expert_hidden=i, experts=e, activation="silu", shared=0)
    store = SimpleNamespace(root=tmp_path, manifest={"experts": {"0:0": {"header": image.json.name}}},
                            get_fp32=lambda _: torch.zeros(e, h),
                            expert=lambda _: (image.prefix, json.loads(image.json.read_text())))
    with upstream_loader() as (loader, device, _):
        monkeypatch.setattr(kernels, "strata_moe", loader, raising=False)
        monkeypatch.setattr(bh_tp4_ops, "replicated_matrix", lambda *args: None)
        moe = StrataMoE(SimpleNamespace(spec=spec, store=store, device=device, mode=profile.mode), 0)
    assert moe.P["routed_codecs"] == {0, 2, 3} and not moe.P["is_bfp4_only"]
    assert len(moe.batch_views) == 2
    for part in ("gu", "gu_meta", "dn", "dn_meta"):
        np.testing.assert_array_equal(undo_upload_pages(moe.P[part], image, part), image_array(image, part))
    for view, expected in zip(moe.batch_views, ({2, 3}, {0}), strict=True):
        assert view["routed_codecs"] == expected
        assert view["is_bfp4_only"] == (expected == {0})
        for part in ("gu_meta", "dn_meta"):
            base = moe.P[part].numpy().view("<u4")
            masked = view[part].numpy().view("<u4")
            np.testing.assert_array_equal(masked[..., 1:], base[..., 1:])
            np.testing.assert_array_equal(masked[..., 0], np.where(np.isin(base[..., 0], list(expected)),
                                                                  base[..., 0], 255))


@pytest.mark.parametrize("producer", ("glm53", "intellect4"))
def test_mckp_record_and_dma_sidecars(tmp_path, monkeypatch, caplog, producer):
    h, i, e = 1024, 2048, 8
    packer = pack_glm53_mckp if producer == "glm53" else pack_intellect4
    for name, value in (("H", h), ("I_MOE", i), ("E_MOE", e)):
        monkeypatch.setattr(packer, name, value)
    monkeypatch.setenv("STRATA_DN_CPB", "2")
    root = tmp_path / "store"
    experts = root / "experts"
    gen = torch.Generator().manual_seed(123)
    w1, w3, w2 = (torch.randn(shape, generator=gen).bfloat16() for shape in ((i, h), (i, h), (h, i)))
    if producer == "glm53":
        experts.mkdir(parents=True)
        gu = torch.cat((w1, w3))
        s2, s3 = (packer.pack_expert_codes_bytes(gu, w2, codec) for codec in (2, 3))
        packer._write_layer(experts, 0, [(j, 2 if j < 4 else 3, s2 if j < 4 else s3) for j in range(e)], 4)
    else:
        monkeypatch.setattr(packer, "N_LAYERS", 1)
        tensors = {f"layers.0.ffn.experts.{j}.{part}.weight": weight * (j + 1)
                   for j in range(e) for part, weight in (("w1", w1), ("w3", w3), ("w2", w2))}
        config = {"hidden_size": h, "moe_intermediate_size": i, "n_routed_experts": e}
        source = tmp_path / "source"
        write_snapshot(source, tensors, config)
        packer.pack_store(source, root, workers=1, s3_frac=0.5, experts_only=True)
    prefix = experts / "layer_00.mckp"
    manifest = Path(f"{prefix}.json")
    with upstream_loader() as (loader, device, _):
        raw = loader.pack_layer_from_mixed_store(device, prefix, H=h, I=i, E=e, chips=4, alloc_inv_sxd=False)
    assert raw["routed_codecs"] == {2, 3}
    assert prepack_glm53_bh_ep4.prepack_one_layer(manifest, workers=1)
    assert assert_ep_load(prefix, read_header(prefix), group_size=64)["routed_codecs"] == {2, 3}
    assert prepack_glm53_bh_ep4.prepack_tp4i_one_layer(manifest, workers=1)
    assert set(assert_tp4i_load(prefix, {2, 3}, monkeypatch)["codecs"]) == {2, 3}
    assert not caplog.records


def test_muse_glimmer_raw_expert_records(tmp_path, monkeypatch):
    h, i, e = 1024, 512, 4
    real = i * e - 128
    packer = pack_muse_glimmer
    for name, value in (("H", h), ("I_VIRT", i), ("E_VIRT", e), ("I_REAL", real), ("I_PAD", i * e)):
        monkeypatch.setattr(packer, name, value)
    config = {"text_config": {"hidden_size": h, "intermediate_size": real, "num_hidden_layers": 1}}
    prefix = packer.P + "layers.0."
    tensors = {key: torch.ones(h) for key in (packer.P + "embed_tokens.weight", packer.P + "norm.weight", "lm_head.weight")}
    for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        tensors[f"{prefix}{norm}.weight"] = torch.ones(h)
    for part in ("q", "gate", "k", "v", "o"):
        tensors[f"{prefix}self_attn.{part}_proj.weight"] = torch.ones(h, h)
    for part in ("gate", "up", "down"):
        shape = (h, real) if part == "down" else (real, h)
        tensors[f"{prefix}mlp.{part}_proj.weight"] = torch.ones(shape)
    source, root = tmp_path / "source", tmp_path / "store"
    write_snapshot(source, tensors, config)
    packer.pack_store(source, root, workers=1)
    with upstream_loader() as (loader, device, _):
        packed = loader.pack_layer_from_mixed_store(device, root / "experts/layer_00.mckp",
                                                   H=h, I=i, E=e, chips=4, dn_cpb=1, alloc_inv_sxd=False)
    assert packed["routed_codecs"] == {3}
    for part in ("gu_meta", "dn_meta"):
        codes = packed[part].numpy().reshape(4, e, 8, 64).view("<u4")[..., 0]
        assert set(np.unique(codes)) == {3, 255} and np.count_nonzero(codes == 3) == e * 8


def mxfp4_experts(*, e, h, i, layer):
    tensors = {}
    for j in range(e):
        for part, rows, cols in (("w1", i, h), ("w2", h, i)):
            key = f"layers.{layer}.experts.{j}.{part}."
            tensors[key + "weight"] = torch.full((rows, cols // 2), 0x41 + j, dtype=torch.uint8)
            tensors[key + "weight_scale"] = torch.full((rows, cols // 32), 127, dtype=torch.uint8)
    return tensors


def test_nemochonk_flash_projection_codec_sidecars(tmp_path, monkeypatch, caplog):
    h, i, e, layer = 512, 2048, 4, 3
    raw = mxfp4_experts(e=e, h=h, i=i, layer=layer)
    gu, dn = [2, 3, 2, 3], [3, 2, 3, 2]
    kw = dict(H=h, I_full=i, E=e, dn_cpb=2, workers=1, codecs_dn=dn)
    for chips in (1, 4):
        pack_nemochonk_flash.pack_moe_sublayer_ep4(None, layer, gu, tmp_path, chips=chips, prefetched=dict(raw), **kw)
        for s in range(4):
            prefix = tmp_path / f"experts/layer_{layer:02d}_s{s}.mckp"
            header = read_header(prefix, f"bh_ep{chips}")
            assert (header["codecs"], header["codecs_dn"]) == (gu, dn)
            assert assert_ep_load(prefix, header, group_size=64)["routed_codecs"] == {2, 3}
    pack_nemochonk_flash.pack_moe_sublayer_tp4i(None, layer, gu, tmp_path, prefetched=dict(raw), **kw)
    prefix = tmp_path / f"experts/layer_{layer:02d}.mckp"
    header = assert_tp4i_load(prefix, {2, 3}, monkeypatch)
    assert (header["codecs"], header["codecs_dn"]) == (gu, dn)
    assert not caplog.records
    # Older EP images share a manifest with other chip counts. Any declaration is advisory.
    prefix = tmp_path / f"experts/layer_{layer:02d}_s0.mckp"
    header = read_header(prefix)
    header["codecs"] = dn
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(header))
    assert assert_ep_load(prefix, header, group_size=64)["routed_codecs"] == {2, 3}
    assert "gate/up codec list disagrees" in caplog.text


def test_legacy_mixed_images_load_with_fast_unpack_off(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    monkeypatch.setenv("STRATA_BATCHED_PREFILL", "0")
    monkeypatch.setenv("STRATA_DN_CPB", "1")
    H, I = 512, 2048
    gu_codecs = [0, 1, 2, 3, 4, 2, 3, 0]
    dn_codecs = gu_codecs[1:] + gu_codecs[:1]

    def projections(codecs, rows, cols):
        return [dict(codec=codec, w=torch.full((rows, cols), 0.125)) if codec == 0 else
                dict(codec=codec, q=torch.ones(rows, cols, dtype=torch.int8), scales=torch.ones(rows, cols // 64))
                for codec in codecs]

    gu = projections(gu_codecs, 2 * I, H)
    dn = projections(dn_codecs, H, I)
    kw = dict(H=H, I_full=I, dn_cpb=1, act_mode="swiglu", workers=1)
    prefix = tmp_path / "legacy.mckp"
    ep = tp4i.build_ep_slice_rank_buffers(gu, dn, n_slices=4, **kw)[0]
    ep["meta"].pop("codecs_dn")  # Legacy manifests may describe only the gate/up projection.
    binary, manifest = tp4i.write_tp4i_sidecar(prefix, ep)
    binary.rename(Path(f"{prefix}.bh_ep4.bin"))
    manifest.rename(Path(f"{prefix}.bh_ep4.json"))
    assert assert_ep_load(prefix, read_header(prefix), group_size=64)["routed_codecs"] == set(gu_codecs)
    assert "down codec list disagrees" in caplog.text

    split = tp4i.build_tp4i_rank_buffers(gu, dn, **kw)
    tp4i.write_tp4i_sidecar(prefix, split)
    assert assert_tp4i_load(prefix, set(gu_codecs), monkeypatch)["codecs_dn"] == dn_codecs


def test_nemochonk_nano_native_bfp8_sidecar(tmp_path, monkeypatch):
    h, i, e, layer = 256, 512, 4, 3
    source, root = tmp_path / "source", tmp_path / "store"
    wm = write_snapshot(source, mxfp4_experts(e=e, h=h, i=i, layer=layer))
    pack_nemochonk_nano.pack_nano_moe_layer_ep4(source, wm, layer, root, H=h, I=i, E=e, cpb=1, workers=1)
    stub = SimpleNamespace(pack_relu2_upload_mesh=lambda _, ranks: ranks)
    monkeypatch.setitem(sys.modules, "moe", SimpleNamespace(moe_relu2=stub))
    with upstream_loader() as (_, device, _):
        ranks = pack_nemochonk_nano.load_nano_ep4_layer(device, root, layer)
    assert len(ranks) == 4
    assert all(r["kind"] == "relu2" and r["up_data"].any() and r["dn_data"].any() for r in ranks)


@pytest.mark.parametrize("producer", ("qwen38", "ling-strata"))
def test_bfp4_sidecar_without_codec_vector(tmp_path, monkeypatch, producer):
    h, i, e = 256, 256, 4
    if producer == "qwen38":
        packer = pack_qwen38_full
        monkeypatch.setattr(packer, "KT", h // 32)
        monkeypatch.setattr(packer, "PAIRS", i // 32)
        x = torch.ones(i, h)
        expert = packer.pack_one_expert_bfp4(x, -x, x.T)
    else:
        packer = transcode_ling32_strata
        for name, value in (("H", h), ("I_MOE", i), ("KT", h // 32), ("PAIRS", i // 32)):
            monkeypatch.setattr(packer, name, value)
        codec = 2
        sxd = np.ones(i, dtype="<f2").view(np.uint8)
        blocks = np.full((3 * h * i // 256, packer.SB_BYTES[codec]), 0x45, dtype=np.uint8)
        blocks[:, :2] = np.array([1.0], dtype="<f2").view(np.uint8)
        blocks[:, 2:6] = 255
        slab = np.concatenate([sxd, blocks.flatten()])
        expert = packer.transcode_one_expert_slab(slab, codec, codec, 2 * i + (2 * h * i // 256) * packer.SB_BYTES[codec])
    path = tmp_path / "layer_00.bfp4.bin"
    path.write_bytes(expert * e)
    prepack_bfp4_bh_ep4.prepack_one(path, H=h, I=i, E=e, dn_cpb=1)
    header = read_header(path)
    assert "codecs" not in header
    path.rename(tmp_path / "raw.bfp4.bin")
    with upstream_loader() as (loader, device, _):
        packed = loader.pack_layer_from_bfp4_store(device, path, H=h, I=i, E=e, chips=4, gu_ps=1, dn_cpb=1)
    assert packed["is_bfp4_only"] and packed["routed_codecs"] == {0}
    for part in ("gu_meta", "dn_meta"):
        np.testing.assert_array_equal(packed[part].numpy(), bank_metadata(Path(f"{path}.bh_ep4.bin"), header, part))
