# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tt_strata import kernels
from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K
from tt_strata.kernels import mckp_dispatch
from tt_strata.kernels.strata_moe_tp4i import mckp_bucket_capacity
from tt_strata.packers import pack_glm53_mckp as mckp
from tt_strata.packers import prepack_glm53_bh_ep4 as prepack
from tt_strata.runners import glm53_runner as glm


def cfg(experts=288, width=2048):
    return dict(hidden_size=4096, moe_intermediate_size=width, n_routed_experts=experts,
                num_experts_per_tok=8, mlp_layer_types=["sparse"])


def test_three_sources_have_identical_mixed_codes(tmp_path):
    # Match the real matrix dimensions and exercise both codecs and every EP owner.
    config = cfg(experts=4)
    config["num_experts_per_tok"] = 4
    (tmp_path / "config.json").write_text(json.dumps(config))
    experts_dir = tmp_path / "experts"
    experts_dir.mkdir()
    generator = torch.Generator().manual_seed(51)

    def records():
        for e, codec in enumerate((CODEC_S2K, CODEC_S3K, CODEC_S3K, CODEC_S2K)):
            q_gu = torch.randint(1 << codec, (4096, 4096), dtype=torch.uint8, generator=generator)
            q_dn = torch.randint(1 << codec, (4096, 2048), dtype=torch.uint8, generator=generator)
            sc_gu = torch.rand(4096, 64, generator=generator).bfloat16()
            sc_dn = torch.rand(4096, 32, generator=generator).bfloat16()
            yield e, codec, mckp.codes_to_bytes(q_gu, sc_gu, q_dn, sc_dn, codec)

    # _write_layer uses the model's expert count in the manifest; trim only that field for this fixture.
    mckp._write_layer(experts_dir, 0, records(), 2)
    manifest = experts_dir / "layer_00.mckp.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "E": 4}))
    store = glm.Glm53Store(tmp_path)
    from tt_strata.kernels.strata_moe_tp4i import validate_tp4i_shape

    shape = validate_tp4i_shape(4096, 2048, 4, 4, dn_cpb=10)
    reference = store.pack_tp4i(0, shape)
    assert reference["meta"]["codecs"] == [2, 3, 3, 2]

    assert prepack.prepack_tp4i_one_layer(manifest, workers=2)
    prefix = store.expert_prefix(0)
    sidecar_bin = prefix.with_suffix(".mckp.bh_tp4i.bin")
    stamp = sidecar_bin.stat().st_mtime_ns
    assert not prepack.prepack_tp4i_one_layer(manifest, workers=2)
    assert sidecar_bin.stat().st_mtime_ns == stamp
    assert prepack.prepack_tp4i_one_layer(manifest, workers=2, resume=False)
    sidecar = store.pack_tp4i(0, shape)
    assert "tensors" in sidecar["meta"]
    bundle_shape = validate_tp4i_shape(4096, 2048, 4, 4, dn_cpb=13)
    bundle_sidecar = store.pack_tp4i(0, bundle_shape)
    assert bundle_sidecar["meta"]["dn_cpb"] == 13
    assert bundle_sidecar["meta"]["tensors"] == sidecar["meta"]["tensors"]
    for key in ("gu", "gu_meta", "dn", "dn_meta"):
        np.testing.assert_array_equal(sidecar[key], reference[key])
        np.testing.assert_array_equal(bundle_sidecar[key], reference[key])
    # Missing one sidecar member rebuilds it from MCKP. Then leave only the EP4 pair.
    sidecar_bin.unlink()
    assert prepack.prepack_tp4i_one_layer(manifest, workers=2)
    assert prepack.prepack_one_layer(manifest, workers=2)
    ep_bin = prefix.with_suffix(".mckp.bh_ep4.bin")
    ep_meta = prefix.with_suffix(".mckp.bh_ep4.json")
    tp_meta = prefix.with_suffix(".mckp.bh_tp4i.json")
    old_manifest = json.loads(manifest.read_text())
    old_tp4i = json.loads(tp_meta.read_text())
    old_ep4 = json.loads(ep_meta.read_text())
    assert old_tp4i["mckp_sha256"] == old_ep4["mckp_sha256"] == old_manifest["codes_sha256"]
    assert glm._tp4i_source(prefix, shape) == "bh_tp4i"

    # A new code pack, even with the same codec plan, invalidates both images.
    codes_path = prefix.with_suffix(".mckp.bin")
    with codes_path.open("r+b") as f:
        first_byte = f.read(1)
        f.seek(0)
        f.write(bytes([first_byte[0] ^ 1]))
        f.seek(0)
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    manifest.write_text(json.dumps({**old_manifest, "codes_sha256": checksum}))
    assert glm._tp4i_source(prefix, shape) == "mckp"
    current = store.pack_tp4i(0, shape)
    assert not np.array_equal(current["gu"], sidecar["gu"])
    with codes_path.open("r+b") as f:
        f.write(first_byte)
    manifest.write_text(json.dumps(old_manifest))
    for path, fallback in ((sidecar_bin, "bh_ep4"), (ep_bin, "mckp")):
        with path.open("r+b") as f:
            f.truncate(path.stat().st_size - 1)
        assert glm._tp4i_source(prefix, shape) == fallback
    assert prepack.prepack_one_layer(manifest, workers=2)
    assert prepack.prepack_tp4i_one_layer(manifest, workers=2)

    # A legacy pair still works, including with the code manifest absent.
    sidecar_bin.unlink()
    prefix.with_suffix(".mckp.bin").unlink()
    manifest.unlink()
    old_ep4.pop("mckp_sha256")
    ep_meta.write_text(json.dumps(old_ep4))
    transcoded = store.pack_tp4i(0, shape)
    for key in ("gu", "gu_meta", "dn", "dn_meta"):
        np.testing.assert_array_equal(transcoded[key], reference[key])


def test_reject_missing_or_unsupported_tp4i_before_device(tmp_path):
    store = glm.Glm53Store.__new__(glm.Glm53Store)
    store.root = tmp_path
    store.cfg = cfg()
    with pytest.raises(ValueError, match="requires --mode tp4ep4"):
        glm.validate_expert_sharding(store, 2, "tp4_i", [0])
    with pytest.raises(ValueError, match="Restore the .mckp.json/.mckp.bin pair"):
        glm.validate_expert_sharding(store, 4, "tp4_i", [0])
    with pytest.raises(ValueError, match="EP requires MCKP codes or a matching EP4 image"):
        glm.validate_expert_sharding(store, 4, "ep", [0])
    store.cfg = cfg(width=1024)
    with pytest.raises(ValueError, match="I_loc >= 512.*--expert-sharding ep"):
        glm.validate_expert_sharding(store, 4, "tp4_i", [0])


def test_cli_rejects_tp4i_for_pipeline_before_opening(monkeypatch, tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps(cfg()))
    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setattr(sys, "argv", ["glm53_runner", "--store", str(tmp_path), "--mode", "tp2pp2",
                                     "--expert-sharding", "tp4_i"])
    with pytest.raises(SystemExit) as exc:
        glm.main()
    assert exc.value.code == 2
    assert "--expert-sharding tp4_i requires --mode tp4ep4" in capsys.readouterr().err


def test_host_reads_the_layout_from_the_environment(monkeypatch):
    monkeypatch.delenv("STRATA_MOE_SHARDING", raising=False)
    assert glm._resolve_expert_sharding(None) == "ep"
    monkeypatch.setenv("STRATA_MOE_SHARDING", "TP4_I")
    assert glm._resolve_expert_sharding(None) == "tp4_i"
    assert glm._resolve_expert_sharding("ep") == "ep"


@pytest.mark.parametrize("sharding", ("ep", "tp4_i"))
@pytest.mark.parametrize("repo,switch,expected", [
    (mckp.REPO, None, True), (mckp.REPO, "", True), (mckp.REPO, "0", False),
    ("perplexity-ai/hydra-1-flash", None, False), ("perplexity-ai/hydra-1-flash", "1", True),
    (None, None, False),
])
def test_host_latches_the_store_default(monkeypatch, tmp_path, sharding, repo, switch, expected):
    (tmp_path / "config.json").write_text(json.dumps(dict(cfg(), vocab_size=32, rms_norm_eps=1e-6)))
    if repo is not None:
        (tmp_path / "pack_state.json").write_text(json.dumps({"repo": repo}))
    if switch is None:
        monkeypatch.delenv("STRATA_FAST_MCKP_DEQUANT", raising=False)
    else:
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", switch)
    monkeypatch.setenv("STRATA_CHECK_UPLOADS", "0")  # there is no chip here
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(synchronize_device=Mock()))
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=Mock()))
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(fwht128_matrix=Mock()), raising=False)
    monkeypatch.setattr(glm, "_make_causal_mask_tile", Mock())
    monkeypatch.setattr(glm, "dram_usage_summary", Mock())
    monkeypatch.setattr(glm, "validate_expert_sharding", Mock())
    layers = []

    def build_layer(host, _):
        layers.append(host._mckp_selector)
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0" if expected else "1")

    monkeypatch.setattr(glm, "Glm53DecoderLayer", build_layer)
    host = glm.Glm53StageHost(glm.Glm53Store(tmp_path), "device", [0, 1], chips=4,
                              has_embed=False, has_head=False, expert_sharding=sharding)

    assert layers == [host._mckp_selector] * 2
    assert host._mckp_selector.sharding == sharding and host._mckp_selector.enabled == expected


@pytest.mark.parametrize("sharding, fused, fast_router", [
    ("ep", "0", "1"), ("ep", "1", "1"), ("tp4_i", "0", "0"),
    ("tp4_i", "0", "1"), ("tp4_i", "1", "0"), ("tp4_i", "1", "1"),
])
def test_routed_and_shared_program_order(monkeypatch, sharding, fused, fast_router):
    calls = []
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    selector = mckp_dispatch.ModeSelector("glm53", sharding, 4)
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    monkeypatch.setenv("STRATA_FUSED_SHARED", fused)
    monkeypatch.setenv("STRATA_FAST_ROUTER", fast_router)
    monkeypatch.setenv("STRATA_DN_CPB", "13")
    monkeypatch.delenv("STRATA_SHARED_FL_DOWN", raising=False)
    monkeypatch.setenv("STRATA_BATCHED_PREFILL", "1")
    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="l1", DRAM_MEMORY_CONFIG="dram", BufferType=SimpleNamespace(L1="L1"),
        add=lambda a, b, **kw: calls.append(("add", a, b)) or "sum",
        deallocate=lambda _: None,
        slice=lambda x, _start, _end: x,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace(rows=lambda x, _: x)))
    sm = SimpleNamespace(
        pack_layer_from_mixed_store=Mock(side_effect=lambda *a, **kw:
                                       {"E": 288 + int(bool(kw["extra_bfp4_experts"])), "E_loc": 72,
                                        "chips": 4, "routed_codecs": {CODEC_S2K, CODEC_S3K}}),
        moe_layer_ep=lambda *a, **kw: calls.append(("decode", a[4], kw["gu_exp_cpb"], kw["reduce"])) or "routed",
        ccl_mem_cfg=lambda: "ccl", reduce_sum_mesh=lambda a, n: calls.append(("reduce", n)) or a,
    )
    smp = SimpleNamespace(
        moe_prefill_mckp_ep=lambda *a, **kw: calls.append(("prefill", a[1]["E"], a[1]["E_loc"], kw["T"], kw["k"], kw["gu_exp_cpb"], kw["reduce"])) or "routed",
    )
    monkeypatch.setattr(kernels, "strata_moe", sm, raising=False)
    monkeypatch.setattr(kernels, "strata_moe_prefill", smp, raising=False)
    strata_moe_tp4i = importlib.import_module("tt_strata.kernels.strata_moe_tp4i")

    append = Mock(return_value="width_sharded_merged")
    monkeypatch.setattr(strata_moe_tp4i, "append_shared_bfp4_expert", append)
    def packed_sizes(dev, data, **kwargs):
        experts = 289 if data == "width_sharded_merged" else 288
        return {"E": experts, "E_loc": experts, "chips": 4, "sharding": "tp4_i",
                "routed_codecs": {CODEC_S2K, CODEC_S3K}}

    upload = Mock(side_effect=packed_sizes)
    monkeypatch.setattr(strata_moe_tp4i, "upload_packed_layer", upload)
    router = Mock(return_value=SimpleNamespace(
        route_row=lambda x, *, include_extra=True: calls.append(
            ("route", include_extra and bool(router.call_args.kwargs["extra_cnt"]))
        ) or ("ids", "weights"),
        route_batch=lambda x, t: calls.append(("route_batch", t)) or ("ids", "weights"),
    ))
    monkeypatch.setattr(glm, "BlackholeSigmoidGroupRouter", router)
    monkeypatch.setattr(glm, "BlackholeSwiGLUClamped", lambda *a, **kw: SimpleNamespace(
        megatron=True, forward_partial=lambda x, **kw: calls.append(("shared", kw["rows"])) or "shared",
    ))

    shared_weight = torch.empty(2048, 1)
    store = SimpleNamespace(get=lambda k: shared_weight, expert_prefix=lambda l: f"layer_{l:02d}",
                            pack_tp4i=Mock(return_value="width_sharded"))
    host = SimpleNamespace(store=store, cfg=cfg(), device="device", chips=4, expert_sharding=sharding, h128=None,
                           max_seq=4224,
                           _mckp_selector=selector)
    layer = glm.Glm53StrataMoELayer(host, 0)
    assert layer.P["fast_mckp_selector"] is selector and layer.prefill_P["fast_mckp_selector"] is selector
    ep = sharding == "ep"
    merged = fused == fast_router == "1"
    assert router.call_args.kwargs["extra_cnt"] == int(merged)
    assert router.call_args.kwargs["extra_id0"] == (288 if merged else 0)
    if ep:
        sm.pack_layer_from_mixed_store.assert_called_once_with(
            "device", "layer_00", H=4096, I=2048, E=288, chips=4, dn_cpb=10,
            extra_bfp4_experts=[(shared_weight, shared_weight, shared_weight, 0)] if merged else None,
            prefill=(8, (32, 128, 512)),
        )
        upload.assert_not_called()
    else:
        sm.pack_layer_from_mixed_store.assert_not_called()
        if merged:
            append.assert_called_once_with("width_sharded", shared_weight, shared_weight, shared_weight)
        else:
            append.assert_not_called()
        upload.assert_called_once_with("device", "width_sharded_merged" if merged else "width_sharded", dn_cpb_override=13,
                                       prefill=(8, (32, 128, 512)))

    x = SimpleNamespace(shape=(1, 1, 32, 4096), memory_config=lambda: SimpleNamespace(buffer_type="L1"))
    decode = [("route", merged), ("decode", 9 if merged else 8, 4 if ep else 9 if merged else 8, False)]
    if not merged:
        decode.extend([("shared", 1), ("add", "routed", "shared")])
    layer.decode(x)
    assert calls == [*decode, ("reduce", 4)]
    calls.clear()
    layer.decode(x, reduce=False)
    assert calls == decode
    calls.clear()
    layer.prefill(x, 13)
    assert calls == [("route_batch", 13 if ep else 32), ("prefill", 288, 72 if ep else 288, 13, 8, 3 if ep else 8, False),
                     ("shared", 32), ("add", "routed", "shared"), ("reduce", 4)]
    calls.clear()
    monkeypatch.setenv("STRATA_BATCHED_PREFILL", "")
    assert glm._prefill_plan(8, 4224) is None
    monkeypatch.setattr(glm, "_concat_chunked", lambda rows, **kw: rows)
    x.shape = (1, 1, 4, 4096)
    layer.prefill(x, 4)
    row = decode if ep else [("route", False), ("decode", 8, 8, False), ("shared", 1), ("add", "routed", "shared")]
    assert calls == [*row, ("reduce", 4)] * 4


@pytest.mark.parametrize("switch,expected", [(None, (8, (32, 128, 256, 512))), ("1", (8, (32, 128, 256, 512))),
                                            ("0", None), ("", None), ("false", None)])
def test_prefill_plan_uses_the_configured_lengths_and_switch(monkeypatch, switch, expected):
    if switch is None:
        monkeypatch.delenv("STRATA_BATCHED_PREFILL", raising=False)
    else:
        monkeypatch.setenv("STRATA_BATCHED_PREFILL", switch)
    assert glm._prefill_plan(8, 768) == expected


def test_mckp_workspace_follows_prompt_pieces():
    for a, b, rows, ep, tp in [(4, 32, 32, 96, 304), (33, 128, 128, 112, 336), (129, 512, 512, 208, 432)]:
        assert glm.prompt_pieces(a, 4224)[0][2] == glm.prompt_pieces(b, 4224)[0][2] == rows
        assert mckp_bucket_capacity(72, 8, rows) == ep
        assert mckp_bucket_capacity(288, 8, rows) == tp
