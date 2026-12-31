# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tt_strata import kernels
from tt_strata.format.tensix_format import CODEC_S2K
from tt_strata.kernels import mckp_dispatch
from tt_strata.kernels.strata_moe_tp4i import mckp_bucket_capacity
from tt_strata.packers import pack_intellect4
from tt_strata.runners import bh_kda_mla, bh_tp4_ops, intellect4_runner as runner

CFG = dict(hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=256,
           num_experts_per_tok=6, routed_scaling_factor=1.5)


@pytest.mark.parametrize("switch", ("SINK", "PROJ", "EXPERT", "COMP"))
def test_fast_decode_switch_defaults_and_overrides(monkeypatch, switch):
    knob = "STRATA_I4_" + switch
    monkeypatch.delenv("STRATA_I4_FAST", raising=False)
    monkeypatch.delenv(knob, raising=False)
    assert runner._fast_decode_path(switch)
    monkeypatch.setenv(knob, "0")
    assert not runner._fast_decode_path(switch)
    monkeypatch.setenv(knob, "1")
    monkeypatch.setenv("STRATA_I4_FAST", "0")
    assert not runner._fast_decode_path(switch)


def test_decode_expert_pack_keeps_prefill_mode(monkeypatch):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    monkeypatch.delenv("STRATA_I4_FAST", raising=False)
    monkeypatch.delenv("STRATA_I4_EXPERT", raising=False)
    monkeypatch.setenv("STRATA_I4_EXPERT_PAIR", "1")
    monkeypatch.setenv("STRATA_I4_PROJ", "0")
    monkeypatch.setenv("STRATA_I4_COMP", "0")
    pack = dict(H=4096, I=2048, chips=4, sharding="ep", routed_codecs={CODEC_S2K})
    moe = SimpleNamespace(P=pack)
    host = runner.Intellect4StrataHost.__new__(runner.Intellect4StrataHost)
    host.fast_decode, host.expert_sharding, host.chips = True, "ep", 4
    host.layers = [{"moe": moe}]

    host._prepare_decode_paths()

    assert moe.fast_pack["i4_expert_pair"]
    assert moe.fast_pack["fast_mckp_selector"].enabled
    assert "i4_expert_pair" not in pack and "fast_mckp_selector" not in pack


@pytest.mark.parametrize("switch, value", [("STRATA_GU_ROW_SPLIT", "1"), ("STRATA_I4_EXPERT_PAIR", "0"),
                                           ("STRATA_I4_EXPERT_PAIR", None)])
def test_decode_expert_pack_leaves_the_pair_readers_off(monkeypatch, switch, value):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    for name in ("STRATA_I4_FAST", "STRATA_I4_EXPERT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STRATA_I4_PROJ", "0")
    monkeypatch.setenv("STRATA_I4_COMP", "0")
    monkeypatch.setenv("STRATA_I4_EXPERT_PAIR", "1")
    if value is None:
        monkeypatch.delenv(switch)
    else:
        monkeypatch.setenv(switch, value)
    moe = SimpleNamespace(P=dict(H=4096, I=2048, chips=4, sharding="ep", routed_codecs={CODEC_S2K}))
    host = runner.Intellect4StrataHost.__new__(runner.Intellect4StrataHost)
    host.fast_decode, host.expert_sharding, host.chips = True, "ep", 4
    host.layers = [{"moe": moe}]

    host._prepare_decode_paths()

    assert "i4_expert_pair" not in moe.fast_pack


def test_stream_split_default_falls_back_to_released_prepare(monkeypatch):
    from tt_strata.kernels import bh_glm53_stream_prepare as fused

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.delenv("STRATA_STREAM_SPLIT", raising=False)
    monkeypatch.setattr(fused, "configured", lambda *args, **kw: True)
    released = object()
    prepare = Mock(side_effect=lambda *args, stream_split, **kw: None if stream_split else released)
    monkeypatch.setattr(fused, "prepare", prepare)
    hc = SimpleNamespace(fn_t=None, params_rm=None, rms_eps=1e-6)

    def run():
        return bh_kda_mla.BlackholeSinkhornMHC.prepare_decode(hc, None, None, 1e-6, fuse=True,
                                                            stream_split_default=True)

    assert run() is released
    assert [call.kwargs["stream_split"] for call in prepare.call_args_list] == [True, False]
    prepare.reset_mock()
    monkeypatch.setenv("STRATA_STREAM_SPLIT", "0")
    assert run() is released and not prepare.call_args.kwargs["stream_split"]


def test_layout_selection_before_open(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("STRATA_MOE_SHARDING", raising=False)
    assert runner.resolve_expert_sharding(None) == "ep"
    monkeypatch.setenv("STRATA_MOE_SHARDING", " TP4_I ")
    assert runner.resolve_expert_sharding(None) == "tp4_i"
    assert runner.resolve_expert_sharding("ep") == "ep"

    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setattr(sys, "argv", ["intellect4_runner", "--store", str(tmp_path), "--chips", "2"])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "--expert-sharding tp4_i requires --chips 4" in capsys.readouterr().err

    store = SimpleNamespace(cfg=CFG, expert_prefix=lambda lid: tmp_path / f"layer_{lid:02d}.mckp")
    with pytest.raises(ValueError, match="no compatible TP4_I source"):
        runner.validate_expert_sharding(store, 4, "tp4_i", 1)


@pytest.mark.parametrize("layout", ("ep", "tp4_i"))
def test_shared_partial_joins_routed_partial_before_reduction(monkeypatch, layout):
    monkeypatch.setenv("STRATA_FUSED_SHARED", "1")
    monkeypatch.setenv("STRATA_FAST_ROUTER", "1")
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    selector = mckp_dispatch.ModeSelector("intellect4", layout, 4)
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    calls = []
    sm = SimpleNamespace(
        pack_layer_from_mixed_store=Mock(return_value={"sharding": "ep", "chips": 4, "routed_codecs": {CODEC_S2K}}),
        moe_layer_ep=lambda *a, **kw: calls.append(("decode", kw["gu_exp_cpb"], kw["reduce"])) or "routed",
        reduce_sum_mesh=lambda a, n, **kw: calls.append(("reduce", a, n)) or "reduced",
    )
    smp = SimpleNamespace(moe_prefill_mckp_ep=lambda *a, **kw:
                          calls.append(("prefill", kw["T"], kw["gu_exp_cpb"], kw["reduce"])) or "routed")
    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="l1", DRAM_MEMORY_CONFIG="dram",
        add=lambda a, b, **kw: calls.append(("add", a, b)) or "local_sum",
        deallocate=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace(rows=lambda x, _: x)))
    monkeypatch.setattr(kernels, "strata_moe", sm, raising=False)
    monkeypatch.setattr(kernels, "strata_moe_prefill", smp, raising=False)
    strata_moe_tp4i = importlib.import_module("tt_strata.kernels.strata_moe_tp4i")

    packed = Mock(return_value="width_sharded")
    upload = Mock(return_value={"sharding": "tp4_i", "chips": 4, "routed_codecs": {CODEC_S2K}})
    monkeypatch.setattr(runner, "pack_tp4i", packed)
    monkeypatch.setattr(strata_moe_tp4i, "upload_packed_layer", upload)
    monkeypatch.setattr(bh_tp4_ops, "replicated_matrix", lambda *_: None)
    monkeypatch.setattr(runner, "_to_dev_rep", lambda *_, **kw: None)
    monkeypatch.setattr(bh_kda_mla, "BlackholeSwiGLUClamped", lambda *a, **kw: SimpleNamespace(
        forward_partial=lambda x, rows, **kw: calls.append(("shared", rows)) or "shared",
    ))

    store = SimpleNamespace(cfg=CFG, get_layer=lambda *_: torch.zeros(256), expert_prefix=lambda _: "layer_03")
    layer = runner.BlackholeDeepseekV4MoE("device", 4, store, 3, None, expert_sharding=layout, mckp_selector=selector)
    assert layer.P["fast_mckp_selector"] is selector
    ep = layout == "ep"
    if ep:
        sm.pack_layer_from_mixed_store.assert_called_once_with(
            "device", "layer_03", H=4096, I=2048, E=256, chips=4, act_mode="swiglu", alloc_inv_sxd=False,
        )
        packed.assert_not_called()
        upload.assert_not_called()
    else:
        sm.pack_layer_from_mixed_store.assert_not_called()
        assert packed.call_args.args[1]["I_loc"] == 512
        upload.assert_called_once_with("device", "width_sharded", dn_cpb_override=10)

    layer._route_npu = lambda x, rows, ids: calls.append(("route", rows)) or ("ids", "weights")
    layer.decode(SimpleNamespace(shape=(1, 1, 1, 4096)), None)
    assert calls == [("route", 1), ("decode", 10 if ep else 6, False), ("shared", 1),
                     ("add", "routed", "shared"), ("reduce", "local_sum", 4)]

    for count, rows in ((13, 32), (73, 128), (257, 512)):
        calls.clear()
        layer.prefill(SimpleNamespace(shape=(1, 1, rows, 4096)), count, None)
        assert calls == [("route", rows), ("prefill", count, 3 if ep else 8, False), ("shared", rows),
                         ("add", "routed", "shared"), ("reduce", "local_sum", 4)]


@pytest.mark.parametrize("layout", ("ep", "tp4_i"))
def test_host_passes_one_selector_to_all_expert_layers(monkeypatch, layout):
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "1")
    config = dict(CFG, hc_mult=4, hc_eps=1e-6, rms_norm_eps=1e-6, vocab_size=32, num_hidden_layers=2,
                  qk_rope_head_dim=64, hc_sinkhorn_iters=1, sliding_window=128, head_dim=128)
    state = {"hc_head_fn": torch.zeros(4, 4 * config["hidden_size"]), "hc_head_base": torch.zeros(4)}
    store = SimpleNamespace(cfg=config, get_global=lambda name: state.get(name, torch.zeros(1, 1)),
                            get_layer=lambda *_: torch.zeros(1))
    monkeypatch.setenv("STRATA_CHECK_UPLOADS", "0")  # there is no chip here
    tt = SimpleNamespace(as_tensor=Mock(), bfloat16="bf16", ROW_MAJOR_LAYOUT="row", DRAM_MEMORY_CONFIG="dram")
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace(norm_weight=Mock())))
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(fwht128_matrix=Mock()), raising=False)
    monkeypatch.setattr(bh_tp4_ops, "rep_kw", lambda *_: {})
    monkeypatch.setattr(bh_tp4_ops, "sharded_col_lm_head", Mock())
    monkeypatch.setattr(bh_kda_mla, "BlackholeSinkhornMHC", Mock())
    monkeypatch.setattr(runner, "validate_expert_sharding", Mock())
    monkeypatch.setattr(runner, "_to_dev_rep", Mock())
    monkeypatch.setattr(runner, "_build_dsv4_rope_dev", Mock())
    monkeypatch.setattr(runner, "_make_j64_dev", Mock())
    monkeypatch.setattr(runner, "BlackholeDeepseekV4Attention", Mock(return_value=SimpleNamespace(has_comp=False)))
    moe = Mock()
    monkeypatch.setattr(runner, "BlackholeDeepseekV4MoE", moe)

    runner.Intellect4StrataHost(store, "device", max_seq=128, expert_sharding=layout)

    first, second = [call.kwargs["mckp_selector"] for call in moe.call_args_list]
    assert first is second and first.enabled and first.sharding == layout and first.runner == "intellect4"


@pytest.mark.parametrize("real, rows, ep, tp", [(13, 32, 80, 272), (73, 128, 96, 288), (257, 512, 176, 368)])
def test_prompt_shapes_at_context_limit(real, rows, ep, tp):
    assert runner.prompt_pieces(512 + real, 512 + real, trim_to_limit=False) == [
        (0, 512, 512), (512, real, rows),
    ]
    assert mckp_bucket_capacity(64, 6, rows) == ep
    assert mckp_bucket_capacity(256, 6, rows) == tp


def test_repacking_intellect4_records_source_checksum(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "out"
    experts = out / "experts"
    experts.mkdir(parents=True)
    prefix = experts / "layer_00.mckp"
    old_image = Path(f"{prefix}.bh_tp4i.bin")
    old_image.write_bytes(b"old image")
    (source / "config.json").write_text(json.dumps({**CFG, "n_routed_experts": 4}))
    weights = {f"layers.0.ffn.experts.{e}.{proj}.weight": "mock"
               for e in range(4) for proj in ("w1", "w2", "w3")}
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    monkeypatch.setattr(pack_intellect4, "E_MOE", 4)
    monkeypatch.setattr(pack_intellect4, "N_LAYERS", 1)
    monkeypatch.setattr(pack_intellect4, "safe_open", lambda *a, **k: SimpleNamespace(get_tensor=lambda _: torch.ones(1)))
    monkeypatch.setattr(pack_intellect4, "pack_expert_codes_bytes", lambda *a: (b"a", b"bc", b"d", b"e"))

    pack_intellect4.pack_store(source, out, workers=1, experts_only=True)
    assert not old_image.exists()
    codes = Path(f"{prefix}.bin").read_bytes()
    assert json.loads(Path(f"{prefix}.json").read_text())["codes_sha256"] == hashlib.sha256(codes).hexdigest()


@pytest.mark.parametrize("truncated", (False, True))
def test_ep_uses_codes_when_image_is_stale_or_short(monkeypatch, tmp_path, capsys, truncated):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    spec = importlib.util.spec_from_file_location("ep_loader_under_test", Path(kernels.__file__).with_name("strata_moe.py"))
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    prefix = tmp_path / "layer.mckp"
    raw = Path(f"{prefix}.bin")
    raw.touch()
    records = [dict(e=e, codec=CODEC_S2K) for e in range(256)]
    Path(f"{prefix}.json").write_text(json.dumps(dict(H=4096, I=2048, E=256, codes_sha256="current", records=records)))
    Path(f"{prefix}.bh_ep4.bin").write_bytes(bytes(19 if truncated else 20))
    Path(f"{prefix}.bh_ep4.json").write_text(json.dumps(dict(
        H=4096, I=2048, E=256, banks=8, chips=4, mckp_sha256="current" if truncated else "previous",
        tensors={name: {"nbytes": 5, "off": i * 5, "shape": [5]}
                 for i, name in enumerate(("gu", "gu_meta", "dn", "dn_meta"))},
    )))
    memmap = np.memmap

    def map_codes(path, *args, **kwargs):
        if Path(path) == raw:
            raise RuntimeError("reading current codes")
        return memmap(path, *args, **kwargs)

    monkeypatch.setattr(np, "memmap", map_codes)
    dev = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8, y=1))
    with pytest.raises(RuntimeError, match="reading current codes"):
        sm.pack_layer_from_mixed_store(dev, prefix, H=4096, I=2048, E=256, chips=4)
    cause = "expected 20 bytes, found 19" if truncated else "unverified MCKP codes"
    assert cause in capsys.readouterr().out
