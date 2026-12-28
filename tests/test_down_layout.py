# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Packing and decode must agree on the nonempty slices of every bank."""

import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from tt_strata.format.tensix_format import CODEC_S15_5TRIT, CODEC_S2K
from tt_strata.packers import prepack_bfp4_bh_ep4 as prepack


def test_trim_down_layout(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    sm = importlib.import_module("tt_strata.kernels.strata_moe")
    for hidden in (1536, 2560, 2656, 4096):
        banks = sm._dn_bank_cols(hidden, 8)
        for cpb in range(1, 17):
            used = sm._dn_layout_width(cpb, banks)
            packed = prepack._dn_core_slices(banks, cpb)
            trimmed = sm._dn_core_slices(banks, used)
            assert [s for s in packed if s[2]] == [s for s in trimmed if s[2]]
    assert sm._dn_layout_width(13, sm._dn_bank_cols(2560, 8)) == 10
    assert sm._dn_layout_width(13, sm._dn_bank_cols(4096, 8)) == 13
    with pytest.raises(ValueError):
        sm._dn_layout_width(0, banks)


def test_identical_prepacked_weights_for_empty_down_slices(tmp_path):
    h, i, e = 2560, 256, 4
    raw = np.random.default_rng(42).bytes(h * i * 3 * e // 1024 * 576)
    banks = {}
    for workers in (9, 10, 13):
        path = tmp_path / f"{workers}.bfp4.bin"
        path.write_bytes(raw)
        prepack.prepack_one(path, H=h, I=i, E=e, dn_cpb=workers)
        banks[workers] = (tmp_path / f"{path.name}.bh_ep4.bin").read_bytes()
    assert banks[13] == banks[10]
    assert banks[9] != banks[10]


@pytest.mark.parametrize("stored,requested,fast", [(13, 10, True), (10, 13, True), (10, 9, False), (9, 9, True)])
def test_prepack_checks_effective_worker_count(monkeypatch, tmp_path, stored, requested, fast):
    import json

    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    sm = importlib.import_module("tt_strata.kernels.strata_moe")
    monkeypatch.setattr(sm, "_dram_banks", lambda *args: 8)
    monkeypatch.setenv("STRATA_DN_CPB", str(requested))
    header = dict(banks=8, H=2560, I=768, E=4, chips=4, dn_cpb=stored, gu_r=1, dn_r=1, gu_wrow=1, dn_wrow=1,
                  tensors={"gu": {"off": 0, "nbytes": 1, "shape": [1]}})
    (tmp_path / "x.bh_ep4.json").write_text(json.dumps(header))
    (tmp_path / "x.bh_ep4.bin").touch()
    def load_file(path, *, mode, **kwargs):
        raise RuntimeError("prepacked" if mode == "c" else "raw")

    monkeypatch.setattr(np, "memmap", load_file)
    with pytest.raises(RuntimeError, match="prepacked" if fast else "raw"):
        sm.pack_layer_from_bfp4_store(None, tmp_path / "x", H=2560, I=768, E=4, chips=4, gu_ps=1)


@pytest.mark.parametrize("chips", [1, 2, 4])
def test_mixed_prepack_rank_axis(monkeypatch, tmp_path, chips):
    import json

    runtime = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", runtime)
    sm = importlib.import_module("tt_strata.kernels.strata_moe")
    monkeypatch.setattr(sm, "ttnn", runtime)
    monkeypatch.setattr(sm, "_dram_banks", lambda *args: 8)
    monkeypatch.setattr(sm, "_bank_grid", lambda banks: None)
    monkeypatch.delenv("STRATA_DN_CPB", raising=False)
    runtime.from_torch.side_effect = lambda t, **kw: t
    runtime.ShardTensorToMesh.return_value = "shard"
    prefix = tmp_path / "layer.mckp"
    manifest = dict(H=768, I=1024, E=4, act_mode="clamped_relu2")
    (tmp_path / "layer.mckp.json").write_text(json.dumps(manifest))
    header = dict(**manifest, banks=8, chips=chips, gu_ps=1, dn_cpb=3, gu_r=1, dn_r=1,
                  gu_wrow=1024, dn_wrow=1024, tensors={})
    arrays = {}
    with (tmp_path / f"layer.mckp.bh_ep{chips}.bin").open("wb") as f:
        for i, name in enumerate(("gu", "gu_meta", "dn", "dn_meta")):
            shape = (chips, 32, 64) if i % 2 else (chips, 1, 8192)
            data = np.random.default_rng(i).integers(0, 256, shape, dtype=np.uint8)
            if name.endswith("_meta"):
                codes = data.reshape(chips, 4, 8, 64).view("<u4")[..., 0]
                codes.fill(255)
                for expert in range(4):
                    codes[expert % chips, expert] = CODEC_S2K if expert % 2 else CODEC_S15_5TRIT
            header["tensors"][name] = dict(off=f.tell(), shape=shape, nbytes=data.nbytes)
            data.tofile(f)
            arrays[name] = data
    (tmp_path / f"layer.mckp.bh_ep{chips}.json").write_text(json.dumps(header))

    weights = sm.pack_layer_from_mixed_store(None, prefix, **manifest, chips=chips, dn_cpb=6)
    for name, expected in arrays.items():
        t = weights[name]
        assert t.ndim == (2 if chips == 1 else 3)
        if not name.endswith("_meta"):
            # Reassemble the small pages of each bank.
            t = t.reshape(chips, -1, 8, t.shape[-1] // 8).transpose(1, 2)
        np.testing.assert_array_equal(t.reshape(expected.shape).numpy(), expected)
    if chips == 1:
        runtime.ShardTensorToMesh.assert_not_called()
        runtime.ReplicateTensorToMesh.assert_not_called()
        assert all("mesh_mapper" not in call.kwargs for call in runtime.from_torch.call_args_list)
    else:
        assert runtime.from_torch.call_args_list[0].kwargs["mesh_mapper"] == "shard"
    # A different division of real columns cannot reuse this file.
    with pytest.raises(FileNotFoundError, match="layer.mckp.bin"):
        sm.pack_layer_from_mixed_store(None, prefix, **manifest, chips=chips, dn_cpb=2)
