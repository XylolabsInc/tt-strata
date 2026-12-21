# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Packing and decode must agree on the nonempty slices of every bank."""

import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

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
    header = dict(banks=8, H=2560, I=768, E=4, chips=4, dn_cpb=stored, gu_r=1, dn_r=1, gu_wrow=1, dn_wrow=1)
    (tmp_path / "x.bh_ep4.json").write_text(json.dumps(header))
    (tmp_path / "x.bh_ep4.bin").touch()
    monkeypatch.setattr(np, "fromfile", MagicMock(side_effect=RuntimeError("prepacked")))
    monkeypatch.setattr(np, "memmap", MagicMock(side_effect=RuntimeError("raw")))
    with pytest.raises(RuntimeError, match="prepacked" if fast else "raw"):
        sm.pack_layer_from_bfp4_store(None, tmp_path / "x", H=2560, I=768, E=4, chips=4, gu_ps=1)
