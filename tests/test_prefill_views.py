# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU emulation of tile order for a batched, row-independent FWHT."""

import importlib
import sys
from unittest.mock import MagicMock

import pytest
import torch

from tt_strata.format.tensix_format import get_h128


@pytest.mark.parametrize("routed_codecs", [{0, 2, 3}, {1, 2}])
def test_batched_mckp_rejects_unsupported_expert_view_before_dispatch(monkeypatch, routed_codecs):
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    mod = importlib.import_module("tt_strata.kernels.strata_moe_prefill")
    with pytest.raises(ValueError, match="Mixed-codec batched prefill cannot dispatch"):
        mod.moe_prefill_mckp_ep(None, {"routed_codecs": routed_codecs}, None, None, T=128, k=6)


def _tile_view(tensor, shape):
    # An alias preserves tile order and the order of values inside a tile.
    *_, rows, cols = tensor.shape
    tiles = tensor.reshape(-1, rows // 32, 32, cols // 32, 32).transpose(2, 3)
    return tiles.reshape(-1, shape[-2] // 32, shape[-1] // 32, 32, 32).transpose(2, 3).reshape(shape)


@pytest.mark.parametrize("cols", [640, 768, 1280, 4096])
@pytest.mark.parametrize("tiled", [False, True])
def test_grouped_tile_fwht(monkeypatch, cols, tiled):
    tt = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    mod = importlib.import_module("tt_strata.kernels.strata_moe_prefill")
    monkeypatch.setattr(mod, "ttnn", tt)
    monkeypatch.setenv("STRATA_TILE_FWHT", "1")
    x = torch.randn(1, 1, 64, cols)
    h = get_h128(dtype=torch.float32)
    xt = MagicMock()
    xt.layout, xt.shape = tt.TILE_LAYOUT, x.shape
    xt.memory_config.return_value.is_sharded.return_value = False
    tt.experimental.view.side_effect = lambda a, s: _tile_view(x if a is xt else a, s)
    tt.matmul.side_effect = lambda a, b, **kw: a @ b
    tt.to_layout.side_effect = lambda a, layout: a

    out = mod._fwht128_batched_tile(xt, h, dim=cols, rows_pad=64, tiled_output=tiled)
    torch.testing.assert_close(out, (x.reshape(-1, 128) @ h).reshape_as(x))
    assert tt.to_layout.call_count == int(not tiled)
    assert all(call.args[0] is not xt for call in tt.deallocate.call_args_list)


@pytest.mark.parametrize("use_view", [False, True])
@pytest.mark.parametrize("own_input", [False, True])
def test_fwht_input_lifetime(monkeypatch, use_view, own_input):
    tt = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    mod = importlib.import_module("tt_strata.kernels.strata_moe_prefill")
    monkeypatch.setattr(mod, "ttnn", tt)
    monkeypatch.setenv("STRATA_TILE_FWHT", str(int(use_view)))
    x = MagicMock()
    x.layout, x.shape = tt.TILE_LAYOUT, (1, 1, 64, 1792)
    x.memory_config.return_value.is_sharded.return_value = False
    events = []

    def layout(value, _layout):
        events.append("copy" if value is x else "reformat")
        return MagicMock()

    def release(value):
        if value is x:
            events.append("free")

    tt.to_layout.side_effect = layout
    tt.experimental.view.side_effect = lambda *args: MagicMock()
    tt.matmul.side_effect = lambda *args, **kwargs: events.append("matmul") or MagicMock()
    tt.deallocate.side_effect = release
    mod._fwht128_batched_tile(x, MagicMock(), rows_pad=64, dim=1792, tiled_output=True, deallocate_input=own_input)
    assert events.count("free") == int(own_input)
    if own_input:
        if use_view:
            assert events == ["matmul", "free"]
        else:
            assert events[:3] == ["copy", "free", "reformat"]
