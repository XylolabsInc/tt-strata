# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import pytest
import torch

from test_compressed_attention_device import host_topk


@pytest.mark.parametrize("dtype, index_dtype", [(torch.bfloat16, torch.uint16), (torch.float32, torch.uint32)])
def test_sim_topk_supplies_positions_for_deepseek_scatter(monkeypatch, dtype, index_dtype):
    scores = torch.tensor([[[[2, -1, 3, 5, 4]]]], dtype=dtype)

    def from_torch(data, *, dtype, layout, device):
        assert layout == "tile" and device == "simulator"
        assert data.dtype == dtype
        return data

    tt = SimpleNamespace(to_torch=lambda x: scores, from_torch=from_torch, TILE_LAYOUT="tile",
                         bfloat16=torch.bfloat16, uint16=torch.uint16, uint32=torch.uint32)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    x = SimpleNamespace(dtype=dtype, padded_shape=(1, 1, 32, 32), device=lambda: "simulator")
    values, indices = host_topk(x, k=3, dim=3, largest=True, sorted=True)
    assert values.tolist() == [[[[5, 4, 3]]]]
    assert indices is not None and indices.dtype == index_dtype
    assert indices.tolist() == [[[[3, 4, 2]]]]
