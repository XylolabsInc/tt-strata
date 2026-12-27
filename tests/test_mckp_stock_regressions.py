# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for stock MCKP programs with the fast unpack disabled."""

import os

import pytest

if not os.environ.get("TT_METAL_SIMULATOR"):
    pytest.skip("requires Blackhole ttsim", allow_module_level=True)

import torch
import ttnn

from tt_strata.format.tensix_format import CODEC_S2K, CODEC_S3K
from tt_strata.kernels import strata_moe as moe
from tt_strata.kernels import strata_moe_prefill as prefill


@pytest.fixture(scope="module")
def device():
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def upload(dev, tensor, *, dtype=ttnn.bfloat16, tiled=False, l1=False):
    return ttnn.from_torch(tensor, device=dev, dtype=dtype,
                          layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
                          memory_config=ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG)


def allocate(dev, rows, width, *, dtype=ttnn.bfloat16, tiled=False, l1=False):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, rows, width)), dtype,
        ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT, dev,
        ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG,
    )


def test_bucketer_rejects_an_800_bucket_request(device):
    routes = torch.zeros(512, 32, dtype=torch.int32)
    routes[:477, :16] = torch.arange(16, dtype=torch.int32)
    routes[477:, :16] = torch.arange(16, 576, dtype=torch.int32).reshape(35, 16)
    ids = upload(device, routes.reshape(1, 1, 512, 32), dtype=ttnn.uint16)
    weights = upload(device, torch.ones((1, 1, 512, 32), dtype=torch.bfloat16))
    meta = upload(device, torch.zeros((576 * 8, 64), dtype=torch.uint8), dtype=ttnn.uint8)
    packed = dict(E=576, E_loc=576, banks=8, gu_meta=meta)
    with pytest.raises(ValueError, match=r"rank 0 needs 800 expert buckets, capacity is 768"):
        prefill.bucket_local_experts(ids, weights, packed, T=512, k=16, max_buckets=768)
