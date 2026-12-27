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


def test_decode_tail_only_overwrites_previous_cb_contents(device):
    H, I = 1024, 256
    for codec in (CODEC_S2K, CODEC_S3K):
        codes = torch.full((H, I), (1 << codec) - 1, dtype=torch.uint8)
        scales = torch.ones(H, I // 64, dtype=torch.bfloat16)
        gate = dict(codec=codec, q=torch.zeros(2 * I, H, dtype=torch.uint8),
                    scales=torch.ones(2 * I, H // 64, dtype=torch.bfloat16))
        packed = moe.pack_layer(device, [gate], [dict(codec=codec, q=codes, scales=scales)],
                                torch.ones(1, I, dtype=torch.bfloat16), H=H, I=I, gu_ps=1, dn_cpb=4)
        ids = upload(device, torch.zeros((1, 1, 1, 32), dtype=torch.int32), dtype=ttnn.uint16, l1=True)
        for value in (1.0, 0.0, 0.0):
            h = upload(device, torch.full((1, 1, 1, I), value, dtype=torch.bfloat16), tiled=True, l1=True)
            result = moe.down(h, packed, ids, 1)
            words = ttnn.to_torch(result)
            assert torch.isfinite(words).all()
            assert bool(torch.count_nonzero(words)) is bool(value), f"codec={codec}, input={value}"
            ttnn.deallocate(result)
            ttnn.deallocate(h)
        ttnn.deallocate(ids)
        for tensor in packed.values():
            if isinstance(tensor, ttnn.Tensor):
                ttnn.deallocate(tensor)


def describe_batch(dev, monkeypatch, *, H=1024, I=512, cpb=4):
    buffers = [allocate(dev, 1, 32, dtype=ttnn.uint32), allocate(dev, 1, 64, dtype=ttnn.uint16)]
    meta = allocate(dev, 8, 64, dtype=ttnn.uint8)
    bank_cols = moe._dn_bank_cols(H, 8)
    packed = dict(H=H, I=I, banks=8, gu_ps=1, dn_cpb=cpb, bank_cols=bank_cols,
                  core_slices=moe._dn_core_slices(bank_cols, cpb), gu=meta, gu_meta=meta, dn=meta, dn_meta=meta)
    descriptors = []
    monkeypatch.setattr(ttnn, "generic_op", lambda tensors, program: descriptors.append(program))

    def call(*, down=False, l1=False):
        x = allocate(dev, 32, I if down else H, tiled=down, l1=l1)
        fn = prefill._down_mckp_batch if down else prefill._gate_up_mckp_batch
        try:
            ttnn.deallocate(fn(x, packed, *buffers, max_buckets=1))
            return descriptors[-1]
        finally:
            ttnn.deallocate(x)

    return call


def test_ep_down_ring_matches_every_worker_stride(device, monkeypatch):
    call = describe_batch(device, monkeypatch, H=4096, I=2048, cpb=5)
    prog = call(down=True)
    output_cb = next(cb for cb in prog.cbs if cb.format_descriptors[0].buffer_index == 16)
    assert output_cb.total_size == 12 * 2048


def test_prefill_cache_distinguishes_tensor_accessors(device, monkeypatch):
    call = describe_batch(device, monkeypatch)
    for down in (False, True):
        dram = call(down=down)
        l1 = call(down=down, l1=True)
        assert list(dram.kernels[0].compile_time_args) != list(l1.kernels[0].compile_time_args)
        assert list(dram.kernels[0].compile_time_args) == list(call(down=down).kernels[0].compile_time_args)


def test_prefill_cache_tracks_changed_fidelity(device, monkeypatch):
    call = describe_batch(device, monkeypatch)
    for down in (False, True):
        monkeypatch.setenv("STRATA_FIDELITY", "hifi3")
        a = call(down=down)
        monkeypatch.setenv("STRATA_FIDELITY", "hifi2")
        b = call(down=down)
        assert a.kernels[2].config.math_fidelity == ttnn.MathFidelity.HiFi3
        assert b.kernels[2].config.math_fidelity == ttnn.MathFidelity.HiFi2
