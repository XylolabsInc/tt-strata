# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import mmap
import os

import numpy as np
import pytest
import torch
from test_compressed_attention_device import MAX_SEQ, device  # noqa: F401
from test_compressed_decode_device import check_fixed_decode
from test_warm_up_compressed_device import VOCAB, deepseek

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")


@pytest.fixture
def engram(tmp_path):
    from tt_strata.runners.deepseek_v41_runner import HostMmapEngramProvider

    # A single 2-gram column backed by 17 different 32-wide FP8 rows.
    path = tmp_path / "engram.bin"
    weights = bytes(24 + (i * 11 + i // 32) % 32 for i in range(17 * 32))
    path.write_bytes(weights + bytes([127] * 17))
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as rows:
        provider = HostMmapEngramProvider.__new__(HostMmapEngramProvider)
        provider._mmaps = {0: (f, rows, 0, len(weights), 32, 1)}
        provider._fp8_lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        provider._ue8_lut = (np.arange(256, dtype=np.int32) << 23).view(np.float32)
        provider.cache = np.zeros(MAX_SEQ, dtype=np.int64)
        provider.token_map = np.arange(VOCAB, dtype=np.int64)
        provider.max_ngram, provider.pad_id = 2, 0
        provider.multipliers = np.array([[31, 113]], dtype=np.int64)
        provider.primes = np.array([[[17]]], dtype=np.int64)
        provider.offsets = np.array([[0]], dtype=np.int64)
        yield provider


def test_deepseek_fixed_decode(device, monkeypatch, engram):  # noqa: F811
    host, prefill, _ = deepseek(device, monkeypatch, use_trace=True, engram_provider=engram)
    check_fixed_decode(device, monkeypatch, host, prefill, "DeepSeek-V4.1", 1)
