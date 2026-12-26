# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

from tt_strata.kernels.q8_embedding import PackedEmbedding
from tt_strata.runners.ling32_flash_runner import Ling32FlashHost


pytestmark = pytest.mark.skipif(
    os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator",
)


@pytest.fixture(scope="module")
def device():
    import ttnn

    slow = os.getenv("TT_METAL_SLOW_DISPATCH_MODE") or os.getenv("TT_METAL_SIMULATOR")
    dev = ttnn.open_device(device_id=0, trace_region_size=0 if slow else 1 << 20)
    dev.enable_program_cache()
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def test_ling_decode_gather_keeps_token_zero_rows(device, monkeypatch):
    import ttnn
    from tensix_runner import ops

    host = Ling32FlashHost.__new__(Ling32FlashHost)
    host.device, host.chips = device, 1
    q = torch.stack([torch.arange(-64, 64, dtype=torch.int8), torch.full((128,), 12, dtype=torch.int8)])
    s = torch.tensor([[0.5, 0.25, 2, -1], [2, 1, 0.25, 0.5]], dtype=torch.bfloat16)
    reference = (q.float().reshape(2, 4, 32) * s.float().unsqueeze(-1)).reshape(2, 128).bfloat16()
    expected = reference[[1] + [0] * 31]
    host.embedding = ttnn.from_torch(reference, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ids = host._make_ids([1], device=True)
    # Inspect every logical row at the gather boundary, before the decode slice.
    monkeypatch.setattr(ops, "rows", lambda tensor, rows: tensor)
    host.packed_embedding = None
    legacy = host._embed(ids, 1)
    host.packed_embedding = PackedEmbedding(device, (q, s), chips=1, shard_dim=1)
    packed = host._embed(ids, 1)
    try:
        for out in (legacy, packed):
            got = ttnn.to_torch(out).reshape(32, 128)
            torch.testing.assert_close(got.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    finally:
        for tensor in (legacy, packed, ids):
            ttnn.deallocate(tensor)



@pytest.mark.skipif(
    any(os.getenv(name) for name in (
        "TT_METAL_SIMULATOR", "TT_METAL_SLOW_DISPATCH_MODE", "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    )), reason="recording and replay require fast dispatch on a real chip",
)
def test_packed_embedding_trace_and_eager_keep_their_own_addresses(device):
    import ttnn

    q = torch.tensor([[2] * 128, [6] * 128], dtype=torch.int8)
    s = torch.full((2, 4), 0.25, dtype=torch.bfloat16)
    table = PackedEmbedding(device, (q, s), chips=1, shard_dim=1)

    def ids(token, dev=None):
        data = torch.full((1, 32), token, dtype=torch.int32)
        return ttnn.from_torch(data, dtype=ttnn.uint32, device=dev)

    def check_words(output, value):
        assert torch.equal(ttnn.to_torch(output), torch.full((1, 1, 32, 128), value, dtype=torch.bfloat16))

    left, right = ids(1, device), ids(0, device)
    assert left.buffer_address() != right.buffer_address()
    warm = table.lookup(left, decode=True)
    check_words(warm, 1.5)
    ttnn.deallocate(warm)
    programs = device.num_program_cache_entries()

    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        recorded = table.lookup(left, decode=True)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        check_words(recorded, 1.5)
        eager = table.lookup(right, decode=True)
        assert eager.buffer_address() != recorded.buffer_address()
        check_words(eager, 0.5)
        ttnn.copy_host_to_device_tensor(ids(0), left, cq_id=0)
        ttnn.copy_host_to_device_tensor(ids(1), right, cq_id=0)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        check_words(recorded, 0.5)
        check_words(eager, 0.5)
        check_words(table.lookup(right, decode=True), 1.5)
        assert device.num_program_cache_entries() == programs
    finally:
        ttnn.release_trace(device, trace)
