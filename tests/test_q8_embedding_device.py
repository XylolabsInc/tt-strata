# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os

import pytest
import torch

from tt_strata.kernels.q8_embedding import PackedEmbedding
from tt_strata.runners.deepseek_v41_runner import DeepSeekV41StrataHost, _unpack_q8_g32
from tt_strata.runners.prompt_pieces import prompt_pieces

pytestmark = pytest.mark.skipif(os.getenv("TENSIX_RUN_SILICON") != "1", reason="requires a chip or the simulator")
LENGTHS = (1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512)
PIECES = (32, 128, 512)


@pytest.fixture(scope="module")
def device():
    import ttnn

    dev = ttnn.open_device(device_id=0, trace_region_size=0)
    dev.enable_program_cache()
    yield dev
    ttnn.close_device(dev)


def pairs(vocab, hidden, *, extreme=False):
    rng = torch.Generator().manual_seed(hidden)
    codes = torch.randint(-127, 128, (vocab, hidden), generator=rng, dtype=torch.int8)
    scales = torch.randint(0x3880, 0x4280, (vocab, hidden // 32), generator=rng, dtype=torch.int16)
    if extreme:
        scales[0, :8] = torch.tensor([0, -32768, 1, 127, 128, 0x7F7F, -129, -16419], dtype=torch.int16)
        codes[0, 0:32] = torch.arange(-16, 16)
    return codes, scales.view(torch.bfloat16)


def ids_on_device(dev, ids):
    import ttnn

    return ttnn.from_torch(ids.reshape(1, -1), dtype=ttnn.uint32, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def check_words(device, packed, ids, expected, *, rows=None, output_rows=None):
    import ttnn

    tok = ids_on_device(device, ids)
    out = packed.lookup(tok, rows=rows, output_rows=output_rows)
    got = ttnn.to_torch(out).reshape(out.shape[-2], out.shape[-1])
    torch.testing.assert_close(got.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    ttnn.deallocate(out)
    ttnn.deallocate(tok)
    return got


def test_ling_column_shard_lookup(device):
    import ttnn

    vocab, hidden = 137, 1024
    q, s = pairs(vocab, hidden, extreme=True)
    bf = _unpack_q8_g32(q, s)
    packed = PackedEmbedding(device, (q, s), chips=1, shard_dim=1)
    ids = torch.tensor([0, vocab - 1, vocab - 1] + list(range(1, vocab))).repeat(4)
    for n in LENGTHS:
        padded = prompt_pieces(n, 512, PIECES)[0][2]
        indices = torch.nn.functional.pad(ids[:n], (0, padded - n))
        check_words(device, packed, indices, bf[indices])
    # Decode takes the first ID and leaves the other tile rows at +0.
    for token in (0, vocab - 1, 3):
        indices = torch.tensor([token] + [0] * 31)
        expect = torch.zeros((32, hidden), dtype=torch.bfloat16)
        expect[0] = bf[token]
        check_words(device, packed, indices, expect, rows=1, output_rows=32)
    assert len(packed.programs) == 4
    n_programs = device.num_program_cache_entries()
    first, last = (ids_on_device(device, torch.full((32,), token)) for token in (0, vocab - 1))
    assert first.buffer_address() != last.buffer_address()
    a = packed.lookup(first, rows=1)
    b = packed.lookup(last, rows=1)
    assert a.buffer_address() != b.buffer_address()
    for tensor, token in ((a, 0), (b, vocab - 1)):
        assert torch.equal(ttnn.to_torch(tensor).reshape(-1).view(torch.int16), bf[token].view(torch.int16))
    assert device.num_program_cache_entries() == n_programs


def test_deepseek_vocab_shards_lookup_and_owner_mask(device):
    rank_vocab, hidden = 41, 5120
    host = DeepSeekV41StrataHost.__new__(DeepSeekV41StrataHost)
    host.chips, host.embed_sharded, host.embed_part_v = 4, True, rank_vocab
    q, s = pairs(4 * rank_vocab, hidden)
    bf = _unpack_q8_g32(q, s)
    edges = [0, len(q) - 1] + [i for edge in range(rank_vocab, len(q), rank_vocab) for i in (edge - 1, edge)]
    ids = edges + [edges[2], 0, edges[3]] * 171

    for rank in range(host.chips):
        lo, hi = rank * rank_vocab, (rank + 1) * rank_vocab
        table = PackedEmbedding(device, (q[lo:hi], s[lo:hi]), chips=1, shard_dim=0)
        for real in (len(edges), *LENGTHS[rank::host.chips]):
            padded = prompt_pieces(real, 512, PIECES)[0][2]
            indices = ids[:real] + [0] * (padded - real)
            local, owner = host._embedding_inputs(indices)
            ix = local[rank].long()
            got = check_words(device, table, ix, bf[lo + ix])
            select = owner[rank, 0, :, 0].bool()
            assert select.tolist() == [lo <= token < hi for token in indices]
            assert torch.equal(got[select].view(torch.int16), bf[torch.tensor(indices)[select]].view(torch.int16))
        local, _ = host._embedding_inputs([hi - 1])
        check_words(device, table, local[rank].long(), bf[hi-1:hi])
