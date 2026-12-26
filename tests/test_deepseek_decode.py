# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import torch
from test_compressed_decode import StandIn

from tt_strata.runners.compressed_decode import DecodeInputs
from tt_strata.runners.deepseek_v41_runner import DeepSeekV41StrataHost


def test_sharded_embedding_and_engram_inputs_change_in_place(monkeypatch):
    tt = StandIn()
    tt.ShardTensorToMesh = lambda dev, dim: ("shard", dim)
    tt.ReplicateTensorToMesh = lambda dev: ("replicate",)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    calls = []

    def hashes(ids, pos):
        calls.append((ids, pos))
        return torch.tensor([[[ids[0], pos]]])

    host = DeepSeekV41StrataHost.__new__(DeepSeekV41StrataHost)
    host.chips, host.embed_sharded, host.embed_part_v = 4, True, 16
    host.engram_idx_map = {0: 0}
    host.engram_provider = SimpleNamespace(
        compute_hashes=hashes, lookup_rows_bf16=lambda lid, ids, pad: ids.reshape(1, 1, 1, 2).to(torch.bfloat16),
    )
    host.layers = [(object(), None, None, None, None, None, None)]
    inputs = DecodeInputs(object(), 4, 128, 512, (), 0)
    host._write_decode_token(inputs, 18, 10)
    ids, mask, engram = inputs.ids, inputs.embed_mask, inputs.engrams[0]
    assert ids.flatten().tolist() == [0, 2, 0, 0]
    assert mask.flatten().tolist() == [0, 1, 0, 0]
    assert engram.flatten().tolist() == [18, 10]

    tt.events.clear()
    host._write_decode_token(inputs, 55, 11)
    assert tt.events == ["stage", "write"] * 3
    assert inputs.ids is ids and inputs.embed_mask is mask and inputs.engrams[0] is engram
    assert ids.flatten().tolist() == [0, 0, 0, 7]
    assert mask.flatten().tolist() == [0, 0, 0, 1]
    assert engram.flatten().tolist() == [55, 11]
    assert calls == [([18], 10), ([55], 11)]
