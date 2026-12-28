# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import sys
from types import SimpleNamespace

import pytest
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


def test_every_prompt_piece_has_its_page_tables_before_a_trace(monkeypatch):
    from types import SimpleNamespace

    from tt_strata.runners import compressed_decode as cd, deepseek_v41_runner as ds
    from tt_strata.runners.prompt_pieces import prompt_pieces, window_span

    made, max_seq, window = set(), 2048, 128
    monkeypatch.setattr(cd, "pages_from", lambda attn, name, pages, first, dev, chips: made.add((name, first)))
    attn = SimpleNamespace(window=window, max_seq=max_seq, n_kv_pages=1, n_comp_pages=1, dev=None, chips=1)
    for rate in (1, 2):
        cd.prepare_tables(attn, rate, piece=ds.PIECES[-1])
    for length in range(1, max_seq + 1):
        for start, _, rows in prompt_pieces(length, max_seq, ds.PIECES):
            assert ("window", start + window_span(start, rows, window)[2]) in made
            assert {("groups", start), ("groups", start // 2)} <= made


@pytest.mark.parametrize("fused", ["0", "1"])
def test_warm_up_compares_the_trace_with_the_path_it_records(monkeypatch, fused):
    """The eager step never has the fused attention. A near tie between the two must not turn the trace off."""
    monkeypatch.setenv("STRATA_DS_FUSED_ATTN", fused)
    given = {}
    trace = SimpleNamespace(
        inputs=None, rates=[], _trace_failed=False, warm_eager=lambda steps: iter(()), run=lambda tok, pos: "fixed step",
        warm=lambda **kw: given.update(kw),
    )
    host = DeepSeekV41StrataHost.__new__(DeepSeekV41StrataHost)
    host._decode_trace, host.max_seq, host.vocab, host.pieces, host.use_trace = trace, 64, 100, (32,), True
    monkeypatch.setattr(host, "_decode_eager", lambda tok, pos: "eager step", raising=False)
    for _, step in host.warm_up_steps():
        step()
    assert given["eager"](1, 1) == ("fixed step" if fused == "1" else "eager step")
