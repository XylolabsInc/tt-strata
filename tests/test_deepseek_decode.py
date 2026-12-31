# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_compressed_decode import StandIn

from tt_strata.runners.compressed_decode import DecodeInputs
from tt_strata.runners.deepseek_v41_runner import DeepSeekV41StrataHost


@pytest.mark.parametrize("chips, metadata, override, expected", [
    (4, {}, None, True),
    (4, {"pack_version": "v2_mckp_ldlq"}, None, False),
    (4, {}, "0", False),
    (2, {}, None, False),
    (4, {"model": "other"}, None, False),
    (4, {"codec": "other"}, None, False),
    (4, {"calibrated": False}, None, False),
    (4, {"expert_sharding": "tp4_i"}, None, False),
    (2, {}, "1", True),
])
def test_imported_host_sets_fast_streams(monkeypatch, tmp_path, chips, metadata, override, expected):
    from tt_strata import kernels
    from tt_strata.runners import bh_tp4_ops as tp4, deepseek_v41_runner as ds

    monkeypatch.setenv("STRATA_CHECK_UPLOADS", "0")
    if override is None:
        monkeypatch.delenv("STRATA_DS_FAST_STREAMS", raising=False)
    else:
        monkeypatch.setenv("STRATA_DS_FAST_STREAMS", override)
    meta = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "codec": "MIXED_MCKP_S3K_S2K_S15_5TRIT_G128",
        **metadata,
    }
    (tmp_path / "experts").mkdir()
    (tmp_path / "experts" / "layer_00.mckp.json").write_text(
        json.dumps({"pack_version": meta.pop("pack_version", "v3_mckp_calibrated")}))
    cfg = dict(hidden_size=32, hc_mult=4, hc_eps=1e-6, rms_norm_eps=1e-6, vocab_size=32,
               num_hidden_layers=1, qk_rope_head_dim=64, hc_sinkhorn_iters=20, sliding_window=128, head_dim=512)
    store = SimpleNamespace(root=tmp_path, meta=meta, cfg=cfg, get_global=lambda _: torch.zeros(32, 32),
                            get_layer=lambda *_: torch.zeros(1))
    tt = SimpleNamespace(as_tensor=Mock(), ShardTensorToMesh=Mock(), bfloat16="bf16",
                         ROW_MAJOR_LAYOUT="row", DRAM_MEMORY_CONFIG="dram")
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace(norm_weight=Mock())))
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(fwht128_matrix=Mock()), raising=False)
    monkeypatch.setattr(tp4, "_use_fl", lambda: False)
    monkeypatch.setattr(tp4, "sharded_col_lm_head", Mock())
    monkeypatch.setattr(ds, "_to_dev_rep", Mock())
    monkeypatch.setattr(ds, "_make_j64_dev", Mock())
    monkeypatch.setattr(ds, "_build_dsv41_rope_dev", Mock())
    monkeypatch.setattr(ds, "BlackholeDeepSeekV41Attention", Mock(return_value=SimpleNamespace(is_kv_src=False)))
    monkeypatch.setattr(ds, "BlackholeDeepSeekV41MoE", Mock(return_value=SimpleNamespace(P={})))
    mhc = Mock()
    monkeypatch.setattr(ds, "BlackholePipelinedMHC", mhc)

    DeepSeekV41StrataHost(store, "device", chips=chips, max_seq=128)

    assert [call.kwargs["use_fast_aux"] for call in mhc.call_args_list] == [expected, expected]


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
