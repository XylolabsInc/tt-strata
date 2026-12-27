# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prompts in the modes that split the layers between chips, very short contexts, the kernel folder a bundle names, and resumed packs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tt_strata.runners import glm53_runner, ling32_flash_runner, ling32_runner, qwen38_runner
from tt_strata.runners.prompt_pieces import prefill_rope, warm_up_steps

STAGES = [
    (ling32_runner, "Ling32StageHost", "_prefill_layers"),
    (glm53_runner, "Glm53StageHost", "_prefill_layers"),
    (qwen38_runner, "Qwen38StageHost", "_prefill_layers"),
]


class Ran(Exception):
    pass


@pytest.fixture
def no_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(deallocate=lambda t: None))
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=SimpleNamespace()))


def stage(module, name, method, *, has_head, mixers=()):
    host = object.__new__(getattr(module, name))
    host.max_seq, host.has_embed, host.has_head, host.chips = 4224, True, has_head, 1
    host.layers = {i: SimpleNamespace(mixer=m) for i, m in enumerate(mixers)}
    host.layer_ids = list(host.layers)
    host.release_trace = lambda: None
    pieces = []

    def layers(x, *args, **kw):
        pieces.append((x, args))
        if len(pieces) == host.expected:
            raise Ran
        return ()

    for embed in ("_embed_piece", "_embed_streams"):
        if hasattr(type(host), embed):
            setattr(host, embed, lambda tokens, rows, *a, **k: (len(tokens), rows))
    setattr(host, method, layers)
    return host, pieces


@pytest.mark.parametrize("module, name, method", STAGES)
@pytest.mark.parametrize("length", [513, 1000, 4000])
def test_a_stage_without_the_head_takes_a_long_prompt_whole(no_device, module, name, method, length):
    host, pieces = stage(module, name, method, has_head=False)
    host.expected = 1
    with pytest.raises(Ran):
        host.prefill_stage([1] * length, None)
    # As in v0.1.2: all tokens, padded to whole tiles, so that both stages agree on the rows.
    assert [x for x, _ in pieces] == [(length, -(-length // 32) * 32)]


def test_qwen38_with_a_stock_mixer_takes_a_long_prompt_whole(no_device):
    host, pieces = stage(*STAGES[2], has_head=True, mixers=[object()])
    host.expected = 1
    with pytest.raises(Ran):
        host.prefill_stage([1] * 513, None)
    assert pieces[0][0] == (513, 544)


@pytest.mark.parametrize("limit", [1, 2, 31, 32, 127])
def test_warm_up_fits_a_very_short_context(limit):
    lengths = []
    steps = warm_up_steps(reset=lambda: None, prefill=lambda ids: lengths.append(len(ids)) or 1, decode=lambda tok, pos: tok, limit=limit)
    for _, step in steps:
        step()
    assert lengths and all(1 <= n <= limit for n in lengths)


def test_rope_tables_survive_a_prompt_as_long_as_the_table(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(clone=lambda t: t.clone()))
    table = torch.arange(32.0)
    rope = SimpleNamespace(max_seq=32, prefill=lambda start, rows: (table[start:start + rows], table[start:start + rows]))
    whole = prefill_rope(rope, 0, 32)
    assert all(t.data_ptr() != table.data_ptr() and torch.equal(t, table) for t in whole)
    rope.max_seq = 64
    assert prefill_rope(rope, 0, 32)[0].data_ptr() == table.data_ptr()


@pytest.mark.parametrize("named", [True, False])
def test_ling_flash_keeps_the_kernel_folder_of_its_bundle(monkeypatch, tmp_path, named):
    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=stop)))
    monkeypatch.setenv("TT_STRATA_CACHE", str(tmp_path / "own"))
    for name in ("TT_VISIBLE_DEVICES", "TT_MESH_GRAPH_DESC_PATH", "TENSIX_DECODE_PROGRAM", "STRATA_FABRIC", "TT_METAL_CACHE"):
        monkeypatch.setenv(name, "")  # restored after the test, whatever main() writes
        monkeypatch.delenv(name)
    if named:
        monkeypatch.setenv("TT_METAL_CACHE", str(tmp_path / "bundle"))
    monkeypatch.setattr(sys, "argv", ["ling32_flash_runner", "--store", str(tmp_path)])
    with pytest.raises(Stop):
        ling32_flash_runner.main()
    import os

    assert os.environ["TT_METAL_CACHE"] == str(tmp_path / ("bundle" if named else "own/ling32_flash_tp4ep4"))


def test_a_glm_pack_does_not_go_on_with_another_revision(tmp_path):
    import json

    from tt_strata.packers import pack_glm53_mckp as pack

    state = {"repo": pack.REPO, "revision": "main", "done_shards": ["a.safetensors"], "done_layers_exp": []}
    (tmp_path / "pack_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="shards from revision 'main'"):
        pack.main(["--rtn", "--out-store", str(tmp_path), "--dl-tmp", str(tmp_path / "dl")])
    assert json.loads((tmp_path / "pack_state.json").read_text()) == state


@pytest.mark.parametrize("options, regions", [([], [24 << 20, 0]), (["--no-trace"], [0])])
def test_ling_flash_records_a_trace_unless_it_does_not_fit(monkeypatch, tmp_path, capsys, options, regions):
    from tt_strata.runners import bh_tp4_ops, server_stop

    opened, closed = [], []

    class Served(Exception):
        pass

    class Host:
        def __init__(self, store, dev, **kw):
            if dev:
                raise RuntimeError("TT_FATAL\nOut of Memory: Not enough space to allocate 1 B DRAM buffer")
            self.use_trace = kw["use_trace"]

        def warm_up_steps(self):
            assert self._trace_failed == self.use_trace  # with no region left, a requested trace counts as failed
            raise Served

        def release_trace(self):
            pass

    tokenizer = SimpleNamespace(eos_token_id=None)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)))
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(close_mesh_device=closed.append))
    monkeypatch.setattr(bh_tp4_ops, "open_mesh", lambda **kw: opened.append(kw["trace_region_size"]) or kw["trace_region_size"])
    monkeypatch.setattr(server_stop, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(ling32_flash_runner, "Ling32FlashHost", Host)
    monkeypatch.setattr(ling32_flash_runner, "Ling32FlashStore", lambda path: SimpleNamespace(packed_embedding=None))
    for name in ("TT_VISIBLE_DEVICES", "TT_MESH_GRAPH_DESC_PATH", "TENSIX_DECODE_PROGRAM", "STRATA_FABRIC"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("TT_METAL_CACHE", str(tmp_path / "bundle"))
    monkeypatch.setattr(sys, "argv", ["ling32_flash_runner", "--store", str(tmp_path), "--serve", *options])
    with pytest.raises(Served):
        ling32_flash_runner.main()
    assert opened == closed == regions
    assert ("TRACE FALLBACK -> EAGER" in capsys.readouterr().out) == (len(regions) == 2)
