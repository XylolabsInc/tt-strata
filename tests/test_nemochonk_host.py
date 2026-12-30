# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Mistral Large 5 (NemoChonk Flash-422B & Nano-95B) packers and codecs."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from tt_strata.format.tensix_format import (
    CODEC_S2K,
    CODEC_S3K,
    fwht128,
    mxfp4_fwht128_and_quantize_strata,
    quantize_to_strata_codes,
)
from tt_strata.packers.pack_nemochonk_flash import (
    build_balanced_codec_plan,
    parse_blocks,
    unpack_mxfp4,
)
from tt_strata.packers.pack_nemochonk_nano import bfp8_tiles


def test_nemochonk_recaptures_after_unpack_mode_downgrade(monkeypatch):
    import sys
    from types import SimpleNamespace

    from tt_strata.kernels import mckp_dispatch
    from tt_strata.runners.nemochonk_runner import NemoChonkHost

    released = []
    runtime = SimpleNamespace(active=False, last_id=0)

    def begin(*args, **kwargs):
        runtime.active = True
        runtime.last_id += 1
        return runtime.last_id

    def end(*args, **kwargs):
        runtime.active = False

    def body(*args, **kwargs):
        if runtime.active and runtime.last_id == 1:
            raise mckp_dispatch.RetryMckpTrace("warm the smaller unpack program")
        return "token"

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(
        begin_trace_capture=begin, end_trace_capture=end, is_trace_capture_active=lambda _: runtime.active,
        deallocate=lambda _: None, release_trace=lambda _, trace_id: released.append(trace_id),
    ))
    host = SimpleNamespace(
        max_seq=512, force_sparse_dsa=False, dsa_topk=512, use_trace=True, _trace_failed=False,
        _traces={}, device=object(), _make_ids=lambda ids, **kw: ids, _make_pos=lambda pos, **kw: pos,
        _decode_body=body, _read_tok=lambda _: 42,
    )
    host.release_traces = lambda: NemoChonkHost.release_traces(host)
    assert NemoChonkHost.step(host, 1, 0) == (42, {})
    assert released == [1] and host._traces == {} and not host._trace_failed
    assert NemoChonkHost.step(host, 42, 1) == (42, {})
    assert host._traces[False][0] == 2 and not host._trace_failed


def test_parse_blocks_flash_and_nano():
    # Flash-422B: 92 sublayers -> 52 blocks (40 GDP + 12 DSA, 4 dense + 36 MoE)
    flash_pat = (
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    )
    assert len(flash_pat) == 92
    fb = parse_blocks({"hybrid_layer_pattern": flash_pat})
    assert len(fb) == 52
    assert sum(1 for b in fb if b["mixer_type"] == "gdp") == 40
    assert sum(1 for b in fb if b["mixer_type"] == "dsa") == 12
    assert sum(1 for b in fb if b["ffn_type"] == "dense") == 4
    assert sum(1 for b in fb if b["ffn_type"] == "moe") == 36
    assert [b["mixer_idx"] for b in fb if b["ffn_type"] == "moe"][:3] == [5, 7, 9]

    # Nano-95B: 72 sublayers -> 40 blocks (32 GDP + 8 DSA, 4 dense + 28 MoE)
    nano_pat = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    assert len(nano_pat) == 72
    nb = parse_blocks({"hybrid_layer_pattern": nano_pat})
    assert len(nb) == 40
    assert sum(1 for b in nb if b["mixer_type"] == "gdp") == 32
    assert sum(1 for b in nb if b["mixer_type"] == "dsa") == 8
    assert sum(1 for b in nb if b["ffn_type"] == "dense") == 4
    assert sum(1 for b in nb if b["ffn_type"] == "moe") == 28


def test_balanced_codec_plan_ep4():
    subs = [5, 7, 9, 12, 14, 16]
    plan = build_balanced_codec_plan(subs, n_experts=64, chips=4, s3_frac=0.25)
    tot_s3 = 0
    for s in subs:
        per_rank = [sum(1 for e in range(64) if e % 4 == r and plan[s][e] == CODEC_S3K) for r in range(4)]
        assert len(set(per_rank)) == 1, f"Unbalanced rank S3_K counts in L{s}: {per_rank}"
        tot_s3 += sum(per_rank)
    assert tot_s3 == int(round(0.25 * len(subs) * 64))


def test_mxfp4_unpack_and_bfp8_tiles_exact():
    torch.manual_seed(0)
    w_u8 = torch.randint(0, 256, (64, 64), dtype=torch.uint8)
    sc_u8 = torch.randint(120, 132, (64, 4), dtype=torch.uint8)
    w = unpack_mxfp4(w_u8, sc_u8)
    assert w.shape == (64, 128) and w.dtype == torch.float32
    # C-fused MXFP4 -> FWHT -> Strata matches pure PyTorch within tie tolerance
    for cd in (CODEC_S2K, CODEC_S3K):
        q_ref, s_ref = quantize_to_strata_codes(fwht128(w), cd)
        res = mxfp4_fwht128_and_quantize_strata(w_u8, sc_u8, cd)
        if res is not None:
            q_c, s_c = res
            assert int((q_ref != q_c).sum()) <= 4
            assert float((s_ref - s_c).abs().mean()) < 1e-4

    # BFP8_b tiles roundtrip for Nano lossless EP4
    tiles = bfp8_tiles(w.numpy())
    assert tiles.shape == (2, 4, 1088) and tiles.dtype == np.uint8


@pytest.mark.parametrize(
    "chips,lossless,latent_dim,profile,gdp,shared,flash_decode",
    [
        (1, False, 1536, None, "bfp8", "bfp8", False),
        (2, False, 1536, None, "bfp4", "bfp4", False),
        (4, False, 1536, None, "bfp4", "bfp4", True),
        (4, False, 768, None, "bfp4", "bfp4", False),
        (1, True, 768, None, "bfp4", "bfp4", False),
        (4, True, 768, None, "bfp4", "bfp4", False),
        (1, False, 1536, "balanced", "bfp4", "bfp4", False),
        (4, False, 1536, "gdp_bfp8", "bfp8", "bfp4", True),
    ],
)
def test_nemochonk_default_trunk_profile(monkeypatch, chips, lossless, latent_dim, profile, gdp, shared, flash_decode):
    import sys
    from types import SimpleNamespace

    from tt_strata import kernels
    from tt_strata.runners.decode_options import MEASURED
    from tt_strata.runners import nemochonk_runner

    class FirstWeightRead(Exception):
        pass

    def get_weight(_key):
        raise FirstWeightRead

    monkeypatch.setenv("STRATA_CHECK_UPLOADS", "0")  # there is no chip here
    options = MEASURED["nemochonk_flash"]
    for option in options:
        monkeypatch.setenv(option, "")
        monkeypatch.delenv(option)
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=None))
    monkeypatch.setitem(
        sys.modules, "tt_strata.kernels.bh_ep_remap_ids", SimpleNamespace(make_rank_tensor=lambda *_: None),
    )
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(fwht128_matrix=lambda _: None), raising=False)
    monkeypatch.setattr(nemochonk_runner, "check_ep1_context", lambda *_: None)
    store = SimpleNamespace(
        params={"dim": 5632, "vocab_size": 32, "norm_eps": 1e-5, "dsa": {"topk": 2048},
                "moe": {"expert_latent_dim": latent_dim, "expert_hidden_dim": 7168 if latent_dim == 1536 else 4096,
                        "num_experts": 512},
                "residual": {"wide_residual": {"num_residuals": 3}}},
        blocks=[{"ffn_type": "moe", "mixer_idx": 5}],
        has_nano_ep4=lambda _: lossless,
        has_tp4i=lambda _: latent_dim == 1536,
        get_global=get_weight,
    )
    host = nemochonk_runner.NemoChonkHost.__new__(nemochonk_runner.NemoChonkHost)
    with pytest.raises(FirstWeightRead):
        host.__init__(store, None, chips=chips, trunk_profile=profile,
                      expert_sharding="ep" if latent_dim == 768 else None)

    assert host.moe_mode == ("nano_bfp8" if lossless else "strata")
    assert host.flash_decode == flash_decode
    assert {option for option in options if os.environ.get(option) == "1"} == (set(options) if flash_decode else set())
    assert (host.gdp_default_fmt, host.shared_default_fmt) == (gdp, shared)
    assert (host.dsa_fmt, host.dense_fmt, host.latent_fmt) == ("bfp8",) * 3


@pytest.mark.parametrize("max_seq", [0, 16385, 16416])
def test_nemochonk_rejects_unsupported_context_in_cli(monkeypatch, capsys, max_seq):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_runner

    store = SimpleNamespace(params={"dsa": {"topk": 2048}}, blocks=[{"has_indexer": True}])
    monkeypatch.setattr(nemochonk_runner, "NemoChonkStore", lambda _: store)
    monkeypatch.setattr(sys, "argv", ["nemochonk", "--store", "pack", "--max-seq", str(max_seq)])
    with pytest.raises(SystemExit, match="2"):
        nemochonk_runner.main()
    assert "--max-seq" in capsys.readouterr().err


def test_ep1_context_budget_rounds_caches_to_tiles(monkeypatch):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_memory as memory

    view = SimpleNamespace(total_bytes_free_per_bank=1_013_000)
    ttnn = SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_: view)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(memory, "ep1_layout_paths", lambda *_: [object()])
    monkeypatch.setattr(memory, "_expert_bytes", lambda *_: 500_000)
    monkeypatch.setattr(memory, "_resident_bytes", lambda *_: 1_000_000)
    host = SimpleNamespace(
        device=SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8, y=1)),
        store=SimpleNamespace(blocks=[{"mixer_type": "dsa", "has_indexer": True}]),
        params={"head_dim": 256, "dsa": {"head_dim": 128}},
        max_seq=96,
    )
    with pytest.raises(memory.ContextLimitError, match="Use --max-seq 64 or lower"):
        memory.check_ep1_context(host, "bfp8")
    host.max_seq = 64
    memory.check_ep1_context(host, "bfp8")


@pytest.fixture
def dsa_host():
    from types import SimpleNamespace

    from tt_strata.runners.nemochonk_runner import NemoChonkHost

    host = NemoChonkHost.__new__(NemoChonkHost)
    host.store = SimpleNamespace(
        params={"dsa": {"topk": 2048}},
        blocks=[{"mixer_type": "dsa", "has_indexer": True, "ffn_type": "none"}],
    )
    host.max_seq = 4224
    return host


@pytest.mark.parametrize("method", ["prefill", "generate"])
@pytest.mark.parametrize("length,message", [(0, "at least one token"), (2049, "DSA prefill limit of 2048")])
def test_prompt_limit_precedes_device_work(monkeypatch, dsa_host, method, length, message):
    import sys
    from unittest.mock import Mock

    from tt_strata.runners.nemochonk_memory import ContextLimitError

    monkeypatch.setitem(sys.modules, "ttnn", None)
    dsa_host.reset_states = Mock()
    dsa_host.release_traces = Mock()
    with pytest.raises(ContextLimitError, match=message):
        getattr(dsa_host, method)([1] * length)
    dsa_host.reset_states.assert_not_called()
    dsa_host.release_traces.assert_not_called()


def test_prompt_capacity_includes_last_valid_token(dsa_host):
    from tt_strata.runners.nemochonk_memory import ContextLimitError, validate_prompt_length

    validate_prompt_length(dsa_host.store, 4224, 2048)
    validate_prompt_length(dsa_host.store, 32, 32)
    with pytest.raises(ContextLimitError, match="exceeds --max-seq 32"):
        validate_prompt_length(dsa_host.store, 32, 33)


@pytest.mark.parametrize("position", [-1, 4224, 1.5])
def test_step_rejects_invalid_position_before_device_work(monkeypatch, dsa_host, position):
    import sys
    from unittest.mock import Mock

    from tt_strata.runners.nemochonk_memory import ContextLimitError

    monkeypatch.setitem(sys.modules, "ttnn", None)
    dsa_host._make_ids = Mock()
    with pytest.raises(ContextLimitError, match=r"Decode position .* \[0, 4224\)"):
        dsa_host.step(1, position)
    dsa_host._make_ids.assert_not_called()


@pytest.mark.parametrize("mode", ["generate", "dump-logits", "bar-kl", "bench"])
def test_cli_validates_request_before_opening_device(monkeypatch, capsys, tmp_path, dsa_host, mode):
    import struct
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_runner

    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setattr(nemochonk_runner, "NemoChonkStore", lambda _: dsa_host.store)
    monkeypatch.setattr(nemochonk_runner, "TekkenV15Tokenizer", lambda _: SimpleNamespace(encode_chat=lambda _: [1] * 2049))
    args = ["nemochonk", "--store", "pack", "--mode", mode]
    message = "DSA prefill limit of 2048"
    if mode == "dump-logits":
        args += ["--tokens", ",".join(["1"] * 2049)]
    elif mode == "bar-kl":
        (tmp_path / "bar-wiki-ref.kld").write_bytes(b"_logits_" + struct.pack("<Iii", 2049, 262144, 1))
        args += ["--ref-kl-dir", str(tmp_path)]
    elif mode == "bench":
        args += ["--max-seq", "4192"]
        message = "Decode position 4223"
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="2"):
        nemochonk_runner.main()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
def test_server_returns_400_for_oversize_prompt(monkeypatch, dsa_host, endpoint):
    from io import BytesIO
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tt_strata.runners import nemochonk_runner

    requests = []

    def server(_addr, handler):
        body = b'{"messages":[{"role":"user","content":"hello"}],"prompt":"hello"}'
        request = handler.__new__(handler)
        request.path = endpoint
        request.headers = {"Content-Length": str(len(body))}
        request.rfile = BytesIO(body)
        request._send = Mock()
        requests.append(request)
        return SimpleNamespace(serve_forever=request.do_POST)

    monkeypatch.setattr(nemochonk_runner, "ThreadingHTTPServer", server)
    dsa_host.reset_states = Mock()
    tokenizer = Mock()
    tokenizer.encode.return_value = tokenizer.encode_messages.return_value = [1] * 2049
    nemochonk_runner.run_server(dsa_host, tokenizer, "test", "127.0.0.1", 0)
    code, body = requests[0]._send.call_args.args
    assert code == 400
    assert "DSA prefill limit of 2048" in body["error"]
    dsa_host.reset_states.assert_not_called()


@pytest.mark.parametrize("missing", ["json", "bin"])
def test_ep1_rejects_missing_budget_sidecar(monkeypatch, capsys, tmp_path, missing):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_runner

    prefix = tmp_path / "layer_05_s0.mckp"
    present = "bin" if missing == "json" else "json"
    (tmp_path / f"{prefix.name}.bh_ep1.{present}").touch()
    store = SimpleNamespace(
        params={},
        blocks=[{"ffn_type": "moe", "mixer_idx": 5}],
        expert_slice_prefix=lambda *_: prefix,
        has_nano_ep4=lambda _: False,
    )
    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setattr(nemochonk_runner, "NemoChonkStore", lambda _: store)
    monkeypatch.setattr(sys, "argv", ["nemochonk", "--store", "pack", "--chips", "1"])

    with pytest.raises(SystemExit, match="2"):
        nemochonk_runner.main()
    message = capsys.readouterr().err
    assert "Cannot calculate the EP1 Strata DRAM budget" in message
    assert f"{prefix.name}.bh_ep1.{missing} is missing" in message


def test_flash_tp4_bf16_fit_guard_precedes_device_open(monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    from tt_strata.runners import nemochonk_runner

    store = SimpleNamespace(
        params={},
        blocks=[{"ffn_type": "moe", "mixer_idx": 5}] * 36 + [{"ffn_type": "dense"}] * 16,
        has_nano_ep4=lambda _: False,
    )
    monkeypatch.setitem(sys.modules, "ttnn", None)
    monkeypatch.setattr(nemochonk_runner, "NemoChonkStore", lambda _: store)
    monkeypatch.setattr(sys, "argv", ["nemochonk", "--store", "pack", "--chips", "4",
                                      "--trunk-profile", "bf16", "--max-seq", "4224"])

    with pytest.raises(SystemExit, match="2"):
        nemochonk_runner.main()
    assert "Flash TP4 Strata with --trunk-profile bf16 and --max-seq 4224 exceeds" in capsys.readouterr().err


def test_fused_wide_decode_ownership_and_guards(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from tt_strata.kernels import bh_wide
    from tt_strata.runners.bh_nemochonk import BlackholeWideResidual

    ttnn = Mock()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setenv("STRATA_FUSED_WIDE", "1")
    mix = Mock()
    monkeypatch.setattr(bh_wide, "wide_mix", mix)
    op = BlackholeWideResidual(torch.randn(3), torch.randn(3), torch.randn(3))

    def row(n=1, h=3072):
        return SimpleNamespace(shape=(1, 1, n, h), layout=ttnn.TILE_LAYOUT,
                               dtype=ttnn.bfloat16, memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG)

    streams, update = [row() for _ in range(3)], row()
    assert not bh_wide.eligible(streams[:2])
    assert not bh_wide.eligible(streams, row(h=6144))
    assert not bh_wide.eligible([row(h=33)] * 3)
    l1 = row()
    l1.memory_config = lambda: ttnn.L1_MEMORY_CONFIG
    assert bh_wide.eligible(streams, l1)
    assert not bh_wide.eligible([l1, *streams[1:]], update)
    invalid = row()
    invalid.memory_config = lambda: None
    assert not bh_wide.eligible(streams, invalid)
    assert op.read(streams) is mix.return_value
    mix.assert_called_once_with(streams, op.read_w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert op.write(streams, update, dealloc_old=False) is mix.return_value
    mix.assert_called_with(streams, op.ret_w, update=update, write_weights=op.write_w,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate.assert_not_called()
    op.write(streams, update)
    assert ttnn.deallocate.call_args_list == [call(s) for s in streams]

    mix.reset_mock()
    op.read([row(n=32)] * 3)
    monkeypatch.delenv("STRATA_FUSED_WIDE")
    op.write(streams, update)
    mix.assert_not_called()
    assert ttnn.multiply.call_count == 9
    assert ttnn.add.call_count == 5


def test_nemo_wide_norm_switch_and_l1_budget(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tt_strata.kernels import bh_nemo_wide, bh_wide_read_norm
    from tt_strata.runners import bh_tp4_ops as tp4
    from tt_strata.runners.bh_nemochonk import BlackholeWideReadout
    from tt_strata.runners.nemochonk_runner import NemoChonkDecoderBlock

    # Verify L1 circular-buffer budgets leave well over 256 KiB free per core.
    assert bh_wide_read_norm.worker_cb_bytes(1) == 39_936
    assert bh_wide_read_norm.worker_cb_bytes(2) == 58_368
    assert bh_wide_read_norm.rms_cb_bytes(6) == 48_128
    assert bh_wide_read_norm.worker_cb_bytes(2) + bh_wide_read_norm.MIN_FREE_L1 <= bh_wide_read_norm.L1_CAPACITY
    assert bh_wide_read_norm.rms_cb_bytes(8) + bh_wide_read_norm.MIN_FREE_L1 <= bh_wide_read_norm.L1_CAPACITY

    # Verify kernel source inlining for every role.
    for role in (
        "WIDE_RN_WORKER_READ",
        "WIDE_RN_WORKER_WRITE",
        "WIDE_RN_WORKER_COMPUTE",
        "WIDE_RN_RMS_READ",
        "WIDE_RN_RMS_WRITE",
        "WIDE_RN_RMS_COMPUTE",
    ):
        src = bh_wide_read_norm._source(role)
        assert f"#define {role} 1" in src
        assert "#pragma once" not in src
        assert '#include "bh_wide_read_norm.h"' not in src
        assert '#include "dense_ops.h"' not in src
        assert '#include "strata_store_done.h"' not in src

    # Switch off (default): read_normed and read_normed_pair use the old path only.
    ttnn = Mock()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.delenv("STRATA_NEMO_WIDE_NORM", raising=False)
    monkeypatch.delenv("STRATA_FUSED_WIDE", raising=False)
    fused = Mock()
    monkeypatch.setattr(bh_wide_read_norm, "wide_read_norm", fused)
    packed = Mock(side_effect=[("p0",), ("p1", "p2")])
    monkeypatch.setattr(bh_nemo_wide, "read_normed", packed)
    monkeypatch.setenv("STRATA_NEMO_WIDE_PACK", "1")
    norm_mock = Mock(side_effect=["out0", "out1", "out2"])
    monkeypatch.setattr(tp4, "fast_rms_norm", norm_mock)

    op0 = BlackholeWideReadout(torch.zeros(3))
    op1 = BlackholeWideReadout(torch.ones(3))
    streams = ["s0", "s1", "s2"]
    assert op0.read_normed(streams, "w0", 1e-5) == "out0"
    assert op0.read_normed_pair(streams, "w0", op1, "w1", 1e-5) == ("out1", "out2")
    fused.assert_not_called()
    packed.assert_not_called()
    assert norm_mock.call_count == 3
    assert op0.read_normed(streams, "w0", 1e-5, flash_decode=True) == "p0"
    assert op0.read_normed_pair(streams, "w0", op1, "w1", 1e-5, flash_decode=True) == ("p1", "p2")

    # Switch on: read_normed uses 1 branch, read_normed_pair uses 2 branches.
    monkeypatch.setenv("STRATA_NEMO_WIDE_NORM", "1")
    fused.side_effect = [("f0",), ("f1", "f2"), None, None, None]
    assert op0.read_normed(streams, "w0", 1e-5) == "f0"
    assert op0.read_normed_pair(streams, "w0", op1, "w1", 1e-5) == ("f1", "f2")
    assert fused.call_args_list[0].args == (streams, ((op0.read_w, "w0"),), 1e-5)
    assert fused.call_args_list[1].args == (streams, ((op0.read_w, "w0"), (op1.read_w, "w1")), 1e-5)

    # Ineligible (returns None): falls back cleanly to old path.
    norm_mock.side_effect = ["fb0", "fb1"]
    assert op0.read_normed_pair(streams, "w0", op1, "w1", 1e-5) == ("fb0", "fb1")

    # Decoder block routes MoE pre-attention through read_normed_pair.
    blk = object.__new__(NemoChonkDecoderBlock)
    blk.ffn_type = "moe"
    blk.mixer_type = "gdp"
    blk.flash_decode = True
    blk.eps = 1e-5
    blk.attn_norm = "an"
    blk.sc_norm = "sn"
    blk.ffn_norm = "fn"
    blk.attn_wr = Mock()
    blk.attn_wr.read_normed_pair.return_value = ("x_attn", "sc")
    blk.attn_wr.write.return_value = ["s0'", "s1'", "s2'"]
    blk.sc_readout = "sc_r"
    blk.mixer = SimpleNamespace(decode=lambda x, *, flash_decode: "y_attn")
    blk.ffn_wr = Mock()
    blk.ffn_wr.read_normed.return_value = "x_ffn"
    blk.ffn_wr.write.return_value = ["s0''", "s1''", "s2''"]
    blk.ffn = SimpleNamespace(decode=lambda x, sc, *, flash_decode: "y_ffn")
    out_streams = blk.decode(streams, "pos")
    assert out_streams == ["s0''", "s1''", "s2''"]
    blk.attn_wr.read_normed_pair.assert_called_once_with(streams, "an", "sc_r", "sn", 1e-5, flash_decode=True)
    blk.ffn_wr.read_normed.assert_called_once_with(["s0'", "s1'", "s2'"], "fn", 1e-5, flash_decode=True)
