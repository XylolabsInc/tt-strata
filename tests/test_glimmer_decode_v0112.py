# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for the v0.1.12 Muse-Glimmer TP4 decode switches and kernels."""

from collections import defaultdict
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import tt_strata

EIGHT_SWITCHES = (
    "GU_STREAM",
    "LOCAL_EXPERTS",
    "H128_L1",
    "NORM_ONES",
    "NORM_DMA",
    "PREP_ONE",
    "DOWN_PACK",
    "EMB_RMS",
)


class _Kernel(NS):
    SourceType = NS(SOURCE_CODE="source")


class _ReaderConfig(NS):
    pass


class _WriterConfig(NS):
    pass


def _tensor(shape, dtype, layout, dev, mc):
    padded = (*shape[:-2], max(32, shape[-2]), shape[-1]) if len(shape) >= 2 else tuple(shape)
    t = NS(
        shape=tuple(shape),
        padded_shape=padded,
        dtype=dtype,
        layout=layout,
        device=lambda: dev,
        memory_config=lambda: mc,
        buffer_page_size=lambda: 2048,
        is_sharded=lambda: False,
    )
    t.buffer_address = lambda: id(t)
    return t


def _pages(program):
    return {
        fmt.buffer_index: cb.total_size // fmt.page_size
        for cb in program.cbs
        for fmt in cb.format_descriptors
    }


@pytest.fixture
def glim_env(monkeypatch):
    programs = []
    dev = NS(
        compute_with_storage_grid_size=lambda: NS(x=11, y=10),
        worker_core_from_logical_core=lambda c: NS(x=c.x + 1, y=c.y + 1),
    )
    l1 = NS(arch="blackhole", physical=1_200_000, streaming_limit=1_200_000)
    ops = NS(
        kernels=NS(enabled=lambda: False, fast_rmsnorm_mod=lambda: None),
        program_l1=lambda _dev: l1,
        _norm_bytes=lambda *a: 1_343_488,
        _fp32_norm_chunk=object(),
        _block_columns=lambda *a: 128,
        rms_norm=MagicMock(side_effect=lambda x, *a, **kw: _tensor(x.shape, x.dtype, x.layout, dev, x.memory_config())),
        fidelity_for=MagicMock(return_value="hifi4"),
        compute_config=MagicMock(return_value="cfg"),
        rows=lambda t, _rows: t,
    )
    tt = NS(
        Shape=tuple,
        allocate_tensor_on_device=_tensor,
        deallocate=lambda _t: None,
        to_memory_config=lambda t, mc: _tensor(t.shape, t.dtype, t.layout, t.device(), mc),
        CoreRangeSet=list,
        CoreRange=lambda a, b: (a, b),
        CoreCoord=lambda x, y: NS(x=x, y=y),
        CoreType=NS(WORKER="worker"),
        NOC=NS(NOC_1=1),
        RuntimeArgs=lambda: defaultdict(dict),
        TensorAccessorArgs=lambda _t: NS(get_compile_time_args=list),
        ProgramDescriptor=NS,
        KernelDescriptor=_Kernel,
        CBDescriptor=NS,
        CBFormatDescriptor=NS,
        SemaphoreDescriptor=NS,
        ComputeConfigDescriptor=NS,
        ReaderConfigDescriptor=_ReaderConfig,
        WriterConfigDescriptor=_WriterConfig,
        MathFidelity=NS(HiFi4=4, HiFi3=3, HiFi2=2, LoFi=0),
        UnpackToDestMode=NS(Default=0, UnpackToDestFp32=1),
        bfloat16="bf",
        bfloat4_b="b4",
        bfloat8_b="b8",
        float32="fp",
        uint32="uint",
        uint16="u16",
        uint8="u8",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="rm",
        DRAM_MEMORY_CONFIG="dram",
        L1_MEMORY_CONFIG="l1",
        ShardTensorToMesh=lambda _dev, dim=0: ("shard", dim),
        from_torch=MagicMock(side_effect=lambda t, **kw: _tensor(tuple(t.shape), kw.get("dtype", "u16"), kw.get("layout", "rm"), dev, kw.get("memory_config", "l1"))),
        slice=MagicMock(side_effect=lambda t, start, end, memory_config=None: _tensor(tuple(end), t.dtype, t.layout, dev, memory_config or t.memory_config())),
        reshape=lambda t, *args: t,
        experimental=NS(
            nlp_create_qkv_heads_decode=MagicMock(
                side_effect=lambda _qkv, **kw: (
                    _tensor((1, 1, 8, 128), "bf", "tile", dev, kw.get("memory_config", "shard")),
                    _tensor((1, 1, 1, 128), "bf", "tile", dev, kw.get("memory_config", "shard")),
                    _tensor((1, 1, 1, 128), "bf", "tile", dev, kw.get("memory_config", "shard")),
                )
            ),
        ),
        generic_op=lambda _tensors, prog: programs.append(prog),
    )

    sm_was_loaded = "tt_strata.kernels.strata_moe" in sys.modules
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setitem(sys.modules, "tensix_runner", NS(ops=ops))

    from tt_strata.kernels import _source, bh_fast_aux, bh_glimmer_decode, glimmer_codes, strata_moe
    from tt_strata.runners import bh_tp4_ops, glimmer_runner

    monkeypatch.setattr(strata_moe, "ttnn", tt)
    monkeypatch.setattr(strata_moe, "_PROGRAMS", {})
    monkeypatch.setattr(strata_moe, "_SOURCES", {})
    monkeypatch.setattr(bh_fast_aux, "_PROGRAMS", {})
    monkeypatch.setattr(bh_fast_aux, "_SRCS", {})
    monkeypatch.setattr(_source, "_CACHE", {})
    monkeypatch.setattr(_source, "_CB_OVERRIDES", None)
    monkeypatch.setattr(_source, "_PATHS_IN_USE", set())

    def row(width, mc):
        return _tensor((1, 1, 1, width), "bf", "tile", dev, mc)

    with patch.dict(os.environ, {"STRATA_CB_ALL": "1"}, clear=True):
        yield NS(
            tt=tt,
            dev=dev,
            l1=l1,
            ops=ops,
            programs=programs,
            row=row,
            runner=glimmer_runner,
            tp4=bh_tp4_ops,
            launch=bh_glimmer_decode,
            sm=strata_moe,
            fa=bh_fast_aux,
            codes=glimmer_codes,
            source=_source,
        )

    if not sm_was_loaded:
        sys.modules.pop("tt_strata.kernels.strata_moe", None)


def test_defaults_and_opt_out(glim_env):
    runner = glim_env.runner
    for opt in EIGHT_SWITCHES:
        assert runner._glim(opt, 4) is True
        assert runner._glim(opt, 1) is False
        assert runner._explicit_glim(opt) is False

    for opt in EIGHT_SWITCHES:
        os.environ["STRATA_GLIM_" + opt] = "0"
        assert runner._glim(opt, 4) is False
        assert runner._explicit_glim(opt) is False
        os.environ["STRATA_GLIM_" + opt] = "1"
        assert runner._glim(opt, 4) is True
        assert runner._glim(opt, 1) is True
        assert runner._explicit_glim(opt) is True


def test_decode_projection_banks(glim_env, monkeypatch):
    tp = glim_env.tp4
    fl = NS(dev_mod=NS(resolve_banks=lambda *args: 8), matmul=MagicMock())
    monkeypatch.setattr(tp, "_get_fl", lambda: fl)
    dev = glim_env.dev
    assert tp._fl_layout(dev, 2304, 6656, "bfp8", force=True) == (8, 2, 5)
    for n, k, block, workers in ((2304, 6656, 1, 9), (6656, 1024, 2, 13)):
        layout = tp._fl_layout(dev, n, k, "bfp8", force=True, tight=True)
        assert layout == (8, block, workers)
        assert 8 * workers * block * 32 == n
        w = tp._FLWeight({"bank_nsb": workers}, k, n, "bfp8")
        fn = tp.local_linear if n == 2304 else tp.local_linear_packed
        x = glim_env.row(k, "l1")
        fn(x, w, cpb=workers)
        assert fl.matmul.call_args.kwargs["cpb"] == workers
        with patch.dict(os.environ, STRATA_FL_CPB2="1"):
            fn(x, w, cpb=workers)
            assert fl.matmul.call_args.kwargs["cpb"] == 2
        fn(x, w)
        assert "cpb" not in fl.matmul.call_args.kwargs


def test_prep_one_default_and_fallbacks(glim_env):
    raw = glim_env.row(2304, "l1")

    def make_layer(*, attn_fast=True, chips=4):
        return NS(
            chips=chips,
            fmt="bfp8",
            attn_fast=attn_fast,
            w_qkvg=None,
            w_o_fast=None,
            D=128,
            H_loc=8,
            local_kv_heads=1,
            q_loc=1024,
            eps=1e-5,
            use_rope=False,
            kv=MagicMock(),
            gated_join=MagicMock(),
            scale=1,
            dev=glim_env.dev,
            window=None,
            _head_norm=MagicMock(side_effect=lambda x, _dec: x),
        )

    # Default ON on 4 chips uses prep_one.
    layer = make_layer()
    with (
        patch.object(glim_env.tp4, "local_linear", return_value=raw) as project,
        patch.object(glim_env.tp4, "local_linear_packed") as output,
    ):
        glim_env.runner.BlackholeGlimmerAttention.decode(
            layer, None, None, None, None, {"heads": "shard"}, defer_reduce=True,
        )
    assert project.call_args.kwargs["cpb"] == 9
    assert output.call_args.kwargs["cpb"] == 13
    assert layer.gated_join.call_args.args[1] is raw
    assert layer.gated_join.call_args.kwargs["gate_offset"] == 40
    out = (layer.kv.attend.call_args.args[0], *layer.kv.update.call_args.args[:2])
    assert [t.shape for t in out] == [(1, 1, n, 128) for n in (8, 1, 1)]
    assert all(t.memory_config() == "shard" for t in out)
    (prog,) = glim_env.programs
    assert _pages(prog) == {0: 4, 1: 1, 2: 1, 3: 4, 4: 1, 5: 1, 16: 4}
    rd, wr, compute = prog.kernels
    assert compute.core_ranges[0][1].x == 1
    assert compute.config.fp32_dest_acc_en is True
    assert compute.compile_time_args == [0x3C000000]  # 1/128
    for i, t in enumerate(out):
        assert rd.runtime_args[i][0] == [id(raw), i]
        assert wr.runtime_args[i][0] == [id(t), i]

    # Opting out with =0 uses the v0.1.11 slice + head split path.
    glim_env.programs.clear()
    os.environ["STRATA_GLIM_PREP_ONE"] = "0"
    layer_off = make_layer()
    with patch.object(glim_env.tp4, "local_linear", return_value=raw), patch.object(glim_env.tp4, "local_linear_packed"):
        glim_env.runner.BlackholeGlimmerAttention.decode(
            layer_off, None, None, None, None, {"heads": "shard"}, defer_reduce=True,
        )
    assert glim_env.programs == []
    assert layer_off._head_norm.call_count == 2

    # Unmet precondition (external fast_rmsnorm_mod): silent fallback when unset, raises when =1.
    del os.environ["STRATA_GLIM_PREP_ONE"]
    glim_env.ops.kernels = NS(enabled=lambda: True, fast_rmsnorm_mod=lambda: object())
    layer_fb = make_layer()
    with patch.object(glim_env.tp4, "local_linear", return_value=raw), patch.object(glim_env.tp4, "local_linear_packed"):
        glim_env.runner.BlackholeGlimmerAttention.decode(
            layer_fb, None, None, None, None, {"heads": "shard"}, defer_reduce=True,
        )
    assert glim_env.programs == []
    assert layer_fb._head_norm.call_count == 2

    os.environ["STRATA_GLIM_PREP_ONE"] = "1"
    with patch.object(glim_env.tp4, "local_linear", return_value=raw), patch.object(glim_env.tp4, "local_linear_packed"):
        with pytest.raises(ValueError, match="stock tensix_runner RMS"):
            glim_env.runner.BlackholeGlimmerAttention.decode(
                make_layer(), None, None, None, None, {"heads": "shard"}, defer_reduce=True,
            )

    # attn_fast=False with explicit PREP_ONE=1 raises.
    glim_env.ops.kernels = NS(enabled=lambda: False, fast_rmsnorm_mod=lambda: None)
    with pytest.raises(ValueError, match="ATTN_FAST"):
        glim_env.runner.BlackholeGlimmerAttention.decode(
            make_layer(attn_fast=False), None, None, None, None, {"heads": "shard"}, defer_reduce=True,
        )


def test_emb_rms_default_and_fallbacks(glim_env):
    x = glim_env.row(6656, "dram")
    host = NS(H=6656, eps=1e-5, chips=4)
    norm = glim_env.runner.GlimmerStrataHost._norm_embedding

    # Prefill (rows=32) stays on ops.rms_norm; decode (rows=1) uses fused EMB_RMS by default.
    norm(host, x, 32, 32)
    glim_env.ops.rms_norm.assert_called_once()
    glim_env.ops.rms_norm.reset_mock()

    y = norm(host, x, 32, 1)
    assert (y.shape, y.memory_config()) == (x.shape, "dram")
    (prog,) = glim_env.programs
    assert _pages(prog) == {0: 8, 1: 2, 2: 1, 3: 1, 16: 2}
    assert prog.kernels[2].config.unpack_to_dest_mode[3] == 1

    # Setting STRATA_GLIM_EMB_RMS=0 restores ops.rms_norm.
    os.environ["STRATA_GLIM_EMB_RMS"] = "0"
    norm(host, x, 32, 1)
    glim_env.ops.rms_norm.assert_called_once_with(x, None, 1e-5)
    assert len(glim_env.programs) == 1
    glim_env.ops.rms_norm.reset_mock()
    del os.environ["STRATA_GLIM_EMB_RMS"]

    # Sliced reduction (_block_columns < 128): silent fallback when unset, raises when =1.
    glim_env.ops._block_columns = lambda *a: 96
    norm(host, x, 32, 1)
    glim_env.ops.rms_norm.assert_called_once_with(x, None, 1e-5)
    assert len(glim_env.programs) == 1
    glim_env.ops.rms_norm.reset_mock()

    os.environ["STRATA_GLIM_EMB_RMS"] = "1"
    with pytest.raises(ValueError, match="whole-width"):
        norm(host, x, 32, 1)
    with pytest.raises(ValueError, match="whole-width"):
        glim_env.launch.embedding_rms(x, 1e-5)

    # Wrong geometry: silent fallback when unset, raises when =1.
    del os.environ["STRATA_GLIM_EMB_RMS"]
    host_1chip = NS(H=6656, eps=1e-5, chips=1)
    norm(host_1chip, x, 32, 1)
    glim_env.ops.rms_norm.assert_called_once()
    glim_env.ops.rms_norm.reset_mock()

    os.environ["STRATA_GLIM_EMB_RMS"] = "1"
    with pytest.raises(ValueError, match="TP4"):
        norm(host_1chip, x, 32, 1)

    # Already-native L1 delegates to ops.rms_norm even when strict.
    glim_env.l1.physical = glim_env.l1.streaming_limit = 1_500_000
    glim_env.launch.embedding_rms(x, 1e-5)
    glim_env.ops.rms_norm.assert_called_once_with(x, None, 1e-5)
    assert len(glim_env.programs) == 1


def test_down_pack_kernel_and_runner_fallbacks(glim_env):
    sm = glim_env.sm
    x = glim_env.row(1280, "l1")
    banks = sm._dn_bank_cols(6656, 8)
    pack = dict(
        H=6656, I=1280, banks=8, chips=4, dn_cpb=13, dn=x, dn_meta=x,
        bank_cols=banks, core_slices=sm._dn_core_slices(banks, 13),
        glimmer_dn_native=True, glimmer_prefetch=True,
    )
    workers = [(NS(x=i % 11, y=i // 11), i // 13, i % 13) for i in range(104)]
    with patch.object(sm, "_place_cores", return_value=workers):
        for enabled in (False, True, False):
            pack["glimmer_down_pack"] = enabled
            y = sm.down(x, pack, x, 16, memory_config="l1")
            assert y.shape == ((1, 1, 32, 224) if enabled else (1, 1, 1, 6656))
    off, on, again = glim_env.programs
    assert off is again
    assert _pages(off) == _pages(on)
    assert _pages(on)[16] == 2
    assert off.kernels[2].kernel_source == on.kernels[2].kernel_source
    flag = "#define STRATA_GLIM_DOWN_PACK 1"
    assert flag not in off.kernels[1].kernel_source
    assert flag in on.kernels[1].kernel_source
    assert "#define STRATA_CB_DN_META 1" in on.kernels[0].kernel_source
    assert "#define STRATA_CB_DN_META 1" in on.kernels[1].kernel_source
    tiles = []
    for core, _, _ in workers:
        start, count = on.kernels[1].runtime_args[core.x][core.y][6:8]
        assert count == 2
        tiles.extend(range(start, start + count))
    assert sorted(tiles) == list(range(208))

    # Local, double-buffered native down can fetch columns in the writer.
    # The other schedules still use the reader for the weights.
    with patch.object(sm, "_place_cores", return_value=workers):
        for packed, prefetch in ((True, True), (False, True), (True, False), (True, True)):
            sm.down(x, {**pack, "glimmer_down_pack": packed, "glimmer_prefetch": prefetch}, x, 4)
    dual, unpacked, single, reused = glim_env.programs[-4:]
    assert reused is dual
    assert _pages(dual)[5] == 4 * 48
    assert isinstance(dual.kernels[0].config, _WriterConfig)
    assert isinstance(dual.kernels[1].config, _ReaderConfig)
    flag = "#define STRATA_GLIM_DUAL_NOC 1"
    assert all(flag in kernel.kernel_source for kernel in dual.kernels[:2])
    assert flag not in dual.kernels[2].kernel_source
    for fallback in (on, unpacked, single):
        assert _pages(fallback)[5] == 64
        assert flag not in fallback.kernels[1].kernel_source
        assert isinstance(fallback.kernels[0].config, _ReaderConfig)
        assert isinstance(fallback.kernels[1].config, _WriterConfig)

    # Runner forward_row: default ON with defer_reduce skips pack_decode_row.
    x_row = glim_env.row(6656, "dram")
    p = dict(
        H=6656, I=1280, banks=8, gu_ps=2, bank_cols=banks,
        routed_codecs=(sm.CODEC_S2K,), native_dn=x_row, native_gu=x_row,
        native_dn_meta=x_row, native_gu_meta=x_row,
    )
    layer = NS(P=p, chips=4, dev=glim_env.dev, H=6656, I_v=1280, E=16, ids_const=x_row, w_const=x_row, h128=x_row)
    fn = glim_env.runner.BlackholeGlimmerStrataMLP.forward_row
    with patch.object(sm, "moe_layer_ep", return_value=x_row) as moe, patch.object(
        glim_env.fa, "pack_decode_row",
    ) as pack_row:
        # Unset (default ON)
        out = fn(layer, x_row, defer_reduce=True)
        assert out is x_row
        assert moe.call_args.args[1].get("glimmer_down_pack") is True
        assert pack_row.call_count == 0
        assert "glimmer_down_pack" not in p

        # Opt out (=0)
        os.environ["STRATA_GLIM_DOWN_PACK"] = "0"
        out_off = fn(layer, x_row, defer_reduce=True)
        assert out_off is pack_row.return_value
        assert moe.call_args.args[1].get("glimmer_down_pack", False) is False
        assert pack_row.call_count == 1

        # defer_reduce=False: silent fallback when unset, raises when =1.
        del os.environ["STRATA_GLIM_DOWN_PACK"]
        os.environ["STRATA_GLIM_PACK"] = "0"
        fn(layer, x_row, defer_reduce=False)
        assert moe.call_args.args[1].get("glimmer_down_pack", False) is False
        os.environ["STRATA_GLIM_DOWN_PACK"] = "1"
        with pytest.raises(ValueError, match="TP4_POST_PRE"):
            fn(layer, x_row, defer_reduce=False)

        # DN_NATIVE=0 with defer_reduce=True: silent fallback when unset, raises when =1.
        del os.environ["STRATA_GLIM_DOWN_PACK"]
        os.environ["STRATA_GLIM_DN_NATIVE"] = "0"
        out_fb = fn(layer, x_row, defer_reduce=True)
        assert out_fb is pack_row.return_value
        assert moe.call_args.args[1].get("glimmer_down_pack", False) is False
        os.environ["STRATA_GLIM_DOWN_PACK"] = "1"
        with pytest.raises(ValueError, match="native Glimmer"):
            fn(layer, x_row, defer_reduce=True)


def test_gu_stream_keeps_local_experts_within_one_bank(glim_env):
    sm = glim_env.sm
    x = glim_env.row(6656, "l1")
    ids = glim_env.row(32, "l1")
    pack = {
        "H": 6656, "I": 1280, "banks": 8, "chips": 4, "gu_ps": 2, "gt": 2, "gu": x, "gu_meta": x,
        "routed_codecs": (sm.CODEC_S3K,), "local_ids": ids,
        "glimmer_gu_native": True, "gu_spread": True, "glimmer_gu_stream": True,
    }
    for routes in (x, ids, x):
        sm.gate_up(x, pack, routes, x, 4, exp_cpb=10)
    general, local, again = glim_env.programs
    assert general is again and local is not general
    assert len(general.kernels[0].core_ranges) == 110
    for kernel in local.kernels[:2]:
        assignments = sorted(args[-3] for col in kernel.runtime_args.values() for args in col.values())
        assert assignments == list(range(96))
        for col in kernel.runtime_args.values():
            for args in col.values():
                bank, worker, count, _ = args[-4:]
                assert count == 96
                first, end = worker * 160 // count, (worker + 1) * 160 // count
                assert first // 5 == (end - 1) // 5
                assert bank == first // 20
                assert 1 <= end - first <= 2

    # A smaller grid must keep its own worker count even with local IDs.
    with patch.object(glim_env.dev, "compute_with_storage_grid_size", return_value=NS(x=10, y=9)):
        sm.gate_up(x, pack, ids, x, 4, exp_cpb=10)
    assert len(glim_env.programs[-1].kernels[0].core_ranges) == 90


def test_gu_stream_kernel_and_runner_fallbacks(glim_env):
    sm = glim_env.sm
    x = glim_env.row(6656, "l1")
    pack = dict(
        H=6656, I=1280, banks=8, chips=4, gu_ps=2, gt=2,
        gu=x, gu_meta=x, routed_codecs=(sm.CODEC_S3K,),
        glimmer_gu_native=True, gu_spread=True,
    )
    sm.gate_up(x, {**pack, "glimmer_gu_stream": False, "glimmer_gu_pair": True}, x, x, 4)
    sm.gate_up(x, {**pack, "glimmer_gu_stream": True}, x, x, 4)
    off, on = glim_env.programs
    assert _pages(off)[1] == 208
    assert _pages(off)[5] == 64
    assert isinstance(off.kernels[0].config, _ReaderConfig)
    assert isinstance(off.kernels[1].config, _WriterConfig)
    assert "#define STRATA_GLIM_GU_STREAM 1" not in off.kernels[0].kernel_source

    assert _pages(on)[1] == 128
    assert _pages(on)[5] == 128
    assert _pages(on)[6] == 4 * 6
    assert isinstance(on.kernels[0].config, _WriterConfig)
    assert isinstance(on.kernels[1].config, _ReaderConfig)
    reader = on.kernels[0].kernel_source
    assert "#define STRATA_GLIM_GU_STREAM 1" in reader
    assert "struct GlimmerWeights" in on.kernels[1].kernel_source

    # Sparse reads require zero padding in both activation slots and the fourth scale slot.
    # The initialization DMA must finish before the first pass writes live rows.
    setup, _ = reader.split("cb_reserve_back(cb_xs, KT_PER_PASS);")
    init, _, rest = setup.partition("#if defined(STRATA_GLIM_GU_STREAM)\n")[2].partition("#endif")
    assert "smoe::zero_l1(z, get_write_ptr(cb_xs), 128u * BF_TILE);" in init
    assert "smoe::zero_l1(z, get_write_ptr(cb_s) + 3u * NC * BF_TILE, NC * BF_TILE);" in init
    assert "noc_async_read_barrier();" in rest

    # Runner forward_row: default ON suppresses GU_PAIR; =0 restores GU_PAIR; GU_NATIVE=0 falls back silently.
    banks = sm._dn_bank_cols(6656, 8)
    p = dict(
        H=6656, I=1280, banks=8, gu_ps=2, bank_cols=banks,
        routed_codecs=(sm.CODEC_S3K,), native_dn=x, native_gu=x,
        native_dn_meta=x, native_gu_meta=x,
    )
    layer = NS(P=p, chips=4, dev=glim_env.dev, H=6656, I_v=1280, E=16, ids_const=x, w_const=x, h128=x)
    fn = glim_env.runner.BlackholeGlimmerStrataMLP.forward_row
    with patch.object(sm, "moe_layer_ep", return_value=x) as moe:
        fn(layer, x, defer_reduce=True)
        used = moe.call_args.args[1]
        assert used.get("glimmer_gu_stream") is True
        assert "glimmer_gu_pair" not in used

        os.environ["STRATA_GLIM_GU_STREAM"] = "0"
        fn(layer, x, defer_reduce=True)
        used_off = moe.call_args.args[1]
        assert "glimmer_gu_stream" not in used_off
        assert used_off.get("glimmer_gu_pair") is True

        del os.environ["STRATA_GLIM_GU_STREAM"]
        os.environ["STRATA_GLIM_GU_NATIVE"] = "0"
        fn(layer, x, defer_reduce=True)
        used_fb = moe.call_args.args[1]
        assert "glimmer_gu_stream" not in used_fb
        assert "glimmer_gu_pair" not in used_fb

        os.environ["STRATA_GLIM_GU_STREAM"] = "1"
        with pytest.raises(ValueError, match="STRATA_GLIM_GU_STREAM"):
            fn(layer, x, defer_reduce=True)


def test_local_experts_ids_and_fallbacks(glim_env):
    # Non-contiguous expert placement across 4 ranks, 8 banks each.
    gu_meta = np.full((4, 16, 8, 16), 255, dtype=np.uint32)
    placement = ((0, 5, 10, 15), (1, 4, 11, 14), (2, 7, 8, 13), (3, 6, 9, 12))
    for rank, experts in enumerate(placement):
        for e in experts:
            gu_meta[rank, e, :, 0] = 3
    dn_meta = gu_meta.copy()
    ids = glim_env.codes._local_ids(gu_meta.view(np.uint8).reshape(4, 128, 64), dn_meta.view(np.uint8).reshape(4, 128, 64))
    assert ids.shape == (4, 1, 1, 32)
    for rank, experts in enumerate(placement):
        assert tuple(ids[rank, 0, 0, :4]) == experts
        assert np.all(ids[rank, 0, 0, 4:] == 0xFFFF)

    # Mismatched DN bank rejects.
    bad_dn = dn_meta.copy()
    bad_dn[0, 0, 7, 0] = 255
    with pytest.raises(ValueError, match="four local experts"):
        glim_env.codes._local_ids(gu_meta.view(np.uint8).reshape(4, 128, 64), bad_dn.view(np.uint8).reshape(4, 128, 64))

    # Runner forward_row: default ON passes local_ids and k=4; =0 passes ids_const and k=16.
    sm = glim_env.sm
    x = glim_env.row(6656, "l1")
    local_t = glim_env.row(32, "l1")
    banks = sm._dn_bank_cols(6656, 8)
    p = dict(
        H=6656, I=1280, banks=8, gu_ps=2, bank_cols=banks,
        routed_codecs=(sm.CODEC_S3K,), native_dn=x, native_gu=x,
        native_dn_meta=x, native_gu_meta=x, local_ids=local_t, inv_sxd_unit=True,
    )
    layer = NS(P=p, chips=4, dev=glim_env.dev, H=6656, I_v=1280, E=16, ids_const=x, w_const=x, h128=x)
    fn = glim_env.runner.BlackholeGlimmerStrataMLP.forward_row
    with patch.object(sm, "moe_layer_ep", return_value=x) as moe:
        fn(layer, x, defer_reduce=True)
        assert moe.call_args.args[2] is local_t
        assert moe.call_args.args[4] == 4

        os.environ["STRATA_GLIM_LOCAL_EXPERTS"] = "0"
        fn(layer, x, defer_reduce=True)
        assert moe.call_args.args[2] is x
        assert moe.call_args.args[4] == 16

        # Missing local_ids: silent fallback when unset, raises when =1.
        del os.environ["STRATA_GLIM_LOCAL_EXPERTS"]
        p_no_local = {k: v for k, v in p.items() if k != "local_ids"}
        layer_no_local = NS(P=p_no_local, chips=4, dev=glim_env.dev, H=6656, I_v=1280, E=16, ids_const=x, w_const=x, h128=x)
        fn(layer_no_local, x, defer_reduce=True)
        assert moe.call_args.args[2] is x
        assert moe.call_args.args[4] == 16

        os.environ["STRATA_GLIM_LOCAL_EXPERTS"] = "1"
        with pytest.raises(ValueError, match="STRATA_GLIM_LOCAL_EXPERTS"):
            fn(layer_no_local, x, defer_reduce=True)


def test_h128_l1_default_and_fallbacks(glim_env):
    h128 = glim_env.row(128, "dram")
    h128_l1 = glim_env.row(128, "l1")
    h = glim_env.row(6656, "dram")

    def make_host(*, with_l1=True):
        seen = []
        host = NS(
            chips=4,
            fused_norm=True,
            h128=h128,
            h128_l1=h128_l1 if with_l1 else None,
            rope=NS(decode=lambda pos, mc: (pos, pos)),
            mcs={"rope": "rope"},
            _decode_fused_norm=lambda h_in, pos, cos, sin, dh: (seen.append(dh), h_in)[1],
        )
        return host, seen

    decode_layers = glim_env.runner.GlimmerStrataHost._decode_layers

    host, seen = make_host(with_l1=True)
    decode_layers(host, h, None, None)
    assert seen == [h128_l1]

    os.environ["STRATA_GLIM_H128_L1"] = "0"
    host_off, seen_off = make_host(with_l1=True)
    decode_layers(host_off, h, None, None)
    assert seen_off == [h128]

    del os.environ["STRATA_GLIM_H128_L1"]
    host_fb, seen_fb = make_host(with_l1=False)
    decode_layers(host_fb, h, None, None)
    assert seen_fb == [h128]

    os.environ["STRATA_GLIM_H128_L1"] = "1"
    host_err, _ = make_host(with_l1=False)
    with pytest.raises(ValueError, match="STRATA_GLIM_H128_L1"):
        decode_layers(host_err, h, None, None)


def test_norm_ones_and_norm_dma_kernel_and_fallbacks(glim_env):
    fa = glim_env.fa
    dev = glim_env.dev
    y_all = _tensor((1, 1, 32, 4 * 7 * 32), "bf", "tile", dev, "l1")
    res = _tensor((1, 1, 32, 7 * 32), "bf", "tile", dev, "l1")
    bank = _tensor((1, 1, 32, 6 * 7 * 32), "bf", "tile", dev, "l1")

    fa.reduce4_post_pre_rmsnorm_tiles(y_all, res, bank, 0, 1, 6656, 1e-8, 1e-5, dma=False, ones_slot=None)
    fa.reduce4_post_pre_rmsnorm_tiles(y_all, res, bank, 0, 1, 6656, 1e-8, 1e-5, dma=True, ones_slot=5)
    fa.reduce4_post_pre_rmsnorm_tiles(y_all, res, bank, 0, 1, 6656, 1e-8, 1e-5, dma=False, ones_slot=None)
    off, on, again = glim_env.programs
    assert off is again
    assert off is not on
    assert "#define STRATA_GLIM_NORM_ONES 1" not in off.kernels[1].kernel_source
    assert "#define STRATA_GLIM_NORM_DMA 1" not in off.kernels[1].kernel_source
    assert len(off.kernels[1].runtime_args[0][0]) == 7

    assert "#define STRATA_GLIM_NORM_ONES 1" in on.kernels[1].kernel_source
    assert "#define STRATA_GLIM_NORM_DMA 1" in on.kernels[1].kernel_source
    assert len(on.kernels[1].runtime_args[0][0]) == 8
    assert on.kernels[1].runtime_args[0][0][7] == 5 * 7

    with pytest.raises(ValueError, match="all-ones slot"):
        fa.reduce4_post_pre_rmsnorm_tiles(y_all, res, bank, 0, 1, 6656, 1e-8, 1e-5, ones_slot=6)

    # Runner _decode_fused_norm: default ON passes dma=True and ones_slot; =0 passes dma=False, ones_slot=None.
    h = glim_env.row(6656, "dram")
    layer = {
        "in_norm": h,
        "post_attn_norm_slot": 0,
        "pre_ffn_norm_slot": 1,
        "post_ffn_norm_slot": 2,
        "post_attn_norm_packed": h,
        "pre_ffn_norm_packed": h,
        "post_ffn_norm_packed": h,
        "attn": NS(decode=MagicMock(return_value=res)),
        "mlp": NS(forward_row=MagicMock(return_value=res)),
    }
    host = NS(
        chips=4,
        H=6656,
        eps=1e-5,
        post_eps=1e-8,
        norm_tiles=True,
        norm_bank=bank,
        ones_slot=4,
        final_norm_slot=3,
        final_norm_packed=h,
        h128=h,
        mcs={},
        layers=[layer],
    )
    from tt_strata.kernels import bh_fabric_reduce4 as fab

    fn = glim_env.runner.GlimmerStrataHost._decode_fused_norm
    with patch.object(fa, "pack_decode_row", return_value=res), patch.object(
        glim_env.tp4, "fast_rms_norm", return_value=h,
    ), patch.object(glim_env.sm, "all_gather_mesh", return_value=y_all) as gather_fn, patch.object(
        fab, "fabric_reduce4_post_pre_rmsnorm_tiles", return_value=(res, h),
    ) as fab_fn, patch.object(
        fa, "reduce4_post_pre_rmsnorm_tiles", return_value=(res, h),
    ) as tiles_fn, patch.object(
        fa, "reduce4_post_pre_rmsnorm", return_value=(res, h),
    ) as stock_fn:
        # Four-chip default uses fused single-kernel fabric exchange + norm without all_gather_mesh.
        fn(host, h, None, None, None, h)
        assert fab_fn.call_count == 2
        assert fab_fn.call_args.kwargs == {"dma": True, "ones_slot": 4}
        assert gather_fn.call_count == 0
        assert tiles_fn.call_count == 0

        os.environ["STRATA_GLIM_NORM_DMA"] = "0"
        os.environ["STRATA_GLIM_NORM_ONES"] = "0"
        fn(host, h, None, None, None, h)
        assert fab_fn.call_args.kwargs == {"dma": False, "ones_slot": None}

        # STRATA_FABRIC_FUSED_NORM=0 falls back cleanly to all_gather_mesh + reduce4_post_pre_rmsnorm_tiles.
        os.environ["STRATA_FABRIC_FUSED_NORM"] = "0"
        del os.environ["STRATA_GLIM_NORM_DMA"]
        del os.environ["STRATA_GLIM_NORM_ONES"]
        fn(host, h, None, None, None, h)
        assert gather_fn.call_count == 2
        assert tiles_fn.call_count == 2
        assert tiles_fn.call_args.kwargs == {"dma": True, "ones_slot": 4}

        os.environ["STRATA_GLIM_NORM_DMA"] = "0"
        os.environ["STRATA_GLIM_NORM_ONES"] = "0"
        fn(host, h, None, None, None, h)
        assert tiles_fn.call_args.kwargs == {"dma": False, "ones_slot": None}

        # norm_tiles=False: silent fallback when unset, raises when explicitly =1.
        del os.environ["STRATA_FABRIC_FUSED_NORM"]
        del os.environ["STRATA_GLIM_NORM_DMA"]
        del os.environ["STRATA_GLIM_NORM_ONES"]
        host.norm_tiles = False
        fn(host, h, None, None, None, h)
        assert stock_fn.call_count == 2

        os.environ["STRATA_GLIM_NORM_DMA"] = "1"
        with pytest.raises(ValueError, match="NORM_TILES"):
            fn(host, h, None, None, None, h)
        del os.environ["STRATA_GLIM_NORM_DMA"]
        os.environ["STRATA_GLIM_NORM_ONES"] = "1"
        with pytest.raises(ValueError, match="NORM_TILES"):
            fn(host, h, None, None, None, h)


def test_fabric_fused_norm_route_spec_covers_all_three_peers():
    from tt_strata.kernels.bh_fabric_reduce4 import _route_spec

    for is_ring in (True, False):
        for r in range(4):
            fwd_dst, fwd_range, bwd_dst, bwd_range = _route_spec(r, is_ring)
            assert fwd_range + bwd_range == 3
            reached = set()
            if fwd_range > 0:
                assert fwd_dst is not None
                for hop in range(fwd_range):
                    reached.add((r + 1 + hop) % 4 if is_ring else r + 1 + hop)
            if bwd_range > 0:
                assert bwd_dst is not None
                for hop in range(bwd_range):
                    reached.add((r - 1 - hop) % 4 if is_ring else r - 1 - hop)
            assert reached == ({0, 1, 2, 3} - {r})


def test_excluded_switches_not_shipped():
    root = Path(__file__).resolve().parents[1] / "tt_strata"
    targets = (
        root / "runners" / "glimmer_runner.py",
        root / "kernels" / "strata_moe.py",
        root / "kernels" / "bh_fast_aux.py",
        root / "kernels" / "cpp" / "bh_glimmer_norm_data.cpp",
        root / "kernels" / "cpp" / "strata_moe_dn.cpp",
        root / "kernels" / "cpp" / "strata_fwht128.cpp",
    )
    banned = ("STRATA_GLIM_DN_STREAM", "STRATA_GLIM_NORM_FWHT", "STRATA_GLIM_ATTN_PREP")
    for path in targets:
        text = path.read_text()
        for token in banned:
            assert token not in text, f"{path.name} should not contain {token}"
