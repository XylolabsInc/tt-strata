# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for tt_strata.format.tensix_format and self-contained tt_strata.kernels."""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

from tt_strata.format import tensix_format as sf
from tt_strata.kernels import ple_gather_160 as ple160

ROOT = Path(__file__).resolve().parents[1]


def test_tensix_format_fwht_codecs_and_ref_moe():
    h = sf.get_h128(dtype=torch.float32)
    assert h.shape == (128, 128)
    assert torch.allclose(h @ h.T, torch.eye(128), atol=1e-5)

    x = torch.randn(3, 256)
    assert torch.allclose(sf.fwht128(sf.fwht128(x)), x, atol=1e-5)

    w = torch.randn(64, 128)
    for codec in (sf.CODEC_S15, sf.CODEC_S2K, sf.CODEC_S3K):
        codes, scales = sf.quantize_to_strata_codes(w, codec)
        dq = sf.dequantize_strata_codes(codes, scales, codec)
        assert dq.shape == w.shape and torch.isfinite(dq).all()
        assert torch.corrcoef(torch.stack([w.flatten(), dq.flatten()]))[0, 1] > 0.7

    scales = torch.ones((64, 4), dtype=torch.bfloat16)
    assert sf.pack_scales_compact_bank(scales).dtype == torch.uint8
    w_s3, h_s3 = sf.pack_strata_bank_codes(torch.zeros((128, 64), dtype=torch.int8), sf.CODEC_S3K)
    assert w_s3.dtype == torch.uint8 and h_s3 is not None and h_s3.dtype == torch.uint8
    assert sf.pack_bfp2c_tiles(torch.ones((32, 32), dtype=torch.int8)).numel() == 256

    torch.manual_seed(0)
    H, I, E, k = 128, 128, 4, 2
    y, xr, hr = sf.strata_moe_layer_ref(
        torch.randn(1, H),
        torch.randn(E, 2 * I, H) * 0.05,
        torch.randn(E, H, I) * 0.05,
        torch.ones((E, I), dtype=torch.bfloat16),
        torch.tensor([0, 2], dtype=torch.long),
        torch.tensor([0.6, 0.4], dtype=torch.float32),
    )
    assert y.shape == (1, H) and xr.shape == (1, H) and hr.shape == (k, I) and torch.isfinite(y).all()


def test_ple_gather_160_host_packers():
    codes4 = np.arange(35 * 80, dtype=np.uint8).reshape(35, 80)
    scales = np.ones((35, 5), dtype=np.uint16) * 0x3F80
    assert ple160.pack_ple_pages_160(codes4, scales, is_int4=True).shape == (2, ple160.PAGE_WORDS_INT4)

    codes2 = np.arange(35 * 40, dtype=np.uint8).reshape(35, 40)
    assert ple160.pack_ple_pages_160(codes2, scales, is_int4=False).shape == (2, ple160.PAGE_WORDS_INT2)

    meta = ple160.pack_meta_host([1, 2, 3], list(range(16)), list(range(100, 116)))
    assert meta.shape == (1, 80) and meta.dtype == torch.int32


def test_all_device_kernel_sources_inline_self_contained(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock(name="ttnn"))
    for name in list(sys.modules):
        if name.startswith("tt_strata.kernels."):
            monkeypatch.delitem(sys.modules, name)

    sm = importlib.import_module("tt_strata.kernels.strata_moe")
    smp = importlib.import_module("tt_strata.kernels.strata_moe_prefill")
    aux = importlib.import_module("tt_strata.kernels.bh_fast_aux")
    kf = importlib.import_module("tt_strata.kernels.bh_kda_fast")
    smhc = importlib.import_module("tt_strata.kernels.bh_sinkhorn_mhc")
    gr = importlib.import_module("tt_strata.kernels.bh_group_router")
    p160 = importlib.import_module("tt_strata.kernels.ple_gather_160")

    for txt in (
        sm._source("strata_moe_gu.cpp", "STRATA_GU_READER"),
        sm._source("strata_moe_dn.cpp", "STRATA_DN_COMPUTE"),
        smp._source("strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_READER"),
        smhc._col_source("MHC_COL_READER"),
    ):
        assert '#include "strata_compat.h"' not in txt and len(txt) > 500

    for kname in ("fast_rmsnorm_reader.cpp", "fast_rmsnorm_compute.cpp", "fast_rmsnorm_writer.cpp"):
        txt = aux._wave4_src(kname)
        assert '#include "dense_ops.h"' not in txt and len(txt) > 200
    assert "TensorAccessorArgs<5>()" in aux._wave4_src("fast_rmsnorm_reader.cpp")
    assert "TensorAccessorArgs<1>()" in aux._wave4_src("fast_rmsnorm_writer.cpp")
    assert "TensorAccessorArgs<8>()" not in aux._wave4_src("fast_rmsnorm_writer.cpp")

    for kname, role in (
        ("bh_reduce_add_rmsnorm_compute.cpp", None),
        ("bh_rar_v2_compute.cpp", None),
        ("bh_mla_prep_pack.cpp", "STRATA_MLA_QROPE_COMPUTE"),
        ("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_COMPUTE"),
    ):
        txt = aux._src_dense(kname, role)
        assert '#include "dense_ops.h"' not in txt
        if role:
            assert f"#define {role} 1" in txt

    for kname in (
        "bh_softmax_topk.cpp",
        "bh_gdn_gates.cpp",
        "bh_gdn_gates_sfpu_reader.cpp",
        "bh_gdn_gates_sfpu_compute.cpp",
        "bh_gdn_gates_sfpu_writer.cpp",
        "bh_kda_fscale_concat.cpp",
        "bh_mhc_rms_flat_reader.cpp",
        "bh_mhc_proj_partial_reader.cpp",
        "bh_mhc_proj_partial_compute.cpp",
        "bh_mhc_proj_partial_writer.cpp",
        "bh_sinkhorn_reduce_4x4.cpp",
        "bh_sinkhorn_fpu_reader.cpp",
        "bh_sinkhorn_fpu_compute.cpp",
        "bh_sinkhorn_fpu_writer.cpp",
        "bh_mhc_mix_reader.cpp",
        "bh_mhc_mix_compute.cpp",
        "bh_mhc_mix_writer.cpp",
        "bh_clamped_swiglu_reader.cpp",
        "bh_clamped_swiglu_compute.cpp",
        "bh_clamped_swiglu_writer.cpp",
        "bh_gated_add.cpp",
        "bh_local_max16.cpp",
        "bh_pack_decode_row.cpp",
        "bh_global_pick16.cpp",
        "bh_reduce_add_rmsnorm_reader.cpp",
        "bh_reduce_add_rmsnorm_writer.cpp",
        "bh_rar_v2_reader.cpp",
        "bh_rar_v2_writer.cpp",
    ):
        assert len(aux._src(kname)) > 100

    for kname in (
        "bh_kda_step_reader.cpp",
        "bh_kda_step_compute.cpp",
        "bh_kda_step_writer.cpp",
        "bh_kda_gnorm_reader.cpp",
        "bh_kda_gnorm_compute.cpp",
        "bh_kda_gnorm_writer.cpp",
        "bh_kda_1pass_reader.cpp",
        "bh_kda_1pass_compute.cpp",
        "bh_kda_1pass_writer.cpp",
    ):
        assert len(kf._src(kname)) > 100

    assert len(gr._KERNEL_SRC) > 100
    for role in ("GRL_READER", "GRL_COMPUTE", "GRL_WRITER"):
        assert f"#define {role} 1" in gr._grl_src(role)
    assert len(p160._source()) > 100

    # Ensure no kernel module uses .resolve().parent / (breaks symlinked installs/caches)
    for py in (ROOT / "tt_strata/kernels").glob("*.py"):
        assert ".resolve().parent" not in py.read_text(), py.name


def test_decode_row_gather_guards_and_ownership(monkeypatch):
    from types import SimpleNamespace

    tt = MagicMock()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.delitem(sys.modules, "tt_strata.kernels.strata_moe", raising=False)
    sm = importlib.import_module("tt_strata.kernels.strata_moe")
    from tt_strata.kernels import bh_fast_aux

    pack = MagicMock()
    monkeypatch.setattr(bh_fast_aux, "pack_decode_row", pack)
    class DeviceShape(tuple):
        def __getitem__(self, index):
            assert isinstance(index, int), "TTNN Shape only accepts integer indices"
            return super().__getitem__(index)

    row = SimpleNamespace(shape=DeviceShape((1, 1, 1, 2560)), layout=tt.TILE_LAYOUT, dtype=tt.bfloat16, is_sharded=lambda: False)
    monkeypatch.delenv("STRATA_PACK_DECODE_CCL", raising=False)
    assert not sm._packable_row(row)
    monkeypatch.setenv("STRATA_PACK_DECODE_CCL", "1")
    for change in (dict(shape=(1, 1, 32, 2560)), dict(shape=(1, 1, 1, 2570)),
                   dict(dtype=tt.float32), dict(layout=tt.ROW_MAJOR_LAYOUT), dict(is_sharded=lambda: True)):
        assert not sm._packable_row(SimpleNamespace(**(vars(row) | change)))
    for mc, enabled in ((tt.DRAM_MEMORY_CONFIG, True), (tt.L1_MEMORY_CONFIG, False)):
        _, width = sm._gather_partials(row, mc, can_pack=enabled)
        assert width is None and tt.all_gather.call_args.args == (row,)
    pack.assert_not_called()
    tt.deallocate.reset_mock()
    out, width = sm._gather_partials(row, tt.L1_MEMORY_CONFIG)
    assert out is tt.all_gather.return_value and width == 2560
    pack.assert_called_once_with(row)
    assert tt.all_gather.call_args.args == (pack.return_value,)
    assert [c.args[0] for c in tt.deallocate.call_args_list] == [row, pack.return_value]


def test_mhc_partial_gather_forwards_layout(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    from tt_strata.kernels import strata_moe as sm
    from tt_strata.runners.bh_kda_mla import BlackholeSinkhornMHC

    hc = BlackholeSinkhornMHC.__new__(BlackholeSinkhornMHC)
    inject = MagicMock()
    monkeypatch.setattr(hc, "inject_reduce4", inject)
    mc, local, gathered, hyper, post, comb = (object() for _ in range(6))
    monkeypatch.setattr(sm, "ccl_mem_cfg", lambda: mc)
    for width in (None, 4096):
        gather = MagicMock(return_value=(gathered, width))
        monkeypatch.setattr(sm, "_gather_partials", gather)
        result = hc.gather_inject_reduce4(hyper, local, post, comb)
        assert result is inject.return_value
        gather.assert_called_once_with(local, mc, force_pack=False, num_links=None)
        inject.assert_called_with(hyper, gathered, post, comb, packed=width is not None)


def test_a_path_in_use_is_named_once(capsys, monkeypatch):
    from tt_strata.kernels import _source

    monkeypatch.setattr(_source, "_PATHS_IN_USE", set())
    for _ in range(3):
        _source.path_in_use("STRATA_X")
    _source.path_in_use("STRATA_Y")
    assert capsys.readouterr().out.splitlines() == ["[strata path] STRATA_X in use", "[strata path] STRATA_Y in use"]


def test_mhc_partial_reader_reads_back_for_other_widths():
    from tt_strata.kernels import bh_fast_aux

    released = bh_fast_aux._src("bh_mhc_proj_partial_reader.cpp")
    assert bh_fast_aux._mhc_partial_reader(4096) == released
    deepseek = bh_fast_aux._mhc_partial_reader(5120)
    assert deepseek.endswith(released)
    for name in ("ONES", "HPACK", "H"):
        assert deepseek.split("#include", 1)[0].count(f"#define STRATA_CB_MHC_PARTIAL_{name} 1\n") == 1
