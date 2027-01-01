# SPDX-License-Identifier: Apache-2.0
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tt_strata.kernels import bh_fast_aux as fa


def test_fused_norm_descriptor_and_reuse(monkeypatch):
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    generic_op = Mock()
    tt = SimpleNamespace(
        L1_MEMORY_CONFIG="L1", bfloat16="bf16", float32="fp32", TILE_LAYOUT="tile",
        MathFidelity=SimpleNamespace(HiFi4="hifi4"),
        UnpackToDestMode=SimpleNamespace(Default="default", UnpackToDestFp32="fp32"),
        Shape=tuple, CoreCoord=lambda x, y: SimpleNamespace(x=x, y=y), CoreRange=lambda a, b: (a, b),
        CoreRangeSet=list, RuntimeArgs=lambda: defaultdict(dict),
        CBFormatDescriptor=SimpleNamespace, CBDescriptor=SimpleNamespace, ProgramDescriptor=SimpleNamespace,
        ReaderConfigDescriptor=SimpleNamespace, WriterConfigDescriptor=SimpleNamespace,
        ComputeConfigDescriptor=SimpleNamespace, TensorAccessorArgs=Mock(),
        generic_op=generic_op,
    )
    tt.KernelDescriptor = lambda **kwargs: SimpleNamespace(**kwargs)
    tt.KernelDescriptor.SourceType = SimpleNamespace(SOURCE_CODE="source")
    tt.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [99]
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(fa, "_PROGRAMS", {})

    addresses = iter(range(1, 30))

    def tensor(shape, mem="L1"):
        return SimpleNamespace(
            shape=shape, dtype="bf16", layout="tile", device=lambda: dev, memory_config=lambda: mem,
            buffer_address=lambda address=next(addresses): address, is_sharded=lambda: False,
        )

    tt.allocate_tensor_on_device = lambda shape, *args: tensor(shape, args[-1])
    gathered = tensor((1, 1, 32, 896))
    packed = (1, 1, 32, 224)
    res, post, pre = tensor(packed), tensor(packed, "DRAM"), tensor(packed, "DRAM")
    residual, normed = fa.reduce4_post_pre_rmsnorm(gathered, res, post, pre, 6656, 1e-8, 1e-5)
    tensors, program = generic_op.call_args.args
    assert tensors == [gathered, res, post, pre, residual, normed]
    assert residual.shape == packed and normed.shape == (1, 1, 1, 6656)
    assert program.semaphores == []
    assert sum(cb.total_size for cb in program.cbs) == 160 * 1024
    rd, wr, cp = program.kernels
    assert [k.compile_time_args for k in (rd, wr, cp)] == [[208, 7, 99, 99], [208, 7] + [99] * 5, [7]]
    assert [i for i, mode in enumerate(cp.config.unpack_to_dest_mode) if mode == "fp32"] == [10]
    rows, owners = [], []
    for i in range(104):
        start, count = wr.runtime_args[i % 11][i // 11][-2:]
        tile, owner, post_eps, pre_eps, inv_width = cp.runtime_args[i % 11][i // 11]
        assert count == 2 and start // 32 == (start + count - 1) // 32 == tile
        assert (post_eps, pre_eps, inv_width) == (fa._bits(1e-8), fa._bits(1e-5), fa._bits(1 / 6656))
        rows.extend(range(start, start + count))
        if owner:
            owners.append(tile)
    assert rows == list(range(208))
    assert owners == list(range(7))

    next_y = tensor(gathered.shape)
    next_res, _ = fa.reduce4_post_pre_rmsnorm(next_y, residual, pre, post, 6656, 1e-7, 1e-6)
    assert generic_op.call_args.args[1] is program
    assert rd.runtime_args[0][0] == [next_y.buffer_address(), residual.buffer_address()]
    assert wr.runtime_args[0][0][:4] == [next_y.buffer_address(), pre.buffer_address(), post.buffer_address(),
                                          next_res.buffer_address()]
    assert cp.runtime_args[0][0][2:4] == [fa._bits(1e-7), fa._bits(1e-6)]
    with pytest.raises(ValueError, match="packed BF16"):
        fa.reduce4_post_pre_rmsnorm(tensor((1, 1, 1, 26624)), res, post, pre, 6656, 1e-8, 1e-5)


def test_projection_weight_order_and_packed_gamma(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from tt_strata.runners import glimmer_runner as runner

    q = torch.arange(32 * 128).reshape(-1, 1).to(torch.bfloat16)
    g = q + 8192
    k = torch.full((256, 1), -1)
    k[128:] = -2
    v = k - 2
    slices = [(0, 1), (0, 1), (1, 2), (1, 2)]
    ranks = runner._qkvg_ranks(q, k, v, g, 4, slices, 128)
    for rank, (a, b) in enumerate(slices):
        joined = ranks[rank]
        assert joined.shape == (2304, 1) and joined.dtype == torch.bfloat16
        torch.testing.assert_close(joined[:1024], q.chunk(4)[rank].to(torch.bfloat16))
        torch.testing.assert_close(joined[1024:1152], k[a * 128:b * 128].to(torch.bfloat16))
        torch.testing.assert_close(joined[1152:1280], v[a * 128:b * 128].to(torch.bfloat16))
        torch.testing.assert_close(joined[1280:], g.chunk(4)[rank].to(torch.bfloat16))

    monkeypatch.setattr(runner, "_to_dev_rep", lambda dev, weight, chips: weight)
    gamma = torch.arange(6656).reshape(-1) / 6656
    for offset in (0, 1):
        packed = runner._pack_norm_weight(None, gamma, 4, offset=offset)
        assert packed.shape == (1, 1, 32, 224)
        unpacked = packed.reshape(32, 7, 32).transpose(0, 1).flatten()
        torch.testing.assert_close(unpacked[:6656], (gamma + offset).to(torch.bfloat16), atol=0, rtol=0)
        assert torch.count_nonzero(unpacked[6656:]) == 0


def test_fused_paths_default_on_four_chips(monkeypatch):
    from tt_strata.runners.glimmer_runner import _glim

    for name in ("TP4_POST_PRE", "ATTN_FAST"):
        monkeypatch.delenv("STRATA_GLIM_" + name, raising=False)
        assert _glim(name, 4) and not _glim(name, 1)
        monkeypatch.setenv("STRATA_GLIM_" + name, "0")
        assert not _glim(name, 4)


@pytest.mark.parametrize("switch", [
    None, "STRATA_GLIM_PREFILL", "STRATA_GLIM_PREFILL_QKVG", "STRATA_GLIM_ATTN_FAST",
    "STRATA_FAST_LINEAR", "STRATA_DENSE_READER", "STRATA_FL_MODE",
])
def test_glimmer_prompt_weight_dispatch(monkeypatch, switch):
    torch = pytest.importorskip("torch")
    from tt_strata.runners import glimmer_runner as runner, bh_tp4_ops as tp

    for name in ("STRATA_GLIM_PREFILL", "STRATA_GLIM_PREFILL_QKVG", "STRATA_GLIM_ATTN_FAST",
                 "STRATA_FAST_LINEAR", "STRATA_DENSE_READER", "STRATA_GLIM_PREP_ONE"):
        monkeypatch.delenv(name, raising=False)
    if switch:
        monkeypatch.setenv(switch, "0" if switch.startswith("STRATA_GLIM") else "1")

    monkeypatch.setenv("STRATA_FL_MODE", "opt")
    if switch == "STRATA_FL_MODE":
        monkeypatch.setenv("STRATA_FAST_LINEAR", "1")
        monkeypatch.setenv("STRATA_FL_MODE", "all")
        monkeypatch.setattr(tp, "_fl_layout", lambda *args: "packed")

    class Packed:
        pass

    monkeypatch.setattr(tp, "_FLWeight", Packed)
    monkeypatch.setattr(runner._paths, "ensure_kernels_on_path", lambda *args: None)
    monkeypatch.setitem(sys.modules, "prep", SimpleNamespace(gated_join=None))
    monkeypatch.setitem(sys.modules, "tensix_runner.kv", SimpleNamespace(PagedKV=lambda *a: None))
    monkeypatch.setattr(tp, "sharded_col_matrix", lambda *a: "separate")
    monkeypatch.setattr(tp, "sharded_row_matrix", lambda *a, **kw: Packed() if kw else "o")
    uploads = []

    def upload(dev, ranks, fmt, chips, **kw):
        uploads.append((ranks, kw))
        return Packed() if kw.get("force_fl") else "ordinary"

    monkeypatch.setattr(tp, "sharded_col_ranks", upload)
    store = SimpleNamespace(
        cfg=dict(hidden_size=6656, num_attention_heads=32, num_key_value_heads=2),
        get_layer=lambda *a: torch.zeros(4096, 1, dtype=torch.bfloat16),
    )
    attn = runner.BlackholeGlimmerAttention(None, 4, store, 0, max_seq=4096)
    if switch in (None, "STRATA_FAST_LINEAR"):
        assert attn.prompt_qkvg == "ordinary" and not hasattr(attn, "w_q")
        assert [kw for _, kw in uploads] == [{"force_stock": True}, {"force_fl": True, "tight": True}]
        assert uploads[0][0] is uploads[1][0]
    else:
        assert attn.prompt_qkvg is None and attn.w_q == attn.w_g == "separate"
        assert attn.w_k == attn.w_v == "ordinary"
    if attn.attn_fast:
        assert isinstance(attn.w_qkvg, Packed)


@pytest.mark.parametrize("rows", [32, 128, 512, 1024])
def test_prompt_matmul_widths_and_order(monkeypatch, rows):
    torch = pytest.importorskip("torch")
    from tt_strata.runners import glimmer_runner as runner, bh_tp4_ops as tp

    def slice_tensor(x, start, end):
        return x[tuple(slice(i, j) for i, j in zip(start, end))]

    widths = []

    def linear(x, w, fid):
        widths.append(w.shape[-1])
        return w.view(1, 1, 1, -1).expand(1, 1, rows, -1)

    tt = SimpleNamespace(slice=slice_tensor, concat=torch.cat, deallocate=lambda _: None)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(tp, "local_linear", linear)
    monkeypatch.setattr(runner, "path_in_use", lambda _: None)
    joined = torch.arange(2304).view(1, -1)
    attn = SimpleNamespace(prompt_qkvg=joined, q_loc=1024, local_kv_heads=1, D=128, H=1)
    x = torch.empty(1, 1, rows, 1)
    project = runner.BlackholeGlimmerAttention._prompt_projections
    qkv, gate = project(attn, x, "hifi4")
    assert widths == ([2304] if rows == 512 else [1024, 1024, 128, 128])
    widths.clear()
    attn.prompt_qkvg = None
    attn.w_q, attn.w_k, attn.w_v, attn.w_g = joined.split([1024, 128, 128, 1024], dim=-1)
    ref_qkv, ref_gate = project(attn, x, "hifi4")
    assert widths == [1024, 1024, 128, 128]
    assert torch.equal(qkv, ref_qkv) and torch.equal(gate, ref_gate)
