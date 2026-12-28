# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fused single-launch Blackhole decode kernel for Gated DeltaProduct (GDP)."""

from __future__ import annotations

import torch

from ._source import load_cpp
from .bh_fast_aux import BF_TILE, FP32_TILE, TILE, _bits, _cb, _dev_key, _grid_coords

_PROGRAMS: dict = {}
_CONSTS: dict = {}
_PACKED_TAPS: dict = {}

# CB indices matching bh_gdp_step_{reader,compute,writer}.cpp.
CB = {
    "s0": 0,
    "win": 1,
    "tap": 2,
    "g_in": 3,
    "bet_in": 4,
    "const": 5,
    "qscale": 6,
    "gate": 7,
    "norm_w": 8,
    "qk_raw": 9,
    "v": 10,
    "q": 11,
    "k": 12,
    "conv_out": 13,
    "qk_norm": 14,
    "scr": 15,
    "out": 16,
    "sout": 17,
    "exp_g": 18,
    "bt": 19,
    "s_a": 20,
    "s_b": 21,
    "s_mm": 22,
    "pred": 23,
    "dl": 24,
    "kt": 25,
    "o": 26,
    "gated": 27,
    "t4a": 28,
    "inv_f32": 29,
    "t1a": 30,
}

# CBs read exclusively by copy_tile in FP32 Dst (never by FPU matmul/mul/transpose).
_UNPACK_TO_DEST_FP32 = (
    "s0",
    "g_in",
    "bet_in",
    "qscale",
    "norm_w",
    "exp_g",
    "bt",
    "s_a",
    "s_b",
    "pred",
    "o",
    "gated",
    "inv_f32",
)

# Scratch size in cb_scr: 4 * 22 * 128 B (conv rows) + 5 * 128 B (gate rows) + alignment slack.
SCR_BYTES = 12288


def _mesh_shards(dev, tensor) -> list[torch.Tensor]:
    import ttnn

    n = int(dev.get_num_devices()) if callable(getattr(dev, "get_num_devices", None)) else 1
    if n <= 1:
        return [ttnn.to_torch(tensor)]
    devs = list(ttnn.get_device_tensors(tensor))
    if len(devs) == n:
        return [ttnn.to_torch(dt) for dt in devs]
    base = ttnn.to_torch(devs[0] if devs else tensor)
    return [base for _ in range(n)]


def _get_consts(dev, qk_hd: int):
    """Build and cache 2-tile FP32 constants: page 0 = ones(32,32), page 1 = q_scale row 0 / 1.0 else."""
    import ttnn

    key = (_dev_key(dev), int(qk_hd))
    cached = _CONSTS.get(key)
    if cached is not None:
        return cached
    n_chips = int(dev.get_num_devices()) if callable(getattr(dev, "get_num_devices", None)) else 1
    pages = torch.ones((2, TILE, TILE), dtype=torch.float32)
    pages[1, 0, :] = float(qk_hd ** -0.5)
    kw = {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if n_chips > 1 else {}
    t = ttnn.from_torch(
        pages.contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **kw,
    )
    _CONSTS[key] = t
    return t


def _pack_conv_taps(dev, conv_taps: list, *, n_heads: int, qk_hd: int, v_hd: int, n_u: int):
    """Pack 4 [1, 1, 1, c_conv] BF16 tap tensors into [H_loc * 4, 32, 32] BF16 TILE per chip.

    Row c (c = 0..21) of page (h * 4 + j) holds tap j for head h's channel tile c:
      0..3: q, 4..15: k[u=0..2], 16..21: v[u=0..2].
    Must run once before trace capture; cached by tap tensor identity.
    """
    import ttnn

    key = (_dev_key(dev), *(id(t) for t in conv_taps), int(n_heads), int(qk_hd), int(v_hd), int(n_u))
    cached = _PACKED_TAPS.get(key)
    if cached is not None:
        return cached[1]

    n_chips = int(dev.get_num_devices()) if callable(getattr(dev, "get_num_devices", None)) else 1
    taps_per_chip = list(zip(*(_mesh_shards(dev, t) for t in conv_taps)))
    kt = qk_hd // TILE
    vt = v_hd // TILE
    q_tiles = n_heads * kt
    k_tiles = n_heads * n_u * kt

    def _pack_one(wt_list: tuple[torch.Tensor, ...]) -> torch.Tensor:
        w = [x.to(torch.bfloat16).flatten() for x in wt_list]
        pages = torch.zeros((n_heads, 4, TILE, TILE), dtype=torch.bfloat16)
        for h in range(n_heads):
            ch_tids = (
                [h * kt + t for t in range(kt)]
                + [q_tiles + h * n_u * kt + t for t in range(n_u * kt)]
                + [q_tiles + k_tiles + h * n_u * vt + t for t in range(n_u * vt)]
            )
            for c, tid in enumerate(ch_tids):
                sl = slice(tid * TILE, (tid + 1) * TILE)
                for j in range(4):
                    pages[h, j, c, :] = w[j][sl]
        return pages.reshape(n_heads * 4, TILE, TILE).contiguous()

    if n_chips > 1:
        host = torch.cat([_pack_one(taps_per_chip[r]) for r in range(n_chips)], dim=0).contiguous()
        packed = ttnn.from_torch(
            host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )
    else:
        packed = ttnn.from_torch(
            _pack_one(taps_per_chip[0]),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    # Hold conv_taps alongside the packed tensor so their object ids cannot be reused.
    _PACKED_TAPS[key] = (tuple(conv_taps), packed)
    return packed


def eligible(
    qkv_raw,
    gate_row,
    dec_row,
    bet_row,
    conv_ring: list,
    state,
    conv_taps: list,
    neg_exp_a,
    dt_bias,
    o_norm_w,
    *,
    n_heads: int,
    qk_hd: int,
    v_hd: int,
    n_u: int,
    conv_k: int,
) -> bool:
    """Return True if shapes, dtypes, layouts, and memory configs fit the fused GDP kernel."""
    import ttnn

    if qk_hd != 128 or v_hd != 64 or n_u != 3 or conv_k != 4 or n_heads <= 0:
        return False
    if len(conv_ring) != 3 or len(conv_taps) != 4:
        return False
    dev = qkv_raw.device()
    grid = dev.compute_with_storage_grid_size()
    if n_heads > int(grid.x) * int(grid.y):
        return False
    c_conv = n_heads * (qk_hd + n_u * qk_hd + n_u * v_hd)
    g_loc = n_heads * v_hd
    dec_pad = ((n_heads + TILE - 1) // TILE) * TILE
    bet_pad = ((n_heads * n_u + TILE - 1) // TILE) * TILE

    def _ok(t, shape, dtype):
        return (
            tuple(t.shape) == shape
            and t.dtype == dtype
            and t.layout == ttnn.TILE_LAYOUT
            and not t.is_sharded()
        )

    if not _ok(qkv_raw, (1, 1, 1, c_conv), ttnn.bfloat16):
        return False
    if not _ok(gate_row, (1, 1, 1, g_loc), ttnn.bfloat16):
        return False
    if not _ok(dec_row, (1, 1, 1, dec_pad), ttnn.float32):
        return False
    if not _ok(bet_row, (1, 1, 1, bet_pad), ttnn.float32):
        return False
    if not _ok(neg_exp_a, (1, 1, 1, dec_pad), ttnn.float32):
        return False
    if not _ok(dt_bias, (1, 1, 1, dec_pad), ttnn.float32):
        return False
    if not _ok(o_norm_w, (1, n_heads, 1, v_hd), ttnn.float32):
        return False
    if not _ok(state, (1, n_heads, qk_hd, v_hd), ttnn.float32):
        return False
    for r in conv_ring:
        if not _ok(r, (1, 1, 1, c_conv), ttnn.bfloat16):
            return False
    for tap in conv_taps:
        if not _ok(tap, (1, 1, 1, c_conv), ttnn.bfloat16):
            return False
    return True


def gdp_decode_step(
    qkv_raw,
    gate_row,
    dec_row,
    bet_row,
    conv_ring: list,
    state,
    conv_taps: list,
    neg_exp_a,
    dt_bias,
    o_norm_w,
    *,
    n_heads: int,
    qk_hd: int = 128,
    v_hd: int = 64,
    n_u: int = 3,
    decay_lower_bound: float | None = -20.0,
    eps: float = 1e-5,
    memory_config=None,
    packed_taps=None,
    _step_order: tuple[int, int, int] = (0, 1, 2),
):
    """Run one fused Gated DeltaProduct decode step in a single program launch.

    Updates `conv_ring` (3 tensors) and `state` in place and returns `o_flat`
    of shape [1, 1, 1, n_heads * v_hd] in BF16 TILE layout.
    """
    import ttnn

    assert qk_hd == 128 and v_hd == 64 and n_u == 3, (qk_hd, v_hd, n_u)
    assert len(conv_ring) == 3 and len(conv_taps) == 4
    assert sorted(_step_order) == [0, 1, 2], _step_order

    dev = qkv_raw.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    g_loc = int(n_heads) * int(v_hd)
    o_flat = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, g_loc]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc
    )

    consts = _get_consts(dev, qk_hd)
    ptaps = (
        packed_taps
        if packed_taps is not None
        else _pack_conv_taps(dev, conv_taps, n_heads=n_heads, qk_hd=qk_hd, v_hd=v_hd, n_u=n_u)
    )
    r0, r1, r2 = conv_ring

    has_lb = 1 if decay_lower_bound is not None else 0
    lb_bits = _bits(decay_lower_bound) if has_lb else 0
    eps_bits = _bits(eps)
    u0, u1, u2 = (int(x) for x in _step_order)

    rd_tensors = (qkv_raw, r0, r1, r2, ptaps, dec_row, bet_row, neg_exp_a, dt_bias, gate_row, o_norm_w, consts)
    wr_tensors = (state, o_flat)

    key = (
        "bh_gdp_step_v1",
        _dev_key(dev),
        int(n_heads),
        has_lb,
        lb_bits,
        eps_bits,
        (u0, u1, u2),
        tuple(str(t.memory_config()) for t in (*rd_tensors, *wr_tensors)),
    )
    cached = _PROGRAMS.get(key)
    rd_addrs = [t.buffer_address() for t in rd_tensors]
    wr_addrs = [t.buffer_address() for t in wr_tensors]

    if cached is None:
        coords = _grid_coords(dev, int(n_heads))
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

        cb_specs = (
            ("s0", ttnn.float32, FP32_TILE, 8),
            ("win", ttnn.bfloat16, BF_TILE, 4),
            ("tap", ttnn.bfloat16, BF_TILE, 4),
            ("g_in", ttnn.float32, FP32_TILE, 3),
            ("bet_in", ttnn.float32, FP32_TILE, 3),
            ("const", ttnn.float32, FP32_TILE, 1),
            ("qscale", ttnn.float32, FP32_TILE, 1),
            ("gate", ttnn.bfloat16, BF_TILE, 2),
            ("norm_w", ttnn.float32, FP32_TILE, 2),
            ("qk_raw", ttnn.bfloat16, BF_TILE, 4),
            ("v", ttnn.bfloat16, BF_TILE, 6),
            ("q", ttnn.float32, FP32_TILE, 4),
            ("k", ttnn.float32, FP32_TILE, 4),
            ("conv_out", ttnn.bfloat16, BF_TILE, 1),
            ("qk_norm", ttnn.float32, FP32_TILE, 4),
            ("scr", ttnn.uint8, SCR_BYTES, 1),
            ("out", ttnn.bfloat16, BF_TILE, 2),
            ("sout", ttnn.float32, FP32_TILE, 8),
            ("exp_g", ttnn.float32, FP32_TILE, 1),
            ("bt", ttnn.float32, FP32_TILE, 3),
            ("s_a", ttnn.float32, FP32_TILE, 8),
            ("s_b", ttnn.float32, FP32_TILE, 8),
            ("s_mm", ttnn.float32, FP32_TILE, 8),
            ("pred", ttnn.float32, FP32_TILE, 2),
            ("dl", ttnn.float32, FP32_TILE, 2),
            ("kt", ttnn.float32, FP32_TILE, 4),
            ("o", ttnn.float32, FP32_TILE, 2),
            ("gated", ttnn.float32, FP32_TILE, 2),
            ("t4a", ttnn.float32, FP32_TILE, 4),
            ("inv_f32", ttnn.float32, FP32_TILE, 1),
            ("t1a", ttnn.float32, FP32_TILE, 1),
        )
        cbs = [_cb(cr, CB[name], dt, ps, npg) for name, dt, ps, npg in cb_specs]

        ct_r = [int(n_heads), u0, u1, u2]
        for t in rd_tensors:
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = []
        for t in wr_tensors:
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [has_lb, lb_bits, eps_bits, u0, u1, u2]

        rd_rt = ttnn.RuntimeArgs()
        wr_rt = ttnn.RuntimeArgs()
        cp_rt = ttnn.RuntimeArgs()
        for h, c in enumerate(coords):
            rd_rt[c.x][c.y] = [*rd_addrs, h]
            wr_rt[c.x][c.y] = [*wr_addrs, h]
            cp_rt[c.x][c.y] = []

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for name in _UNPACK_TO_DEST_FP32:
            utd[CB[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = utd

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_gdp_step_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=ct_r,
                    runtime_args=rd_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_gdp_step_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=ct_w,
                    runtime_args=wr_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=load_cpp("bh_gdp_step_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cr,
                    compile_time_args=ct_c,
                    runtime_args=cp_rt,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = (prog, coords)
    else:
        prog, coords = cached
        rd_rt = prog.kernels[0].runtime_args
        wr_rt = prog.kernels[1].runtime_args
        for c in coords:
            r = rd_rt[c.x][c.y]
            for j, addr in enumerate(rd_addrs):
                r[j] = addr
            w = wr_rt[c.x][c.y]
            w[0] = wr_addrs[0]
            w[1] = wr_addrs[1]

    ttnn.generic_op([*rd_tensors, *wr_tensors], prog)
    return o_flat
