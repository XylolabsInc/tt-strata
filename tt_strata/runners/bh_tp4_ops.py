# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Megatron TP4 + EP4 tensor-parallel helpers for Tenstorrent Blackhole meshes (1, 2, or 4 chips).

Eliminates redundant all_gather CCLs by keeping column-parallel projections local per chip and using
row-parallel output projections with a single reduce_sum_mesh at block boundaries (and fusing
y_moe_loc + y_shared_loc locally before ONE single reduce_sum_mesh per MoE+Shared FFN block).

Round 2 upgrades (all 0-semaphore, gated cleanly by env vars):
  - STRATA_FAST_LINEAR=1  : Wave-4 subblock-major TRID-ring fast_linear (XROWS=2 decode, K-chunked
                            prefill, fused SwiGLU glu_up, BFP4 HiFi3 / BFP8 / BF16, 64B DRAM pages)
  - STRATA_FAST_RMSNORM=1 : Wave-4 0-semaphore multicore fast_rmsnorm (decode rows==1 + fused residual)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import torch

TILE = 32
from ..kernels import ccl, weight_sums
from ..kernels._source import path_in_use
from . import paths as _paths

DEFAULT_1X4_MGD = _paths.default_1x4_mgd()

_DR_MOD = None
_FL_MOD = None
_FRMS_MOD = None


def _use_fl() -> bool:
    return os.environ.get("STRATA_FAST_LINEAR", "0") == "1"


def _use_frms() -> bool:
    return os.environ.get("STRATA_FAST_RMSNORM", "0") == "1"


def _use_dr() -> bool:
    return (not _use_fl()) and os.environ.get("STRATA_DENSE_READER", "0") == "1"


def _ensure_wave4_path():
    _paths.ensure_kernels_on_path()


def _get_fl():
    global _FL_MOD
    if _FL_MOD is None:
        _ensure_wave4_path()
        from dense_reader import fast_linear as _fl
        _FL_MOD = _fl
    return _FL_MOD


def _get_frms():
    global _FRMS_MOD
    if _FRMS_MOD is None:
        _ensure_wave4_path()
        from dense_reader import fast_rmsnorm as _frms
        _FRMS_MOD = _frms
    return _FRMS_MOD


def _get_dr():
    global _DR_MOD
    if _DR_MOD is None:
        _paths.ensure_kernels_on_path()
        from dense_reader import linear as _dr_linear
        _DR_MOD = _dr_linear
    return _DR_MOD


class _FLWeight:
    """Wave-4 subblock-major TRID-ring fast_linear weight (1 or N-chip MeshDevice, preserves (1, N) topology)."""

    __slots__ = ("packed", "k", "n", "fmt", "sharded_col")

    def __init__(self, packed: dict, k: int, n: int, fmt: str, sharded_col: bool = False):
        self.packed = packed
        self.k = int(k)
        self.n = int(n)
        self.fmt = fmt
        self.sharded_col = bool(sharded_col)


def _fl_layout(dev, n_loc: int, k_loc: int, fmt: str, *, glu: bool = False, force: bool = False, tight: bool = False):
    if ((not force) and (not _use_fl())) or fmt not in ("bfp4", "bfp8", "bf16"):
        return None
    if n_loc <= 0 or k_loc <= 0 or (k_loc % TILE != 0):
        return None
    if not force:
        fl_mode = os.environ.get("STRATA_FL_MODE", "opt")
        if fl_mode == "opt":
            if (not glu) and (n_loc < 32768):
                return None
        elif fl_mode == "lm_head_only":
            if n_loc < 32768:
                return None
        elif fl_mode == "max_n":
            fl_max_n = int(os.environ.get("STRATA_FL_MAX_N", "1536"))
            if (not glu) and fl_max_n > 0 and n_loc > fl_max_n:
                return None
        elif fl_mode == "all" and (not glu) and n_loc < 32768:
            path_in_use("STRATA_FL_MODE")

    nt_out = math.ceil(n_loc / TILE)
    nt_real = 2 * nt_out if glu else nt_out
    max_b = _get_fl().dev_mod.resolve_banks(dev, None, None)
    banks = min(max_b, max(1, nt_real)) if nt_real < max_b else max_b

    nt_per_bank = math.ceil(nt_real / banks)
    if glu:
        sbw = 2 if nt_per_bank <= 4 else 4
    else:
        sbw = 1 if nt_per_bank <= 3 else (2 if nt_per_bank <= 12 else 4)

    if sbw == 4 and nt_per_bank % 4 == 2 and (tight or os.environ.get("STRATA_FL_TIGHT", "0") == "1"):
        # Blocks of two tiles need no padding here; blocks of four do.
        if not tight:
            path_in_use("STRATA_FL_TIGHT")
        sbw = 2
    if tight and not glu and nt_per_bank % 2:
        # A single-tile subblock keeps odd-width banks equally loaded.
        sbw = 1
    bank_nsb = math.ceil(nt_per_bank / sbw)
    return banks, sbw, bank_nsb


def _pack_fl_ranks(
    dev,
    w_ranks: list[torch.Tensor],
    fmt: str,
    chips: int,
    *,
    glu_up_ranks: list[torch.Tensor] | None = None,
    replicated: bool = False,
    sharded_col: bool = False,
    force: bool = False,
    tight: bool = False,
):
    """Pack per-rank [n_loc, k_loc] tensors into Wave-5 fast_linear format preserving (1, chips) mesh topology."""
    n_loc, k_loc = int(w_ranks[0].shape[0]), int(w_ranks[0].shape[1])
    glu = glu_up_ranks is not None
    layout = _fl_layout(dev, n_loc, k_loc, fmt, glu=glu, force=force, tight=tight)
    if layout is None:
        return None
    banks, sbw, bank_nsb = layout

    import ttnn
    from tensix_runner import weights

    fl = _get_fl()
    dev_mod = fl.dev_mod
    dt = weights.dtype(fmt)
    tb = fl.TILE_BYTES[dt]
    kt = k_loc // TILE
    nt_out = math.ceil(n_loc / TILE)
    nt_real = 2 * nt_out if glu else nt_out
    bank_nt = bank_nsb * sbw
    shard_bytes = bank_nsb * kt * sbw * tb
    assert shard_bytes % 64 == 0, shard_bytes

    bank_t0 = [b * bank_nt for b in range(banks)]
    bank_valid = [max(0, min(bank_nt, nt_real - t0)) for t0 in bank_t0]

    @weight_sums.agreed
    def _pack_one(w_sl: torch.Tensor, u_sl: torch.Tensor | None) -> torch.Tensor:
        w_cpu = w_sl.detach().cpu()
        u_cpu = u_sl.detach().cpu() if u_sl is not None else None
        data = torch.zeros((banks, shard_bytes), dtype=torch.uint8)
        src_dt = w_cpu.dtype if w_cpu.dtype in (torch.bfloat16, torch.float32) else torch.float32
        for b in range(banks):
            t0 = bank_t0[b]
            nv = bank_valid[b]
            if nv == 0:
                continue
            sub = torch.zeros((bank_nt * TILE, k_loc), dtype=src_dt)
            if glu:
                ot0, onv = t0 // 2, nv // 2
                r0, r1 = ot0 * TILE, min(n_loc, (ot0 + onv) * TILE)
                g_blk = torch.zeros((onv * TILE, k_loc), dtype=src_dt)
                u_blk = torch.zeros((onv * TILE, k_loc), dtype=src_dt)
                g_blk[: r1 - r0] = w_cpu[r0:r1]
                u_blk[: r1 - r0] = u_cpu[r0:r1]
                inter = torch.stack(
                    [g_blk.reshape(onv, TILE, k_loc), u_blk.reshape(onv, TILE, k_loc)], dim=1
                ).reshape(nv * TILE, k_loc)
                sub[: nv * TILE] = inter
                del g_blk, u_blk, inter
            else:
                r0, r1 = t0 * TILE, min(n_loc, (t0 + nv) * TILE)
                sub[: r1 - r0] = w_cpu[r0:r1]
            tiles = fl._pack_tiles_nk(sub, dt)
            sb_tiles = tiles.reshape(kt, bank_nsb, sbw, tb).permute(1, 0, 2, 3).contiguous()
            data[b] = sb_tiles.reshape(-1)
            del sub, tiles, sb_tiles
        rows_ = shard_bytes // 64
        t_ = data.reshape(banks, rows_, 64).permute(1, 0, 2).contiguous().reshape(rows_, banks * 64)
        del data
        return t_

    rows = shard_bytes // 64
    grid = dev_mod.bank_grid(banks)
    spec = ttnn.ShardSpec(grid, (rows, 64), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)

    if chips <= 1:
        t = _pack_one(w_ranks[0], glu_up_ranks[0] if glu else None)
        w_dev = ttnn.from_torch(t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)
        del t
    elif replicated:
        t = _pack_one(w_ranks[0], glu_up_ranks[0] if glu else None)
        w_dev = ttnn.from_torch(
            t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
        del t
    else:
        parts = [_pack_one(w_ranks[r], glu_up_ranks[r] if glu else None) for r in range(chips)]
        t_all = weight_sums.stacked(parts)
        del parts
        w_dev = ttnn.from_torch(
            t_all, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )
        del t_all

    packed = {
        "w": w_dev,
        "dtype": dt,
        "tb": tb,
        "k": k_loc,
        "n_out": n_loc,
        "nt_out": nt_out,
        "nt_real": nt_real,
        "kt": kt,
        "sbw": sbw,
        "glu": glu,
        "banks": banks,
        "bank_nsb": bank_nsb,
        "bank_nt": bank_nt,
        "bank_t0": bank_t0,
        "bank_valid": bank_valid,
        "bytes": banks * shard_bytes,
        # Keep mesh_split=False so fast_linear._fix_mesh_topology never rewrites MeshShape(1,4) -> MeshShape([4])!
        "mesh_split": False,
        "mesh_chips": chips,
    }
    return _FLWeight(packed, k_loc, n_loc, fmt, sharded_col=sharded_col)


class _DRWeight:
    """DRAM width-sharded dense_reader weight [1, 1, K, N_loc] per chip (1 or N-chip MeshDevice)."""

    __slots__ = ("t", "k", "n", "fmt")

    def __init__(self, t, k: int, n: int, fmt: str):
        self.t = t
        self.k = int(k)
        self.n = int(n)
        self.fmt = fmt


def _make_dr_weight(dev, wt_ranks: list[torch.Tensor], fmt: str, chips: int, *, replicated: bool = False, allow_pad: bool = False):
    """Build DRAM width-sharded _DRWeight if eligible (n_loc >= 512, aligned to banks*32 unless allow_pad, k%32==0), else None."""
    if not _use_dr() or fmt not in ("bfp8", "bfp4", "bf16"):
        return None
    k_loc, n_loc = int(wt_ranks[0].shape[0]), int(wt_ranks[0].shape[1])
    dr = _get_dr()
    banks = dr.dram_banks(dev)
    align = TILE * banks
    if k_loc % TILE != 0 or n_loc < 512:
        return None
    if not allow_pad and (n_loc % align != 0):
        return None
    import ttnn
    from tensix_runner import weights

    n_pad = ((n_loc + align - 1) // align) * align
    if n_pad != n_loc:
        padded_ranks = []
        for r in wt_ranks:
            p = torch.zeros((k_loc, n_pad), dtype=torch.float32)
            p[:, :n_loc] = r.float()
            padded_ranks.append(p)
        wt_use = padded_ranks
    else:
        wt_use = [r.float() for r in wt_ranks]

    mc = dr.sharded_memcfg(dev, k_loc, n_pad)
    dt = weights.dtype(fmt)
    if chips <= 1:
        t = ttnn.from_torch(
            wt_use[0].reshape(1, 1, k_loc, n_pad).contiguous(),
            dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc,
        )
    elif replicated:
        t = ttnn.from_torch(
            wt_use[0].reshape(1, 1, k_loc, n_pad).contiguous(),
            dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    else:
        stacked = torch.stack([r.reshape(1, k_loc, n_pad) for r in wt_use], dim=0).contiguous()
        t = ttnn.from_torch(
            stacked, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )
    return _DRWeight(t, k_loc, n_loc, fmt)


def sharded_col_lm_head(dev, w: torch.Tensor, fmt: str, chips: int):
    """Column-parallel lm_head [vocab, H] -> Wave-4 fast_linear (STRATA_FAST_LINEAR=1), dense_reader, or ops.matrix."""
    from tensix_runner import ops
    if _use_fl() and (chips <= 1 or int(w.shape[0]) % (TILE * chips) == 0):
        loc = int(w.shape[0]) // max(chips, 1)
        w_ranks = [w[r * loc : (r + 1) * loc] for r in range(max(chips, 1))]
        flw = _pack_fl_ranks(dev, w_ranks, fmt, chips, replicated=(chips <= 1), sharded_col=(chips > 1))
        if flw is not None:
            return flw
    if _use_dr() and (chips <= 1 or int(w.shape[0]) % (TILE * chips) == 0):
        loc = int(w.shape[0]) // max(chips, 1)
        wt_ranks = [w[r * loc : (r + 1) * loc].T.contiguous() for r in range(max(chips, 1))]
        drw = _make_dr_weight(dev, wt_ranks, fmt, chips, replicated=(chips <= 1), allow_pad=True)
        if drw is not None:
            return drw
    return ops.matrix(dev, w, fmt, kernel=False)


def lm_head_linear(h, w, chips: int, fidelity: str = "hifi2"):
    """Run lm_head [1,1,1,H] @ w -> full [1,1,1,vocab] logits (gathers across chips if sharded)."""
    import ttnn
    from tensix_runner import ops
    if isinstance(w, (_FLWeight, _DRWeight)):
        h_in = h
        dealloc_h = False
        if math.prod(tuple(h.shape)[:-1]) == 1 and h.memory_config().buffer_type != ttnn.BufferType.L1:
            h_in = ttnn.to_memory_config(h, ttnn.L1_MEMORY_CONFIG)
            dealloc_h = True
        y_loc = local_linear(h_in, w, fidelity)
        if dealloc_h:
            ttnn.deallocate(h_in)
        if chips > 1:
            y_full = ccl.all_gather(y_loc, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(y_loc)
            return y_full
        return y_loc
    return ops.linear(h, w, fidelity)


def open_mesh(chips: int = 4, *, trace_region_size: int = 64 << 20, l1_small_size: int = 24576, fabric: str | None = None):
    """Open 1 chip or a 1 x chips mesh (chips in (1, 2, 4)) with verified 1x4 MGD and fabric config."""
    if chips == 4 and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        if Path(DEFAULT_1X4_MGD).exists():
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = DEFAULT_1X4_MGD
    import ttnn
    from tensix_runner import device as tr_dev

    if chips <= 1:
        return ttnn.open_device(device_id=0, l1_small_size=l1_small_size, trace_region_size=trace_region_size)

    tr_dev._read_first_copy()
    fab_name = fabric or os.environ.get("STRATA_FABRIC", "FABRIC_1D")
    pkt_sz = int(os.environ.get("STRATA_FABRIC_PKT", "0") or "0")
    if pkt_sz > 0:
        rcfg = ttnn.FabricRouterConfig()
        rcfg.max_packet_payload_size_bytes = pkt_sz
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, fab_name), router_config=rcfg)
    else:
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, fab_name))
    return ttnn.open_mesh_device(
        ttnn.MeshShape(1, chips),
        l1_small_size=l1_small_size,
        trace_region_size=trace_region_size,
    )


def close_stage(dev, chips: int, stage):
    close_device(dev, chips, stage.release_trace if stage is not None else None)


def close_device(dev, chips: int, release=None):
    import ttnn

    error = sys.exception()
    clean = True
    try:
        if release is not None:
            release()
    except Exception as exc:
        if error is None:
            raise
        error.add_note(f"Trace cleanup failed: {exc!r}")
        clean = False
    finally:
        error = sys.exception()
        try:
            close = ttnn.close_mesh_device if chips > 1 else ttnn.close_device
            close(dev)
        except Exception as exc:
            if error is None:
                raise
            error.add_note(f"Device close failed: {exc!r}")
            clean = False
    return clean


def rep_kw(dev, chips: int) -> dict:
    import ttnn
    return {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}


def replicated_matrix(dev, w: torch.Tensor, fmt: str, chips: int, *, force_fl: bool = False):
    """Upload [out, in] weight as replicated tensor (Wave-4 fast_linear when STRATA_FAST_LINEAR=1 or force_fl)."""
    import ttnn
    from tensix_runner import weights
    flw = _pack_fl_ranks(dev, [w], fmt, chips, replicated=True, force=force_fl)
    if flw is not None:
        return flw
    wt = w.T.contiguous()
    drw = _make_dr_weight(dev, [wt], fmt, chips, replicated=True)
    if drw is not None:
        return drw
    return ttnn.as_tensor(
        wt,
        dtype=weights.dtype(fmt),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **rep_kw(dev, chips),
    )


def sharded_col_matrix(dev, w: torch.Tensor, fmt: str, chips: int, *, force_fl: bool = False):
    """Column-parallel [out, in] -> [out // chips, in] per chip (stays local!)."""
    import ttnn
    from tensix_runner import weights
    if chips <= 1:
        return replicated_matrix(dev, w, fmt, 1, force_fl=force_fl)
    assert w.shape[0] % (TILE * chips) == 0, f"sharded_col_matrix: out={w.shape[0]} not divisible by {TILE * chips}"
    loc = int(w.shape[0]) // chips
    w_ranks = [w[r * loc : (r + 1) * loc] for r in range(chips)]
    flw = _pack_fl_ranks(dev, w_ranks, fmt, chips, replicated=False, sharded_col=True, force=force_fl)
    if flw is not None:
        return flw
    wt_ranks = [wr.T.contiguous() for wr in w_ranks]
    drw = _make_dr_weight(dev, wt_ranks, fmt, chips, replicated=False)
    if drw is not None:
        return drw
    return ttnn.as_tensor(
        w.T.contiguous(),
        dtype=weights.dtype(fmt),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
    )


def sharded_col_glu_matrix(dev, w_gate: torch.Tensor, w_up: torch.Tensor, fmt: str, chips: int, *, force_fl: bool = False):
    """Column-parallel fused GLU [gate | up] via Wave-4 fast_linear (returns _FLWeight or None if disabled)."""
    if (not force_fl) and (not _use_fl()):
        return None
    if chips > 1:
        assert w_gate.shape[0] % (TILE * chips) == 0
        loc = int(w_gate.shape[0]) // chips
        g_ranks = [w_gate[r * loc : (r + 1) * loc] for r in range(chips)]
        u_ranks = [w_up[r * loc : (r + 1) * loc] for r in range(chips)]
        return _pack_fl_ranks(dev, g_ranks, fmt, chips, glu_up_ranks=u_ranks, replicated=False, sharded_col=True, force=force_fl)
    return _pack_fl_ranks(dev, [w_gate], fmt, 1, glu_up_ranks=[w_up], replicated=True, force=force_fl)


def sharded_col_padded_matrix(dev, w: torch.Tensor, fmt: str, chips: int):
    """Column-parallel [out, in] where out // chips may be < 32 (padded per rank to multiple of 32)."""
    import ttnn
    from tensix_runner import weights
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    assert out_dim % chips == 0, f"out={out_dim} not divisible by chips={chips}"
    loc = out_dim // chips
    pad_loc = ((loc + TILE - 1) // TILE) * TILE
    w_ranks = []
    for r in range(chips):
        if pad_loc == loc:
            w_ranks.append(w[r * loc : (r + 1) * loc])
        else:
            wp = torch.zeros((pad_loc, in_dim), dtype=w.dtype)
            wp[:loc] = w[r * loc : (r + 1) * loc]
            w_ranks.append(wp)
    flw = _pack_fl_ranks(dev, w_ranks, fmt, chips, replicated=(chips <= 1), sharded_col=(chips > 1))
    if flw is not None:
        return flw
    if chips <= 1:
        return replicated_matrix(dev, w_ranks[0], fmt, 1)
    wt = torch.cat([wr.T.contiguous() for wr in w_ranks], dim=-1).contiguous()
    return ttnn.as_tensor(
        wt,
        dtype=weights.dtype(fmt),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
    )


def sharded_col_fused_matrix(dev, w_list: list[torch.Tensor], fmt: str, chips: int, *, force_fl: bool = False):
    """Fuse multiple column-parallel weights [W_0, W_1, ...] so chip r holds [W_0_r | W_1_r | ...]."""
    import ttnn
    from tensix_runner import weights
    in_dim = int(w_list[0].shape[1])
    loc_widths = []
    for w in w_list:
        assert int(w.shape[1]) == in_dim
        assert int(w.shape[0]) % (TILE * chips) == 0, f"fused col width {w.shape[0]} not divisible by {TILE * chips}"
        loc_widths.append(int(w.shape[0]) // chips)
    if chips <= 1:
        wf = torch.cat(w_list, dim=0)
        return replicated_matrix(dev, wf, fmt, 1, force_fl=force_fl), loc_widths
    per_rank_nk = [
        torch.cat([w[r * lw : (r + 1) * lw] for w, lw in zip(w_list, loc_widths)], dim=0).contiguous()
        for r in range(chips)
    ]
    flw = _pack_fl_ranks(dev, per_rank_nk, fmt, chips, replicated=False, sharded_col=True, force=force_fl)
    if flw is not None:
        return flw, loc_widths
    per_rank = [x.T.contiguous() for x in per_rank_nk]
    drw = _make_dr_weight(dev, per_rank, fmt, chips, replicated=False)
    if drw is not None:
        return drw, loc_widths
    wt = torch.cat(per_rank, dim=-1).contiguous()
    t = ttnn.as_tensor(
        wt,
        dtype=weights.dtype(fmt),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
    )
    return t, loc_widths


def sharded_row_matrix(dev, w: torch.Tensor, fmt: str, chips: int, *, force_fl: bool = False, tight: bool = False):
    """Row-parallel [out, in] -> [out, in // chips] per chip (shards K dim across chips!)."""
    import ttnn
    from tensix_runner import weights
    if chips <= 1:
        return replicated_matrix(dev, w, fmt, 1, force_fl=force_fl)
    assert w.shape[1] % (TILE * chips) == 0, f"sharded_row_matrix: in={w.shape[1]} not divisible by {TILE * chips}"
    k_loc = int(w.shape[1]) // chips
    w_ranks = [w[:, r * k_loc : (r + 1) * k_loc].contiguous() for r in range(chips)]
    if force_fl or not (os.environ.get("STRATA_SMALL_K_STOCK", "0") == "1" and k_loc <= 1024 and fmt == "bfp8"):
        flw = _pack_fl_ranks(dev, w_ranks, fmt, chips, replicated=False, sharded_col=False, force=force_fl, tight=tight)
        if flw is not None:
            return flw
    wt_ranks = [wr.T.contiguous() for wr in w_ranks]
    drw = _make_dr_weight(dev, wt_ranks, fmt, chips, replicated=False)
    if drw is not None:
        return drw
    return ttnn.as_tensor(
        w.T.contiguous(),
        dtype=weights.dtype(fmt),
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )


def local_linear(
    x, w, fidelity: str = "hifi4", mc=None, *, residual=None, out32: bool = False, glu_act: int = 0, cpb=None,
):
    """Local per-chip matmul using Wave-4 fast_linear, dense_reader, or stock decode_program."""
    import ttnn
    from tensix_runner import ops
    out = mc or ttnn.DRAM_MEMORY_CONFIG
    if isinstance(w, _FLWeight):
        fl = _get_fl()
        m_rows = math.prod(tuple(x.shape)[:-1])
        use_fid = fidelity
        if w.fmt == "bfp4" and use_fid == "lofi":
            use_fid = "hifi3"
        elif m_rows == 1 and w.fmt == "bfp8" and (not out32) and os.environ.get("STRATA_BFP8_LOFI", "0") == "1":
            use_fid = "lofi"
        extra_kw = {"cpb": cpb} if m_rows == 1 and cpb else {}
        if m_rows == 1 and os.environ.get("STRATA_FL_CPB2", "0") == "1" and w.packed["bank_nsb"] >= 2:
            extra_kw["cpb"] = 2
        elif w.fmt == "bfp4" and w.k >= 4096 and w.n >= 8192:
            extra_kw["cpb"] = 6
        return fl.matmul(
            x,
            w.packed,
            fidelity=use_fid,
            glu_act=glu_act,
            residual=residual,
            memory_config=out,
            out32=out32,
            **extra_kw,
        )
    if isinstance(w, _DRWeight):
        dr = _get_dr()
        m = int(x.shape[-2])
        x_in = x
        dealloc_x = False
        if m <= 32 and x.memory_config().buffer_type != ttnn.BufferType.L1:
            x_in = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            dealloc_x = True
        opts = {}
        if m <= 32 and w.n <= 8192:
            cpb = int(os.environ.get("STRATA_DR_CPB", "4"))
            opts = {"cores_per_bank": cpb, "split": True, "rows": True}
        elif m > 32:
            opts = {"full_sync": True}
        try:
            y = dr.matmul(x_in, w.t, None, fidelity=fidelity, memory_config=out, **opts)
        except Exception:
            y = dr.matmul(x_in, w.t, None, fidelity=fidelity, memory_config=out)
        if dealloc_x:
            ttnn.deallocate(x_in)
        if int(y.shape[-1]) != w.n:
            z = ttnn.slice(y, [0, 0, 0, 0], [1, 1, int(y.shape[-2]), w.n], memory_config=out)
            ttnn.deallocate(y)
            y = z
        if residual is not None:
            y2 = ttnn.add(y, residual); ttnn.deallocate(y); y = y2
        if out32 and y.dtype != ttnn.float32:
            y2 = ttnn.typecast(y, ttnn.float32); ttnn.deallocate(y); y = y2
        return y
    program = ops.decode_program(x, w, out)
    y = ttnn.linear(
        x,
        w,
        dtype=(ttnn.float32 if out32 else None),
        compute_kernel_config=ops.compute_config(fidelity, matmul=True, device=x.device()),
        memory_config=out,
        **({"program_config": program} if program is not None else {}),
    )
    if residual is not None:
        y2 = ttnn.add(y, residual); ttnn.deallocate(y); y = y2
    return y


def local_linear_packed(x, w, fidelity: str = "hifi4", *, cpb=None):
    """Single-row local matmul returning packed [1,1,32,ceil(nt_out/32)*32] BF16 TILE in L1.

    Uses fast_linear.matmul(..., dense_out=True) when w is _FLWeight (0 extra launches);
    otherwise computes in L1 and packs via bh_fast_aux.pack_decode_row.
    """
    import ttnn
    from tensix_runner import ops
    from tt_strata.kernels import bh_fast_aux as fa

    if isinstance(w, _FLWeight) and math.prod(tuple(x.shape)[:-1]) == 1:
        fl = _get_fl()
        use_fid = fidelity
        if w.fmt == "bfp4" and use_fid == "lofi":
            use_fid = "hifi3"
        elif w.fmt == "bfp8" and os.environ.get("STRATA_BFP8_LOFI", "0") == "1":
            use_fid = "lofi"
        extra_kw = {"cpb": cpb} if cpb else {}
        if os.environ.get("STRATA_FL_CPB2", "0") == "1" and w.packed["bank_nsb"] >= 2:
            extra_kw["cpb"] = 2
        elif w.fmt == "bfp4" and w.k >= 4096 and w.n >= 8192:
            extra_kw["cpb"] = 6
        return fl.matmul(
            x,
            w.packed,
            fidelity=use_fid,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            dense_out=True,
            **extra_kw,
        )
    y = local_linear(x, w, fidelity, mc=ttnn.L1_MEMORY_CONFIG)
    y1 = ops.rows(y, 1)
    packed = fa.pack_decode_row(y1)
    if y1 is not y and y1.buffer_address() != y.buffer_address():
        ttnn.deallocate(y1)
    ttnn.deallocate(y)
    return packed


def fast_rms_norm(x, weight, eps: float, *, residual=None, memory_config=None):
    """Single-row decode Wave-4 0-semaphore multicore RMSNorm (falls back cleanly to ops.rms_norm on prefill)."""
    import ttnn
    from tensix_runner import ops
    rows = math.prod(tuple(x.shape)[:-1])
    k_dim = int(x.shape[-1])
    if (
        _use_frms()
        and rows == 1
        and k_dim % TILE == 0
        and x.dtype == ttnn.bfloat16
        and x.layout == ttnn.TILE_LAYOUT
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        frms = _get_frms()
        mc = memory_config or ttnn.L1_MEMORY_CONFIG
        nc = 24 if k_dim >= 3840 else 16
        return frms.rms_norm(x, weight, eps, memory_config=mc, cores=nc, residual=residual)
    y = ops.rms_norm(x, weight, eps)
    if residual is not None:
        y2 = ttnn.add(y, residual); ttnn.deallocate(y); y = y2
    return y


def reduce_sum_mesh(y_part, chips: int, *, memory_config=None, pack_row: bool = False, num_links: int | None = None):
    """Sum-reduce partial [1, 1, R, H] TILE tensor across 1 x chips mesh."""
    from tt_strata.kernels import strata_moe as sm
    if pack_row or num_links is not None:
        return sm.reduce_sum_mesh(y_part, chips, memory_config=memory_config, pack_row=pack_row, num_links=num_links)
    return sm.reduce_sum_mesh(y_part, chips, memory_config=memory_config)


class MegatronSwiGLU:
    """Megatron-style fused [gate|up] column-parallel + down row-parallel SwiGLU (0 or 1 CCL total!)."""

    def __init__(self, dev, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, *, fmt: str = "bfp8", chips: int = 1,
                 swiglu_limit: float | None = None, clamp_after_silu: bool = False, force_fl: bool = False):
        self.dev = dev
        self.chips = int(chips)
        self.fmt = fmt
        self.limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None
        self.clamp_after_silu = clamp_after_silu
        self.w_glu = sharded_col_glu_matrix(dev, w_gate, w_up, fmt, self.chips, force_fl=force_fl) if self.limit is None else None
        if self.w_glu is None:
            self.w_gu, (self.i_loc, _) = sharded_col_fused_matrix(dev, [w_gate, w_up], fmt, self.chips, force_fl=force_fl)
        else:
            self.w_gu = None
            self.i_loc = int(w_gate.shape[0]) // max(self.chips, 1)
        if os.environ.get("STRATA_SHARED_FL_DOWN", "0") == "1":
            k_loc = int(w_down.shape[1]) // max(self.chips, 1)
            ranks_dn = [w_down[:, r * k_loc : (r + 1) * k_loc].contiguous() for r in range(self.chips)]
            fl_dn = _pack_fl_ranks(dev, ranks_dn, fmt, self.chips, replicated=False, sharded_col=False, force=True)
            self.w_down = fl_dn if fl_dn is not None else sharded_row_matrix(dev, w_down, fmt, self.chips, force_fl=force_fl)
        else:
            self.w_down = sharded_row_matrix(dev, w_down, fmt, self.chips, force_fl=force_fl)

    def forward_partial(self, x, rows: int | None = None, *, out_mc=None, residual=None):
        """Return local per-chip partial sum [1, 1, R, H] (+ optional fused residual) WITHOUT reducing across chips."""
        import ttnn
        from tensix_runner import ops
        fid = ops.fidelity_for(self.fmt)
        mc = out_mc or ttnn.DRAM_MEMORY_CONFIG
        if self.w_glu is not None:
            h = local_linear(x, self.w_glu, fid, mc=mc if (rows == 1) else None, glu_act=0)
            if rows is not None:
                h = ops.rows(h, rows)
            y_loc = local_linear(h, self.w_down, fid, mc=mc, residual=residual)
            ttnn.deallocate(h)
            return ops.rows(y_loc, rows) if rows is not None else y_loc
        r = rows if rows is not None else int(x.shape[-2])
        imc = mc if (rows == 1) else ttnn.DRAM_MEMORY_CONFIG
        gu = local_linear(x, self.w_gu, fid, mc=imc)
        if self.limit is not None and r == 1 and os.environ.get("STRATA_CLAMPED_SWIGLU", "1") == "1":
            from tt_strata.kernels import bh_fast_aux as _fa
            h = _fa.clamped_swiglu(gu, self.limit, clamp_after_silu=self.clamp_after_silu, memory_config=imc)
            ttnn.deallocate(gu)
        else:
            g = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, r, self.i_loc], memory_config=imc)
            u = ttnn.slice(gu, [0, 0, 0, self.i_loc], [1, 1, r, 2 * self.i_loc], memory_config=imc)
            ttnn.deallocate(gu)
            if self.limit is not None:
                if not self.clamp_after_silu:
                    g2 = ttnn.clamp(g, max=self.limit, memory_config=imc); ttnn.deallocate(g); g = g2
                u2 = ttnn.clamp(u, min=-self.limit, max=self.limit, memory_config=imc); ttnn.deallocate(u); u = u2
            gs = ttnn.silu(g, memory_config=imc); ttnn.deallocate(g)
            if self.clamp_after_silu and self.limit is not None:
                clipped = ttnn.clamp(gs, max=self.limit, memory_config=imc); ttnn.deallocate(gs); gs = clipped
            h = ttnn.multiply(gs, u, memory_config=imc); ttnn.deallocate(gs); ttnn.deallocate(u)
        if rows is not None:
            h = ops.rows(h, rows)
        y_loc = local_linear(h, self.w_down, fid, mc=mc, residual=residual)
        ttnn.deallocate(h)
        return ops.rows(y_loc, rows) if rows is not None else y_loc

    def __call__(self, x, rows: int | None = None, *, reduce: bool = True):
        y_loc = self.forward_partial(x, rows=rows)
        if not reduce or self.chips <= 1:
            return y_loc
        return reduce_sum_mesh(y_loc, self.chips)


def register_sharded_gdn_conv_taps(dev, taps_dev: list, cw_ranks: list[torch.Tensor], C: int):
    """Populate gdn_conv._PACKED with a ShardTensorToMesh(dim=0) packed tap tensor for head-parallel TP4."""
    import sys
    import ttnn

    _paths.ensure_kernels_on_path("gated_delta")
    import gdn_conv

    CT = C // TILE
    work = gdn_conv.plan(dev, CT)
    key = (id(dev), *(id(t) for t in taps_dev), id(None), C, tuple((i0, n) for _, i0, n in work))
    if key in gdn_conv._PACKED:
        return
    per_rank_pages = []
    first = None
    for cw in cw_ranks:
        w = [cw[:, k].float().contiguous() for k in range(4)]
        pages = []
        f_r = []
        for _, i0, n in work:
            f_r.append(5 * len(pages))
            for j0 in range(0, n, gdn_conv.GROUP):
                blk = torch.zeros(5, TILE, TILE)
                for j in range(min(gdn_conv.GROUP, n - j0)):
                    ct = (i0 + j0 + j) % CT
                    sl = slice(ct * TILE, (ct + 1) * TILE)
                    for k in range(4):
                        blk[k, j] = w[k][sl]
                pages.append(blk)
        if first is None:
            first = f_r
        per_rank_pages.append(torch.cat(pages, dim=0))
    stacked = torch.cat(per_rank_pages, dim=0).contiguous()
    packed = ttnn.from_torch(
        stacked,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )
    gdn_conv._PACKED[key] = (taps_dev, None, packed, first)


def register_sharded_gdn_fold_taps(dev, taps_dev: list, cw_ranks: list[torch.Tensor], H_loc: int, HV_loc: int, K: int = 128, V: int = 128):
    """Populate gdn_verify._FOLD_TAPS with a ShardTensorToMesh(dim=0) packed tap tensor for head-parallel TP4."""
    import sys
    import ttnn

    _paths.ensure_kernels_on_path("gated_delta")
    import gdn_verify

    kt, vt = K // TILE, V // TILE
    plans = [gdn_verify._fold_cores(dev, HV_loc, HV_loc // H_loc)]
    if hasattr(gdn_verify, "_can_split_fold") and gdn_verify._can_split_fold(dev, HV_loc, HV_loc // H_loc, kt, vt):
        plans.append(gdn_verify._fold_cores_split(dev, HV_loc))
    for plan in plans:
        chans = gdn_verify._fold_chans(plan, H_loc, HV_loc, kt, vt, (0, H_loc * kt, 2 * H_loc * kt))
        key = (id(dev), *(id(t) for t in taps_dev), id(None), tuple(map(tuple, chans)))
        if key in gdn_verify._FOLD_TAPS:
            continue
        per_rank_pages = []
        for cw in cw_ranks:
            w = [cw[:, k].float().contiguous() for k in range(4)]
            pages = []
            for ch in chans:
                blk = torch.zeros(5, TILE, TILE)
                for c, ct in enumerate(ch):
                    sl = slice(ct * TILE, (ct + 1) * TILE)
                    for k in range(4):
                        blk[k, c] = w[k][sl]
                pages.append(blk)
            per_rank_pages.append(torch.cat(pages, dim=0))
        stacked = torch.cat(per_rank_pages, dim=0).contiguous()
        packed = ttnn.from_torch(
            stacked,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )
        gdn_verify._FOLD_TAPS[key] = (taps_dev, None, packed)


def replicated_fl_router_matrix(dev, w: torch.Tensor, chips: int, *, fmt: str = "bf16"):
    """Pack router w [E, H] (stock BF16 when STRATA_ROUTER_STOCK=1, else fast_linear) for FP32 decode logits in L1."""
    if os.environ.get("STRATA_ROUTER_STOCK", "0") == "1":
        import ttnn
        from tensix_runner import weights
        wt = w.to(torch.bfloat16).T.contiguous()
        return ttnn.as_tensor(
            wt,
            dtype=weights.dtype(fmt),
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **rep_kw(dev, chips),
        )
    w_bf16 = w.to(torch.bfloat16).contiguous()
    return _pack_fl_ranks(dev, [w_bf16], fmt=fmt, chips=chips, replicated=True, sharded_col=False, force=True)


def sharded_col_ranks(
    dev, w_ranks: list[torch.Tensor], fmt: str, chips: int, *,
    force_stock: bool = False, force_fl: bool = False, tight: bool = False,
):
    """Upload per-rank column-parallel weights [out_loc, in] (one per chip) cleanly."""
    import ttnn
    from tensix_runner import weights as tr_weights
    assert len(w_ranks) == max(chips, 1)
    if (not force_stock) and (force_fl or _use_fl()):
        flw = _pack_fl_ranks(
            dev, w_ranks, fmt, chips, replicated=(chips <= 1), sharded_col=(chips > 1), force=force_fl, tight=tight,
        )
        if flw is not None:
            return flw
    if chips <= 1:
        from tensix_runner import ops
        return ops.matrix(dev, w_ranks[0], fmt, kernel=False)
    w_cat = torch.cat([wr.to(torch.bfloat16).T.contiguous() for wr in w_ranks], dim=-1).contiguous()
    return ttnn.as_tensor(
        w_cat, dtype=tr_weights.dtype(fmt), layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=-1),
    )


def sharded_row_ranks(dev, w_ranks: list[torch.Tensor], fmt: str, chips: int, *, force_stock: bool = False):
    """Upload per-rank row-parallel weights [out, in_loc] (one per chip) cleanly."""
    import ttnn
    from tensix_runner import weights as tr_weights
    assert len(w_ranks) == max(chips, 1)
    if (not force_stock) and _use_fl():
        flw = _pack_fl_ranks(dev, w_ranks, fmt, chips, replicated=(chips <= 1), sharded_col=False)
        if flw is not None:
            return flw
    if chips <= 1:
        from tensix_runner import ops
        return ops.matrix(dev, w_ranks[0], fmt, kernel=False)
    w_cat = torch.cat([wr.to(torch.bfloat16).T.contiguous() for wr in w_ranks], dim=0).contiguous()
    return ttnn.as_tensor(
        w_cat, dtype=tr_weights.dtype(fmt), layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )


def lm_head_fast_top1(h, w, chips: int, fidelity: str = "hifi2"):
    """Run the local TP4 lm_head, a per-chip local_max16, an all_gather of those small records and a one-core
    global pick, so the greedy token is chosen on the device. Returns (token_dev [1, 1, 1, 16] uint32 RM on every
    chip, word 0 = the global token id; v_loc). Read it with read_picked_token()."""
    import ttnn
    from tt_strata.kernels import bh_fast_aux as fa
    if isinstance(w, (_FLWeight, _DRWeight)):
        h_in = h
        dealloc_h = False
        if math.prod(tuple(h.shape)[:-1]) == 1 and h.memory_config().buffer_type != ttnn.BufferType.L1:
            h_in = ttnn.to_memory_config(h, ttnn.L1_MEMORY_CONFIG)
            dealloc_h = True
        y_loc = local_linear(h_in, w, fidelity, mc=ttnn.DRAM_MEMORY_CONFIG)
        if dealloc_h:
            ttnn.deallocate(h_in)
        v_loc = int(w.n)
        m16 = fa.local_max16(y_loc, v_loc, cores=32)
        ttnn.deallocate(y_loc)
        nc = int(m16.shape[-2])
        if chips > 1:
            from tt_strata.kernels import strata_moe as sm
            m16 = sm.all_gather_mesh(m16, chips, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = fa.global_pick16(m16, v_loc, nc, max(int(chips), 1))
        ttnn.deallocate(m16)
        return out, v_loc
    return None, 0


def read_picked_token(token_dev, chips: int) -> int:
    """Read the token id that lm_head_fast_top1 picked on the device (4 bytes from the first chip)."""
    import ttnn
    t = ttnn.get_device_tensors(token_dev)[0] if chips > 1 else token_dev
    return int(ttnn.to_torch(t).reshape(-1)[0].item()) & 0xFFFFFFFF

def reduce_add_mesh(y_part, x_res, chips: int, *, memory_config=None):
    from tt_strata.kernels import strata_moe as sm
    return sm.reduce_add_mesh(y_part, x_res, chips, memory_config=memory_config)


def all_gather_mesh(y_part, chips: int, *, memory_config=None):
    from tt_strata.kernels import strata_moe as sm
    return sm.all_gather_mesh(y_part, chips, memory_config=memory_config)


def reduce_add_rmsnorm_mesh(y_part, x_res, w_norm, eps: float, chips: int, *, cores: int | None = None, memory_config=None):
    from tt_strata.kernels import strata_moe as sm
    return sm.reduce_add_rmsnorm_mesh(y_part, x_res, w_norm, eps, chips, cores=cores, memory_config=memory_config)
