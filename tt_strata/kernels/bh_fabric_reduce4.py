# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Zero-barrier ping-pong 1D-Ring/Line Fabric exchange fused into 4-chip Blackhole decode kernels."""

from __future__ import annotations

import torch

from ._source import load_cpp, path_in_use
from .bh_fast_aux import _cb

BF_TILE = 2048
MAX_TPC = 4  # up to 8 packed tiles across 2 link workers -> H up to 8192

_GN_STATE: dict[tuple, dict] = {}


def _route_spec(r: int, is_ring: bool):
    if is_ring:
        return (r + 1) % 4, 2, (r + 3) % 4, 1
    # 1D Line (0 - 1 - 2 - 3): no wrap link between 0 and 3.
    fwd_r = 3 - r
    bwd_r = r
    fwd_dst = (r + 1) if fwd_r > 0 else None
    bwd_dst = (r - 1) if bwd_r > 0 else None
    return fwd_dst, fwd_r, bwd_dst, bwd_r


def _get_gn_state(dev, np_tiles: int, coords):
    import ttnn
    from .bh_fast_aux import _norm_tile_peer_xy

    key = (dev.id(), np_tiles)
    st = _GN_STATE.get(key)
    if st is not None and st["dev"] is dev:
        return st

    crs_all = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    link_coords = coords[:2] if np_tiles >= 2 else coords[:1]
    crs_links = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in link_coords])
    peer_xy = _norm_tile_peer_xy(dev, coords)
    if peer_xy is None:
        raise RuntimeError("fabric_reduce4_post_pre_rmsnorm_tiles requires uniform worker coords across mesh")

    tiles_per_core = 2 * 4 * MAX_TPC
    st_spec = ttnn.ShardSpec(crs_links, (32, tiles_per_core * 32), ttnn.ShardOrientation.ROW_MAJOR)
    st_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, st_spec)
    staging = ttnn.from_torch(
        torch.zeros((1, 1, 32, len(link_coords) * tiles_per_core * 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=st_mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )

    ct_spec = ttnn.ShardSpec(crs_all, (1, 16), ttnn.ShardOrientation.ROW_MAJOR)
    ct_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ct_spec)
    ctrl = ttnn.from_torch(
        torch.zeros((len(coords), 16), dtype=torch.int32),
        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ct_mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )

    sem0 = ttnn.create_global_semaphore(dev, crs_links, 0)
    sem1 = ttnn.create_global_semaphore(dev, crs_links, 0)
    max_payload = min(8192, int(ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes()))
    max_payload = max(BF_TILE, (max_payload // BF_TILE) * BF_TILE)
    defines = list(ttnn._ttnn.fabric.get_fabric_kernel_defines(dev, "Linear"))
    from . import ccl as _ccl
    is_ring = bool(_ccl._on_ring(ttnn, dev, staging))

    st = {
        "dev": dev, "coords": coords, "crs_all": crs_all, "peer_xy": peer_xy,
        "staging": staging, "ctrl": ctrl, "sem0": sem0, "sem1": sem1,
        "sem0_addr": int(ttnn.get_global_semaphore_address(sem0)),
        "sem1_addr": int(ttnn.get_global_semaphore_address(sem1)),
        "max_payload": max_payload, "defines": defines, "is_ring": is_ring,
        "src_c": load_cpp("bh_glimmer_norm_compute.cpp", "GLIMMER_NORM_TILES_COMPUTE"),
    }
    _GN_STATE[key] = st
    return st


def fabric_reduce4_post_pre_rmsnorm_tiles(
    y_part, residual, norm_bank, post_slot: int, next_slot: int, width: int, post_eps: float, next_eps: float,
    *, dma: bool = False, ones_slot: int | None = None,
):
    """Single-kernel fused 2-link Fabric exchange + reduce4 + post-RMSNorm + residual + pre-RMSNorm."""
    import ttnn
    from .bh_fast_aux import _bits, _grid_coords

    dev = y_part.device()
    mc = ttnn.L1_MEMORY_CONFIG
    TILE = 32
    FP32_TILE = 4096
    kt = width // TILE
    np_tiles = (kt + TILE - 1) // TILE
    packed_shape = (1, 1, TILE, np_tiles * TILE)
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        raise ValueError(f"fabric_reduce4_post_pre_rmsnorm_tiles supports 1..{2 * MAX_TPC} tiles, got {np_tiles}")

    coords = _grid_coords(dev, np_tiles)
    st = _get_gn_state(dev, np_tiles, coords)
    crs = st["crs_all"]
    peer_xy = st["peer_xy"]

    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape(list(packed_shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_next = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    mail_bytes = ((2 * np_tiles * 64) + 63) & ~63
    cbs = [
        *[_cb(crs, cb, ttnn.bfloat16, BF_TILE, pages) for cb, pages in (
            (0, 2), (1, 2), (2, 1), (3, 1), (4, 1), (5, 1),
            (6, 1), (7, 1), (16, 1), (17, 1), (18, 16),
        )],
        *[_cb(crs, cb, ttnn.float32, FP32_TILE, 1) for cb in (8, 9, 10, 11, 12, 13, 14)],
        _cb(crs, 15, ttnn.uint8, mail_bytes, 1),
    ]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False,
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = modes

    w_defs = ""
    if ones_slot is not None:
        w_defs += "#define STRATA_GLIM_NORM_ONES 1\n"
    if dma:
        w_defs += "#define STRATA_GLIM_NORM_DMA 1\n"
    src_r = load_cpp("bh_fabric_glimmer_norm_data.cpp", "GLIMMER_FABRIC_NORM_READER")
    src_w = w_defs + load_cpp("bh_fabric_glimmer_norm_data.cpp", "GLIMMER_FABRIC_NORM_WRITER")

    ct_r = [
        kt, np_tiles, MAX_TPC, st["max_payload"],
        *ttnn.TensorAccessorArgs(y_part).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(residual).get_compile_time_args(),
    ]
    ct_w = [
        kt, np_tiles,
        *ttnn.TensorAccessorArgs(norm_bank).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(x_new).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(h_next).get_compile_time_args(),
    ]

    ya = y_part.buffer_address()
    ra = residual.buffer_address()
    nb = norm_bank.buffer_address()
    ox = x_new.buffer_address()
    oh = h_next.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    post_base = post_slot * np_tiles
    next_base = next_slot * np_tiles
    scalars = [_bits(post_eps), _bits(next_eps), _bits(1.0 / width)]
    is_ring = st["is_ring"]

    shape = list(dev.shape)
    row_dim = (shape[0] == 4)

    def _coord(r: int):
        return ttnn.MeshCoordinate(r, 0) if row_dim else ttnn.MeshCoordinate(0, r)

    mpd = ttnn.MeshProgramDescriptor()
    for r in range(4):
        src_node = dev.get_fabric_node_id(_coord(r))
        fwd_dst, fwd_range, bwd_dst, bwd_range = _route_spec(r, is_ring)
        fwd_node = dev.get_fabric_node_id(_coord(fwd_dst)) if fwd_dst is not None else None
        bwd_node = dev.get_fabric_node_id(_coord(bwd_dst)) if bwd_dst is not None else None

        base_sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0),
        ]
        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=base_sems, cbs=cbs)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for p, c in enumerate(coords):
            is_link = 1 if ((np_tiles >= 2 and p < 2) or (np_tiles == 1 and p == 0)) else 0
            if is_link:
                step = 2 if np_tiles >= 2 else 1
                t_cnt = (np_tiles - p + step - 1) // step
                fwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, p, pd_sem, c)
                    if fwd_node is not None else []
                )
                bwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, p, pd_sem, c)
                    if bwd_node is not None else []
                )
            else:
                t_cnt = 0
                fwd_args, bwd_args = [], []
            rd_rt[c.x][c.y] = [
                ya, ra, p, r, staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                is_link, t_cnt, fwd_range, bwd_range, *peer_xy, *fwd_args, *bwd_args,
            ]
            w_args = [nb, ox, oh, p, post_base, next_base]
            if ones_slot is not None:
                w_args.append(ones_slot * np_tiles)
            wr_rt[c.x][c.y] = w_args
            cp_rt[c.x][c.y] = scalars

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=src_r,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, defines=st["defines"],
                    runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=src_w,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w,
                    runtime_args=wr_rt, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_c"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=[np_tiles],
                    runtime_args=cp_rt, config=ccfg,
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=cbs,
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    ttnn.generic_op([y_part, residual, norm_bank, st["staging"], st["ctrl"], x_new, h_next], mpd)
    path_in_use("STRATA_FABRIC_FUSED_NORM")
    return x_new, h_next
