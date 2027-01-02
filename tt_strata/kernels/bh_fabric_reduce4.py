# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Zero-barrier ping-pong 1D-Ring/Line Fabric All-Reduce & All-Gather for 4-chip Blackhole decode."""

from __future__ import annotations

import torch
from ._source import load_cpp, path_in_use
from .bh_fast_aux import _cb

BF_TILE = 2048
MAX_TPC = 4  # up to 8 packed tiles across 2 link workers -> H up to 8192 (covers Glimmer/Nemo/GLM/DS/I4)
_STATE: dict[int, dict] = {}


def _get_state(dev):
    import ttnn

    key = dev.id()
    st = _STATE.get(key)
    if st is not None and st["dev"] is dev:
        return st

    c0, c1 = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)
    coords = [c0, c1]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c1)])
    crs1 = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])

    phys = [dev.worker_core_from_logical_core(c) for c in coords]
    peer_xy = [(int(p.x), int(p.y)) for p in phys]

    tiles_per_core = 2 * 4 * MAX_TPC
    st_spec = ttnn.ShardSpec(crs, (32, tiles_per_core * 32), ttnn.ShardOrientation.ROW_MAJOR)
    st_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, st_spec)
    staging = ttnn.from_torch(
        torch.zeros((1, 1, 32, len(coords) * tiles_per_core * 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=st_mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )

    ct_spec = ttnn.ShardSpec(crs, (1, 16), ttnn.ShardOrientation.ROW_MAJOR)
    ct_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ct_spec)
    ctrl = ttnn.from_torch(
        torch.zeros((len(coords), 16), dtype=torch.int32),
        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ct_mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )

    sem0 = ttnn.create_global_semaphore(dev, crs, 0)
    sem1 = ttnn.create_global_semaphore(dev, crs, 0)
    max_payload = min(8192, int(ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes()))
    max_payload = max(BF_TILE, (max_payload // BF_TILE) * BF_TILE)
    defines = list(ttnn._ttnn.fabric.get_fabric_kernel_defines(dev, "Linear"))
    from . import ccl as _ccl
    is_ring = bool(_ccl._on_ring(ttnn, dev, staging))

    st = {
        "dev": dev, "coords": coords, "crs": crs, "crs1": crs1, "peer_xy": peer_xy,
        "staging": staging, "ctrl": ctrl, "sem0": sem0, "sem1": sem1,
        "sem0_addr": int(ttnn.get_global_semaphore_address(sem0)),
        "sem1_addr": int(ttnn.get_global_semaphore_address(sem1)),
        "max_payload": max_payload, "defines": defines, "is_ring": is_ring,
        "src_r": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_READER"),
        "src_w": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_WRITER"),
        "src_c": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_COMPUTE"),
        "src_ag": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_ALLGATHER"),
        "src_ar_r": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_AR_ROW_READER"),
        "src_ar_w": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_AR_ROW_WRITER"),
        "src_ar_c": load_cpp("bh_fabric_reduce4.cpp", "STRATA_FAB_AR_ROW_COMPUTE"),
    }
    _STATE[key] = st
    return st


def _route_spec(r: int, is_ring: bool):
    if is_ring:
        return (r + 1) % 4, 2, (r + 3) % 4, 1
    # 1D Line (0 - 1 - 2 - 3): no wrap link between 0 and 3.
    fwd_r = 3 - r
    bwd_r = r
    fwd_dst = (r + 1) if fwd_r > 0 else None
    bwd_dst = (r - 1) if bwd_r > 0 else None
    return fwd_dst, fwd_r, bwd_dst, bwd_r


def can_fabric_allgather(x_part, chips: int) -> bool:
    import ttnn

    if chips != 4 or x_part.is_sharded():
        return False
    if x_part.dtype != ttnn.bfloat16 or x_part.layout != ttnn.TILE_LAYOUT:
        return False
    if tuple(x_part.shape)[:2] != (1, 1):
        return False
    rows = int(x_part.shape[2])
    cols = int(x_part.shape[3])
    if rows not in (1, 32) or cols <= 0 or cols % 32 != 0:
        return False
    np_tiles = cols // 32
    return 1 <= np_tiles <= 2 * MAX_TPC


def fabric_allgather4_packed(x_part, *, memory_config=None):
    """Zero-barrier ping-pong 4-chip 1D-Ring/Line Fabric All-Gather on [1,1,R,np*32] (R in {1,32}, np<=8)."""
    import ttnn

    dev = x_part.device()
    rows = int(x_part.shape[2])
    np_tiles = int(x_part.shape[3]) // 32
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        raise ValueError(f"fabric_allgather4_packed supports 1..{2*MAX_TPC} tiles, got {np_tiles}")

    st = _get_state(dev)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, 4 * np_tiles * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc,
    )

    if np_tiles == 1:
        slices = [(0, 1)]
        coords = [st["coords"][0]]
        crs = st["crs1"]
    else:
        t0_cnt = (np_tiles + 1) // 2
        t1_cnt = np_tiles - t0_cnt
        slices = [(0, t0_cnt), (t0_cnt, t1_cnt)]
        coords = st["coords"]
        crs = st["crs"]

    shape = list(dev.shape)
    row_dim = (shape[0] == 4)

    def _coord(r: int):
        return ttnn.MeshCoordinate(r, 0) if row_dim else ttnn.MeshCoordinate(0, r)

    ct_ag = [
        MAX_TPC, st["max_payload"],
        *ttnn.TensorAccessorArgs(x_part).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(y).get_compile_time_args(),
    ]
    x_addr = x_part.buffer_address()
    y_addr = y.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    is_ring = st["is_ring"]

    mpd = ttnn.MeshProgramDescriptor()
    for r in range(4):
        src_node = dev.get_fabric_node_id(_coord(r))
        fwd_dst, fwd_range, bwd_dst, bwd_range = _route_spec(r, is_ring)
        fwd_node = dev.get_fabric_node_id(_coord(fwd_dst)) if fwd_dst is not None else None
        bwd_node = dev.get_fabric_node_id(_coord(bwd_dst)) if bwd_dst is not None else None

        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        rt = ttnn.RuntimeArgs()
        for w_idx, (c, (t_start, t_cnt)) in enumerate(zip(coords, slices)):
            px, py = st["peer_xy"][w_idx]
            fwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, w_idx, pd_sem, c)
                if fwd_node is not None else []
            )
            bwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, w_idx, pd_sem, c)
                if bwd_node is not None else []
            )
            rt[c.x][c.y] = [
                x_addr, y_addr, np_tiles, staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                r, t_start, t_cnt, px, py, fwd_range, bwd_range,
                *fwd_args, *bwd_args,
            ]

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=st["src_ag"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_ag, defines=st["defines"],
                    runtime_args=rt, config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=[],
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    ttnn.generic_op([x_part, st["staging"], st["ctrl"], y], mpd)
    path_in_use("STRATA_FABRIC_AG")
    return y


def fabric_reduce4_packed(x_packed, *, memory_config=None):
    """Single-kernel zero-barrier 4-chip 1D-Ring/Line Fabric All-Reduce on packed [1,1,32,np*32] L1 tensor."""
    import ttnn

    dev = x_packed.device()
    np_tiles = int(x_packed.shape[-1]) // 32
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        raise ValueError(f"fabric_reduce4_packed supports 1..{2*MAX_TPC} packed tiles, got {np_tiles}")

    st = _get_state(dev)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, np_tiles * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc,
    )

    if np_tiles == 1:
        slices = [(0, 1)]
        coords = [st["coords"][0]]
        crs = st["crs1"]
        max_c = 1
    else:
        t0_cnt = (np_tiles + 1) // 2
        t1_cnt = np_tiles - t0_cnt
        slices = [(0, t0_cnt), (t0_cnt, t1_cnt)]
        coords = st["coords"]
        crs = st["crs"]
        max_c = max(t0_cnt, t1_cnt)

    shape = list(dev.shape)
    row_dim = (shape[0] == 4)

    def _coord(r: int):
        return ttnn.MeshCoordinate(r, 0) if row_dim else ttnn.MeshCoordinate(0, r)

    ct_r = [MAX_TPC, st["max_payload"], *ttnn.TensorAccessorArgs(x_packed).get_compile_time_args()]
    ct_w = [*ttnn.TensorAccessorArgs(y).get_compile_time_args()]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    x_addr = x_packed.buffer_address()
    y_addr = y.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    is_ring = st["is_ring"]

    mpd = ttnn.MeshProgramDescriptor()
    for r in range(4):
        src_node = dev.get_fabric_node_id(_coord(r))
        fwd_dst, fwd_range, bwd_dst, bwd_range = _route_spec(r, is_ring)
        fwd_node = dev.get_fabric_node_id(_coord(fwd_dst)) if fwd_dst is not None else None
        bwd_node = dev.get_fabric_node_id(_coord(bwd_dst)) if bwd_dst is not None else None

        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, 4 * max_c),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, 2 * max_c),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, max_c),
        ]
        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=cbs)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for w_idx, (c, (t_start, t_cnt)) in enumerate(zip(coords, slices)):
            px, py = st["peer_xy"][w_idx]
            fwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, w_idx, pd_sem, c)
                if fwd_node is not None else []
            )
            bwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, w_idx, pd_sem, c)
                if bwd_node is not None else []
            )
            rd_rt[c.x][c.y] = [
                x_addr, staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                r, t_start, t_cnt, px, py, fwd_range, bwd_range,
                *fwd_args, *bwd_args,
            ]
            wr_rt[c.x][c.y] = [y_addr, t_start, t_cnt]
            cp_rt[c.x][c.y] = [t_cnt]

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=st["src_r"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, defines=st["defines"],
                    runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_w"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w,
                    runtime_args=wr_rt, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_c"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=[],
                    runtime_args=cp_rt, config=ccfg,
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=cbs,
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    ttnn.generic_op([x_packed, st["staging"], st["ctrl"], y], mpd)
    path_in_use("STRATA_FABRIC_REDUCE4")
    return y


_GN_STATE: dict[tuple, dict] = {}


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
    """Single-kernel Fused 2-Link Fabric Exchange + Reduce4 + Post-RMSNorm + Residual + Pre-RMSNorm."""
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
        raise ValueError(f"fabric_reduce4_post_pre_rmsnorm_tiles supports 1..{2*MAX_TPC} tiles, got {np_tiles}")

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
            (6, 1), (7, 1), (16, 1), (17, 1), (18, 32),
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


_MHC_STATE: dict[tuple, dict] = {}


def _get_mhc_state(dev, nc: int, coords):
    import ttnn
    from .bh_fast_aux import _norm_tile_peer_xy

    key = (dev.id(), nc)
    st = _MHC_STATE.get(key)
    if st is not None and st["dev"] is dev:
        return st

    crs_all = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    link_coords = coords[:2] if nc >= 2 else coords[:1]
    crs_links = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in link_coords])
    peer_xy = _norm_tile_peer_xy(dev, coords)
    if peer_xy is None:
        raise RuntimeError("fabric_mhc_inject_reduce4 requires uniform worker coords across mesh")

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
        "src_r": load_cpp("bh_fabric_mhc_inject_reader.cpp"),
        "src_w": load_cpp("bh_mhc_mix_writer.cpp"),
        "src_c": load_cpp("bh_mhc_mix_compute.cpp"),
    }
    _MHC_STATE[key] = st
    return st


def fabric_mhc_inject_reduce4(hyper_4xh, y_packed_local, post_col, comb_t, *, cores: int = 32, memory_config=None):
    """Single-kernel Fused 2-Link Fabric Exchange + Reduce4 + mHC Inject -> [1,1,4,H]."""
    import ttnn

    dev = hyper_4xh.device()
    TILE = 32
    h_dim = int(hyper_4xh.shape[-1])
    kt = h_dim // TILE
    np_tiles = (kt + 31) // 32
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        raise ValueError(f"fabric_mhc_inject_reduce4 supports 1..{2*MAX_TPC} packed tiles, got {np_tiles}")
    if tuple(y_packed_local.shape) != (1, 1, TILE, np_tiles * TILE):
        raise ValueError(f"Expected packed local [1,1,32,{np_tiles*TILE}], got {tuple(y_packed_local.shape)}")

    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out_rows = int(hyper_4xh.shape[-2])
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, out_rows, h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    # Cap at 32 cores (4 tiles/core for H=4096) so unicast wake takes <0.15 us with zero multicast complexity.
    nc = max(2 if np_tiles >= 2 else 1, min(int(cores), 32, kt, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    st = _get_mhc_state(dev, nc, coords)
    crs = st["crs_all"]
    peer_xy = st["peer_xy"]

    base, rem = divmod(kt, nc)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]
    t0_cnt = (np_tiles + 1) // 2 if np_tiles >= 2 else 1
    t1_cnt = np_tiles - t0_cnt

    # Compute exact wake lists for link 0 (core 0) and link 1 (core 1).
    wake_l0, wake_l1 = [], []
    for idx, (ts, no) in enumerate(splits):
        fp = ts >> 5
        lp = (ts + no - 1) >> 5
        if fp < t0_cnt and idx != 0:
            wake_l0.append(peer_xy[idx])
        if np_tiles >= 2 and lp >= t0_cnt and idx != 1:
            wake_l1.append(peer_xy[idx])

    cbs = [
        _cb(crs, 0, ttnn.bfloat16, BF_TILE, 2),
        _cb(crs, 1, ttnn.bfloat16, BF_TILE, 10),
        _cb(crs, 16, ttnn.bfloat16, BF_TILE, 2),
    ]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    ct_r = [
        kt, np_tiles, MAX_TPC, st["max_payload"],
        *ttnn.TensorAccessorArgs(comb_t).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(hyper_4xh).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(post_col).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(y_packed_local).get_compile_time_args(),
    ]
    ct_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    ct_c = [4]  # N_BRANCH = 4

    a_addr = comb_t.buffer_address()
    h_addr = hyper_4xh.buffer_address()
    p_addr = post_col.buffer_address()
    b_addr = y_packed_local.buffer_address()
    o_addr = out.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    link_xy0 = peer_xy[0]
    link_xy1 = peer_xy[1] if len(peer_xy) > 1 else peer_xy[0]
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

        base_sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0)]
        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=base_sems, cbs=cbs)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for idx, (c, (ts, no)) in enumerate(zip(coords, splits)):
            if idx == 0:
                is_link, lt_start, lt_cnt, wakes = 1, 0, t0_cnt, wake_l0
            elif idx == 1 and np_tiles >= 2:
                is_link, lt_start, lt_cnt, wakes = 2, t0_cnt, t1_cnt, wake_l1
            else:
                is_link, lt_start, lt_cnt, wakes = 0, 0, 0, []
            if is_link:
                l_idx = is_link - 1
                fwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, l_idx, pd_sem, c)
                    if fwd_node is not None else []
                )
                bwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, l_idx, pd_sem, c)
                    if bwd_node is not None else []
                )
            else:
                fwd_args, bwd_args = [], []
            rd_rt[c.x][c.y] = [
                a_addr, h_addr, p_addr, b_addr, ts, no, r,
                staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                link_xy0, link_xy1, t0_cnt, is_link, lt_start, lt_cnt,
                fwd_range, bwd_range, len(wakes), *wakes, *fwd_args, *bwd_args,
            ]
            wr_rt[c.x][c.y] = [o_addr, ts, no]
            cp_rt[c.x][c.y] = [no]

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=st["src_r"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, defines=st["defines"],
                    runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_w"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w,
                    runtime_args=wr_rt, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_c"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c,
                    runtime_args=cp_rt, config=ccfg,
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=cbs,
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    ttnn.generic_op([comb_t, hyper_4xh, post_col, y_packed_local, st["staging"], st["ctrl"], out], mpd)
    path_in_use("STRATA_FABRIC_MHC_INJECT")
    return out


_RAR_STATE: dict[tuple, dict] = {}


def _get_rar_state(dev, nc: int, coords):
    import ttnn
    from .bh_fast_aux import _norm_tile_peer_xy, _src_dense

    key = (dev.id(), nc)
    st = _RAR_STATE.get(key)
    if st is not None and st["dev"] is dev:
        return st

    crs_all = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    link_coords = coords[:2] if nc >= 2 else coords[:1]
    crs_links = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in link_coords])
    peer_xy = _norm_tile_peer_xy(dev, coords)
    if peer_xy is None:
        raise RuntimeError("fabric_reduce_add_rmsnorm_v2 requires uniform worker coords across mesh")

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
        "src_r": load_cpp("bh_fabric_rar_v2_reader.cpp"),
        "src_w": load_cpp("bh_fabric_rar_v2_writer.cpp"),
        "src_c": _src_dense("bh_rar_v2_compute.cpp"),
    }
    _RAR_STATE[key] = st
    return st


def fabric_reduce_add_rmsnorm_v2(y_packed_local, x_res, w_norm, eps: float, *, cores: int | None = None, memory_config=None):
    """Single-kernel Fused 2-Link Fabric Exchange + Reduce4 + Residual Add + RMSNorm -> (x_new, h_norm) in L1."""
    import ttnn
    from .bh_fast_aux import _bits, _grid_coords

    dev = y_packed_local.device()
    TILE = 32
    FP32_TILE = 4096
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    H = int(x_res.shape[-1])
    kt = H // TILE
    np_cnt = (kt + 31) // 32
    if not (1 <= np_cnt <= 2 * MAX_TPC):
        raise ValueError(f"fabric_reduce_add_rmsnorm_v2 supports 1..{2*MAX_TPC} packed tiles, got {np_cnt}")

    if cores is None:
        nc_target = 10 if kt == 80 else 16
    else:
        nc_target = int(cores)
    slices = []
    if kt == 80 and nc_target in (5, 10, 20):
        step = kt // nc_target
        for i in range(nc_target):
            slices.append((i * step, step))
    elif kt % nc_target == 0 and (kt // nc_target) <= 32 and all(
        ((i * (kt // nc_target)) >> 5) == (((i + 1) * (kt // nc_target) - 1) >> 5) for i in range(nc_target)
    ):
        step = kt // nc_target
        for i in range(nc_target):
            slices.append((i * step, step))
    else:
        for pt in range(np_cnt):
            g0 = pt * 32
            g1 = min(kt, g0 + 32)
            glen = g1 - g0
            step = 8 if glen >= 8 else glen
            pos = g0
            while pos < g1:
                cnt = min(step, g1 - pos)
                slices.append((pos, cnt))
                pos += cnt

    nc = len(slices)
    coords = _grid_coords(dev, nc)
    st = _get_rar_state(dev, nc, coords)
    crs = st["crs_all"]
    peer_xy = st["peer_xy"]

    x_new = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    h_norm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    max_own = max(cnt for _, cnt in slices)
    cbs = [
        _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
        _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_cnt),
        _cb(crs, 2, ttnn.bfloat16, BF_TILE, np_cnt),
        _cb(crs, 3, ttnn.bfloat16, BF_TILE, np_cnt),
        _cb(crs, 4, ttnn.bfloat16, BF_TILE, np_cnt),
        _cb(crs, 5, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 6, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 7, ttnn.float32, FP32_TILE, np_cnt),
        _cb(crs, 8, ttnn.float32, FP32_TILE, 1),
        _cb(crs, 9, ttnn.float32, FP32_TILE, 1),
        _cb(crs, 10, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 16, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 18, ttnn.bfloat16, BF_TILE, 2 * max_own + 1),
    ]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False,
    )
    ct_r = [kt, np_cnt, MAX_TPC, st["max_payload"], *ttnn.TensorAccessorArgs(y_packed_local).get_compile_time_args()]
    ct_w = [kt, np_cnt, *ttnn.TensorAccessorArgs(w_norm).get_compile_time_args()]
    ct_c = [np_cnt]

    ya = y_packed_local.buffer_address()
    xa = x_res.buffer_address()
    wa = w_norm.buffer_address()
    oxa = x_new.buffer_address()
    oha = h_norm.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    link_xy0 = peer_xy[0]
    link_xy1 = peer_xy[1] if len(peer_xy) > 1 else peer_xy[0]
    t0_cnt = (np_cnt + 1) // 2 if np_cnt >= 2 else 1
    t1_cnt = np_cnt - t0_cnt
    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(H))
    is_ring = st["is_ring"]
    wake_l0 = [peer_xy[i] for i in range(nc) if i != 0]
    wake_l1 = [peer_xy[i] for i in range(nc) if i != 1] if np_cnt >= 2 else []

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

        base_sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0)]
        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=base_sems, cbs=cbs)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for idx, (c, (ts, cnt)) in enumerate(zip(coords, slices)):
            if idx == 0:
                is_link, lt_start, lt_cnt, wakes = 1, 0, t0_cnt, wake_l0
            elif idx == 1 and np_cnt >= 2:
                is_link, lt_start, lt_cnt, wakes = 2, t0_cnt, t1_cnt, wake_l1
            else:
                is_link, lt_start, lt_cnt, wakes = 0, 0, 0, []
            if is_link:
                l_idx = is_link - 1
                fwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, l_idx, pd_sem, c)
                    if fwd_node is not None else []
                )
                bwd_args = (
                    ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, l_idx, pd_sem, c)
                    if bwd_node is not None else []
                )
            else:
                fwd_args, bwd_args = [], []
            rd_rt[c.x][c.y] = [
                ya, xa, r, staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                link_xy0, link_xy1, t0_cnt, is_link, lt_start, lt_cnt,
                fwd_range, bwd_range, len(wakes), *wakes, *fwd_args, *bwd_args,
            ]
            wr_rt[c.x][c.y] = [wa, oxa, oha, ts, cnt]
            cp_rt[c.x][c.y] = [ts >> 5, eps_b, inv_k_b]

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=st["src_r"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, defines=st["defines"],
                    runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_w"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w,
                    runtime_args=wr_rt, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_c"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c,
                    runtime_args=cp_rt, config=ccfg,
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=cbs,
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    ttnn.generic_op([y_packed_local, x_res, w_norm, st["staging"], st["ctrl"], x_new, h_norm], mpd)
    path_in_use("STRATA_FABRIC_RAR")
    return x_new, h_norm


def can_fabric_allreduce_row(y_part, chips: int, x_res=None) -> bool:
    import ttnn
    if chips != 4 or y_part.dtype != ttnn.bfloat16 or y_part.layout != ttnn.TILE_LAYOUT:
        return False
    sh = tuple(int(d) for d in y_part.shape)
    if len(sh) != 4 or sh[0] != 1 or sh[1] != 1 or sh[2] != 1 or sh[3] % 32 != 0:
        return False
    kt = sh[3] // 32
    np_tiles = (kt + 31) // 32
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        return False
    if x_res is not None:
        if x_res.dtype != ttnn.bfloat16 or x_res.layout != ttnn.TILE_LAYOUT:
            return False
        rsh = tuple(int(d) for d in x_res.shape)
        if rsh != sh:
            return False
    return True


def fabric_allreduce_row(y_part, *, x_res=None, memory_config=None):
    """Single-kernel fused pack + 2-link Fabric All-Reduce (+ optional residual add) + unpack for [1,1,1,H] BF16 TILE."""
    import ttnn

    dev = y_part.device()
    H = int(y_part.shape[-1])
    kt = H // 32
    np_tiles = (kt + 31) // 32
    if not (1 <= np_tiles <= 2 * MAX_TPC):
        raise ValueError(f"fabric_allreduce_row supports 1..{2*MAX_TPC} packed tiles, got {np_tiles} (H={H})")

    st = _get_state(dev)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    has_res = x_res is not None
    res_t = x_res if has_res else y_part
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc,
    )

    if np_tiles == 1:
        slices = [(0, 1)]
        coords = [st["coords"][0]]
        crs = st["crs1"]
        max_c = 1
    else:
        t0_cnt = (np_tiles + 1) // 2
        t1_cnt = np_tiles - t0_cnt
        slices = [(0, t0_cnt), (t0_cnt, t1_cnt)]
        coords = st["coords"]
        crs = st["crs"]
        max_c = max(t0_cnt, t1_cnt)

    max_own = max(min(kt, (t0 + tc) * 32) - t0 * 32 for t0, tc in slices)
    shape = list(dev.shape)
    row_dim = (shape[0] == 4)

    def _coord(r: int):
        return ttnn.MeshCoordinate(r, 0) if row_dim else ttnn.MeshCoordinate(0, r)

    ct_r = [
        MAX_TPC, st["max_payload"], int(has_res),
        *ttnn.TensorAccessorArgs(y_part).get_compile_time_args(),
        *ttnn.TensorAccessorArgs(res_t).get_compile_time_args(),
    ]
    ct_w = [*ttnn.TensorAccessorArgs(y).get_compile_time_args()]
    ct_c = [int(has_res)]
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    x_addr = y_part.buffer_address()
    res_addr = res_t.buffer_address()
    y_addr = y.buffer_address()
    staging_addr = st["staging"].buffer_address()
    ctrl_addr = st["ctrl"].buffer_address()
    sem0_addr = st["sem0_addr"]
    sem1_addr = st["sem1_addr"]
    is_ring = st["is_ring"]

    mpd = ttnn.MeshProgramDescriptor()
    for r in range(4):
        src_node = dev.get_fabric_node_id(_coord(r))
        fwd_dst, fwd_range, bwd_dst, bwd_range = _route_spec(r, is_ring)
        fwd_node = dev.get_fabric_node_id(_coord(fwd_dst)) if fwd_dst is not None else None
        bwd_node = dev.get_fabric_node_id(_coord(bwd_dst)) if bwd_dst is not None else None

        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, 4 * max_c),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, max_c),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, max_own),
        ]
        if has_res:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, max_c))
        pd_sem = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=cbs)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for w_idx, (c, (t_start, t_cnt)) in enumerate(zip(coords, slices)):
            k0 = t_start * 32
            n_own = min(kt, (t_start + t_cnt) * 32) - k0
            px, py = st["peer_xy"][w_idx]
            fwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, fwd_node, w_idx, pd_sem, c)
                if fwd_node is not None else []
            )
            bwd_args = (
                ttnn._ttnn.fabric.setup_fabric_connection(dev, src_node, bwd_node, w_idx, pd_sem, c)
                if bwd_node is not None else []
            )
            rd_rt[c.x][c.y] = [
                x_addr, res_addr, staging_addr, ctrl_addr, sem0_addr, sem1_addr,
                r, t_start, t_cnt, k0, n_own, px, py, fwd_range, bwd_range,
                *fwd_args, *bwd_args,
            ]
            wr_rt[c.x][c.y] = [y_addr, t_cnt, k0, n_own]
            cp_rt[c.x][c.y] = [t_cnt]

        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=st["src_ar_r"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, defines=st["defines"],
                    runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_ar_w"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w,
                    runtime_args=wr_rt, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=st["src_ar_c"],
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c,
                    runtime_args=cp_rt, config=ccfg,
                ),
            ],
            semaphores=pd_sem.semaphores,
            cbs=cbs,
        )
        mc_coord = _coord(r)
        mpd[ttnn.MeshCoordinateRange(mc_coord, mc_coord)] = pd

    io = [y_part, x_res, st["staging"], st["ctrl"], y] if has_res else [y_part, st["staging"], st["ctrl"], y]
    ttnn.generic_op(io, mpd)
    path_in_use("STRATA_FABRIC_REDUCE4")
    return y
