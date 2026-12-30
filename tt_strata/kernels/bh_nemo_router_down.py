# SPDX-License-Identifier: Apache-2.0
"""Flash router, latent down and logit-bias top-10 in one device program."""
from ._source import path_in_use
from .bh_fast_aux import _bits, _cb
from .bh_nemo_proj import _access, _kernel, _schedule, _tiled


def route_down(x, router, down, fid):
    import ttnn

    dev = x.device()
    bf, fp = ttnn.bfloat16, ttnn.float32
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    gate, bias = router.w_gate, router.bias
    if ((router.chips, router.bias_space, router.E, router.top_k) != (4, "logit", 512, 10)
            or not _tiled(x, (1, 1, 1, 5632), bf, 2048)
            or not _tiled(gate, (5632, 512), bf, 2048)
            or not _tiled(down, (5632, 1536), ttnn.bfloat8_b, 1088)
            or not _tiled(bias, (1, 1, 1, 512), fp, 4096)
            or gate.memory_config() != dram or down.memory_config() != dram
            or dev.arch() != ttnn.Arch.BLACKHOLE or len(dev.get_device_ids()) != dev.get_num_devices()):
        return None
    grid, banks = dev.compute_with_storage_grid_size(), dev.dram_grid_size()
    if grid.x < 8 or grid.y < 7 or banks.x * banks.y != 8:
        return None
    gate_plan = _schedule(x, gate, "hifi4", dram)
    down_plan = _schedule(x, down, fid, l1)
    if gate_plan is None or down_plan is None:
        return None

    # Two router and three latent workers per DRAM bank. The last twelve
    # cores distribute the shortcut (11) and select experts (1).
    coords = [ttnn.CoreCoord(i % 8, i // 8) for i in range(52)]
    try:
        physical = [dev.worker_core_from_logical_core(c) for c in coords]
    except RuntimeError as exc:
        if "returned value that differs from reference" not in str(exc):
            raise
        return None
    xy = [(int(c.x) << 16) | int(c.y) for c in physical]

    def group(subset):
        return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in subset])

    def alloc(width, dtype, layout):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, width]), dtype, layout, dev, l1)

    ids = alloc(32, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    weights = alloc(32, bf, ttnn.ROW_MAJOR_LAYOUT)
    z = alloc(1536, bf, ttnn.TILE_LAYOUT)
    # Allocate the shared address first on the whole grid. CB 30 is raw
    # scratch, never advanced. Its first page on the selector holds logits.
    all_cores = group(coords)
    cbs = [_cb(all_cores, 30, bf, 2048, 11)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=all_cores, initial_value=0)
            for i in range(2)]
    send = ttnn.RuntimeArgs()
    for j, c in enumerate(coords[40:51]):
        send[c.x][c.y] = [x.buffer_address(), j, *xy[:40]]
    kernels = [_kernel(group(coords[40:51]), "bh_nemo_shortcut.cpp", send, _access(x),
                       ttnn.ReaderConfigDescriptor())]

    for workers, w, n, plan in ((coords[:16], gate, 1, gate_plan), (coords[16:40], down, 2, down_plan)):
        cores = group(workers)
        cfg, ct, partial_fp = plan
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(workers):
            col = i if n == 1 else 16*(i//8) + i%8
            rd[c.x][c.y] = [w.buffer_address(), col]
            wr[c.x][c.y] = [col, xy[-1] if n == 1 else z.buffer_address()]
        size = w.buffer_page_size()
        # Allow router weight reads to run further ahead while awaiting x.
        cbs.extend([
            _cb(cores, 0, bf, 2048, 32),
            _cb(cores, 1, w.dtype, size, 64),
            _cb(cores, 2, fp if partial_fp else bf, 4096 if partial_fp else 2048, n),
            _cb(cores, 16, fp if n == 1 else bf, 4096 if n == 1 else 2048, n),
        ])
        kernels.extend([
            _kernel(cores, "bh_nemo_proj_reader.cpp", rd, [w.shape[-1]//32, size, n, *_access(w)],
                    ttnn.ReaderConfigDescriptor()),
            _kernel(cores, "bh_nemo_router_down_writer.cpp", wr, [n, *_access(z)], ttnn.WriterConfigDescriptor()),
            _kernel(cores, "bh_nemo_proj_compute.cpp", ttnn.RuntimeArgs(), [*ct, n], cfg),
        ])

    # Reuse the release's full FP32 sigmoid, logit+bias and stable top-k.
    core = coords[-1]
    pick = group([core])
    cbs.extend(_cb(pick, i, fp, 4096, 1) for i in range(4))
    cbs.append(_cb(pick, 4, ttnn.uint32, 4096, 2))
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd[core.x][core.y] = [bias.buffer_address()]
    wr[core.x][core.y] = [ids.buffer_address(), weights.buffer_address()]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                       fp32_dest_acc_en=True, dst_full_sync_en=False)
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32 if i < 2
                               else ttnn.UnpackToDestMode.Default for i in range(64)]
    flags = "#define INP_FLOAT32 1\n#define STRATA_GRL_FULL_BITS 1\n#define STRATA_GRL_LOGIT_BIAS 1\n"
    kernels.extend([
        _kernel(pick, "bh_nemo_pick_reader.cpp", rd, _access(bias), ttnn.ReaderConfigDescriptor()),
        _kernel(pick, "bh_group_router_logits.cpp", ttnn.RuntimeArgs(), [], cfg,
                role="STRATA_GRL_COMPUTE", defines=flags),
        _kernel(pick, "bh_group_router_logits.cpp", wr,
                [512, 10, 1, 1, _bits(router.scale), 0, 0, *_access(ids, weights)],
                ttnn.WriterConfigDescriptor(), role="STRATA_GRL_WRITER"),
    ])
    ttnn.generic_op([x, gate, down, bias, ids, weights, z],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    path_in_use("STRATA_NEMO_ROUTER_DOWN")
    return ids, weights, z
