# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""One-chip gate/up spread parity and schedule coverage."""

import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

SHAPES = {
    "ling": (4096, 1280, 8, 2, 10, "swiglu", 0.11, (0, 1, 2, 3, 4, 5, 8)),
    "deepseek": (5120, 2304, 6, 3, 10, "swiglu", 0.11, (0, 1, 2, 3, 4, 6)),
    "nemochonk": (1536, 1792, 10, 2, 5, "clamped_relu2", 16.0, (10,)),
    "glm": (4096, 512, 8, 1, 8, "swiglu", 10.0, (8,)),
}


def _assignment(pairs, ids, skipped, workers=110):
    # Construct the bank-major stream independently, then cut worker intervals.
    stream = []
    for bank in range(8):
        for slot, expert in enumerate(ids):
            if expert == 0xFFFF or expert in skipped:
                continue
            q, r = divmod(pairs, 8)
            rank = (bank - expert) % 8
            start = rank * q + min(rank, r)
            stream.extend((bank, slot, start + p) for p in range(q + (rank < r)))
    chunks = [stream[i * len(stream) // workers:(i + 1) * len(stream) // workers]
              for i in range(workers)]
    units = []
    for chunk in chunks:
        worker_units = []
        for bank, slot, pair in chunk:
            if (worker_units and worker_units[-1][0:2] == (bank, slot)
                    and worker_units[-1][2] + worker_units[-1][3] == pair
                    and worker_units[-1][3] < 3):
                b, s, first, count = worker_units[-1]
                worker_units[-1] = (b, s, first, count + 1)
            else:
                worker_units.append((bank, slot, pair, 1))
        units.append(worker_units)
    return stream, chunks, units


def test_host_assignment():
    rng = random.Random(8361)
    table = {"ling": {2: 1, 3: 2, 4: 2, 5: 2, 6: 3},
             "deepseek": {2: 2, 3: 2, 4: 3, 5: 4, 6: 4},
             "nemochonk": {10: 3}, "glm": {8: 2}}
    for name, (_, width, k, _, _, mode, _, _) in SHAPES.items():
        pairs = width // (64 if mode == "clamped_relu2" else 32)
        for n in range(k + 1):
            for _ in range(8):
                slots = rng.sample(range(k), n)
                experts = rng.sample(range(32), k)
                ids = [0xFFFF] * k
                skipped = set()
                for s in range(k):
                    if s in slots:
                        ids[s] = experts[s]
                    elif rng.randrange(2):
                        ids[s] = experts[s]
                        skipped.add(ids[s])
                stream, chunks, units = _assignment(pairs, ids, skipped)
                expected = Counter((s, p) for s in slots for p in range(pairs))
                assert Counter((s, p) for _, s, p in stream) == expected
                assert Counter(item for chunk in chunks for item in chunk) == Counter(stream)
                assert all(len(worker) <= 16 for worker in units)
                assert [item for worker in units for b, s, first, count in worker
                        for item in ((b, s, p) for p in range(first, first + count))] == stream
                maximum = max(map(len, chunks))
                assert maximum == (n * pairs + 109) // 110
                if n in table[name]:
                    assert maximum == table[name][n]
        print(f"[gu spread host] {name}: all counts passed", flush=True)


def _require_ttnn():
    ttnn = pytest.importorskip("ttnn")
    if os.environ.get("STRATA_RUN_DEVICE_TESTS", "1") == "0":
        pytest.skip("STRATA_RUN_DEVICE_TESTS=0")
    return ttnn


@pytest.fixture(scope="module")
def bh_device():
    ttnn = _require_ttnn()
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 << 20)
    try:
        yield dev
    finally:
        from tt_strata.kernels import strata_moe
        for tbl in list(getattr(strata_moe, "_ROW_SPLIT_XY", {}).values()):
            if tbl is not None and tbl.is_allocated():
                ttnn.deallocate(tbl)
        getattr(strata_moe, "_ROW_SPLIT_XY", {}).clear()
        strata_moe._PROGRAMS.clear()
        ttnn.close_device(dev)


def _pack(dev, shape, codec_case):
    import torch
    from tt_strata.format.tensix_format import CODEC_BFP4_R, CODEC_S2K, CODEC_S3K, CODEC_S15, CODEC_S15_5TRIT, GROUP_G
    from tt_strata.kernels import strata_moe
    H, I, _, ps, _, mode, _, _ = shape
    pattern = {"s2": [CODEC_S2K], "s3": [CODEC_S3K],
               "mixed": [CODEC_S2K, CODEC_S3K],
               "bfp": [CODEC_S2K, CODEC_S3K, CODEC_BFP4_R],
               "s15": [CODEC_S15, CODEC_S2K], "trit4": [CODEC_S15_5TRIT, CODEC_S2K, CODEC_BFP4_R],
               "trit": [CODEC_S15_5TRIT, CODEC_S2K, CODEC_S15_5TRIT]}[codec_case]
    codecs = [pattern[e % len(pattern)] for e in range(32)]
    g = torch.Generator().manual_seed(H + I + len(pattern))
    gu, dn = [], []
    nout = I if mode == "clamped_relu2" else 2 * I
    for codec in codecs:
        if codec == CODEC_BFP4_R:
            gu.append({"codec": codec, "w": (torch.randn((nout, H), generator=g) * .25).to(torch.bfloat16)})
        else:
            levels = 4 if codec == CODEC_S2K else 8
            q = torch.randint(0, levels, (nout, H), generator=g, dtype=torch.int8)  # the pack stores 0..levels-1
            if codec in (CODEC_S15, CODEC_S15_5TRIT):
                q = q % 3 - 1
            scales = (torch.rand((nout, H // GROUP_G), generator=g) * .1 + .03).to(torch.bfloat16)
            gu.append({"codec": codec, "q": q, "scales": scales})
        q = torch.randint(0, 4, (H, I), generator=g, dtype=torch.int8)
        scales = (torch.rand((H, I // GROUP_G), generator=g) * .05 + .02).to(torch.bfloat16)
        dn.append({"codec": CODEC_S2K, "q": q, "scales": scales})
    P = strata_moe.pack_layer(dev, gu, dn, torch.ones((32, I), dtype=torch.bfloat16),
                              H=H, I=I, banks=8, gu_ps=ps, act_mode=mode, group_size=GROUP_G)
    P["routed_codecs"] = frozenset(codecs)
    return P


def _free(ttnn, P):
    for key in ("gu", "gu_meta", "dn", "dn_meta", "inv_sxd"):
        t = P.get(key)
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)


def _route(k, n, step):
    present = {(step + j * 3) % k for j in range(k)}
    # Rotating the slot order works even when k and 3 share a factor.
    order = sorted(present) if len(present) == k else list(range(k))
    order = order[step % k:] + order[:step % k]
    active = set(order[:n])
    ids = [((step * 5 + s * 7) % 24) if s in active else
           (24 + s % 8 if (s + step) % 2 else 0xFFFF) for s in range(k)]
    return ids, sorted(active)


def _host_route(ids, step):
    import torch
    ih = torch.full((1, 32), 0xFFFF, dtype=torch.int32)
    wh = torch.zeros((1, 32), dtype=torch.bfloat16)
    ih[0, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    wh[0, :len(ids)] = torch.tensor([.15 + .03 * ((s + step) % 8) for s in range(len(ids))])
    return ih.to(torch.uint16).contiguous(), wh.contiguous()


def _upload(dev, ttnn, x, ids, step):
    ih, wh = _host_route(ids, step)
    return (ttnn.from_torch(x.reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG),
            ttnn.from_torch(ih, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            ttnn.from_torch(wh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG))


def _skip_meta(P, dev, ttnn):
    import torch
    meta = ttnn.to_torch(P["gu_meta"]).contiguous().clone().view(torch.uint32).reshape(32, 8, 16)
    meta[24:, :, 0] = 255
    old = P["gu_meta"]
    P["gu_meta"] = ttnn.from_torch(meta.view(torch.uint8).reshape(32 * 8, 64).contiguous(),
                                   dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(old)


def _run(P, tensors, shape, *, dirty=True):
    import torch
    from tt_strata.kernels import strata_moe
    ttnn = _require_ttnn()
    _, I, k, _, cpb, mode, limit, _ = shape
    address = None
    if dirty:
        # The output lands where the last one was freed: overwrite it, or a tile nobody writes would still look right.
        junk = ttnn.from_torch(torch.full((1, 1, 1, k * I), -7.25, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=tensors[0].device(), memory_config=ttnn.L1_MEMORY_CONFIG)
        address = junk.buffer_address()
        ttnn.deallocate(junk)
    out = strata_moe.gate_up(*tensors[:1], P, *tensors[1:], k, exp_cpb=cpb,
                             ids32=False, swiglu_limit=limit, act_mode=mode)
    assert address is None or out.buffer_address() == address, "the output isn't where the junk was"
    return out


def _bits(ttnn, out, k, I):
    import torch
    return ttnn.to_torch(out).reshape(k, I).to(torch.bfloat16).contiguous().view(torch.uint16)


def _check(ref, got, active):
    import torch
    # Stock allocates output without initializing rows for absent slots.
    for slot in active:
        assert torch.equal(ref[slot], got[slot]), f"slot {slot} differs"


def _cores(prog):
    return sum((r.end.x - r.start.x + 1) * (r.end.y - r.start.y + 1)
               for r in prog.kernels[0].core_ranges.ranges())


def _configure(P, name, fast, mp):
    from tt_strata.kernels import mckp_dispatch
    P.pop("fast_mckp_selector", None)
    mp.setenv("STRATA_FAST_MCKP_DEQUANT", "1" if fast else "0")
    if fast:
        runner = "nemochonk_flash" if name == "nemochonk" else "glm53"
        P["sharding"], P["chips"] = "tp4_i", 4
        selector = mckp_dispatch.ModeSelector(runner, "tp4_i", 4)
        mckp_dispatch.configure(P, runner, selector=selector)
        original = mckp_dispatch.launch
        def pin(packed, shape, reduction_tiles, tensors, build_program, *, batched=False):
            return original(packed, shape, fast, tensors, build_program, batched=batched)
        mp.setattr(mckp_dispatch, "launch", pin)
        return selector
    return None


CASES = [(name, codec, False) for name in SHAPES for codec in ("s2", "s3", "mixed")]
CASES += [("ling", "bfp", False), ("nemochonk", "bfp", False)]
# Fast unpack: the number is the length of the reduction in tiles. From 32 on the paired kernel runs.
CASES += [("nemochonk", "mixed", 16), ("nemochonk", "mixed", 48), ("glm", "mixed", 128)]
# The ternary formats of the packer, whose bytes the reader gathers itself.
CASES += [("ling", "s15", False), ("ling", "trit4", False), ("deepseek", "trit4", False)]


@pytest.mark.parametrize("name,codec,fast", CASES)
def test_device_spread(bh_device, monkeypatch, name, codec, fast):
    import torch
    from tt_strata.kernels import strata_moe, mckp_dispatch
    ttnn = _require_ttnn()
    shape = SHAPES[name]
    H, I, k, _, _, _, _, counts = shape
    P = _pack(bh_device, shape, codec)
    try:
        strata_moe._PROGRAMS.clear()
        _skip_meta(P, bh_device, ttnn)
        with monkeypatch.context() as mp:
            selector = _configure(P, name, fast, mp)
            generator = torch.Generator().manual_seed(H + 42)
            for step, n in enumerate(counts):
                ids, active = _route(k, n, step)
                x = (torch.randn((H,), generator=generator) * .5).to(torch.bfloat16)
                tensors = _upload(bh_device, ttnn, x, ids, step)
                try:
                    # Also exercise the unlimited Ling path with the same pack.
                    run_shape = shape[:6] + ((None if name == "ling" and step == 1 else shape[6]), shape[7])
                    mp.setenv("STRATA_GU_SPREAD", "0")
                    stock = _run(P, tensors, run_shape)
                    ref = _bits(ttnn, stock, k, I)
                    ttnn.deallocate(stock)
                    before = set(strata_moe._PROGRAMS)
                    stock_programs = {key: strata_moe._PROGRAMS[key] for key in before}
                    mp.setenv("STRATA_GU_SPREAD", "1")
                    out = _run(P, tensors, run_shape)
                    if step == 0:
                        added = set(strata_moe._PROGRAMS) - before
                        if name == "glm" and fast:  # nothing to win in a split layout: the stock program stays
                            assert not added
                    if step == 0 and added:
                        new_cores = max(_cores(strata_moe._PROGRAMS[key]) for key in added)
                        old_cores = max(_cores(prog) for prog in stock_programs.values())
                        assert new_cores > old_cores
                        assert new_cores == int(bh_device.compute_with_storage_grid_size().x) * int(bh_device.compute_with_storage_grid_size().y)
                    got = _bits(ttnn, out, k, I)
                    ttnn.deallocate(out)
                    _check(ref, got, active)
                finally:
                    for t in tensors:
                        ttnn.deallocate(t)
            if selector is not None:
                mode = mckp_dispatch.FAST_PAIRED if fast >= 32 else mckp_dispatch.FAST_UNPACK
                assert selector.choices and all(c.mode == mode for c in selector.choices.values())
        print(f"[gu spread] {name} {codec} fast={fast}: passed {counts}", flush=True)
    finally:
        _free(ttnn, P)


def _transposed(ttnn, dev, P):
    """The pack with its gate/up in the five-trit page layout that the release loader uploads."""
    import torch
    from tt_strata.kernels import strata_moe
    from tt_strata.kernels.v2 import trit

    raw = ttnn.to_torch(P["gu"]).contiguous().numpy()
    rows, width = raw.shape[-2], raw.shape[-1] // P["banks"]
    ep = {"H": P["H"], "I": P["I"], "E": P["E"], "banks": P["banks"], "chips": 1, "gu_ps": P["gu_ps"],
          "gu_r": rows, "gu_wrow": width}
    meta = ttnn.to_torch(P["gu_meta"]).contiguous().numpy()
    with ThreadPoolExecutor(max_workers=4) as pool:
        plan = trit._plan("gu", raw.reshape(1, rows, -1), meta.reshape(1, -1, 64), ep, ())
        assert plan.enabled
        image, table = plan.convert(pool, trit._converter())
    spec = ttnn.ShardSpec(strata_moe._bank_grid(P["banks"]), (image.shape[-2], trit.PAGE_BYTES),
                          ttnn.ShardOrientation.ROW_MAJOR)
    memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    upload = lambda data, cfg: ttnn.from_torch(torch.from_numpy(data.copy()), dtype=ttnn.uint8,
                                               layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=cfg)
    gu = upload(image[0], memory)
    trit.check_device_pages(gu, image.shape[-2], P["banks"])
    return dict(P, gu=gu, gu_meta=upload(table[0], ttnn.DRAM_MEMORY_CONFIG),
                trit_parts=("gu",), trit_layout=trit.S15_5TRIT_T_LAYOUT)


@pytest.mark.parametrize("name", ["ling", "deepseek"])
def test_device_spread_trit(bh_device, monkeypatch, name):
    import torch
    from tt_strata.kernels import strata_moe
    from tt_strata.kernels.v2 import trit
    ttnn = _require_ttnn()
    shape = SHAPES[name]
    H, I, k, _, _, _, _, counts = shape
    monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
    P = _pack(bh_device, shape, "trit")
    T = None
    try:
        T = _transposed(ttnn, bh_device, P)
        programs = trit._select(strata_moe, "gate_up", "gu", T, decode=True, act_mode="swiglu").__globals__["_PROGRAMS"]
        programs.clear()  # an earlier shape leaves its programs in the table
        generator = torch.Generator().manual_seed(H + 43)
        for step, n in enumerate(counts):
            ids, _ = _route(k, n, step)
            active = [s for s in range(k) if ids[s] != 0xFFFF]
            x = (torch.randn((H,), generator=generator) * .5).to(torch.bfloat16)
            tensors = _upload(bh_device, ttnn, x, ids, step)
            try:
                got = []
                for spread in "01":
                    monkeypatch.setenv("STRATA_GU_SPREAD", spread)
                    out = _run(T, tensors, shape)
                    got.append(_bits(ttnn, out, k, I))
                    ttnn.deallocate(out)
                if step == 0:
                    grid = bh_device.compute_with_storage_grid_size()
                    cores = sorted(_cores(prog) for prog in programs.values())
                    assert len(cores) == 2 and cores[0] < cores[1] == int(grid.x) * int(grid.y), cores
                _check(*got, active)
            finally:
                for t in tensors:
                    ttnn.deallocate(t)
            print(f"[gu spread trit] {name} step={step} present={len(active)}: passed", flush=True)
    finally:
        if T is not None:
            ttnn.deallocate(T["gu"])
            ttnn.deallocate(T["gu_meta"])
        _free(ttnn, P)


def test_device_trace_replay(bh_device, monkeypatch):
    import torch
    from tt_strata.kernels import strata_moe
    ttnn = _require_ttnn()
    shape = SHAPES["ling"]
    H, I, k = shape[:3]
    P = _pack(bh_device, shape, "mixed")
    tid = None
    trace_out = None
    tensors = None
    try:
        _skip_meta(P, bh_device, ttnn)
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
        generator = torch.Generator().manual_seed(920)
        routes = [_route(k, n, step) for step, n in enumerate((2, 5, 0, 3, 8, 1))]
        xs = [(torch.randn((H,), generator=generator) * .5).to(torch.bfloat16) for _ in routes]
        refs = []
        monkeypatch.setenv("STRATA_GU_SPREAD", "0")
        for step, ((ids, _), x) in enumerate(zip(routes, xs)):
            inputs = _upload(bh_device, ttnn, x, ids, step)
            try:
                out = _run(P, inputs, shape)
                refs.append(_bits(ttnn, out, k, I))
                ttnn.deallocate(out)
            finally:
                for t in inputs:
                    ttnn.deallocate(t)
        monkeypatch.setenv("STRATA_GU_SPREAD", "1")
        tensors = _upload(bh_device, ttnn, xs[0], routes[0][0], 0)
        warm = _run(P, tensors, shape)
        ttnn.deallocate(warm)
        tid = ttnn.begin_trace_capture(bh_device, cq_id=0)
        try:
            trace_out = _run(P, tensors, shape, dirty=False)
        finally:
            ttnn.end_trace_capture(bh_device, tid, cq_id=0)
        for step, ((ids, active), x) in enumerate(zip(routes, xs)):
            ih, wh = _host_route(ids, step)
            hosts = (ttnn.from_torch(x.reshape(1, 1, 1, H).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                     ttnn.from_torch(ih, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT),
                     ttnn.from_torch(wh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT))
            for host, device in zip(hosts, tensors):
                ttnn.copy_host_to_device_tensor(host, device)
            ttnn.execute_trace(bh_device, tid, cq_id=0, blocking=True)
            _check(refs[step], _bits(ttnn, trace_out, k, I), active)
            print(f"[gu spread trace] step={step} present={len(active)}: passed", flush=True)
    finally:
        if tid is not None:
            ttnn.release_trace(bh_device, tid)
        if trace_out is not None and trace_out.is_allocated():
            ttnn.deallocate(trace_out)
        if tensors is not None:
            for t in tensors:
                ttnn.deallocate(t)
        _free(ttnn, P)


@pytest.mark.parametrize("old,new", [
    ("            bank = u_bank[u];\n", ""),  # every unit reads from the worker's home bank
    ("{slots[j], b, p - start, count}", "{slots[j], b, 0u, count}"),  # a unit starts at the first pair of its bank
], ids=("home_bank", "first_pair"))
def test_device_injected_fault_is_caught(bh_device, monkeypatch, old, new):
    import torch
    from tt_strata.kernels import strata_moe
    ttnn = _require_ttnn()
    shape = SHAPES["ling"]
    H, I, k = shape[:3]
    P = _pack(bh_device, shape, "mixed")
    try:
        monkeypatch.setenv("STRATA_FAST_MCKP_DEQUANT", "0")
        ids, active = _route(k, 5, 1)
        x = (torch.randn((H,), generator=torch.Generator().manual_seed(77)) * .5).to(torch.bfloat16)
        tensors = _upload(bh_device, ttnn, x, ids, 1)
        try:
            # Without SKIP pages the experts 24 to 31 are present too.
            active = [s for s in range(k) if ids[s] != 0xFFFF]
            monkeypatch.setenv("STRATA_GU_SPREAD", "0")
            stock = _run(P, tensors, shape)
            ref = _bits(ttnn, stock, k, I)
            ttnn.deallocate(stock)
            original = strata_moe._source
            seen = []

            def faulty(name, role):
                text = original(name, role)
                if name == "strata_moe_gu.cpp":
                    seen.append(text.count(old))
                    text = text.replace(old, new)
                return text

            monkeypatch.setattr(strata_moe, "_source", faulty)
            strata_moe._PROGRAMS.clear()
            monkeypatch.setenv("STRATA_GU_SPREAD", "1")
            out = _run(P, tensors, shape)
            got = _bits(ttnn, out, k, I)
            ttnn.deallocate(out)
            assert seen and all(seen), "the fault wasn't placed"
            with pytest.raises(AssertionError, match="differs"):
                _check(ref, got, active)
        finally:
            strata_moe._PROGRAMS.clear()
            for t in tensors:
                ttnn.deallocate(t)
    finally:
        _free(ttnn, P)
    print("[gu spread fault] caught", flush=True)
