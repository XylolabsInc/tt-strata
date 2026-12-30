# SPDX-License-Identifier: Apache-2.0
"""Flash decode schedules. No chip, model or TT-NN runtime."""
import importlib.util
from itertools import product
import sys
from types import SimpleNamespace

import numpy as np

from tt_strata.kernels import bh_gdp_l1, bh_nemo_down, bh_nemo_wide


def bf16(x):
    w = np.asarray(x, np.float32).view(np.uint32)
    return ((w + 0x7fff + ((w >> 16) & 1)) & 0xffff0000).view(np.float32)


def test_conv_tap_order_and_ring(monkeypatch):
    spec = importlib.util.find_spec("tt_strata.runners.bh_nemochonk")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    spec.loader.exec_module(module)

    class Row(np.ndarray):
        def device(self):
            return None
        def is_sharded(self):
            return False

    # Run the Python reference and emulate the CBs at the device launch boundary.
    rng = np.random.default_rng(91)
    def row():
        return bf16(rng.standard_normal((1, 1, 1, 7040), dtype=np.float32)).view(Row)
    obj = module.BlackholeGDP.__new__(module.BlackholeGDP)
    obj.__dict__.update(chips=4, c_conv=7040, conv_k=4, conv_taps=[row() for _ in range(4)])
    tt = SimpleNamespace(bfloat16=np.float32, float32=np.float32, Shape=tuple, L1_MEMORY_CONFIG=None, TILE_LAYOUT=0,
                         multiply=lambda a,b: bf16(a*b), add=lambda a,b: bf16(a+b),
                         copy=lambda a,b: np.copyto(b,a), silu=lambda x: x, deallocate=lambda x: None,
                         allocate_tensor_on_device=lambda shape,*args: np.empty(shape, np.float32))
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    launched = []

    def launch(name, workers, read, write, pages):
        launched.append(name)
        assert workers == 110 and pages[2] == 8
        raw, gate = np.split(read[0], [7040], axis=-1)
        x = np.stack([raw, *read[1:4]]).reshape(4, workers, 2, 32)
        taps = np.stack(read[4:8]).reshape(x.shape)
        write[1][...] = gate
        write[2][...] = read[8][..., :32]
        write[3][...] = read[8][..., 32:]
        prod = bf16(x*taps)
        acc = prod[0]
        for j in (1, 2, 3):
            acc = bf16(acc + prod[j])
        write[0].flat[:] = acc.ravel()
        for j, idx in enumerate((2, 3, 0)):
            read[1+j].flat[:] = x[idx].ravel()

    monkeypatch.setattr(bh_gdp_l1, "_launch", launch)
    rows = [row() for _ in range(6)]
    gate = row()[..., :640]
    db = rng.standard_normal((1,1,1,64), dtype=np.float32)
    def run(enabled):
        obj.conv_ring = [np.zeros_like(rows[0]) for _ in range(3)]
        result = []
        for x in rows:
            if enabled == "1":
                projected = np.concatenate([x, gate], axis=-1).view(Row)
                acc, g, d, b = obj._convolve_projected(projected, db)
                for actual, gold in zip((g,d,b), (gate,db[..., :32],db[..., 32:]), strict=True):
                    np.testing.assert_array_equal(actual.view("u4"), gold.view("u4"))
            else:
                acc = obj._convolve(x)
            result.append(np.stack([acc, *obj.conv_ring]))
        return np.stack(result)
    np.testing.assert_array_equal(run("0").view("u4"), run("1").view("u4"))
    assert launched == ["bh_gdp_conv"]*len(rows)


def test_down_order_with_cancellation():
    pack = dict(sharding="tp4_i", act_mode="clamped_relu2", H=1536, I=1792, E=512,
                chips=4, gt=2, banks=8, dn_cpb=6, routed_codecs={2, 3},
                bank_cols=[(6*b, 6) for b in range(8)])
    assert bh_nemo_down.eligible(pack, 10, False)
    for key, value in (("sharding", "ep"), ("routed_codecs", {0, 2}), ("gt", 4), ("dn_cpb", 3)):
        assert not bh_nemo_down.eligible(dict(pack, **{key:value}), 10, False)
    assert not bh_nemo_down.eligible(pack, 10, True)
    assert not bh_nemo_down.eligible(pack, 8, False)
    rng = np.random.default_rng(33)
    d = rng.standard_normal((10, 48, 32, 32), dtype=np.float32)
    s = bf16(rng.standard_normal(d.shape, dtype=np.float32))
    d[:, 0, 0, 0] = [1e20, 0, 0, 0, 0, -1e20, 1, 0, 0, 0]
    s[:, 0, 0, 0] = 1
    staged = np.full((480,32,32), np.nan, dtype=np.float32)
    for b in range(8):
        for j in range(12):
            local, col, half = bh_nemo_down.assignment(b, j)
            for u in range(5):
                slot = 5*half+u
                dest = col + half*240 + 48*u
                staged[dest] = d[slot, 6*b+local] * s[slot, 6*b+local]
    def ordered(values):
        out = values[0].copy()
        for term in values[1:]:
            out += term
        return out
    gold = ordered(d*s)
    new = ordered(staged.reshape(d.shape))
    np.testing.assert_array_equal(gold.view("u4"), new.view("u4"))
    assert gold[0,0,0] == 1 and (ordered(d[:5]*s[:5]) + ordered(d[5:]*s[5:]))[0,0,0] == 0


def fake_runtime(monkeypatch):
    class Tensor:
        def __init__(self, shape, dtype, layout, dev, mc):
            self.shape, self.dtype, self.layout, self.dev, self.mc = shape, dtype, layout, dev, mc
        def device(self): return self.dev
        def buffer_address(self): return id(self)
        def memory_config(self): return self.mc
        def is_sharded(self): return False
        def buffer_page_size(self): return 64

    class Kernel(SimpleNamespace):
        SourceType = SimpleNamespace(SOURCE_CODE=0)
    calls = []
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    tt = SimpleNamespace(
        Shape=tuple, bfloat16="bf", float32="fp", TILE_LAYOUT="t", ROW_MAJOR_LAYOUT="rm",
        DRAM_MEMORY_CONFIG="dram", L1_MEMORY_CONFIG="l1", allocate_tensor_on_device=Tensor,
        TensorAccessorArgs=lambda x: SimpleNamespace(get_compile_time_args=lambda: [x.mc]),
        CoreRangeSet=list, CoreRange=lambda a,b: a, CoreCoord=lambda x,y: SimpleNamespace(x=x, y=y),
        RuntimeArgs=lambda: [[None]*10 for _ in range(11)], CBDescriptor=SimpleNamespace,
        CBFormatDescriptor=SimpleNamespace, MathFidelity=SimpleNamespace(HiFi4=4),
        ComputeConfigDescriptor=SimpleNamespace, ReaderConfigDescriptor=SimpleNamespace,
        WriterConfigDescriptor=SimpleNamespace, KernelDescriptor=Kernel, ProgramDescriptor=SimpleNamespace,
        generic_op=lambda args,p: calls.append((args,p)), deallocate=lambda x: None)
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    return tt, dev, calls, Tensor


def test_packed_reads_and_rms_faces(monkeypatch):
    # Inspect both descriptor launches, including the two independent destinations.
    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    streams = [Tensor((1,1,1,5632), "bf", "t", dev, "dram") for _ in range(3)]
    branches = [([.5, .25, i], Tensor((1,1,176,32), "bf", "rm", dev, "dram")) for i in (0, 1)]
    for count in (1, 2):
        calls.clear()
        outputs = bh_nemo_wide.read_normed(streams, branches[:count], 1e-5, None)
        (inputs, mix), (_, rms) = calls
        packed = {id(t):np.full((6, 1024), 65535, dtype=np.uint16) for t in inputs[3:]}
        expected = {id(t):np.arange(5632, dtype=np.uint16).reshape(176,32) + i*6000
                    for i, t in enumerate(inputs[3:])}
        writer = mix.kernels[1]
        for c in writer.core_ranges:
            addr, first, n = writer.runtime_args[c.x][c.y]
            for t in range(first, first+n):
                off = (t%32//16)*512 + t%16*16
                for face in (0, 1):
                    start = off + face*256
                    packed[addr][t//32,start:start+16] = expected[addr][t,face*16:face*16+16]
        reader, writer, compute = rms.kernels
        assert compute.compile_time_args == [6,1,0,0,0]
        assert len(reader.core_ranges) == count*22
        for c in reader.core_ranges:
            addr, gamma, first = reader.runtime_args[c.x][c.y]
            dest, start, n = writer.runtime_args[c.x][c.y]
            i = list(packed).index(addr)
            assert gamma == id(branches[i][1]) and dest == id(outputs[i]) and start == first and n == 8
            off = (first%32//16)*512 + first%16*16
            page = packed[addr][first//32]
            own = np.stack([page[off+f:off+f+128].reshape(8,16) for f in (0,256)], axis=1)
            np.testing.assert_array_equal(own.reshape(8,32), expected[addr][first:first+8])
        for addr, pages in packed.items():
            assert (pages[-1,512:] == 65535).all()
            pages[-1,512:] = 0
            rows = pages.reshape(6,2,2,16,16).transpose(0,1,3,2,4).reshape(-1,32)
            np.testing.assert_array_equal(rows[:176], expected[addr])
            assert not rows[176:].any()


def test_router_order_and_weights():
    rng = np.random.default_rng(39)
    logits = rng.standard_normal(512, dtype=np.float32)
    for bias in (rng.standard_normal(512, dtype=np.float32), -logits, -logits-4):
        # The choice key is different from the unadjusted score used as weight.
        choice = logits + bias
        scores = 1 / (1 + np.exp(-logits))
        def ordered(x):
            bits = x.view(np.int32)
            return bits ^ ((bits >> 31) & 0x7fffffff)
        key = ordered(choice)
        ids = []
        for _ in range(10):
            i = int(np.argmax(key))
            ids.append(i)
            key[i] = np.iinfo(np.int32).min

        def pack(values):
            return values.reshape(16,2,16).transpose(1,0,2).reshape(-1)
        packed = ordered(pack(logits) + pack(bias))
        candidates = []
        for e in range(512):
            offset = (e//32)*16 + (e%32//16)*256 + e%16
            v = int(packed[offset])
            if len(candidates) == 10 and v <= candidates[-1][0]:
                continue
            j = len(candidates)
            while j and candidates[j-1][0] < v:
                j -= 1
            candidates.insert(j, (v, e, offset))
            del candidates[10:]
        assert [e for _, e, _ in candidates] == ids
        def normalize(x):
            denom = np.float32(1e-20)
            for w in x:
                denom += w
            return bf16(x * (np.float32(3.16)/denom))
        weights = normalize(pack(scores)[[off for _, _, off in candidates]])
        np.testing.assert_array_equal(weights.view("u4"), normalize(scores[ids]).view("u4"))


def test_down_launches_and_pages(monkeypatch):
    # Private imports keep the fake TT-NN and the format constants out of other tests.
    from tt_strata import kernels
    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    tt.MathFidelity.HiFi3 = 3
    tt.bfloat4_b, tt.bfloat8_b, tt.uint32 = "b4", "b8", "u32"
    fmt = SimpleNamespace(CODEC_BFP4_R=0, CODEC_S15=1, CODEC_S2K=2, CODEC_S3K=3,
                          CODEC_S15_5TRIT=4, TILE=32, bfp4_tiles_bytes=None, get_h128=None,
                          pack_bfp2c_tiles=None, pack_s15_5trit_tiles=None,
                          pack_scales_compact_bank=None, pack_strata_bank_codes=None)
    monkeypatch.setitem(sys.modules, "tt_strata.format.tensix_format", fmt)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    for name in ("mckp_dispatch", "strata_moe"):
        spec = importlib.util.find_spec("tt_strata.kernels."+name)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        monkeypatch.setattr(kernels, name, mod, raising=False)
        spec.loader.exec_module(mod)
    data = Tensor((1,1,1,17920), "bf", "t", dev, "l1")
    ids = Tensor((1,1,1,32), "u16", "rm", dev, "l1")
    pack = dict(sharding="tp4_i", act_mode="clamped_relu2", H=1536, I=1792, E=512,
                chips=4, gt=2, banks=8, dn_cpb=6, routed_codecs={2, 3},
                bank_cols=[(6*b, 6) for b in range(8)], dn=data, dn_meta=ids,
                core_slices=[(b,c,1,6*b+c) for b in range(8) for c in range(6)])
    monkeypatch.setenv("STRATA_DN_EXPERT_SPLIT", "0")
    for flash_decode, pair, unpack, prefetch in product((0, 1), repeat=4):
        monkeypatch.setenv(bh_nemo_down.PREFETCH, str(prefetch))
        monkeypatch.setenv(bh_nemo_down.SWITCH, str(pair))
        monkeypatch.setenv(bh_nemo_down.UNPACK, str(unpack))
        pair, unpack, prefetch = (pair, unpack, prefetch) if flash_decode else (0, 0, 0)
        calls.clear()
        y = kernels.strata_moe.down(data, pack, ids, 10, flash_decode=flash_decode)
        assert len(calls) == 1+pair and calls[-1][0][-1] is y
        _, stage = calls[0]
        rd, wr, cp = stage.kernels
        assert len(rd.core_ranges) == (96 if pair else 48)
        assert cp.compile_time_args == [10,56,4] + [1]*unpack
        assert ("#define STRATA_MCKP_FAST 1" in cp.kernel_source) == bool(unpack)
        assert sum(cb.total_size for cb in stage.cbs) < 640*1024
        pages = {cb.format_descriptors[0].buffer_index: cb.total_size // cb.format_descriptors[0].page_size
                 for cb in stage.cbs}
        depth = 1+prefetch
        assert (pages[1], pages[4], pages[6]) == (56*depth, 6*depth, depth)
        assert rd.compile_time_args[7] == depth
        assert ("#define STRATA_DN_PREFETCH 1" in rd.kernel_source) == bool(prefetch)
        if pair:
            assert "#define STRATA_DN_STAGE 1" in rd.kernel_source
            slots = []
            for c in rd.core_ranges:
                b, col, _, _, _, half = rd.runtime_args[c.x][c.y][4:]
                base = wr.runtime_args[c.x][c.y][-1]
                assert base == b*6 + col + 240*half
                slots.extend(base+48*j for j in range(5))
            assert sorted(slots) == list(range(480))
            rd2, wr2, cp2 = calls[1][1].kernels
            assert "#define STRATA_DN_REDUCE 1" in cp2.kernel_source
            assert cp2.compile_time_args == [10,56,4]
            assert sorted(rd2.runtime_args[c.x][c.y][-1] for c in rd2.core_ranges) == list(range(48))
            assert all(wr2.runtime_args[c.x][c.y][0] == id(y) for c in wr2.core_ranges)


def test_l1_state_ownership_and_precision(monkeypatch):
    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    tt.UnpackToDestMode = SimpleNamespace(Default=0, UnpackToDestFp32=1)
    inputs = [Tensor(shape, "fp", "t", dev, "dram") for shape in
              ((1,40,1,128), (10,3,1,64), (1,1,1,32), (1,1,1,32), (1,10,128,64))]
    out = bh_gdp_l1.recurrence(*inputs, 128**-.5)
    assert out.shape == (1,10,1,64) and out.memory_config() == "l1"
    (tensors, program), = calls
    assert tensors == [*inputs, out]
    rd, wr, cp = program.kernels
    modes = cp.config.unpack_to_dest_mode
    assert {i for i, v in enumerate(modes) if v} == {0, 1, 2, 3, 6, 8, 9, 11, 14}
    assert cp.config.fp32_dest_acc_en and cp.config.dst_full_sync_en
    assert cp.compile_time_args == [np.float32(128**-.5).view("u4")]
    assert sum(cb.total_size for cb in program.cbs) <= 280*1024
    written = []
    for i in range(20):
        x, y = i%10, i//10
        assert rd.runtime_args[x][y] == [*map(id, inputs[:4]), i]
        assert wr.runtime_args[x][y] == [id(inputs[-1]), id(out), i]
        written.extend((i//2)*8 + i%2 + 2*t for t in range(4))
    assert sorted(written) == list(range(80))


def test_flash_projection_workers(monkeypatch):
    from tt_strata.kernels import bh_nemo_dsa, bh_nemo_router_down

    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    tt.Tensor, tt.int32, tt.uint16, tt.uint32, tt.bfloat8_b = Tensor, "i", "u16", "u32", "b8"
    tt.CoreType, tt.SemaphoreDescriptor = SimpleNamespace(WORKER=0), SimpleNamespace
    tt.Arch = SimpleNamespace(BLACKHOLE=1)
    tt.UnpackToDestMode = SimpleNamespace(Default=0, UnpackToDestFp32=1)
    dev.arch, dev.get_num_devices, dev.get_device_ids = lambda: 1, lambda: 4, lambda: range(4)
    dev.dram_grid_size = lambda: SimpleNamespace(x=8, y=1)
    dev.worker_core_from_logical_core = lambda c: tt.CoreCoord(c.x+2, c.y+3)
    Tensor.buffer_page_size = lambda t: {"bf": 2048, "b8": 1088, "fp": 4096}[t.dtype]
    ops = SimpleNamespace(decode_program=lambda x, w, mc: SimpleNamespace(in0_block_w=4) if mc == "l1" else None,
        compute_config=lambda fid, **kw: SimpleNamespace(math_fidelity=fid, math_approx_mode=False,
                                                        fp32_dest_acc_en=True, packer_l1_acc=True))
    monkeypatch.setitem(sys.modules, "tensix_runner", SimpleNamespace(ops=ops))
    x = Tensor((1,1,1,5632), "bf", "t", dev, "l1")
    pos = Tensor((1,), "i", "rm", dev, "dram")
    k, v = (Tensor((1,1,2176,256), "bf", "t", dev, "dram") for _ in range(2))
    w = Tensor((5632,2560), "b8", "t", dev, "dram")
    q = bh_nemo_dsa.project(x, w, pos, k, v, "hifi4")
    (inputs, prog), = calls
    assert inputs == [x, w, pos, k, v, q] and q.shape == (1,1,8,256)
    rd, wr, cp = prog.kernels
    assert cp.compile_time_args == [2,1,1]
    for i in range(80):
        a, b = i%10, i//10
        assert rd.runtime_args[a][b] == [id(w), i]
        target = q if i < 64 else k if i < 72 else v
        assert wr.runtime_args[a][b] == [id(x), id(pos), id(target), i]

    calls.clear()
    router = SimpleNamespace(chips=4, E=512, top_k=10, scale=3.16, bias_space="logit",
        w_gate=Tensor((5632,512), "bf", "t", dev, "dram"), bias=Tensor((1,1,1,512), "fp", "t", dev, "dram"))
    down = Tensor((5632,1536), "b8", "t", dev, "dram")
    ids, weights, z = bh_nemo_router_down.route_down(x, router, down, "hifi3")
    (inputs, prog), = calls
    assert inputs == [x, router.w_gate, down, router.bias, ids, weights, z]
    send, gr, gw, gc, lr, lw, lc, pick, pc, pw = prog.kernels
    assert gc.compile_time_args == [2,1,1] and lc.compile_time_args == [4,1,2]
    assert len(prog.semaphores) == 2 and pw.compile_time_args[:4] == [512,10,1,1]
    assert "STRATA_GRL_LOGIT_BIAS 1" in pc.kernel_source

    def args(kernel, i):
        return kernel.runtime_args[i%8][i//8]

    xy = [((i%8+2) << 16) | (i//8+3) for i in range(52)]
    for i in range(11):
        assert args(send, 40+i) == [id(x), i, *xy[:40]]
    assert args(pick, 51) == [id(router.bias)] and args(pw, 51) == [id(ids), id(weights)]
    for i in range(16):
        assert args(gr, i) == [id(router.w_gate), i] and args(gw, i) == [i, xy[51]]
    columns = []
    for i in range(16,40):
        col, target = args(lw, i)
        assert target == id(z) and args(lr, i) == [id(down), col]
        columns.extend((col, col+8))
    assert sorted(columns) == list(range(48))


def test_parallel_row_workers(monkeypatch):
    from tt_strata.kernels import bh_nemo_rows as rows

    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    tt.Tensor = Tensor
    tt.UnpackToDestMode = SimpleNamespace(Default=0, UnpackToDestFp32=1)
    Tensor.buffer_page_size = lambda x: 4096 if x.dtype == "fp" else 2048
    def row(n, dtype="bf"):
        return Tensor((1, 1, 1, n), dtype, "t", dev, "dram")

    assert rows.prepare(row(7040), *[row(32)]*4, -5.) is None
    result = rows.prepare(row(7040), *(row(32, "fp") for _ in range(4)), -5.)
    assert [x.shape for x in result] == [(1,40,1,128), (10,3,1,64), (1,1,1,32), (1,1,1,32)]
    assert all(x.dtype == "fp" and x.mc == "l1" for x in result)
    (_, prog), = calls
    seen, tiles = set(), []
    for k in prog.kernels[::3]:
        for c in k.core_ranges:
            assert (c.x, c.y) not in seen
            seen.add((c.x, c.y))
            if k.compile_time_args[0] == 2048:
                _, start, n, *_ = k.runtime_args[c.x][c.y]
                tiles.extend(range(start, start+n))
    assert tiles == list(range(220)) and len(seen) == 57
    assert prog.kernels[8].config.unpack_to_dest_mode[0] == 1


def test_flash_joint_row_gather(monkeypatch):
    from tt_strata import kernels
    from tt_strata.kernels import bh_nemo_ccl as ccl

    tt, dev, calls, Tensor = fake_runtime(monkeypatch)
    tt.Tensor = Tensor
    Tensor.buffer_page_size = lambda x: 2048
    def row(n):
        return Tensor((1, 1, 1, n), "bf", "t", dev, "dram")
    freed = []
    tt.deallocate = freed.append
    def gather(x, chips, memory_config):
        assert chips == 4 and memory_config == "l1"
        tt.deallocate(x)
        return Tensor((*x.shape[:3], x.shape[-1]*4), "bf", "t", dev, memory_config)
    monkeypatch.setattr(kernels, "strata_moe", SimpleNamespace(all_gather_mesh=gather), raising=False)
    for name, value in (("STRATA_CCL_MODE","ag_r4"), ("STRATA_CCL_L1","1"), ("STRATA_PACK_DECODE_CCL","1")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(ccl.SWITCH, raising=False)
    assert ccl.enabled(True, 4)
    monkeypatch.setenv(ccl.SWITCH, "0")
    assert not ccl.enabled(True, 4)
    monkeypatch.delenv(ccl.SWITCH)
    assert not ccl.enabled(False, 4) and not ccl.enabled(True, 2)
    for width, joint, pages in ((1536,False,2), (5632,False,6), (5632,True,8)):
        part, up = row(width), row(1408) if joint else None
        out = ccl.reduce(part, 4, "dram", flash=True, up=up)
        (src, pack), (dst, finish) = calls[-2:]
        assert freed == [*src, dst[0]] and dst[0].shape == (1,1,32,pages*128)
        freed.clear()
        assert (list(out) if joint else [out]) == dst[1:]
        assert all(x.shape == part.shape for x in dst[1:])
        assert finish.kernels[0].compile_time_args[0] == pages
        assert len(finish.kernels[0].core_ranges) == width//128
        if joint:
            assert src[1] is up and len(finish.kernels[3].core_ranges) == 44
        # Scatter and recover every half-row, including both face transitions,
        # tails at 48, 176 and 44, and the rank boundary at tile 44.
        buf = {}
        for j, k in enumerate(pack.kernels):
            for c in k.core_ranges:
                addr, _, t, page = k.runtime_args[c.x][c.y]
                assert addr == id(src[j])
                for u, face in product(range(4), range(2)):
                    off = page*2048+(t & 16)*64+(t & 15)*32+u*32+face*512
                    assert off not in buf
                    buf[off] = (j,t+u,face) if t < k.compile_time_args[0] else None
        assert len(buf) == pages*64
        for j in range(1+joint):
            for t, face in product(range(src[j].shape[-1]//32), range(2)):
                off = (6*j+t//32)*2048+(t & 16)*64+(t & 15)*32+face*512
                assert buf[off] == (j,t,face)
