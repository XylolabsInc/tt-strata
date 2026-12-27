# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run the five-trit equality and timing gate with released expert weights."""

from __future__ import annotations

import argparse
import json
import os
import struct
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from tt_strata.kernels.v2 import trit

import numpy as np
import torch

MODELS = {"ling": (8, 8, 4), "ds": (6, 10, 3)}
SAMPLES = {"ling": (8, 5, 4), "ds": (3,)}



CLOCK_SOURCE = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    volatile tt_reg_ptr uint32_t* lo_reg =
        reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile tt_reg_ptr uint32_t* hi_reg =
        reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    uint32_t hi, lo, hi_after;
    do {
        hi = *hi_reg;
        lo = *lo_reg;
        hi_after = *hi_reg;
    } while (hi != hi_after);

    cb_reserve_back(0, 1);
    auto start = get_write_ptr(0);
    auto ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start);
    ptr[0] = lo;
    ptr[1] = hi;
    for (uint32_t i = 2; i < 16; ++i) ptr[i] = 0;

    const uint32_t sync = ptr[15];
    asm volatile("addi x0, %0, 0" :: "r"(sync) : "memory");
    constexpr auto args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(args, get_common_arg_val<uint32_t>(0), 64);
    noc_async_write_page(get_common_arg_val<uint32_t>(1), out, start);
    noc_async_write_barrier();
}
"""



class DeviceClock:
    """One-chip device clocks around a trace, with six marker-only controls."""

    def __init__(self, dev):
        import ttnn
        self.dev = dev
        core = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        self.input = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        self.output = ttnn.allocate_tensor_on_device(
            ttnn.Shape([14, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
        )
        self.program = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=CLOCK_SOURCE,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=cores,
                compile_time_args=ttnn.TensorAccessorArgs(self.output).get_compile_time_args(),
                common_runtime_args=[self.output.buffer_address(), 0],
                config=ttnn.ReaderConfigDescriptor(),
            )],
            cbs=[ttnn.CBDescriptor(total_size=64, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64),
            ])],
            semaphores=[],
        )
        for slot in range(12):
            self.mark(slot)
        ticks = self.read()
        self.control = median(ticks[i+1] - ticks[i] for i in range(0, 12, 2))

    def mark(self, slot):
        import ttnn
        self.program.kernels[0].common_runtime_args = [self.output.buffer_address(), slot]
        ttnn.generic_op([self.input, self.output], self.program)

    def read(self):
        import ttnn
        return [(hi << 32) | lo for lo, hi, *_ in ttnn.to_torch(self.output).tolist()]

    def close(self):
        import ttnn
        ttnn.deallocate(self.input)
        ttnn.deallocate(self.output)


def upload(dev, data, chips, *, tiled=False, l1=False, dtype=None):
    import ttnn
    kwargs = {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}
    return ttnn.from_torch(data, device=dev, dtype=dtype or ttnn.bfloat16, **kwargs,
                           layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
                           memory_config=ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG)


def shards(t, chips):
    import ttnn
    return [ttnn.to_torch(shard) for shard in (ttnn.get_device_tensors(t) if chips > 1 else (t,))]


def tensor_words(t, chips, *, rows=None, expert_slots=None):
    values = []
    for index, shard in enumerate(shards(t, chips)):
        if rows is not None:
            shard = shard.reshape(-1, shard.shape[-1])[:rows[index]]
        if expert_slots is not None:
            shape, slots = expert_slots
            shard = shard.reshape(shape)[slots[index]]
        values.append(shard.contiguous().view(torch.uint16).numpy().copy())
    return values


def route_plan(arrays, ep, k, rank):
    codec = [arr.reshape(4, ep["E"], 8, 64).view("<u4")[:, :, 0, 0] for arr in arrays[1::2]]
    owner = np.argmax(codec[0] != 255, axis=0)
    pairs = [tuple(int(a[r, e]) for a in codec) for e, r in enumerate(owner)]
    local = [int(e) for e in np.flatnonzero(owner == rank)]
    remote = [int(e) for e in np.flatnonzero(owner != rank)]
    codec = trit.CODEC_S15_5TRIT
    choices = sorted(local, key=lambda e: pairs[e].count(codec), reverse=True)
    mixed = []
    covered_gu, covered_dn = set(), set()
    for _ in range(k):
        e = max((e for e in local if e not in mixed),
                key=lambda e: int(pairs[e][0] not in covered_gu) + int(pairs[e][1] not in covered_dn))
        mixed.append(e)
        covered_gu.add(pairs[e][0])
        covered_dn.add(pairs[e][1])
    return owner, pairs, choices, remote, mixed


LING_STOCK_LAYERS = frozenset((4, 71))
LING_GU_ONLY_LAYERS = frozenset((5, 6, 7, 68, 69, 70))
EXPERT_PROGRAM_PARTS = {
    "STRATA_GU_READER": "gu",
    "STRATA_BMGU_READER": "gu",
    "STRATA_DN_READER": "dn",
    "STRATA_BMDN_READER": "dn",
}


def require_layout(pack, model, layer, mode):
    stock_layer = model == "ling" and layer in LING_STOCK_LAYERS
    expected = ()
    if mode and not stock_layer:
        expected = ("gu",) if model == "ling" and layer in LING_GU_ONLY_LAYERS else ("gu", "dn")
    actual = tuple(pack.get("trit_parts", ()))
    reason = pack.get("trit_fallback")
    if actual != expected or reason != ("no five-trit experts" if mode and stock_layer else None):
        raise RuntimeError(f"{model} layer {layer}: expected {expected}, got {actual}, stock reason {reason!r}")
    if expected and not pack.get("trit_native"):
        raise RuntimeError(f"{model} layer {layer}: qualification requires the checked native converter")
    return {"parts": list(actual), "stock": reason, "native": bool(pack.get("trit_native"))}


def require_device_codecs(pack, image, *, rank=None):
    """Compare codes read back from each device using the original bank table."""
    ranks = range(4) if rank is None else (rank,)
    banks = image.sidecar["banks"]
    experts = image.sidecar["E"]
    for part, table in zip(("gu", "dn"), image.arrays[1::2], strict=True):
        source = table.reshape(4, experts, banks, 64).view("<u4")[..., 0]
        converted = part in pack.get("trit_parts", ())
        for r, shard in zip(ranks, shards(pack[f"{part}_meta"], pack["chips"]), strict=True):
            actual = shard.contiguous().numpy().reshape(experts, banks, 64).view("<u4")[..., 0]
            if converted:
                assert np.any(source[r] == trit.CODEC_S15_5TRIT), (part, r, "no source ternary codes")
                expected = np.where(source[r] == trit.CODEC_S15_5TRIT, trit.CODEC_S15_5TRIT_T, source[r])
            else:
                expected = source[r]
            np.testing.assert_array_equal(actual, expected, err_msg=f"{part} rank {r} expert codecs")


def program_shapes(records):
    return {(row["role"], row["trits"], row["cb_bytes"], tuple(map(tuple, row["compile_args"]))) for row in records}


def require_program_mode(records, *, parts):
    if not records:
        raise RuntimeError("no expert programs were recorded")
    for record in records:
        role = record["role"]
        expected = EXPERT_PROGRAM_PARTS[role] in parts
        if record["trits"] != expected:
            raise RuntimeError(f"{role}: incompatible program layout (expected five-trit={expected})")


def case_plan(k, picks, remote, mixed, stage, abbreviated=False):
    if stage != "prefill":
        for n in ((2, k) if abbreviated else (0, 1, 2, 4, k)):
            ids = picks[:n] + remote[:k-n]
            yield f"d{n}", [ids], 0.11
        yield "d-multi", [picks[:k]], 0.11
        yield "d-mixed", [mixed[::2] + mixed[1::2]], 10.0
        if not abbreviated:
            yield "d-mixed-reverse", [mixed[::-1]], 0.11
    if stage != "decode":
        for T, visits in ((1, 1), (32, 31), (32, 32), (128, 33), (512, 33)):
            assignments = [picks[:2] + remote[:k-2] if row < visits else picks[1:3] + remote[:k-2] for row in range(T)]
            yield f"p{T}-v{visits}", assignments, 0.11
        yield "p8-v7", [picks[:1] + remote[:k-1] if row < 7 else picks[1:2] + remote[:k-1]
                         for row in range(8)], 0.11
        yield "p8-mixed", [mixed[row % k:] + mixed[:row % k] for row in range(8)], 10.0
        yield "p33-v33", [picks[:2] + remote[:k-2]] * 33, 0.11
        yield "p63-v31", [picks[:2] + remote[:k-2] if row < 31 else picks[1:3] + remote[:k-2]
                          for row in range(63)], 0.11
        # Hit the last real row as well as the first 32. Keep this case sparse
        # on the selected rank so a long partial prompt is practical in ttsim.
        yield "p500-v33", [
            picks[:1] + remote[:k-1] if row < 32 or row == 499 else remote[:k] for row in range(500)
        ], 0.11
        yield "p33-empty", [remote[:k]] * 33, 0.11
        if not abbreviated:
            yield "p32-mixed", [mixed[i % k:] + mixed[:i % k] for i in range(32)], 10.0


def host_buckets(routes, weight, owner, ranks):
    by_rank = {rank: defaultdict(list) for rank in ranks}
    for row, ids in enumerate(routes):
        for j, eid in enumerate(ids):
            rank = owner[eid]
            if rank in by_rank:
                by_rank[rank][eid].append((row, int(weight[row, j])))
    return [[(eid, hits[start:start+32]) for eid, hits in sorted(by_rank[rank].items())
             for start in range(0, len(hits), 32)] for rank in ranks]


def assert_buckets(hdr, desc, bw, expected, chips):
    for header, descs, bws, ref in zip(shards(hdr, chips), shards(desc, chips), shards(bw, chips), expected):
        assert int(header.reshape(-1)[0]) == len(ref)
        descs = descs.reshape(-1, 64)
        bws = bws.reshape(-1, 32).view(torch.uint16)
        for b, (eid, hits) in enumerate(ref):
            ids, weights = zip(*hits)
            pad = 32 - len(hits)
            vals = descs[b].tolist()
            assert vals[:2] == [eid, len(hits)]
            assert vals[32:] == list(ids) + [65535] * pad
            assert bws[b].tolist() == list(weights) + [0] * pad


CONFIG_LIMIT = 70_688
WATCHER_MIN_HEADROOM = 2_048
RISCS = ("ncrisc", "brisc", "trisc0", "trisc1", "trisc2")


def _load_bytes(path):
    image = path.read_bytes()
    if image[:7] != b"\x7fELF\x01\x01\x01":
        raise ValueError(f"expected a 32-bit little-endian ELF in {path}")
    offset = struct.unpack_from("<I", image, 28)[0]
    stride, count = struct.unpack_from("<HH", image, 42)
    loads = [
        length for kind, _, _, _, length, _, _, _ in
        (struct.unpack_from("<8I", image, offset + index * stride) for index in range(count))
        if kind == 1
    ]
    if not loads:
        raise ValueError(f"no TT-Metal load segments in {path}")
    return sum(loads)


def _align_config(count):
    return (count + 15) // 16 * 16


def _runtime_words(kernel):
    args = kernel.runtime_args
    maximum = 0
    for span in kernel.core_ranges.ranges():
        for x in range(span.start.x, span.end.x + 1):
            for y in range(span.start.y, span.end.y + 1):
                try:
                    maximum = max(maximum, len(args[x][y]))
                except IndexError:
                    continue
    return maximum + len(kernel.common_runtime_args)


def watcher_config(program, role, cache):
    """Read the linked XIP segments and the local descriptor sizes for this workload."""
    prefix = role.removesuffix("_READER")
    images = defaultdict(list)
    for case in cache.glob("tt-metal-cache*/kernels/Kernel_Source_Code/*"):
        sources = (case / name for name in ("kernel_includes.hpp", "chlkc_math.cpp"))
        tags = tuple(f"#define {prefix}_{suffix} 1" for suffix in ("READER", "WRITER", "COMPUTE"))
        if not any("#define STRATA_TRIT_SFPU 1" in text and any(tag in text for tag in tags)
                   for text in (path.read_text()[:4096] for path in sources if path.is_file())):
            continue
        for risc in RISCS:
            elf = case / risc / f"{risc}.elf.xip.elf"
            if elf.is_file():
                images[risc].append(_load_bytes(elf))
    if set(images) != set(RISCS) or any(len(values) != 1 for values in images.values()):
        raise RuntimeError(f"{role}: expected one Watcher link per RISC in a fresh per-model cache")
    cb_indices = [f.buffer_index for c in program.cbs for f in c.format_descriptors]
    cb_config = 16 * (max(cb_indices) + 1)
    runtime = _align_config(4 * sum(_runtime_words(kernel) for kernel in program.kernels))
    binaries = {risc: size[0] for risc, size in images.items()}
    size = runtime + cb_config + sum(map(_align_config, binaries.values()))
    budget = dict(config_bytes=size, headroom_bytes=CONFIG_LIMIT - size, limit_bytes=CONFIG_LIMIT,
                  xip_bytes=binaries, rta_bytes=runtime, cb_config_bytes=cb_config)
    print(f"{role} Watcher config {size:,}/{CONFIG_LIMIT:,} B, {CONFIG_LIMIT - size:,} B spare", flush=True)
    if CONFIG_LIMIT - size < WATCHER_MIN_HEADROOM:
        raise RuntimeError(f"{role}: Watcher config has less than 2 KiB headroom")
    return budget


@contextmanager
def observe_programs(dev, records, link_only, watcher_size=False, *, output_hook=None):
    import ttnn
    generic = ttnn.generic_op
    seen = set()

    def run(tensors, program, *args, **kwargs):
        role = str(program.kernels[0].kernel_source).splitlines()[0].split()
        tag = role[1] if len(role) == 3 and role[0] == "#define" else ""
        if tag in EXPERT_PROGRAM_PARTS:
            markers = {"#define STRATA_TRIT_SFPU 1" in str(kernel.kernel_source) for kernel in program.kernels}
            assert len(markers) == 1, (tag, "reader, writer and compute must agree on the weight layout")
            (trits,) = markers
            cbs = sum(cb.total_size for cb in program.cbs)
            ctas = [list(k.compile_time_args) for k in program.kernels]
            fast_mode = (ctas[2][-1] if "#define STRATA_MCKP_FAST 1" in str(program.kernels[2].kernel_source) else 0)
            if tag in ("STRATA_BMGU_READER", "STRATA_BMDN_READER"):
                config = program.kernels[2].config
                assert config.fp32_dest_acc_en and config.dst_full_sync_en
                formats = {f.buffer_index: (f.page_size, cb.total_size)
                           for cb in program.cbs for f in cb.format_descriptors}
                assert formats[4] == (4096, 6 * 4096)
                assert formats[13] == (1088, 16 * 1088)
                assert not program.semaphores
            if output_hook is not None:
                output_hook(tag, tensors[-1])
            key = (tag, trits, cbs, tuple(map(tuple, ctas)))
            first = key not in seen
            if first:
                seen.add(key)
                view = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
                row = dict(role=tag, trits=trits, fast_mode=fast_mode, cb_bytes=cbs, compile_args=ctas,
                           l1_total=view.total_bytes_per_bank, l1_live=view.total_bytes_allocated_per_bank,
                           l1_free=view.largest_contiguous_bytes_free_per_bank)
                records.append(row)
                print(json.dumps(row), flush=True)
            if link_only:
                ttnn.experimental.prepare_generic_op(tensors, program)
                if watcher_size and first and trits:
                    records[-1]["watcher_config"] = watcher_config(program, tag, Path(os.environ["TT_METAL_CACHE"]))
                return None
        return generic(tensors, program, *args, **kwargs)

    ttnn.generic_op = run
    try:
        yield
    finally:
        ttnn.generic_op = generic


def native_layer(dev, image):
    from tt_strata.kernels import strata_moe as moe

    options = {key: image.sidecar[key] for key in ("H", "I", "E", "dn_cpb")}
    return moe.pack_layer_from_mixed_store(
        dev, f"{image.prefix}.bin", chips=4, max_banks=8, alloc_inv_sxd=False, **options,
    )


def run_case(dev, P, h128, cfg, args, name, routes, limit, owner, *, link_only=False, clock=None):
    import ttnn

    from tt_strata.kernels import strata_moe as moe
    from tt_strata.kernels import strata_moe_prefill as pre
    k, dec_slots, pp_slots = cfg
    if name == "d-multi":
        dec_slots = 2
    H, intermediate = P["H"], P["I"]
    chips = args.chips
    ranks = list(range(4)) if chips == 4 else [args.rank]
    is_decode = name[0] == "d"
    T = len(routes)
    pad = 1 if is_decode else (T + 31) // 32 * 32
    gen = torch.Generator().manual_seed(1412 + T)
    x = torch.randn(1, 1, pad, H, generator=gen).mul_(0.3).bfloat16()
    ids = torch.full((1, 1, pad, 32), 65535, dtype=torch.int32)
    weights = torch.zeros(1, 1, pad, 32, dtype=torch.bfloat16)
    ids[0, 0, :T, :k] = torch.tensor(routes)
    weights[0, 0, :T, :k] = torch.arange(1, k+1).bfloat16().div_(k*(k+1)/2)
    dx = upload(dev, x, chips, tiled=True, l1=is_decode)
    di = upload(dev, ids, chips, l1=is_decode, dtype=ttnn.uint16)
    dw = upload(dev, weights, chips, l1=is_decode)
    live = [dx, di, dw]
    arrays, times = {}, {}

    def run(label, op, words=None):
        ttnn.synchronize_device(dev)
        t = perf_counter_ns()
        output = op()
        ttnn.synchronize_device(dev)
        eager_us = (perf_counter_ns() - t) / 1000
        live.append(output)
        times[label] = {"eager_us": eager_us}
        if words is not None and not link_only:
            result = words(output)
            arrays.update({f"{label}-{i}": a for i, a in enumerate(result)})
        if args.replays and not link_only and label not in ("scatter", "reduce"):
            for _ in range(args.warmups - 1):
                warm = op()
                ttnn.deallocate(warm)
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            captured = None
            try:
                try:
                    if clock is not None:
                        clock.mark(12)
                    captured = op()
                    if clock is not None:
                        clock.mark(13)
                finally:
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                samples, ticks = [], []
                for _ in range(args.replays):
                    t = perf_counter_ns()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    samples.append((perf_counter_ns() - t) / 1000)
                    if clock is not None:
                        before, after = clock.read()[12:]
                        if after <= before:
                            raise RuntimeError(f"{name} {label}: device clock marks did not advance")
                        ticks.append(after - before)
                times[label].update(replay_us=median(samples), samples_us=samples)
                if ticks:
                    times[label].update(device_ticks=median(ticks) - clock.control,
                                        ticks_raw=ticks, marker_ticks=clock.control)
                if words is not None:
                    for i, (old, after) in enumerate(zip(result, words(captured))):
                        if not np.array_equal(old, after):
                            raise RuntimeError(f"{name} {label} rank {i}: eager and replay differ")
            finally:
                ttnn.release_trace(dev, tid)
                if captured is not None:
                    ttnn.deallocate(captured)
        return output

    if is_decode:
        placements = [np.flatnonzero(owner[routes[0]] == rank).tolist() for rank in ranks]
        x_rot = run("fwht_in", lambda: moe.fwht128(dx, h128, memory_config=ttnn.L1_MEMORY_CONFIG))
        h = run("gu", lambda: moe.gate_up(x_rot, P, di, dw, k, exp_cpb=dec_slots, swiglu_limit=limit,
                                         clamp_after_silu=args.late_clamp),
                lambda t: tensor_words(t, chips, expert_slots=((k, intermediate), placements)))
        h_rot = run("fwht_out", lambda: moe.fwht128(h, h128, memory_config=ttnn.L1_MEMORY_CONFIG))
        y = run("dn", lambda: moe.down(h_rot, P, di, k), lambda t: tensor_words(t, chips))
        for i, owned in enumerate(placements):
            if not owned and not link_only:
                assert not np.any(arrays[f"dn-{i}"]), (name, ranks[i], "nonowner output")
        if chips == 4 and args.reduce:
            run("reduce", lambda: moe.reduce_sum_mesh(y, chips), lambda t: tensor_words(t, chips))
        details = {"local": [len(p) for p in placements]}
        if name == "d-multi":
            details["experts_per_gu_core"] = max((len(p) + dec_slots - 1) // dec_slots for p in placements)
            assert details["experts_per_gu_core"] > 1
    else:
        cap = pre.mckp_bucket_capacity(P["E_loc"], k, pad)
        hdr, desc, bw = pre.bucket_local_experts(di, dw, P, T=T, k=k, max_buckets=cap)
        live.extend((hdr, desc, bw))
        expected = host_buckets(routes, weights.reshape(pad, 32).view(torch.uint16), owner, ranks)
        assert_buckets(hdr, desc, bw, expected, chips)
        rows = [32 * len(entries) for entries in expected]
        x_rot = run("fwht_in", lambda: pre._fwht128_batched_tile(dx, h128, rows_pad=pad, dim=H))
        h = run("gub", lambda: pre._gate_up_mckp_batch(x_rot, P, hdr, desc, max_buckets=cap,
                                                       exp_cpb=pp_slots, swiglu_limit=limit),
                lambda t: tensor_words(t, chips, rows=rows))
        h_rot = run("fwht_out", lambda: pre._fwht128_batched_tile(h, h128, rows_pad=cap * 32, dim=intermediate, tiled_output=True))
        y = run("dnb", lambda: pre._down_mckp_batch(h_rot, P, hdr, desc, max_buckets=cap),
                lambda t: tensor_words(t, chips, rows=rows))
        if not link_only:
            run("scatter", lambda: pre._scatter_add_buckets(y, hdr, desc, bw, T=T, t_pad=pad, H=H, max_buckets=cap),
                lambda t: tensor_words(t, chips, rows=[T] * chips))
        if not link_only:
            for index, entries in enumerate(expected):
                if not entries and np.any(arrays[f"scatter-{index}"]):
                    raise RuntimeError(f"{name}: empty rank {ranks[index]} scattered a nonzero value")
        details = dict(capacity=cap, buckets=[[(eid, len(rows)) for eid, rows in b] for b in expected])
    for t in reversed(live):
        ttnn.deallocate(t)
    return dict(times=times, **details), arrays


def capture(args):
    simulator = Path(os.environ.get("TT_METAL_SIMULATOR", "")).name
    if simulator not in ("libttsim_bh.so", "libttsim_bh_x4.so") and not args.silicon:
        raise RuntimeError("select the pinned Blackhole simulator or explicitly authorize this silicon run")
    import ttnn

    from tt_strata.kernels import strata_moe as moe
    from tt_strata.runners import bh_tp4_ops as tp4
    os.environ["STRATA_TRIT_SFPU"] = str(args.mode)
    if args.watcher_size and (not args.link_only or args.mode != 1 or not os.environ.get("TT_METAL_WATCHER")
                              or os.environ.get("TT_METAL_WATCHER_NOINLINE")
                              or os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO")):
        raise ValueError("Watcher sizing needs link-only mode 1 with Watcher and hardware code generation")
    if args.clock_ticks and (args.chips != 1 or args.replays == 0 or args.link_only):
        raise ValueError("device-clock timing needs one chip and trace replays")
    if args.exercise_fast_mckp and simulator not in ("libttsim_bh.so", "libttsim_bh_x4.so"):
        raise ValueError("the forced fast selector is a simulator qualification option")
    if args.mode and args.layer not in SAMPLES[args.model]:
        raise ValueError("choose one of the preflight layers")
    prefix = args.store / "experts" / f"layer_{args.layer:02d}.mckp"
    image = trit.read_image(prefix)
    cfg = MODELS[args.model]
    owner, codecs, picks, remote, mixed = route_plan(image.arrays, image.sidecar, cfg[0], args.rank)
    args.out.mkdir(parents=True, exist_ok=False)
    region = ((24 if args.model == "ling" else 96) << 20) if args.replays or args.reduce else 0
    if args.reduce:
        dev = tp4.open_mesh(chips=4, trace_region_size=region)
    elif args.chips == 1:
        dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=region)
    else:
        dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=region)
    dev.enable_program_cache()
    clock = None
    try:
        P = (trit.upload_image(dev, image, rank=args.rank) if args.chips == 1 else
             native_layer(dev, image))
        layout = require_layout(P, args.model, args.layer, args.mode)
        require_device_codecs(P, image, rank=args.rank if args.chips == 1 else None)
        if args.exercise_fast_mckp:
            from tt_strata.kernels.mckp_dispatch import ModeSelector

            # These released runners have no fast selector. Exercise a
            # qualified EP4 selector here without changing runner eligibility.
            routed = {int(code) for table in image.arrays[1::2]
                      for code in np.unique(table.view("<u4")[..., 0])} - {trit.SKIP}
            P.setdefault("routed_codecs", routed)
            selector = ModeSelector("glm53", "ep", 4)
            selector.attach(P)
            assert P.get("fast_mckp_selector") is selector, "fast expert unpack did not opt in"
        h128 = moe.fwht128_matrix(dev)
        if args.clock_ticks:
            clock = DeviceClock(dev)
        programs = []
        cases = {}
        with observe_programs(dev, programs, args.link_only, args.watcher_size):
            for name, routes, limit in case_plan(cfg[0], picks, remote, mixed, args.stage, args.quick):
                if args.case and name not in args.case:
                    continue
                print(name, tuple(codecs[e] for e in routes[0]), flush=True)
                summary, arrays = run_case(dev, P, h128, cfg, args, name, routes, limit, owner,
                                           link_only=args.link_only, clock=clock)
                print(json.dumps(summary["times"]), flush=True)
                np.savez(args.out / f"{name}.npz", **arrays)
                cases[name] = summary
        require_program_mode(programs, parts=layout["parts"])
        if args.exercise_fast_mckp:
            roles = {program["role"] for program in programs}
            fast = {program["role"] for program in programs if program["fast_mode"]}
            assert roles == fast, f"missing fast launches for {sorted(roles - fast)}"
        (args.out / "receipt.json").write_text(json.dumps(
            dict(model=args.model, layer=args.layer, mode=args.mode, ranks=args.chips,
                 layout=layout, programs=programs, cases=cases),
            indent=2) + "\n")
        for key in ("gu", "dn", "gu_meta", "dn_meta"):
            ttnn.deallocate(P[key])
    finally:
        if clock is not None:
            clock.close()
        if args.chips == 1:
            ttnn.close_device(dev)
        else:
            ttnn.close_mesh_device(dev)


def compare(args):
    paths = args.old + args.new
    receipts = [json.loads((p / "receipt.json").read_text()) for p in paths]
    first = receipts[0]
    names = set(first["cases"])
    if not names or any(set(row["cases"]) != names or (row["model"], row["layer"], row["ranks"]) !=
                        (first["model"], first["layer"], first["ranks"]) for row in receipts):
        raise ValueError("incompatible receipts")
    assert [r["mode"] for r in receipts] == [0] * len(args.old) + [1] * len(args.new)
    for receipt in receipts:
        layout = receipt["layout"]
        checked = require_layout(dict(trit_parts=layout["parts"], trit_native=layout["native"],
                                      trit_fallback=layout["stock"]),
                                 receipt["model"], receipt["layer"], receipt["mode"])
        require_program_mode(receipt["programs"], parts=checked["parts"])
    for arms in (receipts[:len(args.old)], receipts[len(args.old):]):
        if any(program_shapes(r["programs"]) != program_shapes(arms[0]["programs"]) for r in arms[1:]):
            raise RuntimeError("expert program descriptors changed between repeats of one arm")
    improvements = {}
    for name in sorted(names):
        with np.load(paths[0] / f"{name}.npz") as ref:
            assert ref.files, f"{name}: no words to compare"
            for p in paths[1:]:
                with np.load(p / f"{name}.npz") as actual:
                    assert set(ref.files) == set(actual.files)
                    for stage in ref.files:
                        if not np.array_equal(ref[stage], actual[stage]):
                            delta = np.count_nonzero(ref[stage] != actual[stage])
                            raise RuntimeError(f"{name} {stage} {p}: {delta} BF16 words differ")
        projections = ("gu", "dn") if name.startswith("d") else ("gub", "dnb")
        marked = all("device_ticks" in r["cases"][name]["times"][op] for r in receipts for op in projections)
        field = "device_ticks" if marked else "replay_us"
        unit = "ticks" if marked else "us"
        arm = []
        for mode in (0, 1):
            arm.append(sum(median(
                receipt["cases"][name]["times"][op].get(field, receipt["cases"][name]["times"][op]["eager_us"])
                for receipt in receipts if receipt["mode"] == mode) for op in projections))
        if min(arm) <= 0:
            raise RuntimeError(f"{name}: projection timings did not exceed the marker overhead")
        improvements[name] = arm[0] / arm[1]
        print(f"{name} word-equal  GU+DN {arm[0]:.1f} -> {arm[1]:.1f} {unit}  ({improvements[name]:.3f}x)")
    if args.gate:
        gate_cases = {"decode": ("d2",), "row-b": ("d2", "p32-v32"), "full": ("d2", "p32-v32", "p512-v33")}
        for name in gate_cases[args.gate]:
            minimum = 1/1.02 if first["layer"] == 4 else (1.25 if name == "d2" else 2.0)
            if improvements[name] < minimum:
                raise SystemExit(f"{name} missed {minimum:.3f}x gate")


GUARD_WORD = 0x3F09


def host_copy(dev, src, dst, chips):
    import ttnn

    mapper = {"mesh_mapper": ttnn.ReplicateTensorToMesh(dev)} if chips > 1 else {}
    host = ttnn.from_torch(src, dtype=dst.dtype, layout=dst.layout, **mapper)
    ttnn.copy_host_to_device_tensor(host, dst, cq_id=0)


class OutputGuards:
    """Fill materialized expert outputs with a BF16 word before enqueue or replay."""

    def __init__(self, dev, chips):
        self.dev = dev
        self.chips = chips
        self.seed = True
        self.host = {}

    def observe(self, _role, output):
        if self.seed:
            self.fill(output)

    def fill(self, output):
        shape = tuple(output.shape)
        if shape not in self.host:
            self.host[shape] = torch.full(shape, GUARD_WORD, dtype=torch.int16).view(torch.bfloat16)
        host_copy(self.dev, self.host[shape], output, self.chips)


def release_loader(args):
    if Path(os.environ.get("TT_METAL_SIMULATOR", "")).name != "libttsim_bh_x4.so":
        raise RuntimeError("native loader checks require the four-rank simulator")
    import ttnn

    from tt_strata.kernels import strata_moe as moe
    from tt_strata.kernels import strata_moe_prefill as pre

    image = trit.read_image(args.store / "experts/layer_05.mckp")
    os.environ["STRATA_TRIT_SFPU"] = "1"
    bad_pack = {"trit_parts": ("gu", "dn"), "trit_layout": "unsupported"}
    calls = (
        lambda: moe.gate_up(None, bad_pack, None, None, 8),
        lambda: moe.down(None, bad_pack, None, 8),
        lambda: pre._gate_up_mckp_batch(None, bad_pack, None, None, max_buckets=1),
        lambda: pre._down_mckp_batch(None, bad_pack, None, None, max_buckets=1),
    )
    with patch.object(ttnn, "generic_op", side_effect=AssertionError("enqueued an unsupported layout")) as enqueue:
        for call in calls:
            try:
                call()
            except ValueError as exc:
                assert "supported reader descriptor" in str(exc)
            else:
                raise AssertionError("accepted an unsupported reader descriptor")
        supported = dict(bad_pack, trit_layout=trit.S15_5TRIT_T_LAYOUT)
        try:
            moe.gate_up(None, supported, None, None, 8, act_mode="clamped_relu2")
        except ValueError as exc:
            assert "requires SwiGLU" in str(exc)
        else:
            raise AssertionError("accepted an activation override incompatible with the loaded format")
        enqueue.assert_not_called()

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=0)
    dev.enable_program_cache()
    banks = moe._dram_banks
    reference = []

    def check(pack, mode, *, fallback=None):
        try:
            if fallback is None:
                require_layout(pack, "ling", 5, mode)
            else:
                assert not pack.get("trit_parts") and fallback in pack["trit_fallback"]
            assert pack["gu_ps"] == 2 and pack["dn_cpb"] == 8 and pack["inv_sxd"] is None
            require_device_codecs(pack, image)
            if not mode or fallback:
                actual = [x.numpy().copy() for name in ("gu_meta", "dn_meta") for x in shards(pack[name], 4)]
                if reference:
                    for expected, got in zip(reference, actual, strict=True):
                        np.testing.assert_array_equal(got, expected)
                else:
                    reference.extend(actual)
        finally:
            for key in ("gu", "gu_meta", "dn", "dn_meta"):
                ttnn.deallocate(pack[key])

    try:
        with patch.dict(os.environ, {"STRATA_TRIT_SFPU": "0"}):
            check(native_layer(dev, image), 0)
        # Use the same eight-bank cap in the stock loader and converted uploader.
        with patch.object(moe, "_dram_banks",
                          side_effect=lambda d, max_banks=None: 12 if max_banks is None else banks(d, max_banks)):
            check(native_layer(dev, image), 1)
        with patch.dict(os.environ, {"STRATA_DN_CPB": ""}), patch.object(
            trit, "upload_image", side_effect=AssertionError("invalid split reached conversion")
        ):
            check(native_layer(dev, image), 1, fallback="invalid STRATA_DN_CPB")
        with patch.object(np, "memmap", wraps=np.memmap) as mapping, patch.object(
            trit, "check_device_pages", side_effect=OverflowError("injected bank-end rejection after upload")
        ), patch.object(ttnn, "deallocate", wraps=ttnn.deallocate) as release:
            pack = native_layer(dev, image)
            assert release.call_count == 2, "release both staged GU tensors"
            assert mapping.call_count == 1, "reuse the original mmap"
            check(pack, 1, fallback="injected bank-end rejection")

        # Use the real loader and a private copy-on-write view of Ling L5.
        # Expert 0, bank 0 starts at byte 0 of its original ternary image.
        assert image.arrays[1][0, 0, :8].view("<u4").tolist() == [trit.CODEC_S15_5TRIT, 0]
        bank_file = Path(f"{image.prefix}.bh_ep4.bin")
        gu_offset = image.sidecar["tensors"]["gu"]["off"]
        original_map = np.memmap

        def corrupt(path, *args, **kwargs):
            raw = original_map(path, *args, **kwargs)
            if Path(path) == bank_file and kwargs.get("mode") == "c":
                raw[gu_offset] = 243
            return raw

        with patch.object(np, "memmap", side_effect=corrupt) as mapping:
            with patch.dict(os.environ, {"STRATA_TRIT_SFPU": "0"}):
                check(native_layer(dev, image), 0)
            with patch.object(ttnn, "from_torch", side_effect=AssertionError("uploaded corrupt weights")) as upload:
                try:
                    native_layer(dev, image)
                except trit.InvalidBankCode as exc:
                    assert str(bank_file) in str(exc)
                else:
                    raise AssertionError("accepted an invalid five-trit byte")
                upload.assert_not_called()
            assert mapping.call_count == 2, "each arm must map the same bank once"
    finally:
        ttnn.close_mesh_device(dev)
    print("5 pre-enqueue rejections and 6 native loader paths passed", flush=True)


def batch_contract_source(original, filename, role, *, poison):
    source = original(filename, role)
    if role.startswith(("STRATA_BMGU_", "STRATA_BMDN_")) and role.endswith(("_READER", "_COMPUTE")):
        source += (
            "\nstatic_assert(strata_trit::code_cb == cb_code && strata_trit::code_step == 3);"
            "\nstatic_assert(cb_wu_s15 == 13);\n"
        )
    if poison and role == "STRATA_BMDN_COMPUTE":
        reset = "    MATH((ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7)));"
        assert source.count(reset) == 1
        poison_code = "    MATH((ckernel::addr_mod_t{.dest = {.incr = 8}}.set(ckernel::ADDR_MOD_7)));\n"
        source = source.replace(reset, poison_code + reset)
    return source


def guarded_decode(dev, pack, args, owner, codecs, picks, remote):
    import ttnn

    from tt_strata.kernels import strata_moe as moe

    k = MODELS[args.model][0]
    ranks = range(args.chips) if args.chips == 4 else (args.rank,)
    routes = (picks[:k], picks[:k-2] + remote[:2], remote[:k])
    assert all(codecs[e][0] == trit.CODEC_S15_5TRIT for e in routes[0])
    h128 = moe.fwht128_matrix(dev)
    rng = torch.Generator().manual_seed(703)
    x = upload(dev, torch.randn(1, 1, 1, pack["H"], generator=rng).bfloat16(), args.chips, tiled=True, l1=True)
    w = upload(dev, torch.ones((1, 1, 1, 32), dtype=torch.bfloat16), args.chips, l1=True)
    x_rot = moe.fwht128(x, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
    guard = OutputGuards(dev, args.chips)
    records, words = [], {}
    try:
        with observe_programs(dev, records, False, output_hook=guard.observe):
            for step, route in enumerate(routes):
                data = torch.full((1, 1, 1, 32), 65535, dtype=torch.int32)
                data[0, 0, 0, :k] = torch.tensor(route)
                ids = upload(dev, data, args.chips, l1=True, dtype=ttnn.uint16)
                gu = moe.gate_up(x_rot, pack, ids, w, k, exp_cpb=2, swiglu_limit=0.11)
                h_rot = moe.fwht128(gu, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
                dn = moe.down(h_rot, pack, ids, k)
                for r, g, y in zip(ranks, tensor_words(gu, args.chips), tensor_words(dn, args.chips), strict=True):
                    local = owner[route] == r
                    slots = g.reshape(k, pack["I"])
                    assert np.all(slots[~local] == GUARD_WORD), (step, r, "GU wrote a remote slot")
                    if not local.any():
                        assert not np.any(y), (step, r, "zero-owner DN words must be +0")
                    if step == 0 and r == args.rank:
                        assert (int(local.sum()) + 1) // 2 == k // 2 > 1
                        assert np.any(slots[local] != GUARD_WORD), "multi-unit GU made no writes"
                    words[f"d{step}-gu-{r}"], words[f"d{step}-dn-{r}"] = g, y
                for t in (dn, h_rot, gu, ids):
                    ttnn.deallocate(t)
    finally:
        for t in (x_rot, x, w, h128):
            ttnn.deallocate(t)
    assert all(r["compile_args"][0][4] == 2 for r in records if r["role"] == "STRATA_GU_READER")
    return records, words


def host_bucket_tensors(dev, expected, cap):
    """Provide the stock descriptor format past the device bucketer's 512-row limit."""
    import ttnn

    (buckets,) = expected
    hdr = torch.zeros((1, 1, 1, 32), dtype=torch.int32)
    desc = torch.zeros((1, 1, cap, 64), dtype=torch.int32)
    weights = torch.zeros((1, 1, cap, 32), dtype=torch.int16)
    desc[..., 32:] = 65535
    hdr[..., 0] = len(buckets)
    for i, (expert, rows) in enumerate(buckets):
        at, values = zip(*rows)
        desc[0, 0, i, :2] = torch.tensor((expert, len(rows)))
        desc[0, 0, i, 32:32 + len(rows)] = torch.tensor(at)
        weights[0, 0, i, :len(rows)] = torch.tensor(values, dtype=torch.int16)
    return (upload(dev, hdr, 1, dtype=ttnn.uint32), upload(dev, desc, 1, dtype=ttnn.uint16),
            upload(dev, weights.view(torch.bfloat16), 1))


def guarded_prefill(dev, pack, args, owner, codecs, picks, remote, mixed):
    import ttnn

    from tt_strata.kernels import strata_moe as moe
    from tt_strata.kernels import strata_moe_prefill as pre

    chips, T = args.chips, args.rows
    ranks = range(chips) if chips == 4 else (args.rank,)
    k, _, slots = MODELS[args.model]
    pad = (T + 31) // 32 * 32
    cap = pre.mckp_bucket_capacity(pack["E_loc"], k, pad) if T == 2048 else 24
    assert T != 2048 or (chips == 1 and args.eager_only)
    remote = [e for e in remote if owner[e] == owner[remote[0]]]
    base = [picks[:1] + remote[:k-1] if row < min(T, 32) or row == T-1 else remote[:k] for row in range(T)]
    spread = [mixed[1:3] + remote[:k-2] if row in (0, 1, T-1) else remote[:k] for row in range(T)]
    routes = (base,) if args.eager_only else (base, spread, [remote[:k]] * T)
    assert any(codecs[e][0] == trit.CODEC_S15_5TRIT for e in routes[0][-1])
    rng = torch.Generator().manual_seed(703)
    x = upload(dev, torch.randn(1, 1, pad, pack["H"], generator=rng).bfloat16(), chips, tiled=True)
    h128 = moe.fwht128_matrix(dev)
    ids = torch.full((1, 1, pad, 32), 65535, dtype=torch.int32)
    weights = torch.zeros((1, 1, pad, 32), dtype=torch.bfloat16)
    di = upload(dev, ids, chips, dtype=ttnn.uint16)
    dw = upload(dev, weights, chips)
    x_rot = pre._fwht128_batched_tile(x, h128, rows_pad=pad, dim=pack["H"])
    guard = OutputGuards(dev, chips)
    records, words = [], []

    def write(route, step):
        ids[0, 0, :T, :k] = torch.tensor(route)
        weights[0, 0, :T, :k] = (torch.arange(1, k + 1, dtype=torch.float32) / (k * (step + 2))).bfloat16()
        host_copy(dev, ids, di, chips)
        host_copy(dev, weights, dw, chips)
        return host_buckets(route, weights.reshape(pad, 32).view(torch.uint16), owner, ranks)

    def build(expected):
        hdr, desc, bw = (host_bucket_tensors(dev, expected, cap) if T == 2048 else
                         pre.bucket_local_experts(di, dw, pack, T=T, k=k, max_buckets=cap))
        g = pre._gate_up_mckp_batch(x_rot, pack, hdr, desc, max_buckets=cap, exp_cpb=slots, swiglu_limit=0.11)
        g_rot = pre._fwht128_batched_tile(g, h128, rows_pad=cap * 32, dim=pack["I"], tiled_output=True)
        y = pre._down_mckp_batch(g_rot, pack, hdr, desc, max_buckets=cap)
        # The stock scatter workspace supports up to 512 rows, like the bucketer.
        scatter = (pre._scatter_add_buckets(y, hdr, desc, bw, T=T, t_pad=pad, H=pack["H"], max_buckets=cap)
                   if T <= 512 else None)
        return hdr, desc, bw, g, g_rot, y, scatter

    def read(out, expected):
        hdr, desc, bw, gu, _, dn, scatter = out
        assert_buckets(hdr, desc, bw, expected, chips)
        arrays = {}
        for part, tensor in (("gu", gu), ("dn", dn), ("scatter", scatter)):
            if tensor is None:
                continue
            for r, entries, data in zip(ranks, expected, tensor_words(tensor, chips), strict=True):
                flat = data.reshape(-1, data.shape[-1])
                if part == "scatter":
                    hits = {row for _, rows in entries for row, _ in rows}
                    untouched = np.ones(len(flat), dtype=bool)
                    untouched[list(hits)] = False
                    assert not np.any(flat[untouched]), (r, "scatter wrote outside routed rows or emitted -0")
                else:
                    cutoff = 32 * len(entries)
                    assert np.all(flat[cutoff:] == GUARD_WORD), (part, r, "wrote past the last bucket")
                    if entries:
                        assert np.any(flat[:cutoff] != GUARD_WORD), (part, r, "no bucket writes")
                    if T == 2048:
                        (last,) = [b * 32 + i for b, (_, rows) in enumerate(entries)
                                   for i, (routed_row, _) in enumerate(rows) if routed_row == 2047]
                        assert np.any((flat[last] != 0) & (flat[last] != GUARD_WORD)), (part, "missing final row")
                arrays[f"{part}-{r}"] = data
        return arrays

    def free(out):
        for tensor in reversed(out):
            if tensor is not None:
                ttnn.deallocate(tensor)

    trace = None
    captured = None
    scratch = []
    summaries = []
    try:
        with observe_programs(dev, records, False, output_hook=guard.observe):
            for step, route in enumerate(routes):
                expected = write(route, step)
                assert all(len(entries) <= cap for entries in expected)
                eager = build(expected)
                words.append(read(eager, expected))
                free(eager)
                summaries.append([[(e, len(rows)) for e, rows in entries] for entries in expected])

            if not args.eager_only:
                expected = write(routes[0], 0)
                ttnn.synchronize_device(dev)
                guard.seed = False
                trace = ttnn.begin_trace_capture(dev, cq_id=0)
                try:
                    # Keep FWHT scratch live through replay so its addresses
                    # cannot alias the DN pages seeded outside the trace.
                    with patch.object(ttnn, "deallocate", side_effect=scratch.append):
                        captured = build(expected)
                finally:
                    ttnn.end_trace_capture(dev, trace, cq_id=0)
                for step, (route, eager) in enumerate(zip(routes, words, strict=True)):
                    expected = write(route, step)
                    guard.fill(captured[3])
                    guard.fill(captured[5])
                    ttnn.execute_trace(dev, trace, cq_id=0, blocking=True)
                    replayed = read(captured, expected)
                    for key, value in eager.items():
                        np.testing.assert_array_equal(value, replayed[key], err_msg=f"replay {step} {key}")
                    words[step] = replayed
        assert len({json.dumps(value) for value in summaries}) == len(routes)
    finally:
        if trace is not None:
            ttnn.release_trace(dev, trace)
        if captured is not None:
            free(captured)
        free(scratch)
        for tensor in (x_rot, h128, dw, di, x):
            ttnn.deallocate(tensor)
    return records, {f"p{i}-{key}": value for i, row in enumerate(words) for key, value in row.items()}, summaries


def guarded(args):
    simulator = Path(os.environ.get("TT_METAL_SIMULATOR", "")).name
    if simulator != ("libttsim_bh.so" if args.chips == 1 else "libttsim_bh_x4.so"):
        raise RuntimeError("guarded qualification requires the pinned simulator")
    import ttnn

    os.environ["STRATA_TRIT_SFPU"] = str(args.mode)
    k = MODELS[args.model][0]
    image = trit.read_image(args.store / "experts" / f"layer_{args.layer:02d}.mckp")
    owner, codecs, picks, remote, mixed = route_plan(image.arrays, image.sidecar, k, args.rank)
    args.out.mkdir(parents=True)
    settings = dict(l1_small_size=24576, trace_region_size=(24 << 20) if not args.eager_only else 0)
    if args.chips == 1:
        dev = ttnn.open_device(device_id=0, **settings)
    else:
        dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), **settings)
    dev.enable_program_cache()
    source = partial(batch_contract_source, trit.kernel_source, poison=args.poison_dn_addrmod)
    try:
        pack = native_layer(dev, image) if args.chips == 4 else trit.upload_image(dev, image, rank=args.rank)
        layout = require_layout(pack, args.model, args.layer, args.mode)
        require_device_codecs(pack, image, rank=args.rank if args.chips == 1 else None)
        # The loaded descriptor still selects its kernel after the environment changes.
        os.environ["STRATA_TRIT_SFPU"] = str(1 - args.mode)
        with patch.object(trit, "kernel_source", source):
            if args.rows == 1:
                records, words = guarded_decode(dev, pack, args, owner, codecs, picks, remote)
                summaries = None
            else:
                records, words, summaries = guarded_prefill(dev, pack, args, owner, codecs, picks, remote, mixed)
        require_program_mode(records, parts=layout["parts"])
        np.savez_compressed(args.out / "words.npz", **words)
        info = dict(model=args.model, layer=args.layer, rows=args.rows, chips=args.chips, rank=args.rank,
                    mode=args.mode, buckets=summaries, replay=not args.eager_only and args.rows > 1,
                    poison_dn_addrmod=args.poison_dn_addrmod, programs=records, layout=layout,
                    words=sum(value.size for value in words.values()))
        (args.out / "guarded.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"{len(words)} outputs, {info['words']:,} guarded words saved", flush=True)
        for key in ("gu", "gu_meta", "dn", "dn_meta"):
            ttnn.deallocate(pack[key])
    finally:
        if args.chips == 1:
            ttnn.close_device(dev)
        else:
            ttnn.close_mesh_device(dev)


def compare_guarded(args):
    old, new = args.old, args.new
    a, b = (json.loads((p / "guarded.json").read_text()) for p in (old, new))
    assert (a["mode"], b["mode"]) == (0, 1)
    for key in ("model", "layer", "rows", "chips", "rank", "buckets", "replay", "words"):
        assert a[key] == b[key], key
    for receipt in (a, b):
        require_program_mode(receipt["programs"], parts=receipt["layout"]["parts"])
    with np.load(old / "words.npz") as ref, np.load(new / "words.npz") as actual:
        assert ref.files and set(ref.files) == set(actual.files)
        assert sum(ref[key].size for key in ref.files) == a["words"]
        for key in ref.files:
            np.testing.assert_array_equal(ref[key], actual[key], err_msg=key)
        print(f"{len(ref.files)} outputs, {a['words']:,} BF16 words identical, including inactive slots and rows")


def replay_memory(device):
    import ttnn

    result = {}
    for field in ("L1", "DRAM", "TRACE"):
        view = ttnn.get_memory_view(device, getattr(ttnn.BufferType, field))
        result[field] = (view.total_bytes_allocated_per_bank, view.largest_contiguous_bytes_free_per_bank)
    return result


def capture_replay(args):
    if Path(os.environ.get("TT_METAL_SIMULATOR", "")).name != "libttsim_bh_x4.so":
        raise RuntimeError("the changing-route test requires the four-rank Blackhole simulator")
    import ttnn

    from tt_strata.kernels import strata_moe as moe
    from tt_strata.runners import compressed_decode as cd

    os.environ["STRATA_TRIT_SFPU"] = str(args.mode)
    k, slots, _ = MODELS[args.model]
    layer = 8 if args.model == "ling" else 3
    prefix = args.store / "experts" / f"layer_{layer:02d}.mckp"
    image = trit.read_image(prefix)
    owner, _, local, remote, mixed = route_plan(image.arrays, image.sidecar, k, 0)
    H, intermediate, chips = image.sidecar["H"], image.sidecar["I"], 4
    region = (24 if args.model == "ling" else 96) << 20
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=region)
    dev.enable_program_cache()
    args.out.mkdir(parents=True, exist_ok=False)
    base_read = cd.read_head
    engine = None
    try:
        P = native_layer(dev, image)
        layout = require_layout(P, args.model, layer, args.mode)
        require_device_codecs(P, image)
        os.environ["STRATA_TRIT_SFPU"] = str(1 - args.mode)
        h128 = moe.fwht128_matrix(dev)
        gen = torch.Generator().manual_seed(47)
        positions = [510, 511, 512, 513, 1023, 1024, 1025, 1026, 512, 513]
        cases = [local[:n] + remote[:k-n] for n in (0, 1, 2, 4, k)] + [mixed, mixed[::-1]]
        samples, words, programs = [], {}, []
        recorded_routes = {}

        def work(inp):
            xrot = moe.fwht128(inp.x, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
            hidden = moe.gate_up(xrot, P, inp.ids, inp.route_weights, k, exp_cpb=slots, swiglu_limit=0.11)
            ttnn.deallocate(xrot)
            hrot = moe.fwht128(hidden, h128, memory_config=ttnn.L1_MEMORY_CONFIG)
            out = moe.down(hrot, P, inp.ids, k)
            ttnn.deallocate(hrot)
            return hidden, out

        def write(inp, index, pos):
            info = cases[index % len(cases)]
            ids = torch.full((1, 1, 1, 32), 65535, dtype=torch.int32)
            ids[0, 0, 0, :k] = torch.tensor(info, dtype=torch.int32)
            w = torch.arange(1, 33, dtype=torch.float32).reshape(1, 1, 1, 32).div_(32).bfloat16()
            x = torch.randn(1, 1, 1, H, generator=gen).bfloat16()
            for name, host, dtype, layout in (
                ("ids", ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT),
                ("route_weights", w, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                ("x", x, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ):
                device_tensor = getattr(inp, name, None)
                if device_tensor is None:
                    value = upload(dev, host, chips, dtype=dtype, tiled=layout == ttnn.TILE_LAYOUT, l1=True)
                    setattr(inp, name, value)
                else:
                    host_tensor = ttnn.from_torch(host, dtype=dtype, layout=layout,
                                                  mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
                    ttnn.copy_host_to_device_tensor(host_tensor, device_tensor, cq_id=0)

        def download(_host, hidden, out):
            h_words = tensor_words(hidden, chips, expert_slots=((k, intermediate), places))
            y_words = tensor_words(out, chips)
            for rank, (ids, g, y) in enumerate(zip(places, h_words, y_words)):
                if not ids:
                    assert not np.any(y)
                words[f"step-{step}-rank-{rank}-gu"] = g
                words[f"step-{step}-rank-{rank}-dn"] = y
            return 1

        host = SimpleNamespace(dev=dev, TRACE_NAME=f"{args.model} MoE replay fixture",
                               chips=chips, use_trace=True, _write_decode_token=write, _decode_body=work,
                               _release_decode=lambda: None)
        rates = {1: 2048, 2: 1024} if args.model == "ds" else {}
        engine = cd.CompressedDecode(host, window=128, width=512, rates=rates)
        cd.read_head = download
        for pos in positions:
            key = engine.key(pos)
            if key not in engine.inputs:
                engine.inputs[key] = cd.DecodeInputs(dev, chips, 128, 512, key, 0)
        with observe_programs(dev, programs, False):
            for step, pos in enumerate(positions):
                if step == 8:
                    engine.begin_prompt()
                    recorded_routes.clear()
                route = cases[step % len(cases)]
                places = [np.flatnonzero(owner[route] == rank).tolist() for rank in range(chips)]
                past = engine._trace_replays
                assert engine.step(step, pos, None) == 1
                caps = engine.key(pos)
                replay = engine._trace_replays > past
                changed = replay and route != recorded_routes[caps]
                if not replay:
                    recorded_routes[caps] = route
                row = dict(pos=pos, route=route, local=list(map(len, places)), caps=caps,
                           replay=replay, changed_experts=changed, memory=replay_memory(dev))
                print(json.dumps(row), flush=True)
                samples.append(row)
        assert not engine._trace_failed and engine._trace_replays >= 4
        assert sum(s["changed_experts"] for s in samples) >= 4
        require_program_mode(programs, parts=layout["parts"])
        np.savez(args.out / "words.npz", **words)
        record = dict(model=args.model, mode=args.mode, layout=layout, samples=samples, programs=programs)
        (args.out / "trace.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        cd.read_head = base_read
        if engine is not None:
            for inp in engine.inputs.values():
                for name in ("ids", "route_weights", "x"):
                    if hasattr(inp, name):
                        inp.buffers[name] = getattr(inp, name)
            engine.release()
        ttnn.close_mesh_device(dev)


def compare_replay(args):
    old, new = args.old, args.new
    a, b = [json.loads((p / "trace.json").read_text()) for p in (old, new)]
    assert a["model"] == b["model"] and (a["mode"], b["mode"]) == (0, 1)
    for record in (a, b):
        layout = record["layout"]
        layer = 8 if record["model"] == "ling" else 3
        pack = {"trit_parts": layout["parts"], "trit_native": layout["native"], "trit_fallback": layout["stock"]}
        require_layout(pack, record["model"], layer, record["mode"])
        require_program_mode(record["programs"], parts=layout["parts"])
        assert sum(s["changed_experts"] for s in record["samples"]) >= 4

    def steps(receipt):
        return [{key: value for key, value in s.items() if key != "memory"}
                for s in receipt["samples"]]

    assert steps(a) == steps(b)
    with np.load(old / "words.npz") as ref, np.load(new / "words.npz") as actual:
        assert ref.files and set(ref.files) == set(actual.files)
        expected = {f"step-{s}-rank-{rank}-{part}" for s in range(len(a["samples"]))
                    for rank in range(4) for part in ("gu", "dn")}
        assert set(ref.files) == expected
        for key in ref.files:
            if not np.array_equal(ref[key], actual[key]):
                raise RuntimeError(f"{key}: BF16 words differ")
        print(f"{len(ref.files)} outputs, {sum(ref[k].size for k in ref.files):,} BF16 words identical")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("capture")
    p.add_argument("model", choices=MODELS)
    p.add_argument("store", type=Path)
    p.add_argument("layer", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", type=int, choices=(0, 1), required=True)
    p.add_argument("--chips", type=int, choices=(1, 4), default=1)
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--warmups", type=int, default=4)
    p.add_argument("--replays", type=int, default=32)
    p.add_argument("--stage", choices=("decode", "prefill", "all"), default="all")
    p.add_argument("--case", action="append")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--late-clamp", action="store_true")
    p.add_argument("--clock-ticks", action="store_true")
    p.add_argument("--reduce", action="store_true")
    p.add_argument("--link-only", action="store_true")
    p.add_argument("--silicon", action="store_true")
    p.add_argument("--watcher-size", action="store_true")
    p.add_argument("--exercise-fast-mckp", action="store_true",
                   help="use an eligible EP4 fast selector on the simulator fixture")
    p.set_defaults(callback=capture)
    p = sub.add_parser("compare")
    p.add_argument("--old", nargs="+", required=True, type=Path)
    p.add_argument("--new", nargs="+", required=True, type=Path)
    p.add_argument("--gate", choices=("decode", "row-b", "full"))
    p.set_defaults(callback=compare)
    p = sub.add_parser("replay")
    p.add_argument("model", choices=MODELS)
    p.add_argument("store", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", type=int, choices=(0, 1), required=True)
    p.set_defaults(callback=capture_replay)
    p = sub.add_parser("compare-replay")
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.set_defaults(callback=compare_replay)
    p = sub.add_parser("release-loader")
    p.add_argument("store", type=Path)
    p.set_defaults(callback=release_loader)
    p = sub.add_parser("guarded")
    p.add_argument("model", choices=MODELS)
    p.add_argument("store", type=Path)
    p.add_argument("layer", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", type=int, required=True, choices=(0, 1))
    p.add_argument("--rows", type=int, required=True, choices=(1, 8, 33, 2048))
    p.add_argument("--chips", type=int, choices=(1, 4), default=1)
    p.add_argument("--rank", type=int, choices=range(4), default=0)
    p.add_argument("--eager-only", action="store_true")
    p.add_argument("--poison-dn-addrmod", action="store_true")
    p.set_defaults(callback=guarded)
    p = sub.add_parser("compare-guarded")
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.set_defaults(callback=compare_guarded)
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()
