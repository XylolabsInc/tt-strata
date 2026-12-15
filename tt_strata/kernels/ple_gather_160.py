# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Blackhole PLE gather + RNE BF16 unpacker for ROW_DIM=160 (Qwen/Qwen3.8-Flash-Next).

Supports:
  - INT4-b32 (90 B/row -> 32 rows/page = 2880 B = 720 uint32, 45x64B aligned)
  - INT2-b32 (50 B/row -> 32 rows/page = 1600 B = 400 uint32, 25x64B aligned)
  - Single-chip 16-head PP4 OR 2-chip MeshShape(1,2) 8+8-head TP2 (with 1 all_gather(dim=3)!)
  - Two interleaved DRAM tensors (dram_lo, dram_hi) per chip so every uint32 tensor stays < 2^31 elements.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import numpy as np
import torch

KERNELS = Path(__file__).parent / "cpp"
HEADS_TOTAL = 16
ROW_DIM = 160
ROWS_PER_PAGE = 32
PAGE_WORDS_INT4 = (ROWS_PER_PAGE * 80 + ROWS_PER_PAGE * 10) // 4  # 720 uint32 = 2880 B
PAGE_WORDS_INT2 = (ROWS_PER_PAGE * 40 + ROWS_PER_PAGE * 10) // 4  # 400 uint32 = 1600 B

_SRC_CACHE: str | None = None
_PROGRAMS: dict = {}


def _source() -> str:
    global _SRC_CACHE
    if _SRC_CACHE is None:
        _SRC_CACHE = (KERNELS / "ple_gather_160.cpp").read_text()
    return _SRC_CACHE


def _ttnn():
    import ttnn
    return ttnn


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    ttnn = _ttnn()
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def pack_ple_pages_160(codes_u8: np.ndarray, scales_u16: np.ndarray, is_int4: bool) -> np.ndarray:
    """Pack raw [N, 80|40] uint8 codes + [N, 5] uint16 BF16 scales -> [n_pages, 720|400] uint32 SOA pages."""
    N = codes_u8.shape[0]
    cb_row = 80 if is_int4 else 40
    assert codes_u8.shape == (N, cb_row) and scales_u16.shape == (N, 5)
    n_pages = (N + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    pad = n_pages * ROWS_PER_PAGE - N
    if pad > 0:
        codes_u8 = np.concatenate([codes_u8, np.zeros((pad, cb_row), dtype=np.uint8)], axis=0)
        scales_u16 = np.concatenate([scales_u16, np.zeros((pad, 5), dtype=np.uint16)], axis=0)
    c_blk = codes_u8.reshape(n_pages, ROWS_PER_PAGE * cb_row)
    s_blk = scales_u16.view(np.uint8).reshape(n_pages, ROWS_PER_PAGE * 10)
    pages_u8 = np.concatenate([c_blk, s_blk], axis=1)
    assert pages_u8.flags["C_CONTIGUOUS"]
    return np.ascontiguousarray(pages_u8).view(np.uint32)


def pack_meta_host(multipliers, vocab_sizes, offsets) -> torch.Tensor:
    """Pack 320 B meta tensor [1, 80] uint32: multipliers[3], 1 pad i64, vocab_sizes[16], offsets[16], 32 B pad."""
    mults = [int(m) for m in (multipliers.tolist() if torch.is_tensor(multipliers) else multipliers)]
    vocabs = [int(v) for v in (vocab_sizes.tolist() if torch.is_tensor(vocab_sizes) else vocab_sizes)]
    offs = [int(o) for o in (offsets.tolist() if torch.is_tensor(offsets) else offsets)]
    buf = bytearray(320)
    struct.pack_into("<3q", buf, 0, *mults)
    struct.pack_into("<16q", buf, 32, *vocabs)
    struct.pack_into("<16q", buf, 160, *offs)
    arr = np.frombuffer(buf, dtype=np.uint32).copy()
    return torch.from_numpy(arr.view(np.int32)).reshape(1, 80)


class PleTable160:
    """Blackhole PLE-160 table supporting single-chip (16 heads) and 2-chip MeshShape(1,2) (8+8 heads)."""

    def __init__(
        self,
        device,
        is_int4: bool,
        dram_lo,
        dram_hi,
        split_pages: int,
        h_count: int,
        cfg_dev,
        meta_dev,
        eos_token_id: int,
    ):
        self.device = device
        self.is_int4 = bool(is_int4)
        self.dram_lo = dram_lo
        self.dram_hi = dram_hi
        self.split_pages = int(split_pages)
        self.h_count = int(h_count)
        self.cfg_dev = cfg_dev
        self.meta_dev = meta_dev
        self.eos_token_id = int(eos_token_id)
        self.history = None
        self.reset_history()

    @classmethod
    def from_store(cls, device, ple_dir: str | Path, multipliers, vocab_sizes, offsets, eos_token_id: int, *, is_int4: bool = True, chips: int = 1):
        """Load pre-packed PLE store directly onto 1 chip (PP4) or 2-chip MeshShape(1,2) (TP2 8+8 split)."""
        ttnn = _ttnn()
        ple_dir = Path(ple_dir)
        tag = "int4" if is_int4 else "int2"
        cb_row = 80 if is_int4 else 40
        p_words = PAGE_WORDS_INT4 if is_int4 else PAGE_WORDS_INT2

        c_path = ple_dir / f"ple_{tag}_codes.bin"
        s_path = ple_dir / f"ple_{tag}_scales.bin"
        total_rows = c_path.stat().st_size // cb_row
        mm_c = np.memmap(c_path, dtype=np.uint8, mode="r", shape=(total_rows, cb_row))
        mm_s = np.memmap(s_path, dtype=np.uint16, mode="r", shape=(total_rows, 5))

        meta_host = pack_meta_host(multipliers, vocab_sizes, offsets)
        rep_map = ttnn.ReplicateTensorToMesh(device) if chips > 1 else None
        meta_dev = ttnn.from_torch(
            meta_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, **({"mesh_mapper": rep_map} if rep_map else {}),
        )

        if chips == 1:
            n_pages = (total_rows + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
            split_pages = n_pages // 2
            # Build lo & hi halves sequentially to keep peak host RAM < 16 GB!
            r_split = split_pages * ROWS_PER_PAGE
            lo_np = pack_ple_pages_160(mm_c[:r_split], mm_s[:r_split], is_int4)
            dram_lo = ttnn.from_torch(
                torch.from_numpy(lo_np.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del lo_np
            hi_np = pack_ple_pages_160(mm_c[r_split:], mm_s[r_split:], is_int4)
            dram_hi = ttnn.from_torch(
                torch.from_numpy(hi_np.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            del hi_np
            cfg_host = torch.zeros((1, 16), dtype=torch.int32)
            cfg_host[0, 0] = 0
            cfg_host[0, 1] = 0
            cfg_host[0, 2] = total_rows
            cfg_dev = ttnn.from_torch(cfg_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return cls(device, is_int4, dram_lo, dram_hi, split_pages, 16, cfg_dev, meta_dev, eos_token_id)

        assert chips in (2, 4), f"Expected chips in (1, 2, 4), got {chips}"
        offs_list = [int(o) for o in (offsets.tolist() if torch.is_tensor(offsets) else offsets)]
        h_per_chip = HEADS_TOTAL // chips
        row_bases = []
        row_counts = []
        n_pages_per = []
        for r in range(chips):
            h0 = r * h_per_chip
            h1 = (r + 1) * h_per_chip
            rb = (offs_list[h0] // ROWS_PER_PAGE) * ROWS_PER_PAGE
            re_raw = offs_list[h1] if h1 < HEADS_TOTAL else total_rows
            re_aligned = min(total_rows, ((re_raw + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE) * ROWS_PER_PAGE)
            rc = re_aligned - rb
            row_bases.append(rb)
            row_counts.append(rc)
            n_pages_per.append((rc + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE)
        n_pages = max(n_pages_per)
        split_pages = n_pages // 2
        hi_pages = n_pages - split_pages

        def _upload_half(p_start: int, npages_half: int):
            buf = np.zeros((chips, npages_half, p_words), dtype=np.uint32)
            for r in range(chips):
                ra = row_bases[r] + p_start * ROWS_PER_PAGE
                rb_end = min(row_bases[r] + row_counts[r], row_bases[r] + (p_start + npages_half) * ROWS_PER_PAGE)
                if rb_end > ra:
                    pg = pack_ple_pages_160(mm_c[ra:rb_end], mm_s[ra:rb_end], is_int4)
                    buf[r, : pg.shape[0]] = pg
            t_dev = ttnn.from_torch(
                torch.from_numpy(buf.view(np.int32)),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            )
            del buf
            return t_dev

        dram_lo = _upload_half(0, split_pages)
        dram_hi = _upload_half(split_pages, hi_pages)
        cfg_host = torch.zeros((chips, 16), dtype=torch.int32)
        for r in range(chips):
            cfg_host[r, 0], cfg_host[r, 1], cfg_host[r, 2] = r * h_per_chip, row_bases[r], row_counts[r]
        cfg_dev = ttnn.from_torch(
            cfg_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
        )
        return cls(device, is_int4, dram_lo, dram_hi, split_pages, h_per_chip, cfg_dev, meta_dev, eos_token_id)

    def reset_history(self, prev_context=None):
        ttnn = _ttnn()
        if prev_context is None:
            p2, p1 = self.eos_token_id, self.eos_token_id
        else:
            p2, p1 = int(prev_context[0]), int(prev_context[1])
        h = torch.zeros((1, 16), dtype=torch.int32)
        h[0, 0], h[0, 1], h[0, 2] = p2, p1, self.eos_token_id
        if self.history is not None:
            ttnn.deallocate(self.history)
        is_mesh = hasattr(self.device, "get_num_devices") and int(self.device.get_num_devices()) > 1
        self.history = ttnn.from_torch(
            h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **({"mesh_mapper": ttnn.ReplicateTensorToMesh(self.device)} if is_mesh else {}),
        )

    def _run(self, ids_or_tok, n_tok: int, hash_mode: int):
        ttnn = _ttnn()
        dev = self.device
        page_bytes = (PAGE_WORDS_INT4 if self.is_int4 else PAGE_WORDS_INT2) * 4
        out_dim = self.h_count * ROW_DIM
        out_row_bytes = out_dim * 2
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_tok, out_dim]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        core = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        key = ("ple160", id(dev), self.is_int4, self.h_count, hash_mode, self.split_pages, n_tok)
        prog = _PROGRAMS.get(key)
        if prog is None:
            cbs = [
                _cb(cores, 0, ttnn.uint32, page_bytes, self.h_count),
                _cb(cores, 1, ttnn.uint32, 64, 1),
                _cb(cores, 2, ttnn.bfloat16, out_row_bytes, 2),
                _cb(cores, 3, ttnn.uint32, 64, 1),
            ]
            if hash_mode:
                cbs.append(_cb(cores, 4, ttnn.uint32, 32, 1))
                cbs.append(_cb(cores, 5, ttnn.uint32, 320, 1))
            ct = [int(self.is_int4), self.h_count, hash_mode, self.split_pages]
            for t in (self.dram_lo, self.dram_hi, ids_or_tok, out, self.cfg_dev, self.history, self.meta_dev):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            rd = ttnn.RuntimeArgs()
            rd[core.x][core.y] = [
                self.dram_lo.buffer_address(), self.dram_hi.buffer_address(),
                ids_or_tok.buffer_address(), out.buffer_address(), self.cfg_dev.buffer_address(),
                self.history.buffer_address(), self.meta_dev.buffer_address(), 0, n_tok,
            ]
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source(),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct,
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                    )
                ],
                semaphores=[],
                cbs=cbs,
            )
            _PROGRAMS[key] = prog
        else:
            prog.kernels[0].runtime_args[core.x][core.y] = [
                self.dram_lo.buffer_address(), self.dram_hi.buffer_address(),
                ids_or_tok.buffer_address(), out.buffer_address(), self.cfg_dev.buffer_address(),
                self.history.buffer_address(), self.meta_dev.buffer_address(), 0, n_tok,
            ]
        ttnn.generic_op([self.dram_lo, self.dram_hi, ids_or_tok, out, self.cfg_dev, self.history, self.meta_dev], prog)
        tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(out)
        # On TP2 (h_count=8, 1280/chip) or TP4 (h_count=4, 640/chip), gather TILE [1,1,S,local] -> [1,1,S,2560]!
        if self.h_count < HEADS_TOTAL:
            full_tiled = ttnn.all_gather(tiled, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(tiled)
            tiled = full_tiled
        return tiled

    def gather_prefill(self, row_ids_dev, n_tok: int):
        return self._run(row_ids_dev, n_tok, hash_mode=0)

    def gather_decode(self, tok_u32_dev):
        return self._run(tok_u32_dev, 1, hash_mode=1)
