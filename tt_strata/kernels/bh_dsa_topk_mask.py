#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""100% on-NPU 1-core BRISC exact causal Top-K sparse mask for Mistral Large 5 Lightning Indexer."""

from __future__ import annotations

import os
from pathlib import Path
import struct

MAX_DSA_SEQ = 16384
KERNELS = Path(__file__).parent / "cpp"
_SRC: str | None = None
_PROGRAMS: dict = {}


def _source() -> str:
    global _SRC
    if _SRC is None:
        _SRC = (KERNELS / "bh_dsa_topk_mask.cpp").read_text()
    return _SRC


def dsa_topk_mask(iscore_f32_tile, cur_pos_i32_rm, *, max_seq: int, topk: int, neg_mask: float = -1e4):
    """Build exact `[1, 1, 1, max_seq]` FP32 TILE sparse causal mask on NPU (100% trace-safe).

    For `cur_pos + 1 <= topk`, emits exact causal mask (`0.0` for `<= cur_pos`, `neg_mask` for `> cur_pos`).
    For `cur_pos + 1 > topk`, selects the exact `topk` highest indexer-score positions in `0..cur_pos`
    via 3-way quickselect on BRISC and masks all other positions with `neg_mask`.
    """
    import ttnn

    assert max_seq % 32 == 0 and max_seq <= MAX_DSA_SEQ and topk >= 1
    dev = iscore_f32_tile.device()
    sp_mask = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, max_seq]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        dev,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    neg_bits = struct.unpack("<I", struct.pack("<f", float(neg_mask)))[0]
    row_io = os.environ.get("STRATA_DSA_ROW_IO") == "1"
    key = (
        "bh_dsa_topk_mask_v1",
        id(dev),
        int(max_seq),
        int(topk),
        neg_bits,
        row_io,
        str(iscore_f32_tile.memory_config()),
        str(cur_pos_i32_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    rt = [iscore_f32_tile.buffer_address(), cur_pos_i32_rm.buffer_address(), sp_mask.buffer_address()]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        scr_bytes = max_seq * 8 + 4096 + 64
        scr_pages = (scr_bytes + 4095) // 4096
        cbs = [
            ttnn.CBDescriptor(
                total_size=scr_pages * 4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=4096)
                ],
            )
        ]
        ct = [int(max_seq), int(topk), neg_bits, int(row_io)]
        for t in (iscore_f32_tile, cur_pos_i32_rm, sp_mask):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source(),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=ra,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        prog.kernels[0].runtime_args[0][0] = rt

    ttnn.generic_op([iscore_f32_tile, cur_pos_i32_rm, sp_mask], prog)
    return sp_mask
