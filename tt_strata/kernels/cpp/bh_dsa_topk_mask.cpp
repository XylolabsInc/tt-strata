// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core BRISC exact causal Top-K sparse attention mask for Mistral Large 5 Lightning Indexer.
//
// Reads:
//   - iscore  : [1, 1, 1, MAX_SEQ] FP32 TILE (row 0 holds per-position indexer scores)
//   - cur_pos : [1] INT32 RM (scalar current position `pos`)
// Writes:
//   - sp_mask : [1, 1, 1, MAX_SEQ] FP32 TILE (row 0 = 0.0f for top-K causal positions <= pos, -1e4f otherwise)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

static FORCE_INLINE uint32_t float_to_ordered_u32(uint32_t bits) {
    // IEEE-754 float bits -> monotone unsigned order; treat NaN as -inf (0)
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0u;
    }
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

static FORCE_INLINE uint32_t median3(uint32_t a, uint32_t b, uint32_t c) {
    if (a > b) { uint32_t t = a; a = b; b = t; }
    if (b > c) { uint32_t t = b; b = c; c = t; }
    if (a > b) { uint32_t t = a; a = b; b = t; }
    return b;
}

static uint32_t nth_largest_u32(uint32_t* arr, uint32_t n, uint32_t k) {
    // Find (n - k)-th smallest element in arr[0..n-1] (0-indexed) using 3-way Dutch National Flag quickselect.
    // Handles all-equal / heavy-tie inputs in O(N) with zero recursion.
    const uint32_t target = n - k;
    uint32_t lo = 0u;
    uint32_t hi = n - 1u;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const uint32_t pivot = median3(arr[lo], arr[mid], arr[hi]);
        uint32_t lt = lo;
        uint32_t i = lo;
        uint32_t gt = hi;
        while (i <= gt) {
            const uint32_t v = arr[i];
            if (v < pivot) {
                arr[i] = arr[lt];
                arr[lt] = v;
                ++lt;
                ++i;
            } else if (v > pivot) {
                arr[i] = arr[gt];
                arr[gt] = v;
                if (gt == 0u) break;
                --gt;
            } else {
                ++i;
            }
        }
        if (target < lt) {
            hi = (lt > 0u) ? (lt - 1u) : 0u;
        } else if (target > gt) {
            lo = gt + 1u;
        } else {
            return pivot;
        }
    }
    return arr[lo];
}

void kernel_main() {
    constexpr uint32_t MAX_SEQ = get_compile_time_arg_val(0);
    constexpr uint32_t TOPK = get_compile_time_arg_val(1);
    constexpr uint32_t NEG_MASK_BITS = get_compile_time_arg_val(2);  // e.g. -1e4f
    constexpr bool row_io = get_compile_time_arg_val(3) != 0;
    constexpr auto s_args = TensorAccessorArgs<4>();
    constexpr auto p_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);

    const auto s_acc = TensorAccessor(s_args, s_addr, 4096u);
    const auto p_acc = TensorAccessor(p_args, p_addr);
    const auto o_acc = TensorAccessor(o_args, o_addr);

    constexpr uint32_t NT = MAX_SEQ / 32u;
    constexpr uint32_t CB_SCR = 0u;
    const uint32_t base = get_write_ptr(CB_SCR);
    uint32_t* const keys = reinterpret_cast<uint32_t*>(base);
    uint32_t* const work = keys + MAX_SEQ;
    volatile uint32_t* const tile = work + MAX_SEQ;  // 4096 B tile buffer
    int32_t* const pos_buf = reinterpret_cast<int32_t*>(work + MAX_SEQ + 1024u);

    // 1) Read cur_pos scalar
    noc_async_read_page(0u, p_acc, reinterpret_cast<uint32_t>(pos_buf));
    noc_async_read_barrier();
    int32_t pos = pos_buf[0];
    if (pos < 0) pos = 0;
    uint32_t n = static_cast<uint32_t>(pos) + 1u;
    if (n > MAX_SEQ) n = MAX_SEQ;

    // All output pages reuse the same tile after a write barrier. Only
    // the two half-rows change. The untouched padding stays zero.
    if constexpr (row_io) {
        for (uint32_t i = 0u; i < 1024u; ++i) tile[i] = 0u;
    }
    if (n <= TOPK) {
        // Exact dense causal mask: 0.0f for s < n, NEG_MASK_BITS for s >= n
        for (uint32_t t = 0u; t < NT; ++t) {
            if constexpr (!row_io) {
                for (uint32_t i = 0u; i < 1024u; ++i) tile[i] = 0u;
            }
            const uint32_t s0 = t * 32u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                tile[c] = ((s0 + c) < n) ? 0u : NEG_MASK_BITS;
                tile[256u + c] = ((s0 + 16u + c) < n) ? 0u : NEG_MASK_BITS;
            }
            strata::store_done(tile + 271u);
            noc_async_write_page(t, o_acc, reinterpret_cast<uint32_t>(tile));
            noc_async_write_barrier();
        }
        return;
    }

    // 2) Read row 0 of iscore tiles for 0..n-1
    const uint32_t active_tiles = (n + 31u) / 32u;
    if constexpr (row_io) {
        // FP32 face rows are 64 bytes. The second face starts at word 256.
        // MAX_SEQ is tile-aligned, including room for the last partial row.
        for (uint32_t t = 0u; t < active_tiles; ++t) {
            const uint64_t src = s_acc.get_noc_addr(t);
            const uint32_t dst = base + t * 128u;
            noc_async_read(src, dst, 64u);
            noc_async_read(src + 1024u, dst + 64u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t s = 0u; s < n; ++s) {
            const uint32_t k = float_to_ordered_u32(keys[s]);
            keys[s] = k;
            work[s] = k;
        }
    } else {
        for (uint32_t t = 0u; t < active_tiles; ++t) {
            noc_async_read_page(t, s_acc, reinterpret_cast<uint32_t>(tile));
            noc_async_read_barrier();
            const uint32_t s0 = t * 32u;
            for (uint32_t c = 0u; c < 16u; ++c) {
                if (s0 + c < n) {
                    const uint32_t k = float_to_ordered_u32(tile[c]);
                    keys[s0 + c] = k;
                    work[s0 + c] = k;
                }
                if (s0 + 16u + c < n) {
                    const uint32_t k = float_to_ordered_u32(tile[256u + c]);
                    keys[s0 + 16u + c] = k;
                    work[s0 + 16u + c] = k;
                }
            }
        }
    }

    // 3) Exact TOPK-th largest ordered key + deterministic tie budget
    const uint32_t thr = nth_largest_u32(work, n, TOPK);
    uint32_t gt_cnt = 0u;
    for (uint32_t s = 0u; s < n; ++s) {
        if (keys[s] > thr) ++gt_cnt;
    }
    uint32_t eq_left = (TOPK > gt_cnt) ? (TOPK - gt_cnt) : 0u;

    // 4) Emit exact sparse mask [1, 1, 1, MAX_SEQ] FP32 TILE
    for (uint32_t t = 0u; t < NT; ++t) {
        if constexpr (!row_io) {
            for (uint32_t i = 0u; i < 1024u; ++i) tile[i] = 0u;
        }
        const uint32_t s0 = t * 32u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const uint32_t s = s0 + c;
            uint32_t out_bits = NEG_MASK_BITS;
            if (s < n) {
                const uint32_t k = keys[s];
                if (k > thr) {
                    out_bits = 0u;
                } else if (k == thr && eq_left > 0u) {
                    out_bits = 0u;
                    --eq_left;
                }
            }
            const uint32_t idx = (c < 16u) ? c : (256u + (c - 16u));
            tile[idx] = out_bits;
        }
        strata::store_done(tile + 271u);
        noc_async_write_page(t, o_acc, reinterpret_cast<uint32_t>(tile));
        noc_async_write_barrier();
    }
}
