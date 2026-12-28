// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// 0-semaphore trace-safe paged KV cache rollback scrubber for MTP speculative drafting.
// Reads [scrub_start, scrub_end] from a 64-byte uint32 device ctrl buffer; when
// scrub_start < scrub_end, zeroes those rejected token rows (up to MAX_SCRUB) in-place
// in cache_k / cache_v ([blocks, NH, BS, D], bfloat8_b or bfloat16 TILE) without touching
// any other row in the tile. When scrub_start >= scrub_end, exits after reading ctrl.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
constexpr uint32_t MAX_SCRUB = 8u;
}  // namespace

void kernel_main() {
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t BS = get_compile_time_arg_val(1);
    constexpr uint32_t NH = get_compile_time_arg_val(2);
    constexpr uint32_t IS_BFP8 = get_compile_time_arg_val(3);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t CBYTES = IS_BFP8 ? 1088u : 2048u;
    constexpr uint32_t PT_ALIGNED = (PT_BYTES + 63u) & ~63u;
    constexpr uint32_t PT_WORDS = PT_BYTES / sizeof(uint32_t);

    constexpr auto cache_args = TensorAccessorArgs<5>();
    constexpr auto ctrl_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<ctrl_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t cache_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pt_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h = get_arg_val<uint32_t>(a++);
    const uint32_t blocks = get_arg_val<uint32_t>(a++);

    const auto cache_acc = TensorAccessor(cache_args, cache_addr, CBYTES);
    const auto ctrl_acc = TensorAccessor(ctrl_args, ctrl_addr, 64u);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr, PT_BYTES);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t ctrl_l1 = base;
    const uint32_t pt_l1 = base + 64u;
    const uint32_t tiles_l1 = pt_l1 + PT_ALIGNED;

    noc_async_read(ctrl_acc.get_noc_addr(0), ctrl_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_l1);
    const uint32_t scrub_start = ctrl[0];
    const uint32_t scrub_end = ctrl[1];
    if (scrub_start >= scrub_end || (scrub_start & 0x80000000u) != 0u) {
        return;
    }

    const uint32_t raw_cnt = scrub_end - scrub_start;
    const uint32_t count = (raw_cnt > MAX_SCRUB) ? MAX_SCRUB : raw_cnt;

    noc_async_read_page(0, pt_acc, pt_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pt_l1);

    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t pos = scrub_start + k;
        const uint32_t blk_idx = pos / BS;
        if (blk_idx >= PT_WORDS) {
            continue;
        }
        const uint32_t block = pt[blk_idx];
        if (block >= blocks) {
            continue;
        }
        const uint32_t inpos = pos % BS;
        const uint32_t r = inpos & 31u;
        const uint32_t page = ((block * NH + h) * (BS / 32u) + (inpos >> 5)) * DT;

        for (uint32_t t = 0u; t < DT; ++t) {
            noc_async_read_page(page + t, cache_acc, tiles_l1 + t * CBYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t fd = (r >> 4) << 1;
        const uint32_t rd = r & 15u;
        for (uint32_t t = 0u; t < DT; ++t) {
            const uint32_t tile = tiles_l1 + t * CBYTES;
            if constexpr (IS_BFP8 != 0u) {
                for (uint32_t c = 0u; c < 2u; ++c) {
                    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                        tile + 64u + (fd + c) * 256u + rd * 16u);
                    mp[0] = 0u;
                    mp[1] = 0u;
                    mp[2] = 0u;
                    mp[3] = 0u;
                    const uint32_t db = (fd + c) * 16u + rd;
                    volatile tt_l1_ptr uint32_t* dw =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (db & ~3u));
                    const uint32_t sh = (db & 3u) * 8u;
                    dw[0] = dw[0] & ~(0xFFu << sh);
                }
            } else {
                for (uint32_t c = 0u; c < 2u; ++c) {
                    volatile tt_l1_ptr uint32_t* dp =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (fd + c) * 512u + rd * 32u);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        dp[w] = 0u;
                    }
                }
            }
        }
        if constexpr (DT > 0u) {
            if constexpr (IS_BFP8 != 0u) {
                const uint32_t last_exp = ((fd + 1u) * 16u + rd) & ~3u;
                strata::store_done(tiles_l1 + (DT - 1u) * CBYTES + last_exp);
            } else {
                strata::store_done(tiles_l1 + (DT - 1u) * CBYTES + (fd + 1u) * 512u + rd * 32u + 28u);
            }
        }
        for (uint32_t t = 0u; t < DT; ++t) {
            noc_async_write(tiles_l1 + t * CBYTES, cache_acc.get_noc_addr(page + t), CBYTES);
        }
        noc_async_write_barrier();
    }
}
