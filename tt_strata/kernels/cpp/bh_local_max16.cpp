// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 16-core 0-semaphore local TP4 vocab argmax over [1, 1, 1, V_loc] BF16 TILE.
// Each core scans its slice of row-0 strips (64 B/tile) with 1-cycle integer-ordered BF16 compare,
// writes (max_val_f32_bits, local_col_idx) -> 1 page of 64 B in [1, 1, 16, 16] uint32 RM!
// Eliminates full-vocab all_gather + to_layout(RM) + ttnn.argmax.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline int32_t bf16_bits_to_ord(uint16_t u) {
    uint32_t f = static_cast<uint32_t>(u) << 16;
    int32_t mask = static_cast<int32_t>(f) >> 31;
    return static_cast<int32_t>(f ^ (static_cast<uint32_t>(mask) >> 1));
}
}  // namespace

void kernel_main() {
    constexpr uint32_t V_LOC = get_compile_time_arg_val(0);
    constexpr auto y_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t core_id = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_tiles = get_arg_val<uint32_t>(a++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t OUT_PAGE = 64;
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_PAGE);

    // Double-buffered 8-tile batch staging in cb_scr (2 * 8 * 128 B = 2048 B + 64 B out)
    constexpr uint32_t BATCH = 16;
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t buf0 = scr;
    const uint32_t buf1 = scr + BATCH * 128u;
    const uint32_t out_l1 = scr + 2u * BATCH * 128u;

    int32_t best_ord = -2147483647 - 1;
    uint16_t best_bf16 = 0xFF80u;  // -inf
    uint32_t best_idx = 0u;

    auto issue_batch = [&](uint32_t b_t0, uint32_t cnt, uint32_t dst) {
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint64_t ya = y_acc.get_noc_addr(b_t0 + i);
            noc_async_read(ya, dst + i * 128u, 32u);
            noc_async_read(ya + 512u, dst + i * 128u + 64u, 32u);
        }
    };

    uint32_t cur_off = 0u;
    uint32_t cur_cnt = (n_tiles < BATCH) ? n_tiles : BATCH;
    if (cur_cnt > 0u) {
        noc_async_read_set_trid(1);
        issue_batch(t0, cur_cnt, buf0);
    }
    uint32_t ping = 0u;
    while (cur_off < n_tiles) {
        const uint32_t nxt_off = cur_off + cur_cnt;
        const uint32_t nxt_cnt = (nxt_off < n_tiles) ? ((n_tiles - nxt_off < BATCH) ? (n_tiles - nxt_off) : BATCH) : 0u;
        const uint32_t cur_trid = ping + 1u;
        const uint32_t nxt_trid = (ping ^ 1u) + 1u;
        const uint32_t cur_buf = ping ? buf1 : buf0;
        const uint32_t nxt_buf = ping ? buf0 : buf1;
        if (nxt_cnt > 0u) {
            noc_async_read_set_trid(nxt_trid);
            issue_batch(t0 + nxt_off, nxt_cnt, nxt_buf);
        }
        noc_async_read_barrier_with_trid(cur_trid);
        invalidate_l1_cache();

        for (uint32_t i = 0; i < cur_cnt; ++i) {
            const uint32_t base_col = (t0 + cur_off + i) * 32u;
            const tt_l1_ptr uint16_t* s0 = reinterpret_cast<const tt_l1_ptr uint16_t*>(cur_buf + i * 128u);
            const tt_l1_ptr uint16_t* s1 = reinterpret_cast<const tt_l1_ptr uint16_t*>(cur_buf + i * 128u + 64u);
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t col = base_col + c;
                if (col < V_LOC) {
                    const uint16_t u = s0[c];
                    const int32_t o = bf16_bits_to_ord(u);
                    if (o > best_ord) { best_ord = o; best_bf16 = u; best_idx = col; }
                }
            }
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t col = base_col + 16u + c;
                if (col < V_LOC) {
                    const uint16_t u = s1[c];
                    const int32_t o = bf16_bits_to_ord(u);
                    if (o > best_ord) { best_ord = o; best_bf16 = u; best_idx = col; }
                }
            }
        }
        cur_off = nxt_off;
        cur_cnt = nxt_cnt;
        ping ^= 1u;
    }
    noc_async_read_set_trid(0);

    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    op[0] = static_cast<uint32_t>(best_bf16) << 16;  // exact IEEE-754 FP32 bits of max BF16 logit
    op[1] = best_idx;
    for (uint32_t k = 2; k < 16u; ++k) op[k] = 0u;
    strata::store_done(op + 15u);
    noc_async_write(out_l1, out_acc.get_noc_addr(core_id), OUT_PAGE);
    noc_async_write_barrier();
}
