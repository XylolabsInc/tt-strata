// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Global greedy pick over the gathered local_max16 records of lm_head_fast_top1, on one core.
// Input [1, 1, NC, 16 * CHIPS] uint32 RM: row i holds core slice i of every chip; chip c's record is
// words c * 16 .. c * 16 + 15 (word 0 = FP32 bits of its max logit, word 1 = its local column).
// Output page 0 of [1, 1, 1, 16] uint32 RM: word 0 = c * V_LOC + local column, word 1 = the FP32 bits.
// Ties keep the lowest token id, as the host pick did (chips in order, then slices in order).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline int32_t f32_bits_to_ord(uint32_t f) {
    if (f == 0x80000000u) {
        f = 0u;  // -0 compares equal to +0
    }
    const int32_t mask = static_cast<int32_t>(f) >> 31;
    return static_cast<int32_t>(f ^ (static_cast<uint32_t>(mask) >> 1));
}
}  // namespace

void kernel_main() {
    constexpr uint32_t V_LOC = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t CHIPS = get_compile_time_arg_val(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW = 64u * CHIPS;

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const auto in_acc = TensorAccessor(in_args, in_addr, ROW);
    const auto out_acc = TensorAccessor(out_args, out_addr, 64u);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t out_l1 = scr + NC * ROW;
    for (uint32_t i = 0; i < NC; ++i) {
        noc_async_read_page(i, in_acc, scr + i * ROW);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr);
    int32_t best = 0;
    uint32_t best_bits = 0u;
    uint32_t best_tok = 0u;
    bool any = false;
    for (uint32_t c = 0; c < CHIPS; ++c) {
        for (uint32_t i = 0; i < NC; ++i) {
            const uint32_t w = i * (16u * CHIPS) + c * 16u;
            const uint32_t bits = rec[w];
            const int32_t o = f32_bits_to_ord(bits);
            if (!any || o > best) {
                any = true;
                best = o;
                best_bits = bits;
                best_tok = c * V_LOC + rec[w + 1u];
            }
        }
    }

    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    op[0] = best_tok;
    op[1] = best_bits;
    for (uint32_t k = 2; k < 16u; ++k) {
        op[k] = 0u;
    }
    strata::store_done(op + 15u);
    noc_async_write_page(0, out_acc, out_l1);
    noc_async_write_barrier();
}
