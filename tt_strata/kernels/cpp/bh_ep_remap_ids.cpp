// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core BRISC EP rank remapper for uint16 routed expert IDs:
//   local_ids[r, s] = (ids[r, s] % CHIPS == rank) ? (ids[r, s] / CHIPS) : 0xFFFF
// 100% on-NPU, trace-safe, handles both decode (T=1 in L1) and prefill (T>=1 in DRAM).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t CHIPS = get_compile_time_arg_val(2);
    constexpr auto i_args = TensorAccessorArgs<3>();
    constexpr auto r_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

    const uint32_t i_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);

    const auto i_acc = TensorAccessor(i_args, i_addr);
    const auto r_acc = TensorAccessor(r_args, r_addr);
    const auto o_acc = TensorAccessor(o_args, o_addr);

    constexpr uint32_t CB_SCR = 0u;
    const uint32_t base = get_write_ptr(CB_SCR);
    uint32_t* const rank_buf = reinterpret_cast<uint32_t*>(base);
    volatile uint16_t* const row_buf = reinterpret_cast<volatile uint16_t*>(base + 64u);

    noc_async_read_page(0u, r_acc, reinterpret_cast<uint32_t>(rank_buf));
    noc_async_read_barrier();
    const uint32_t my_rank = rank_buf[0];

    for (uint32_t t = 0u; t < T; ++t) {
        noc_async_read_page(t, i_acc, reinterpret_cast<uint32_t>(row_buf));
        noc_async_read_barrier();
        for (uint32_t s = 0u; s < 32u; ++s) {
            if (s < K) {
                const uint32_t e = row_buf[s];
                if (e != 0xFFFFu && (e % CHIPS) == my_rank) {
                    row_buf[s] = static_cast<uint16_t>(e / CHIPS);
                } else {
                    row_buf[s] = 0xFFFFu;
                }
            } else {
                row_buf[s] = 0xFFFFu;
            }
        }
        strata::store_done(row_buf + 30u);
        noc_async_write_page(t, o_acc, reinterpret_cast<uint32_t>(row_buf));
        noc_async_write_barrier();
    }
}
