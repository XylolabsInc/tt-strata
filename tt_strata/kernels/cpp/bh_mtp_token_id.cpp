// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// 1-core 0-semaphore device token-ID adapter for traced MTP drafting.
// Reads word 0 from a device uint32 RM token record (e.g. [1, 1, 1, 16] from lm_head_fast_top1)
// and writes [tok_id, 0, ..., 0] to a [1, 32] uint32 RM tensor for ttnn.embedding without host sync.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr uint32_t IN_PAGE = get_compile_time_arg_val(0);
    constexpr uint32_t IN_ALIGNED = (IN_PAGE + 63u) & ~63u;
    constexpr auto in_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const auto in_acc = TensorAccessor(in_args, in_addr, IN_PAGE);
    const auto out_acc = TensorAccessor(out_args, out_addr, 128u);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t out_l1 = scr + IN_ALIGNED;

    noc_async_read(in_acc.get_noc_addr(0), scr, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t tok_id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr)[0];
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    op[0] = tok_id;
    for (uint32_t k = 1u; k < 32u; ++k) {
        op[k] = 0u;
    }
    strata::store_done(op + 31u);
    noc_async_write(out_l1, out_acc.get_noc_addr(0), 128u);
    noc_async_write_barrier();
}
