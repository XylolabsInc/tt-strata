// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore Writer for GLM-5.3 algebraic MHC partials: emits 128 B (24 proj + 1 sum_sq) per core.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_proj = 16, cb_ssq = 17, cb_out = 18;
    constexpr uint32_t PAGE_BYTES = 128;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_id = get_arg_val<uint32_t>(1);
    const auto out_acc = TensorAccessor(out_args, out_addr, PAGE_BYTES);

    cb_wait_front(cb_ssq, 1);
    cb_wait_front(cb_proj, 1);
    cb_reserve_back(cb_out, 1);
    const volatile tt_l1_ptr uint32_t* p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_proj));
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ssq));
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_out));

    // FP32 TILE row 0: cols 0..15 -> p[0..15], cols 16..23 -> p[256..263]
    for (uint32_t i = 0; i < 16u; ++i) o[i] = p[i];
    for (uint32_t i = 0; i < 8u; ++i) o[16u + i] = p[256u + i];
    o[24] = s[0];
    for (uint32_t i = 25u; i < 32u; ++i) o[i] = 0u;

    strata::store_done(o + 31u);
    noc_async_write_page(core_id, out_acc, get_write_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_proj, 1);
    cb_pop_front(cb_ssq, 1);
}
