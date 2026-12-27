// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of dense_reader/fast_rmsnorm.py: zeroes staging tiles in c_17 while compute runs,
// then unpacks this core's n_own rows from ND dense output tiles in c_16 and writes to y.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace frms_w {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace frms_w

void kernel_main() {
    constexpr bool OUT_FP32 = get_compile_time_arg_val(0) != 0;
    constexpr auto y_args = TensorAccessorArgs<1>();
    constexpr uint32_t cb_out = 16, cb_wscr = 17;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n_own = get_arg_val<uint32_t>(2);
    const uint32_t nd = (n_own + 31u) >> 5;

    constexpr uint32_t ty = OUT_FP32 ? frms_w::FP32_TILE : frms_w::BF_TILE;
    const auto y_acc = TensorAccessor(y_args, y_addr, ty);

    // Zero staging buffer while reader & compute are running.
    cb_reserve_back(cb_wscr, n_own);
    const uint32_t lscr = get_write_ptr(cb_wscr);
    frms_w::zero_bytes(get_noc_addr(MEM_ZEROS_BASE), lscr, n_own * ty);
    noc_async_read_barrier();

    cb_wait_front(cb_out, nd);
    invalidate_l1_cache();
    const uint32_t rd = get_read_ptr(cb_out);
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t dst = lscr + i * ty;
        if constexpr (OUT_FP32) {
            const uint32_t off_l = dt * frms_w::FP32_TILE + fl * 1024u + fr * 64u;
            const uint32_t off_r = dt * frms_w::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_l);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_r);
            auto* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            auto* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 1024u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        } else {
            const uint32_t off_l = dt * frms_w::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = dt * frms_w::BF_TILE + (fl + 1u) * 512u + fr * 32u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_l);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_r);
            auto* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            auto* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
        strata::store_done(dst + (OUT_FP32 ? 1084u : 540u));
        noc_async_write_page(t0 + i, y_acc, dst);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, nd);
}
