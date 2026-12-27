// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Fused (Reduce4 or Single) + Residual Add + RMSNorm Writer.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace brar_w {

constexpr uint32_t BF_TILE = 2048;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <typename Acc>
inline void unpack_and_write(uint32_t rd, uint32_t lscr, const Acc& acc, uint32_t t0, uint32_t n_own) {
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = dt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = dt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const uint32_t dst = lscr + i * BF_TILE;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_l);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_r);
        auto* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        auto* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        strata::store_done(dr + 7u);
        noc_async_write_page(t0 + i, acc, dst);
    }
}

}  // namespace brar_w

void kernel_main() {
    constexpr bool DO_NORM = get_compile_time_arg_val(0) != 0;
    constexpr auto ox_args = TensorAccessorArgs<1>();
    constexpr auto oh_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_out_x = 16, cb_out_h = 17, cb_wscr = 18;

    const uint32_t ox_addr = get_arg_val<uint32_t>(0);
    const uint32_t oh_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t n_own = get_arg_val<uint32_t>(3);
    const uint32_t nd = (n_own + 31u) >> 5;

    const auto ox_acc = TensorAccessor(ox_args, ox_addr, brar_w::BF_TILE);
    const auto oh_acc = TensorAccessor(oh_args, oh_addr, brar_w::BF_TILE);

    const uint32_t n_scr = DO_NORM ? (2u * n_own) : n_own;
    cb_reserve_back(cb_wscr, n_scr);
    const uint32_t lscr_x = get_write_ptr(cb_wscr);
    const uint32_t lscr_h = lscr_x + n_own * brar_w::BF_TILE;
    brar_w::zero_bytes(get_noc_addr(MEM_ZEROS_BASE), lscr_x, n_scr * brar_w::BF_TILE);
    noc_async_read_barrier();

    cb_wait_front(cb_out_x, nd);
    if constexpr (DO_NORM) cb_wait_front(cb_out_h, nd);
    invalidate_l1_cache();

    brar_w::unpack_and_write(get_read_ptr(cb_out_x), lscr_x, ox_acc, t0, n_own);
    if constexpr (DO_NORM) {
        brar_w::unpack_and_write(get_read_ptr(cb_out_h), lscr_h, oh_acc, t0, n_own);
    }
    noc_async_write_barrier();

    cb_pop_front(cb_out_x, nd);
    if constexpr (DO_NORM) cb_pop_front(cb_out_h, nd);
}
