// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Zero-semaphore H_loc-core L1 KDA Gated RMSNorm READER (BRISC) v8 — SLIM-NOC (row 0 only!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_KDA_GNORM_ONES)
#include "strata_store_done.h"
#endif

namespace {
inline void zero_l1_bytes(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < nbytes; off += MEM_ZEROS_SIZE) {
        uint32_t chunk = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, chunk);
    }
}
}  // namespace

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t o_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr     = get_arg_val<uint32_t>(a++);
    const uint32_t h          = get_arg_val<uint32_t>(a++);
    const uint32_t g_tile_off = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t BF_TILE   = 2048;
    const auto o_acc = TensorAccessor(o_args, o_addr, FP32_TILE);
    const auto g_acc = TensorAccessor(g_args, g_addr, BF_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, BF_TILE);

    constexpr uint32_t cb_o = 0, cb_g = 1, cb_w = 2, cb_c = 3;
    cb_reserve_back(cb_o, 4);
    cb_reserve_back(cb_g, 4);
    cb_reserve_back(cb_w, 4);
    cb_reserve_back(cb_c, 2);

    const uint32_t o_ptr = get_write_ptr(cb_o);
    const uint32_t g_ptr = get_write_ptr(cb_g);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    const uint32_t c_ptr = get_write_ptr(cb_c);

    zero_l1_bytes(c_ptr, 2u * FP32_TILE);
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint64_t oa = o_acc.get_noc_addr(h * 4u + t);
        noc_async_read(oa, o_ptr + t * FP32_TILE, 64u);
        noc_async_read(oa + 1024u, o_ptr + t * FP32_TILE + 1024u, 64u);

        const uint64_t ga = g_acc.get_noc_addr(g_tile_off + h * 4u + t);
        noc_async_read(ga, g_ptr + t * BF_TILE, 32u);
        noc_async_read(ga + 512u, g_ptr + t * BF_TILE + 512u, 32u);

        const uint64_t wa = w_acc.get_noc_addr(t);
        noc_async_read(wa, w_ptr + t * BF_TILE, 32u);
        noc_async_read(wa + 512u, w_ptr + t * BF_TILE + 512u, 32u);
    }
    noc_async_read_barrier();

    constexpr uint32_t ONE_F32 = 0x3F800000u;
    volatile tt_l1_ptr uint32_t* c0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr);
    volatile tt_l1_ptr uint32_t* c0_f2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + 2048u);
    volatile tt_l1_ptr uint32_t* c1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + FP32_TILE);
    volatile tt_l1_ptr uint32_t* c1_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_ptr + FP32_TILE + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        c0_f0[i * 16u] = ONE_F32;
        c0_f2[i * 16u] = ONE_F32;
        c1_f0[i] = ONE_F32;
        c1_f1[i] = ONE_F32;
    }
#if STRATA_CB_KDA_GNORM_ONES
    strata::store_done(c1_f1 + 15u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_o, 4);
    cb_push_back(cb_g, 4);
    cb_push_back(cb_w, 4);
    cb_push_back(cb_c, 2);
}
