// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core Reader for FPU/SFPU Sinkhorn reduce: packs 16 partial rows + params into 5 FP32 tiles.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_SINKHORN_PART || STRATA_CB_SINKHORN_ONES || STRATA_CB_SINKHORN_BCAST || \
    STRATA_CB_SINKHORN_SCALE || STRATA_CB_SINKHORN_BIAS)
#include "strata_store_done.h"
#endif

static inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t N_PART = get_compile_time_arg_val(0);  // 16
    constexpr auto part_args = TensorAccessorArgs<1>();
    constexpr auto param_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t part_addr = get_arg_val<uint32_t>(a++);
    const uint32_t param_addr = get_arg_val<uint32_t>(a++);
    const uint32_t inv_n_bits = get_arg_val<uint32_t>(a++);

    constexpr uint32_t PAGE_BYTES = 128;
    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t cb_part = 0, cb_one = 1, cb_bcast = 2, cb_scale = 3, cb_bias = 4, cb_scr = 5;

    const auto part_acc = TensorAccessor(part_args, part_addr, PAGE_BYTES);
    const auto param_acc = TensorAccessor(param_args, param_addr, PAGE_BYTES);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Reserve scratch + all 5 output tiles, issue NOC reads + zero-fills concurrently!
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t part_l1 = scr;
    const uint32_t param_l1 = scr + 2048u;

    for (uint32_t i = 0; i < N_PART; ++i) {
        noc_async_read_page(i, part_acc, part_l1 + i * PAGE_BYTES);
    }
    noc_async_read_page(0, param_acc, param_l1);

    cb_reserve_back(cb_part, 1);
    cb_reserve_back(cb_one, 1);
    cb_reserve_back(cb_bcast, 1);
    cb_reserve_back(cb_scale, 1);
    cb_reserve_back(cb_bias, 1);
    const uint32_t lp = get_write_ptr(cb_part);
    const uint32_t lo = get_write_ptr(cb_one);
    const uint32_t lb = get_write_ptr(cb_bcast);
    const uint32_t ls = get_write_ptr(cb_scale);
    const uint32_t lbi = get_write_ptr(cb_bias);
    zero_l1(z, lp, FP32_TILE);
    zero_l1(z, lo, FP32_TILE);
    zero_l1(z, lb, FP32_TILE);
    zero_l1(z, ls, FP32_TILE);
    zero_l1(z, lbi, FP32_TILE);

    noc_async_read_barrier();
    invalidate_l1_cache();

    // 1) cb_part: pack N_PART=16 rows of 32 FP32 into Face 0 (cols 0..15) and Face 1 (cols 16..31)
    const uint32_t* pt = reinterpret_cast<const uint32_t*>(part_l1);
    volatile tt_l1_ptr uint32_t* dp0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp);
    volatile tt_l1_ptr uint32_t* dp1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + 1024u);
    for (uint32_t r = 0; r < N_PART; ++r) {
        const uint32_t* row = pt + r * 32u;
        volatile tt_l1_ptr uint32_t* d0 = dp0 + r * 16u;
        volatile tt_l1_ptr uint32_t* d1 = dp1 + r * 16u;
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = row[c];
            d1[c] = row[16u + c];
        }
    }
#if STRATA_CB_SINKHORN_PART
    if constexpr (N_PART > 0u) strata::store_done(dp1 + N_PART * 16u - 1u);
#endif
    cb_push_back(cb_part, 1);

    // 2) cb_one: Face 0 row 0 cols 0..N_PART-1 = 1.0f
    volatile tt_l1_ptr uint32_t* do0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo);
    for (uint32_t c = 0; c < N_PART; ++c) do0[c] = 0x3F800000u;
#if STRATA_CB_SINKHORN_ONES
    if constexpr (N_PART > 0u) strata::store_done(do0 + N_PART - 1u);
#endif
    cb_push_back(cb_one, 1);

    // 3) cb_bcast: row 24 (Face 2 row 8 cols 0..15, Face 3 row 8 cols 0..7) = inv_n_bits
    volatile tt_l1_ptr uint32_t* db2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb + 2048u + 8u * 64u);
    volatile tt_l1_ptr uint32_t* db3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb + 3072u + 8u * 64u);
    for (uint32_t c = 0; c < 16u; ++c) db2[c] = inv_n_bits;
    for (uint32_t c = 0; c < 8u; ++c) db3[c] = inv_n_bits;
#if STRATA_CB_SINKHORN_BCAST
    strata::store_done(db3 + 7u);
#endif
    cb_push_back(cb_bcast, 1);

    // 4) cb_scale & cb_bias from params_rm
    const uint32_t* par = reinterpret_cast<const uint32_t*>(param_l1);
    const uint32_t pre_s = par[24], post_s = par[25], comb_s = par[26];
    volatile tt_l1_ptr uint32_t* ds0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls);
    volatile tt_l1_ptr uint32_t* ds1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls + 1024u);
    for (uint32_t c = 0; c < 4u; ++c) ds0[c] = pre_s;
    for (uint32_t c = 4u; c < 8u; ++c) ds0[c] = post_s;
    for (uint32_t c = 8u; c < 16u; ++c) ds0[c] = comb_s;
    for (uint32_t c = 0; c < 8u; ++c) ds1[c] = comb_s;
#if STRATA_CB_SINKHORN_SCALE
    strata::store_done(ds1 + 7u);
#endif
    cb_push_back(cb_scale, 1);

    volatile tt_l1_ptr uint32_t* dbi0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lbi);
    volatile tt_l1_ptr uint32_t* dbi1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lbi + 1024u);
    for (uint32_t c = 0; c < 16u; ++c) dbi0[c] = par[c];
    for (uint32_t c = 0; c < 8u; ++c) dbi1[c] = par[16u + c];
#if STRATA_CB_SINKHORN_BIAS
    strata::store_done(dbi1 + 7u);
#endif
    cb_push_back(cb_bias, 1);
}
