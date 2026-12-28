// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core Reader for FPU/SFPU Sinkhorn reduce supporting up to 32 partial rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

static inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t N_PART = get_compile_time_arg_val(0);
    static_assert(N_PART > 0u && N_PART <= 32u);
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

    // Reserve 2 scratch pages (8 KiB): [0..4095] holds up to 32 partial rows, [4096..4223] holds params.
    cb_reserve_back(cb_scr, 2);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t part_l1 = scr;
    const uint32_t param_l1 = scr + 4096u;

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

    // 1) cb_part: pack N_PART rows of 32 FP32 into Faces 0/1 (rows 0..15) and Faces 2/3 (rows 16..31).
    const volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(part_l1);
    for (uint32_t r = 0; r < N_PART; ++r) {
        const volatile tt_l1_ptr uint32_t* row = pt + r * 32u;
        const uint32_t face_base = (r < 16u) ? 0u : 2048u;
        const uint32_t fr = r & 15u;
        volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + face_base + fr * 64u);
        volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + face_base + 1024u + fr * 64u);
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = row[c];
            d1[c] = row[16u + c];
        }
    }
    constexpr uint32_t last_r = N_PART - 1u;
    constexpr uint32_t last_face_base = (last_r < 16u) ? 0u : 2048u;
    strata::store_done(lp + last_face_base + 1024u + (last_r & 15u) * 64u + 60u);
    cb_push_back(cb_part, 1);

    // 2) cb_one: row 0 cols 0..N_PART-1 = 1.0f across Face 0 (cols 0..15) and Face 1 (cols 16..31).
    volatile tt_l1_ptr uint32_t* do0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo);
    constexpr uint32_t n_lo = (N_PART < 16u) ? N_PART : 16u;
    for (uint32_t c = 0; c < n_lo; ++c) do0[c] = 0x3F800000u;
    if constexpr (N_PART > 16u) {
        volatile tt_l1_ptr uint32_t* do1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo + 1024u);
        for (uint32_t c = 0; c < N_PART - 16u; ++c) do1[c] = 0x3F800000u;
        strata::store_done(do1 + (N_PART - 17u));
    } else {
        strata::store_done(do0 + (N_PART - 1u));
    }
    cb_push_back(cb_one, 1);

    // 3) cb_bcast: row 24 (Face 2 row 8 cols 0..15, Face 3 row 8 cols 0..7) = inv_n_bits.
    volatile tt_l1_ptr uint32_t* db2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb + 2048u + 8u * 64u);
    volatile tt_l1_ptr uint32_t* db3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb + 3072u + 8u * 64u);
    for (uint32_t c = 0; c < 16u; ++c) db2[c] = inv_n_bits;
    for (uint32_t c = 0; c < 8u; ++c) db3[c] = inv_n_bits;
    strata::store_done(db3 + 7u);
    cb_push_back(cb_bcast, 1);

    // 4) cb_scale & cb_bias from params_rm.
    const volatile tt_l1_ptr uint32_t* par = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(param_l1);
    const uint32_t pre_s = par[24], post_s = par[25], comb_s = par[26];
    volatile tt_l1_ptr uint32_t* ds0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls);
    volatile tt_l1_ptr uint32_t* ds1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ls + 1024u);
    for (uint32_t c = 0; c < 4u; ++c) ds0[c] = pre_s;
    for (uint32_t c = 4u; c < 8u; ++c) ds0[c] = post_s;
    for (uint32_t c = 8u; c < 16u; ++c) ds0[c] = comb_s;
    for (uint32_t c = 0; c < 8u; ++c) ds1[c] = comb_s;
    strata::store_done(ds1 + 7u);
    cb_push_back(cb_scale, 1);

    volatile tt_l1_ptr uint32_t* dbi0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lbi);
    volatile tt_l1_ptr uint32_t* dbi1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lbi + 1024u);
    for (uint32_t c = 0; c < 16u; ++c) dbi0[c] = par[c];
    for (uint32_t c = 0; c < 8u; ++c) dbi1[c] = par[16u + c];
    strata::store_done(dbi1 + 7u);
    cb_push_back(cb_bias, 1);
}
