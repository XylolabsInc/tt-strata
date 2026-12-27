// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Generalized multi-core batched FWHT-128 (+ optional SmoothQuant inv_sxd[ids]) for Blackhole.
#include <cstdint>

constexpr uint32_t BF_TILE = 2048;

#if !defined(STRATA_FWHT_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#include "strata_store_done.h"

namespace sfwht {

inline uint32_t row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
}

inline void copy32(uint32_t dst, uint32_t src) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        d[i] = s[i];
    }
}

inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace sfwht
#endif

#if defined(STRATA_FWHT_READER)

void kernel_main() {
    constexpr bool HAS_SXD = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t BLOCKS_PER_E = get_compile_time_arg_val(1);
    constexpr uint32_t K_EXP = get_compile_time_arg_val(2);
    constexpr bool IDS32 = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t SXD_PAGE = get_compile_time_arg_val(4);  // I * 2 (up to 4096 B)
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto h_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sxd_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<sxd_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_in = 0, cb_h128 = 1, cb_sxd = 2, cb_scr = 4;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h128_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sxd_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t start_blk = get_arg_val<uint32_t>(a++);
    const uint32_t n_blk = get_arg_val<uint32_t>(a++);  // <= 16

    const auto x_acc = TensorAccessor(x_args, x_addr, BF_TILE);
    const auto h_acc = TensorAccessor(h_args, h128_addr, BF_TILE);
    const auto sxd_acc = TensorAccessor(sxd_args, sxd_addr, SXD_PAGE);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch (28 pages = 57344 B): [0..63] ids, [128..37000] 16*4*576 B xrow, [37120..57344] inv_sxd rows (up to 4 * 4096 B!)
    cb_reserve_back(cb_scr, 28);
    const uint32_t scr_base = get_write_ptr(cb_scr);
    const uint32_t ids_l1 = scr_base;
    const uint32_t xrow_l1 = scr_base + 128u;
    const uint32_t sxd_base_l1 = scr_base + 37120u;

    cb_reserve_back(cb_h128, 16);
    const uint32_t h_ptr = get_write_ptr(cb_h128);
    for (uint32_t t = 0; t < 16; ++t) {
        noc_async_read_page(t, h_acc, h_ptr + t * BF_TILE);
    }

    cb_reserve_back(cb_in, 4);
    const uint32_t in_ptr = get_write_ptr(cb_in);
    sfwht::zero_l1(z, in_ptr, 4u * BF_TILE);

    uint32_t sxd_ptr = 0;
    if constexpr (HAS_SXD) {
        cb_reserve_back(cb_sxd, 4);
        sxd_ptr = get_write_ptr(cb_sxd);
        sfwht::zero_l1(z, sxd_ptr, 4u * BF_TILE);
        noc_async_read(ids_acc.get_noc_addr(0), ids_l1, 64);
    }

    for (uint32_t rr = 0; rr < n_blk; ++rr) {
        const uint32_t gr = start_blk + rr;
        const uint32_t dst_row = xrow_l1 + rr * (4u * 576u);
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_read(x_acc.get_noc_addr(gr * 4u + c), dst_row + c * 576u, 576u);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_h128, 16);

    uint32_t s0 = 0;
    if constexpr (HAS_SXD) {
        const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
        const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
        s0 = start_blk / BLOCKS_PER_E;
        const uint32_t s1 = (start_blk + n_blk - 1u) / BLOCKS_PER_E;
        for (uint32_t s = s0; s <= s1 && s < K_EXP; ++s) {
            const uint32_t e_raw = IDS32 ? ids32[s] : ids16[s];
            const uint32_t e = (e_raw == 0xFFFFu) ? 0u : e_raw;
            noc_async_read_page(e, sxd_acc, sxd_base_l1 + (s - s0) * SXD_PAGE);
        }
    }

    for (uint32_t rr = 0; rr < n_blk; ++rr) {
        const uint32_t ro = sfwht::row_off(rr);
        const uint32_t src_row = xrow_l1 + rr * (4u * 576u);
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t dst_t = in_ptr + c * BF_TILE;
            sfwht::copy32(dst_t + ro, src_row + c * 576u);
            sfwht::copy32(dst_t + ro + 512u, src_row + c * 576u + 512u);
        }
    }
#if STRATA_CB_FWHT_INPUT
    if (n_blk > 0u) strata::store_done(in_ptr + 3u * BF_TILE + sfwht::row_off(n_blk - 1u) + 540u);
#endif
    cb_push_back(cb_in, 4);

    if constexpr (HAS_SXD) {
        noc_async_read_barrier();
        for (uint32_t rr = 0; rr < n_blk; ++rr) {
            const uint32_t gr = start_blk + rr;
            const uint32_t ro = sfwht::row_off(rr);
            const uint32_t s = gr / BLOCKS_PER_E;
            const uint32_t b = gr % BLOCKS_PER_E;
            const uint32_t sbase = sxd_base_l1 + (s - s0) * SXD_PAGE + b * 256u;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t dst_s = sxd_ptr + c * BF_TILE;
                sfwht::copy32(dst_s + ro, sbase + c * 64u);
                sfwht::copy32(dst_s + ro + 512u, sbase + c * 64u + 32u);
            }
        }
#if STRATA_CB_FWHT_SXD
        if (n_blk > 0u) strata::store_done(sxd_ptr + 3u * BF_TILE + sfwht::row_off(n_blk - 1u) + 540u);
#endif
        cb_push_back(cb_sxd, 4);
    }
}

#elif defined(STRATA_FWHT_COMPUTE)

#include "strata_compat.h"

void kernel_main() {
    constexpr bool HAS_SXD = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t cb_in = 0, cb_h128 = 1, cb_sxd = 2, cb_hs = 3, cb_out = 16;

    cb_wait_front(cb_h128, 16);
    if constexpr (!HAS_SXD) {
        sm_ops::mm_init(cb_in, cb_h128, cb_out, 4, 1, 4);
    } else {
        sm_ops::mm_init(cb_hs, cb_h128, cb_out, 4, 1, 4);
    }

    uint32_t mm_in = cb_in;
    if constexpr (HAS_SXD) {
        reconfig_data_format(cb_in, cb_sxd);
        pack_reconfig_data_format(cb_hs);
        sm_ops::mul_init(cb_in, cb_sxd);
        cb_wait_front(cb_in, 4);
        cb_wait_front(cb_sxd, 4);
        cb_reserve_back(cb_hs, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) {
            mul_tiles(cb_in, cb_sxd, c, c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) {
            pack_tile(c, cb_hs);
        }
        tile_regs_release();
        cb_push_back(cb_hs, 4);
        sm_ops::pop(cb_in, 4);
        sm_ops::pop(cb_sxd, 4);
        mm_in = cb_hs;
        reconfig_data_format(cb_h128, cb_hs);
        pack_reconfig_data_format(cb_out);
        sm_ops::mm_init_short(cb_hs, cb_h128, 4, 1, 4);
    }

    cb_wait_front(mm_in, 4);
    cb_reserve_back(cb_out, 4);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        matmul_block(mm_in, cb_h128, k, k * 4u, 0, 0, 4, 1, 4);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) {
        pack_tile(c, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, 4);
    sm_ops::pop(mm_in, 4);
    sm_ops::pop(cb_h128, 16);
}

#elif defined(STRATA_FWHT_WRITER)

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_wscr = 5, cb_out = 16;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_blk = get_arg_val<uint32_t>(1);
    const uint32_t n_blk = get_arg_val<uint32_t>(2);
    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_wscr, 16);
    const uint32_t wscr = get_write_ptr(cb_wscr);
    sfwht::zero_l1(z, wscr, 16u * BF_TILE);
    noc_async_read_barrier();

    cb_wait_front(cb_out, 4);
    const uint32_t out_ptr = get_read_ptr(cb_out);
    for (uint32_t base_r = 0; base_r < n_blk; base_r += 4u) {
        const uint32_t cnt = (n_blk - base_r < 4u) ? (n_blk - base_r) : 4u;
        for (uint32_t dr = 0; dr < cnt; ++dr) {
            const uint32_t rr = base_r + dr;
            const uint32_t gr = start_blk + rr;
            const uint32_t ro = sfwht::row_off(rr);
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t src_t = out_ptr + c * BF_TILE;
                const uint32_t dst_t = wscr + (dr * 4u + c) * BF_TILE;
                sfwht::copy32(dst_t, src_t + ro);
                sfwht::copy32(dst_t + 512u, src_t + ro + 512u);
                strata::store_done(dst_t + 540u);
                noc_async_write_page(gr * 4u + c, y_acc, dst_t);
            }
        }
        noc_async_write_barrier();
    }
    cb_pop_front(cb_out, 4);
}

#endif
