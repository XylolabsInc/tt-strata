// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Dual-NOC zero-copy Fused Reduce4 + Residual Add + RMSNorm Writer (NOC1).
// Phase A (parallel with Reader NOC0): reads y2, y3 directly into dense CBs + w_norm + builds cb_one.
// Phase B (overlapped with Compute steps 2-4): zeros wscr, unpacks & writes x_new as soon as cb_out_x is ready,
// then unpacks & writes h_norm with ZERO /110 divisions!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#include "strata_store_done.h"

namespace rar2_w {

constexpr uint32_t BF_TILE = 2048;

inline uint64_t next_l1_addr(uint32_t base_addr, uint32_t& bank, uint32_t& boff) {
    const uint64_t a = get_noc_addr_from_bank_id<false>(bank, base_addr + boff);
    if (++bank == NUM_L1_BANKS) {
        bank = 0;
        boff += BF_TILE;
    }
    return a;
}

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <uint32_t KT, uint32_t NP>
inline void zero_tail(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * BF_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            noc_async_read(z, last + rem * 32u, (16u - rem) * 32u);
            noc_async_read(z, last + 512u + rem * 32u, (16u - rem) * 32u);
        }
        noc_async_read(z, last + 1024u, 1024u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        noc_async_read(z, last + 1024u + rem2 * 32u, (16u - rem2) * 32u);
        noc_async_read(z, last + 1536u + rem2 * 32u, (16u - rem2) * 32u);
    }
}

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_vec_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z) {
    uint32_t bank = TILE0 % NUM_L1_BANKS;
    uint32_t boff = (TILE0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t t = 0; t < KT; ++t) {
        const uint64_t a = next_l1_addr(base_addr, bank, boff);
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        noc_async_read(a, dst_base + off_l, 32u);
        noc_async_read(a + 512u, dst_base + off_r, 32u);
    }
    zero_tail<KT, NP>(z, dst_base);
}

inline void unpack_write_l1(uint32_t rd, uint32_t lscr, uint32_t out_addr, uint32_t t0, uint32_t n_own) {
    const uint32_t r0 = t0 & 31u;
    uint32_t bank = t0 % NUM_L1_BANKS;
    uint32_t boff = (t0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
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
        const uint64_t oa = next_l1_addr(out_addr, bank, boff);
        noc_async_write(dst, oa, BF_TILE);
    }
}

}  // namespace rar2_w

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr auto w_args = TensorAccessorArgs<3>();

    constexpr uint32_t cb_y2 = 3, cb_y3 = 4, cb_w = 5, cb_one = 6;
    constexpr uint32_t cb_out_x = 16, cb_out_h = 17, cb_wscr = 18;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t ox_addr = get_arg_val<uint32_t>(2);
    const uint32_t oh_addr = get_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(4);
    const uint32_t n_own = get_arg_val<uint32_t>(5);
    const uint32_t r0 = t0 & 31u;

    const auto w_acc = TensorAccessor(w_args, w_addr, 64u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Phase A: read y2, y3 directly into dense CBs + read n_own 64B gamma rows into scratch + build cb_one
    cb_reserve_back(cb_y2, NP);
    cb_reserve_back(cb_y3, NP);
    cb_reserve_back(cb_wscr, 2u * n_own + 1u);
    const uint32_t lscr_x = get_write_ptr(cb_wscr);
    const uint32_t lscr_h = lscr_x + n_own * rar2_w::BF_TILE;
    const uint32_t lwscr  = lscr_h + n_own * rar2_w::BF_TILE;

    if constexpr (get_compile_time_arg_val(2) != 0) {
        uint32_t bank = (2u * NP) % NUM_L1_BANKS;
        uint32_t offset = (2u * NP / NUM_L1_BANKS) * rar2_w::BF_TILE;
        for (uint32_t cb = cb_y2; cb <= cb_y3; ++cb) {
            for (uint32_t t = 0; t < NP; ++t) {
                noc_async_read(rar2_w::next_l1_addr(y_addr, bank, offset),
                               get_write_ptr(cb) + t * rar2_w::BF_TILE, rar2_w::BF_TILE);
            }
        }
    } else {
        rar2_w::read_vec_direct<KT, NP, 2u * KT>(y_addr, get_write_ptr(cb_y2), z);
        rar2_w::read_vec_direct<KT, NP, 3u * KT>(y_addr, get_write_ptr(cb_y3), z);
    }
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64u);
    }

    // Build cb_one while y2, y3, w reads are in flight!
    cb_reserve_back(cb_one, 1);
    {
        STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_ONES) tt_l1_ptr uint32_t* op =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_ONES) tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 512; ++i) op[i] = 0x3F803F80u;
    }
#if STRATA_CB_RAR_V2_ONES
    strata::store_done(get_write_ptr(cb_one) + rar2_w::BF_TILE - 4u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_one, 1);

    noc_async_read_barrier();
    // Unblock Compute Step 1 immediately!
    cb_push_back(cb_y2, NP);
    cb_push_back(cb_y3, NP);

    // Pack tiny n_own gamma weights into cb_w while Compute runs Step 1-3, and zero output staging!
    cb_reserve_back(cb_w, 1);
    const uint32_t lw = get_write_ptr(cb_w);
    noc_async_read(z, lw, rar2_w::BF_TILE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sw = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
        STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_GAMMA) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_GAMMA) tt_l1_ptr uint32_t*>(lw + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_GAMMA) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_V2_GAMMA) tt_l1_ptr uint32_t*>(lw + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sw[q];
            dr[q] = sw[8u + q];
        }
    }
#if STRATA_CB_RAR_V2_GAMMA
    if (n_own > 0u) {
        const uint32_t last = r0 + n_own - 1u;
        const uint32_t right_face = last < 16u ? 1u : 3u;
        strata::store_done(lw + right_face * 512u + (last & 15u) * 32u + 28u);
    }
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_w, 1);

    // Zero output staging tiles while Compute finishes Steps 1-3!
    rar2_w::zero_bytes(z, lscr_x, 2u * n_own * rar2_w::BF_TILE);
    noc_async_read_barrier();

    // Pipelined x_new writeback (ready right after Compute Step 1!)
    cb_wait_front(cb_out_x, 1);
    invalidate_l1_cache();
    rar2_w::unpack_write_l1(get_read_ptr(cb_out_x), lscr_x, ox_addr, t0, n_own);
    cb_pop_front(cb_out_x, 1);

    // h_norm writeback (ready after Compute Step 4!)
    cb_wait_front(cb_out_h, 1);
    invalidate_l1_cache();
    rar2_w::unpack_write_l1(get_read_ptr(cb_out_h), lscr_h, oh_addr, t0, n_own);
    noc_async_write_barrier();
    cb_pop_front(cb_out_h, 1);
}
