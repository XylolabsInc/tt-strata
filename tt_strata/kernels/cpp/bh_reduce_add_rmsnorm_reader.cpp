// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Fused (Reduce4 or Single) + Residual Add + RMSNorm Reader.
// Modes:
//   DO_NORM=1, N_CHIPS=1: x_new = x_res + y0;                     h_norm = rms_norm(x_new, w, eps)
//   DO_NORM=1, N_CHIPS=4: x_new = x_res + y0 + y1 + y2 + y3;      h_norm = rms_norm(x_new, w, eps)
//   DO_NORM=0, N_CHIPS=4: y_sum = y0 + y1 + y2 + y3               (L1 reduce4)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_RAR_OWN || STRATA_CB_RAR_ONES || STRATA_CB_RAR_NORM_INPUTS)
#include "strata_store_done.h"
#endif

namespace brar {

constexpr uint32_t BF_TILE = 2048;

#if (STRATA_CB_RAR_OWN || STRATA_CB_RAR_NORM_INPUTS)
inline uint32_t right_row_last_word(uint32_t row) {
    const uint32_t face = (row & 16u) ? 3u : 1u;
    return (row >> 5) * BF_TILE + face * 512u + (row & 15u) * 32u + 28u;
}
#endif

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

#if (STRATA_CB_RAR_OWN || STRATA_CB_RAR_NORM_INPUTS)
template <typename Word>
#define STRATA_CB_RAR_PACK_WORD Word
#define STRATA_CB_RAR_PACK_ROWS(enabled) pack_rows_to_dense<STRATA_CB_VOLATILE(enabled) uint32_t>
#else
#define STRATA_CB_RAR_PACK_WORD uint32_t
#define STRATA_CB_RAR_PACK_ROWS(enabled) pack_rows_to_dense
#endif
inline void pack_rows_to_dense(uint32_t src_base, uint32_t dst_base, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base + i * 128u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base + i * 128u + 64u);
        tt_l1_ptr STRATA_CB_RAR_PACK_WORD* dl = reinterpret_cast<tt_l1_ptr STRATA_CB_RAR_PACK_WORD*>(dst_base + off_l);
        tt_l1_ptr STRATA_CB_RAR_PACK_WORD* dr = reinterpret_cast<tt_l1_ptr STRATA_CB_RAR_PACK_WORD*>(dst_base + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
}
#undef STRATA_CB_RAR_PACK_WORD

}  // namespace brar

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr uint32_t N_CHIPS = get_compile_time_arg_val(2);  // 1 or 4
    constexpr bool DO_NORM = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(4) != 0;
    constexpr bool PACKED = get_compile_time_arg_val(5) != 0;
    constexpr auto y_args = TensorAccessorArgs<6>();
    constexpr auto x_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_xall = 0;   // NP tiles (x_res packed for all KT, when DO_NORM && HAS_RES)
    constexpr uint32_t cb_yall = 1;   // N_CHIPS * NP tiles (y[c] packed for all KT, when DO_NORM)
    constexpr uint32_t cb_xown = 2;   // nd tiles (x_res packed for n_own, when HAS_RES)
    constexpr uint32_t cb_yown = 3;   // N_CHIPS * nd tiles (y[c] packed for n_own)
    constexpr uint32_t cb_w    = 4;   // nd tiles (gamma packed for n_own, when DO_NORM)
    constexpr uint32_t cb_one  = 5;   // 1 ones tile (when DO_NORM)
    constexpr uint32_t cb_scr  = 6;   // scratch buffer

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t nd = (n_own + 31u) >> 5;

    const auto y_acc = TensorAccessor(y_args, y_addr, brar::BF_TILE);
    const auto x_acc = TensorAccessor(x_args, x_addr, brar::BF_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64);

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);

    if constexpr (!DO_NORM) {
        // Fast reduce4 (+ optional residual add) on n_own tiles ONLY!
        const uint32_t lyscr = lscr;
        const uint32_t lxscr = lyscr + N_CHIPS * n_own * 128u;
        for (uint32_t c = 0; c < N_CHIPS; ++c) {
            const uint32_t base_c = lyscr + c * n_own * 128u;
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t t = t0 + i;
                const uint32_t page = PACKED ? c * ((KT + 31u) >> 5) + (t >> 5) : c * KT + t;
                const uint32_t off = PACKED ? ((t & 16u) * 64u + (t & 15u) * 32u) : 0u;
                const uint64_t ya = y_acc.get_noc_addr(page) + off;
                noc_async_read(ya, base_c + i * 128u, 32);
                noc_async_read(ya + 512u, base_c + i * 128u + 64u, 32);
            }
        }
        if constexpr (HAS_RES) {
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint64_t xa = x_acc.get_noc_addr(t0 + i);
                noc_async_read(xa, lxscr + i * 128u, 32);
                noc_async_read(xa + 512u, lxscr + i * 128u + 64u, 32);
            }
        }
        const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
        cb_reserve_back(cb_yown, N_CHIPS * nd);
        const uint32_t lyo = get_write_ptr(cb_yown);
        brar::zero_bytes(z, lyo, N_CHIPS * nd * brar::BF_TILE);
        uint32_t lxo = 0;
        if constexpr (HAS_RES) {
            cb_reserve_back(cb_xown, nd);
            lxo = get_write_ptr(cb_xown);
            brar::zero_bytes(z, lxo, nd * brar::BF_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t c = 0; c < N_CHIPS; ++c) {
            brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_OWN)(
                lyscr + c * n_own * 128u, lyo + c * nd * brar::BF_TILE, n_own);
        }
        if constexpr (HAS_RES) {
            brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_OWN)(lxscr, lxo, n_own);
        }
#if STRATA_CB_RAR_OWN
        if (n_own > 0u) {
            const uint32_t last_base = HAS_RES ? lxo : lyo + (N_CHIPS - 1u) * nd * brar::BF_TILE;
            strata::store_done(last_base + brar::right_row_last_word(n_own - 1u));
        }
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_yown, N_CHIPS * nd);
        if constexpr (HAS_RES) cb_push_back(cb_xown, nd);
        return;
    }

    // DO_NORM == true: read ALL KT row-0 slices of y[0..N_CHIPS-1] + x_res + n_own gamma weights!
    const uint32_t lyscr = lscr;
    const uint32_t lxscr = lyscr + N_CHIPS * KT * 128u;
    const uint32_t lwscr = lxscr + (HAS_RES ? KT * 128u : 0u);

    for (uint32_t c = 0; c < N_CHIPS; ++c) {
        const uint32_t base_c = lyscr + c * KT * 128u;
        for (uint32_t t = 0; t < KT; ++t) {
            const uint64_t ya = y_acc.get_noc_addr(c * KT + t);
            noc_async_read(ya, base_c + t * 128u, 32);
            noc_async_read(ya + 512u, base_c + t * 128u + 64u, 32);
        }
    }
    if constexpr (HAS_RES) {
        for (uint32_t t = 0; t < KT; ++t) {
            const uint64_t xa = x_acc.get_noc_addr(t);
            noc_async_read(xa, lxscr + t * 128u, 32);
            noc_async_read(xa + 512u, lxscr + t * 128u + 64u, 32);
        }
    }
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64);
    }

    // Build ones tile & zero dense CBs while NOC reads are in flight
    cb_reserve_back(cb_one, 1);
    STRATA_CB_VOLATILE(STRATA_CB_RAR_ONES) tt_l1_ptr uint32_t* op =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_ONES) tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) op[i] = 0x3F803F80u;
#if STRATA_CB_RAR_ONES
    strata::store_done(op + 511u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_one, 1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_yall, N_CHIPS * NP);
    const uint32_t lya = get_write_ptr(cb_yall);
    brar::zero_bytes(z, lya, N_CHIPS * NP * brar::BF_TILE);

    uint32_t lxa = 0, lxo = 0;
    if constexpr (HAS_RES) {
        cb_reserve_back(cb_xall, NP);
        lxa = get_write_ptr(cb_xall);
        brar::zero_bytes(z, lxa, NP * brar::BF_TILE);

        cb_reserve_back(cb_xown, nd);
        lxo = get_write_ptr(cb_xown);
        brar::zero_bytes(z, lxo, nd * brar::BF_TILE);
    }
    cb_reserve_back(cb_yown, N_CHIPS * nd);
    const uint32_t lyo = get_write_ptr(cb_yown);
    brar::zero_bytes(z, lyo, N_CHIPS * nd * brar::BF_TILE);

    cb_reserve_back(cb_w, nd);
    const uint32_t lw = get_write_ptr(cb_w);
    brar::zero_bytes(z, lw, nd * brar::BF_TILE);

    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t c = 0; c < N_CHIPS; ++c) {
        const uint32_t base_c = lyscr + c * KT * 128u;
        brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_NORM_INPUTS)(base_c, lya + c * NP * brar::BF_TILE, KT);
        brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_NORM_INPUTS)(
            base_c + t0 * 128u, lyo + c * nd * brar::BF_TILE, n_own);
    }
    if constexpr (HAS_RES) {
        brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_NORM_INPUTS)(lxscr, lxa, KT);
        brar::STRATA_CB_RAR_PACK_ROWS(STRATA_CB_RAR_NORM_INPUTS)(lxscr + t0 * 128u, lxo, n_own);
    }
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = dt * brar::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = dt * brar::BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sw = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
        STRATA_CB_VOLATILE(STRATA_CB_RAR_NORM_INPUTS) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_NORM_INPUTS) tt_l1_ptr uint32_t*>(lw + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_RAR_NORM_INPUTS) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RAR_NORM_INPUTS) tt_l1_ptr uint32_t*>(lw + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sw[q];
            dr[q] = sw[8u + q];
        }
    }

#if STRATA_CB_RAR_NORM_INPUTS
    if (n_own > 0u) {
        strata::store_done(lw + brar::right_row_last_word(n_own - 1u));
    } else if constexpr (KT > 0u) {
        const uint32_t last_base = HAS_RES ? lxa : lya + (N_CHIPS - 1u) * NP * brar::BF_TILE;
        strata::store_done(last_base + brar::right_row_last_word(KT - 1u));
    }
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_yall, N_CHIPS * NP);
    if constexpr (HAS_RES) {
        cb_push_back(cb_xall, NP);
        cb_push_back(cb_xown, nd);
    }
    cb_push_back(cb_yown, N_CHIPS * nd);
    cb_push_back(cb_w, nd);
}
#undef STRATA_CB_RAR_PACK_ROWS
