// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of dense_reader/fast_rmsnorm.py: single-row decode RMSNorm over [1, 1, 1, K] BF16 TILE.
// Issues 64-byte-aligned row-0 reads first so NOC latency overlaps CB setup, packs all KT row-0
// slices into NP = ceil(KT / 32) dense tiles in c_0, and packs this core's n_own rows into
// ND = ceil(n_own / 32) dense tiles in c_1 (optional gamma in c_2, optional residual in c_8).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (defined(STRATA_RMS_CLOSE) || STRATA_CB_RMS_ONES || STRATA_CB_RMS_PACK || STRATA_CB_RMS_OWN || \
    STRATA_CB_RMS_GAMMA || STRATA_CB_RMS_RESIDUAL)
#include "strata_store_done.h"
#endif

namespace frms {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

#if (STRATA_CB_RMS_PACK || STRATA_CB_RMS_OWN || STRATA_CB_RMS_GAMMA || STRATA_CB_RMS_RESIDUAL)
inline uint32_t right_row_last_word(uint32_t row, uint32_t tile_bytes = BF_TILE) {
    const uint32_t face = (row & 16u) ? 3u : 1u;
    const uint32_t row_end = face * 16u + (row & 15u) + 1u;
    return (row >> 5) * tile_bytes + row_end * (tile_bytes / 64u) - sizeof(uint32_t);
}
#endif

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace frms

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool HAS_W = get_compile_time_arg_val(2) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(3) != 0;
    constexpr bool RES_FP32 = get_compile_time_arg_val(4) != 0;
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_pack = 0, cb_xown = 1, cb_w = 2, cb_scr = 3, cb_one = 4, cb_res = 8;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t nd = (n_own + 31u) >> 5;

    // 1. Issue all input reads into c_3 immediately so NOC traffic overlaps CB zeroing & ones fill.
    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);
    const uint32_t lwscr = lscr + KT * 128u;
    const uint32_t lrscr = lwscr + (HAS_W ? n_own * 64u : 0u);

#ifdef STRATA_RMS_CLOSE
    constexpr auto index_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    const auto index = TensorAccessor(index_args, get_arg_val<uint32_t>(a++), 4u);
    const uint64_t src = index.get_noc_addr(0);
    const uint32_t at = lscr + ((static_cast<uint32_t>(src) - lscr) & 63u);
    noc_async_read(src, at, 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const bool close = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at) < STRATA_RMS_CLOSE;
    cb_reserve_back(18, 1);
    auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18));
    flag[0] = close;
    strata::store_done(flag);
    cb_push_back(18, 1);
    if (!close) return;
#endif
    const auto x_acc = TensorAccessor(x_args, x_addr, frms::BF_TILE);
    for (uint32_t t = 0; t < KT; ++t) {
#ifdef STRATA_RMS_OFFSET
        const uint64_t xa = x_acc.get_noc_addr(STRATA_RMS_OFFSET + t);
#else
        const uint64_t xa = x_acc.get_noc_addr(t);
#endif
        noc_async_read(xa, lscr + t * 128u, 32);
        noc_async_read(xa + 512u, lscr + t * 128u + 64u, 32);
    }
    if constexpr (HAS_W) {
        const auto w_acc = TensorAccessor(w_args, w_addr, 64);
        for (uint32_t i = 0; i < n_own; ++i) {
            noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64);
        }
    }
    if constexpr (HAS_RES) {
        constexpr uint32_t rt = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
        constexpr uint32_t rf1 = RES_FP32 ? 1024u : 512u;
        constexpr uint32_t rlen = RES_FP32 ? 64u : 32u;
        const auto res_acc = TensorAccessor(res_args, res_addr, rt);
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint64_t ra = res_acc.get_noc_addr(t0 + i);
            noc_async_read(ra, lrscr + i * 128u, rlen);
            noc_async_read(ra + rf1, lrscr + i * 128u + 64u, rlen);
        }
    }

    // 2. While reads are in flight, build ones tile in c_4 and zero the compact dense CBs.
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
#if STRATA_CB_RMS_ONES
    strata::store_done(op + 511u);
#endif
    cb_push_back(cb_one, 1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_pack, NP);
    const uint32_t lp = get_write_ptr(cb_pack);
    frms::zero_bytes(z, lp, NP * frms::BF_TILE);

    cb_reserve_back(cb_xown, nd);
    const uint32_t lx = get_write_ptr(cb_xown);
    frms::zero_bytes(z, lx, nd * frms::BF_TILE);

    uint32_t lw = 0;
    if constexpr (HAS_W) {
        cb_reserve_back(cb_w, nd);
        lw = get_write_ptr(cb_w);
        frms::zero_bytes(z, lw, nd * frms::BF_TILE);
    }

    uint32_t lres = 0;
    if constexpr (HAS_RES) {
        constexpr uint32_t rt = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
        cb_reserve_back(cb_res, nd);
        lres = get_write_ptr(cb_res);
        frms::zero_bytes(z, lres, nd * rt);
    }

    noc_async_read_barrier();
    invalidate_l1_cache();

    // 3. Pack KT row-0 slices into c_0 (NP dense tiles) for reduction.
    for (uint32_t t = 0; t < KT; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * frms::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u + 64u);
        STRATA_CB_VOLATILE(STRATA_CB_RMS_PACK) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_PACK) tt_l1_ptr uint32_t*>(lp + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_RMS_PACK) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_PACK) tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
#if STRATA_CB_RMS_PACK
    if constexpr (KT > 0u) strata::store_done(lp + frms::right_row_last_word(KT - 1u));
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_pack, NP);

    // 4. Pack this core's n_own rows into ND dense tiles in c_1 (and c_2 / c_8).
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t t = t0 + i;
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * 128u + 64u);
        STRATA_CB_VOLATILE(STRATA_CB_RMS_OWN) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_OWN) tt_l1_ptr uint32_t*>(lx + off_l);
        STRATA_CB_VOLATILE(STRATA_CB_RMS_OWN) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_OWN) tt_l1_ptr uint32_t*>(lx + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
#if STRATA_CB_RMS_OWN
    if (n_own > 0u) strata::store_done(lx + frms::right_row_last_word(n_own - 1u));
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_xown, nd);

    if constexpr (HAS_W) {
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t dt = i >> 5;
            const uint32_t r = i & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
            const tt_l1_ptr uint32_t* sw = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
            STRATA_CB_VOLATILE(STRATA_CB_RMS_GAMMA) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_GAMMA) tt_l1_ptr uint32_t*>(lw + off_l);
            STRATA_CB_VOLATILE(STRATA_CB_RMS_GAMMA) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_GAMMA) tt_l1_ptr uint32_t*>(lw + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sw[q];
                dr[q] = sw[8 + q];
            }
        }
#if STRATA_CB_RMS_GAMMA
        if (n_own > 0u) strata::store_done(lw + frms::right_row_last_word(n_own - 1u));
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_w, nd);
    }

    if constexpr (HAS_RES) {
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t dt = i >> 5;
            const uint32_t r = i & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            if constexpr (RES_FP32) {
                const uint32_t off_l = dt * frms::FP32_TILE + fl * 1024u + fr * 64u;
                const uint32_t off_r = dt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u + 64u);
                STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t*>(lres + off_l);
                STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t*>(lres + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            } else {
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u + 64u);
                STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t* dl =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t*>(lres + off_l);
                STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t* dr =
            reinterpret_cast<STRATA_CB_VOLATILE(STRATA_CB_RMS_RESIDUAL) tt_l1_ptr uint32_t*>(lres + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
        }
#if STRATA_CB_RMS_RESIDUAL
        if (n_own > 0u) {
            constexpr uint32_t tile_bytes = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
            strata::store_done(lres + frms::right_row_last_word(n_own - 1u, tile_bytes));
        }
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_res, nd);
    }
}
