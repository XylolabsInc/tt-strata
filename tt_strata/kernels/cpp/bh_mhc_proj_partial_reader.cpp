// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 16- or 32-core Reader for GLM-5.3 algebraic MHC (proj_raw + partial_sum_sq).
// Supports K_PER = 8 (16 cores, 32 rows) or K_PER = 4 (32 cores, 16 rows + zero-pad rows 16..31).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_MHC_PARTIAL_ONES || STRATA_CB_MHC_PARTIAL_HPACK || STRATA_CB_MHC_PARTIAL_H)
#include "strata_store_done.h"
#endif

void kernel_main() {
    constexpr uint32_t KT_H = get_compile_time_arg_val(0);   // H / 32 (e.g. 128)
    constexpr uint32_t HC = get_compile_time_arg_val(1);     // 4
    constexpr uint32_t K_PER = get_compile_time_arg_val(2);  // 8 or 4 (HC * K_PER <= 32, K_PER % 4 == 0)
    constexpr uint32_t W_TILE = get_compile_time_arg_val(3); // 1088 (BFP8) or 2048 (BF16)
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_h = 0, cb_w = 1, cb_hpack = 2, cb_one = 3, cb_scr = 4;
    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t FACE_BYTES = HC * 32u;       // 128 B
    constexpr uint32_t STRIDE_BYTES = 2u * FACE_BYTES;  // 256 B

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, W_TILE);

    // 1. Issue all K_PER reads of hyper[k0..k0+K_PER-1] (only rows 0..HC-1 = 256 B/tile!)
    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);
    for (uint32_t j = 0; j < K_PER; ++j) {
        const uint64_t ha = h_acc.get_noc_addr(k0 + j);
        noc_async_read(ha, lscr + j * STRIDE_BYTES, FACE_BYTES);
        noc_async_read(ha + 512u, lscr + j * STRIDE_BYTES + FACE_BYTES, FACE_BYTES);
    }

    // 2. While hyper reads are in flight, fill cb_one (1.0f BF16), zero cb_h (8 tiles) and cb_hpack (if HC*K_PER < 32)
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512u; ++i) {
        op[i] = 0x3F803F80u;
    }
#if STRATA_CB_MHC_PARTIAL_ONES
    strata::store_done(op + 511u);
#endif
    cb_push_back(cb_one, 1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_h, 8);
    const uint32_t hb0 = get_write_ptr(cb_h);
    for (uint32_t off = 0; off < 8u * BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (8u * BF_TILE - off < MEM_ZEROS_SIZE) ? (8u * BF_TILE - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, hb0 + off, n);
    }

    cb_reserve_back(cb_hpack, 1);
    const uint32_t lhp = get_write_ptr(cb_hpack);
    if constexpr (HC * K_PER < 32u) {
        for (uint32_t off = 0; off < BF_TILE; off += MEM_ZEROS_SIZE) {
            const uint32_t n = (BF_TILE - off < MEM_ZEROS_SIZE) ? (BF_TILE - off) : MEM_ZEROS_SIZE;
            noc_async_read(z, lhp + off, n);
        }
    }

    noc_async_read_barrier();
    invalidate_l1_cache();

    // 3. Pack all HC * K_PER rows into ONE 32x32 tile cb_hpack for FPU sum_sq!
    for (uint32_t s = 0; s < HC; ++s) {
        for (uint32_t j = 0; j < K_PER; ++j) {
            const uint32_t row = s * K_PER + j;
            const uint32_t fl = (row < 16u) ? 0u : 2u;
            const uint32_t fr = row & 15u;
            const uint32_t* sl = reinterpret_cast<const uint32_t*>(lscr + j * STRIDE_BYTES + s * 32u);
            const uint32_t* sr = reinterpret_cast<const uint32_t*>(lscr + j * STRIDE_BYTES + FACE_BYTES + s * 32u);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lhp + fl * 512u + fr * 32u);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lhp + (fl + 1u) * 512u + fr * 32u);
            for (uint32_t q = 0; q < 8u; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
    }
#if STRATA_CB_MHC_PARTIAL_HPACK
    if constexpr (HC * K_PER > 0u) {
        constexpr uint32_t last_row = HC * K_PER - 1u;
        constexpr uint32_t right_face = last_row < 16u ? 1u : 3u;
        strata::store_done(lhp + right_face * 512u + (last_row & 15u) * 32u + 28u);
    }
#endif
    cb_push_back(cb_hpack, 1);

    // 4. Stream HC * K_PER tiles in batches of 4 into cb_h + cb_w (pipelined NOC reads!)
    uint32_t slot = 0;
    for (uint32_t s = 0; s < HC; ++s) {
        for (uint32_t j = 0; j < K_PER; j += 4u) {
            if (slot > 0u) {
                cb_reserve_back(cb_h, 4);
            }
            cb_reserve_back(cb_w, 4);
            const uint32_t lh = get_write_ptr(cb_h);
            const uint32_t lw = get_write_ptr(cb_w);
            for (uint32_t u = 0; u < 4u; ++u) {
                const uint32_t jj = j + u;
                noc_async_read_tile(s * KT_H + k0 + jj, w_acc, lw + u * W_TILE);
                const uint32_t* sl = reinterpret_cast<const uint32_t*>(lscr + jj * STRIDE_BYTES + s * 32u);
                const uint32_t* sr = reinterpret_cast<const uint32_t*>(lscr + jj * STRIDE_BYTES + FACE_BYTES + s * 32u);
                volatile tt_l1_ptr uint32_t* hl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lh + u * BF_TILE);
                volatile tt_l1_ptr uint32_t* hr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lh + u * BF_TILE + 512u);
                for (uint32_t q = 0; q < 8u; ++q) {
                    hl[q] = sl[q];
                    hr[q] = sr[q];
                }
            }
            noc_async_read_barrier();
#if STRATA_CB_MHC_PARTIAL_H
            strata::store_done(lh + 3u * BF_TILE + 540u);
#endif
            cb_push_back(cb_h, 4);
            cb_push_back(cb_w, 4);
            slot += 4u;
        }
    }
}
