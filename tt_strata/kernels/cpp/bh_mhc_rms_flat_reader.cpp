// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore multicore Reader for GLM-5.3 4-stream MHC RMSNorm + Flatten.
// Pairs directly with wave4 fast_rmsnorm_compute.cpp + fast_rmsnorm_writer.cpp!
// Input:  hyper_4xh [1, 1, 4, H] BF16 TILE (KT = H/32 tiles; rows 0..3 live = 128 B face0 + 128 B face1)
// Output: flat_n    [1, 1, 1, 4*H] BF16 TILE (4*KT tiles; tile s*KT + k has row 0 = normalized stream s, tile k)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_MHC_FLAT_ONES || STRATA_CB_MHC_FLAT_PACK)
#include "strata_store_done.h"
#endif

namespace fmhc {

constexpr uint32_t BF_TILE = 2048;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace fmhc

void kernel_main() {
    constexpr uint32_t KT_H = get_compile_time_arg_val(0);   // H / 32 (e.g. 128)
    constexpr uint32_t HC = get_compile_time_arg_val(1);     // 4
    constexpr uint32_t NP = get_compile_time_arg_val(2);     // (HC * KT_H + 31) / 32 (e.g. 16)
    constexpr auto x_args = TensorAccessorArgs<3>();

    constexpr uint32_t cb_pack = 0, cb_xown = 1, cb_scr = 3, cb_one = 4;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);

    // 1. Ones BF16 tile in cb_one
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
#if STRATA_CB_MHC_FLAT_ONES
    strata::store_done(op + 511u);
#endif
    cb_push_back(cb_one, 1);

    // 2. Reserve & zero cb_pack (NP) and cb_xown (n_own)
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_pack, NP);
    const uint32_t lp = get_write_ptr(cb_pack);
    fmhc::zero_bytes(z, lp, NP * fmhc::BF_TILE);

    cb_reserve_back(cb_xown, n_own);
    const uint32_t lx = get_write_ptr(cb_xown);
    fmhc::zero_bytes(z, lx, n_own * fmhc::BF_TILE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);

    // 3. Read rows 0..HC-1 of all KT_H tiles (each face strip = HC*32 B = 128 B, 64B-aligned!)
    constexpr uint32_t FACE_BYTES = HC * 32u;  // 128 B for HC=4
    constexpr uint32_t STRIDE_BYTES = 2u * FACE_BYTES;  // 256 B/tile
    const auto x_acc = TensorAccessor(x_args, x_addr, fmhc::BF_TILE);
    for (uint32_t k = 0; k < KT_H; ++k) {
        const uint64_t xa = x_acc.get_noc_addr(k);
        noc_async_read(xa, lscr + k * STRIDE_BYTES, FACE_BYTES);
        noc_async_read(xa + 512u, lscr + k * STRIDE_BYTES + FACE_BYTES, FACE_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 4. Scatter (s, k) -> logical flat tile t = s * KT_H + k into cb_pack and cb_xown
    for (uint32_t s = 0; s < HC; ++s) {
        for (uint32_t k = 0; k < KT_H; ++k) {
            const uint32_t t = s * KT_H + k;
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = pt * fmhc::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = pt * fmhc::BF_TILE + (fl + 1u) * 512u + fr * 32u;

            const volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lscr + k * STRIDE_BYTES + s * 32u);
            const volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lscr + k * STRIDE_BYTES + FACE_BYTES + s * 32u);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_l);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_r);
            for (uint32_t j = 0; j < 8u; ++j) {
                dl[j] = sl[j];
                dr[j] = sr[j];
            }
            if (t >= t0 && t < t0 + n_own) {
                const uint32_t own_off = (t - t0) * fmhc::BF_TILE;
                volatile tt_l1_ptr uint32_t* xl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lx + own_off);
                volatile tt_l1_ptr uint32_t* xr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lx + own_off + 512u);
                for (uint32_t j = 0; j < 8u; ++j) {
                    xl[j] = sl[j];
                    xr[j] = sr[j];
                }
            }
        }
    }

#if STRATA_CB_MHC_FLAT_PACK
    if constexpr (HC * KT_H > 0u) {
        constexpr uint32_t last = HC * KT_H - 1u;
        if (last >= t0 && last - t0 < n_own) {
            strata::store_done(lx + (last - t0) * fmhc::BF_TILE + 540u);
        } else {
            constexpr uint32_t right_face = (last & 31u) < 16u ? 1u : 3u;
            strata::store_done(lp + (last >> 5) * fmhc::BF_TILE + right_face * 512u + (last & 15u) * 32u + 28u);
        }
    }
#endif
    cb_push_back(cb_pack, NP);
    cb_push_back(cb_xown, n_own);
}
