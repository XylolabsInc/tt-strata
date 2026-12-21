// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Dual-NOC zero-copy direct-to-dense Fused Reduce4 + Residual Add + RMSNorm Reader (NOC0).
// Reads y0, y1, x_res (all L1 INTERLEAVED BF16 TILE) directly into NP dense tiles with ZERO /110 divisions
// and ZERO CPU pack_rows_to_dense copy!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace rar2_r {

constexpr uint32_t BF_TILE = 2048;

inline uint64_t next_l1_addr(uint32_t base_addr, uint32_t& bank, uint32_t& boff) {
    const uint64_t a = get_noc_addr_from_bank_id<false>(bank, base_addr + boff);
    if (++bank == NUM_L1_BANKS) {
        bank = 0;
        boff += BF_TILE;
    }
    return a;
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

}  // namespace rar2_r

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);

    constexpr uint32_t cb_y0 = 0;
    constexpr uint32_t cb_y1 = 1;
    constexpr uint32_t cb_x  = 2;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_y0, NP);
    cb_reserve_back(cb_y1, NP);
    cb_reserve_back(cb_x, NP);

    if constexpr (get_compile_time_arg_val(2) != 0) {
        uint32_t bank = 0, offset = 0;
        for (uint32_t cb = cb_y0; cb <= cb_y1; ++cb) {
            for (uint32_t t = 0; t < NP; ++t) {
                noc_async_read(rar2_r::next_l1_addr(y_addr, bank, offset),
                               get_write_ptr(cb) + t * rar2_r::BF_TILE, rar2_r::BF_TILE);
            }
        }
    } else {
        rar2_r::read_vec_direct<KT, NP, 0u>(y_addr, get_write_ptr(cb_y0), z);
        rar2_r::read_vec_direct<KT, NP, KT>(y_addr, get_write_ptr(cb_y1), z);
    }
    rar2_r::read_vec_direct<KT, NP, 0u>(x_addr, get_write_ptr(cb_x), z);

    noc_async_read_barrier();

    cb_push_back(cb_y0, NP);
    cb_push_back(cb_y1, NP);
    cb_push_back(cb_x, NP);
}
