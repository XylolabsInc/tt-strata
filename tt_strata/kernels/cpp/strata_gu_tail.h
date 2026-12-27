// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// KT=24, four output tiles per bank. After the first sixteen K tiles,
// pack_strata_bank_codes stores two 8-tile columns per low word and
// four per high word. One normal 16-tile unpack gives both columns.
#if defined(STRATA_GU_READER) || defined(STRATA_BMGU_READER)
inline void read_gu_tail_pairs(uint32_t bank, uint32_t vc, uint32_t codec, uint32_t wbase, uint32_t hbase) {
    for (uint32_t pair = 0; pair < 2u; ++pair) {
        cb_reserve_back(cb_code, 3);
        uint32_t dst = get_write_ptr(cb_code);
        if (codec == CODEC_S3K) {
            // Two high words cover the first 16 tiles of all four columns.
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + 2u * U32_TILE),
                           dst, U32_TILE, noc_index, vc);
            dst += U32_TILE;
        }
        const uint32_t src = wbase + (4u + pair) * U32_TILE;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
        noc_async_read_barrier();
        cb_push_back(cb_code, 3);
    }
}
#else
template <bool FAST_UNPACK = false>
ALWI void unpack_gu_tail_pair(uint32_t codec, uint32_t pair) {
    cb_wait_front(cb_code, 3);
    if constexpr (FAST_UNPACK) {
        if (codec == CODEC_S2K) unpack_s2k_to_wu_fast();
        else if (pair == 0u) unpack_s3k_to_wu_fast<0>(1);
        else unpack_s3k_to_wu_fast<16>(1);
    } else {
        if (codec == CODEC_S2K) unpack_s2k_to_wu();
        else if (pair == 0u) unpack_s3k_to_wu<0>(1);
        else unpack_s3k_to_wu<16>(1);
    }
    sm_ops::pop(cb_code, 3);
}

template <uint32_t X, uint32_t W, uint32_t ACC>
ALWI void accumulate_gu_tail_pair(uint32_t first_col) {
    reconfig_data_format(W, X);
    pack_reconfig_data_format(ACC);
    sm_ops::lofi_mm_init(X, W, 1, 24);
    cb_wait_front(W, 16);
    for (uint32_t col = 0; col < 2u; ++col) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 8u; ++k) {
            sm_ops::lofi_mm(X, W, 16u + k, col * 8u + k, 1, 24);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(1);
        pack_tile<true>(0, ACC, first_col + col);
        pack_reconfig_l1_acc(0);
        tile_regs_release();
    }
    sm_ops::pop(W, 16);
}
#endif
