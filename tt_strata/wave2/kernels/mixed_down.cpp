// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// strata_moe_dn_mckp_batch.cpp: Batched 32-row mixed S2_K + S3_K down_proj kernel for Blackhole prefill.
//
// Reads the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 mixed S2_K/S3_K down_proj DRAM layout as decode!
// Wave 2 adaptation: IT=40/48/64, compact scale tails and shared S2_K/S3_K tail words.

#include <cstdint>
#include "mixed_layout.h"

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t U32_TILE = 4096;

constexpr uint32_t CODEC_S2K = 2;
constexpr uint32_t CODEC_S3K = 3;

constexpr uint32_t cb_h = 0;
constexpr uint32_t cb_code = 4;
constexpr uint32_t cb_wu = 5;
constexpr uint32_t cb_s = 6;
constexpr uint32_t cb_wdeq = 7;
constexpr uint32_t cb_acc = 8;
constexpr uint32_t cb_meta = 10;
constexpr uint32_t cb_scr = 11;
constexpr uint32_t cb_wscr = 12;
constexpr uint32_t cb_out = 16;

#if !defined(STRATA_BMDN_COMPUTE)
#include "api/dataflow/dataflow_api.h"

namespace smdn_m {
inline void read_dram_chunked(uint32_t bank, uint32_t src_off, uint32_t dst_l1, uint32_t bytes, uint32_t vc) {
    constexpr uint32_t MAX_REQ = 16384u;
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t len = (rem > MAX_REQ) ? MAX_REQ : rem;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src_off + off), dst_l1 + off, len, noc_index, vc);
        off += len;
    }
}
}  // namespace smdn_m
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_BMDN_READER)

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);      // 64
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(1);  // 2
    constexpr uint32_t BANKS = get_compile_time_arg_val(2);   // 8
    constexpr auto h_args = TensorAccessorArgs<3>();
    constexpr auto meta_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t N_FULL16 = IT / 16u;  // 4

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t coff = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t bcols = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, 64u);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = scr;
    const uint32_t desc_l1 = scr + 128u;
    const uint32_t dm_l1 = scr + 256u;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];

    cb_reserve_back(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* mp0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
    mp0[0] = n_buckets;
    mp0[1] = ncols;
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_meta, 1);

    if (n_buckets == 0u || ncols == 0u) return;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1, 128u);
        cb_reserve_back(cb_h, IT);
        const uint32_t h_ptr = get_write_ptr(cb_h);
        for (uint32_t t = 0; t < IT; ++t) {
            noc_async_read_page(b * IT + t, h_acc, h_ptr + t * BF_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(cb_h, IT);

        const uint32_t e = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1)[0];
        noc_async_read(meta_acc.get_noc_addr(e * BANKS + bank), dm_l1, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* dm = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(dm_l1);
        const uint32_t codec = dm[0];
        const uint32_t wbase = dn_addr + dm[1];
        const uint32_t sbase = dn_addr + dm[2];
        const uint32_t hbase = dn_addr + dm[3];

        cb_reserve_back(cb_meta, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = codec;
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_meta, 1);

        // Expand the compact G64 scale faces directly in the reserved L1 tiles.
        constexpr uint32_t GROUPS = IT / 2u;
        constexpr uint32_t FULL16 = IT / 16u;
        constexpr uint32_t FULL32 = IT / 32u;
        constexpr uint32_t REM = IT % 16u;
        constexpr uint32_t BLOCKS = (IT + 15u) / 16u;
        static_assert(IT == 40u || IT == 48u || IT == 64u);
        cb_reserve_back(cb_s, MAX_NC);
        const uint32_t scales_dst = get_write_ptr(cb_s);
        volatile tt_l1_ptr uint32_t* scales_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scales_dst);
        for (uint32_t j = 0; j < MAX_NC * BF_TILE / 4u; ++j) scales_words[j] = 0u;
        for (uint32_t c = 0; c < ncols; ++c) {
            const uint32_t src = sbase + (coff + c) * GROUPS * 64u;
            const uint32_t dst = scales_dst + c * BF_TILE;
            constexpr uint32_t FIRST = GROUPS < 16u ? GROUPS : 16u;
            smdn_m::read_dram_chunked(bank, src, dst, FIRST * 32u, vc);
            smdn_m::read_dram_chunked(bank, src + FIRST * 32u, dst + 512u, FIRST * 32u, vc);
            if constexpr (GROUPS > 16u) {
                smdn_m::read_dram_chunked(bank, src + 1024u, dst + 1024u, (GROUPS - 16u) * 32u, vc);
                smdn_m::read_dram_chunked(bank, src + 1024u + (GROUPS - 16u) * 32u, dst + 1536u, (GROUPS - 16u) * 32u, vc);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_s, MAX_NC);

        // One normalized 16-tile packet per block. Shifts select shared tail
        // lanes in L1, preserving the original DRAM bytes and bank addresses.
        for (uint32_t c = 0; c < ncols; ++c) {
            const uint32_t gc = coff + c;
            for (uint32_t q = 0; q < BLOCKS; ++q) {
                const auto ref = wave2::code_word<IT>(gc, bcols, q);
                cb_reserve_back(cb_code, 3);
                const uint32_t dst = get_write_ptr(cb_code);
                const uint32_t lo_dst = dst + (codec == CODEC_S3K ? U32_TILE : 0u);
                smdn_m::read_dram_chunked(bank, wbase + ref.low_index * U32_TILE, lo_dst, U32_TILE, vc);
                if (codec == CODEC_S3K) {
                    smdn_m::read_dram_chunked(bank, hbase + ref.high_index * U32_TILE, dst, U32_TILE, vc);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* lp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo_dst);
                volatile tt_l1_ptr uint32_t* hp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                for (uint32_t j = 0; j < 1024u; ++j) {
                    lp[j] = lp[j] >> ref.low_shift;
                    if (codec == CODEC_S3K) hp[j] = hp[j] >> ref.high_shift;
                }
                asm volatile("fence" ::: "memory");
                cb_push_back(cb_code, 3);
            }
        }
    }
}

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_BMDN_WRITER)

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr auto y_args = TensorAccessorArgs<1>();
    constexpr auto hdr_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gcol0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);

    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);

    cb_reserve_back(cb_wscr, 1);
    const uint32_t hdr_l1 = get_write_ptr(cb_wscr);
    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    if (n_buckets == 0u || ncols == 0u) return;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        cb_wait_front(cb_out, ncols);
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_write_page(b * HT + gcol0 + c, y_acc, rd + c * BF_TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, ncols);
    }
}

// ============================================================================
// 3. Compute
// ============================================================================
#elif defined(STRATA_BMDN_COMPUTE)

#include "strata_compat.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int K0, int CNT>
inline void smdn_m_s2k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);
    TTI_SFPLOADI(6, 0, 0xC040);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        if constexpr (CNT >= 1) { constexpr int sh0 = 30 - 2 * K0; TTI_SFPSHFT(sh0, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1); }
        if constexpr (CNT >= 2) { constexpr int sh1 = 30 - 2 * (K0 + 1); TTI_SFPSHFT(sh1, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2); }
        if constexpr (CNT >= 3) { constexpr int sh2 = 30 - 2 * (K0 + 2); TTI_SFPSHFT(sh2, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3); }
        if constexpr (CNT >= 4) { constexpr int sh3 = 30 - 2 * (K0 + 3); TTI_SFPSHFT(sh3, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4); }
        if constexpr (CNT >= 5) { constexpr int sh4 = 30 - 2 * (K0 + 4); TTI_SFPSHFT(sh4, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5); }
        if constexpr (CNT >= 6) { constexpr int sh5 = 30 - 2 * (K0 + 5); TTI_SFPSHFT(sh5, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6); }
        sfpi::dst_reg++;
    }
}

template <int K0, int H0, int CNT>
inline void smdn_m_s3k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);
    TTI_SFPLOADI(6, 0, 0xC0E0);
    TTI_SFPLOADI(7, 0, 0x4100);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 64 * 1);
        if constexpr (CNT >= 1) { constexpr int slo = 30 - 2 * K0, shi = 31 - H0; TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2); }
        if constexpr (CNT >= 2) { constexpr int slo = 30 - 2 * (K0 + 1), shi = 31 - (H0 + 1); TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3); }
        if constexpr (CNT >= 3) { constexpr int slo = 30 - 2 * (K0 + 2), shi = 31 - (H0 + 2); TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4); }
        if constexpr (CNT >= 4) { constexpr int slo = 30 - 2 * (K0 + 3), shi = 31 - (H0 + 3); TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5); }
        if constexpr (CNT >= 5) { constexpr int slo = 30 - 2 * (K0 + 4), shi = 31 - (H0 + 4); TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6); }
        if constexpr (CNT >= 6) { constexpr int slo = 30 - 2 * (K0 + 5), shi = 31 - (H0 + 5); TTI_SFPSHFT(slo, 4, 0, 5); TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1); TTI_SFPCAST(0, 0, 0); TTI_SFPMAD(0, 5, 6, 0, 0); TTI_SFPSHFT(shi, 3, 2, 5); TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1); TTI_SFPCAST(2, 2, 0); TTI_SFPMAD(2, 7, 0, 1, 0); TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7); }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace smdn_mc {

#define SMDN_M_UPARAMS_RC(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::RC, ##__VA_ARGS__)

template <int K0, int CNT>
ALWI void run_s2k() { MATH((SMDN_M_UPARAMS_RC((ckernel::sfpu::smdn_m_s2k_pass<K0, CNT>), 0))); }

template <int K0, int H0, int CNT>
ALWI void run_s3k() { MATH((SMDN_M_UPARAMS_RC((ckernel::sfpu::smdn_m_s3k_pass<K0, H0, CNT>), 0))); }

ALWI void unpack_s2k_to_wu() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<6, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<12, 4>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 4); tile_regs_wait(); for (uint32_t j = 1; j <= 4; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 4);
}

template <int HBASE>
ALWI void unpack_s3k_to_wu(uint32_t lo_slot) {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<0, HBASE + 0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<6, HBASE + 6, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<12, HBASE + 12, 4>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 4); tile_regs_wait(); for (uint32_t j = 2; j <= 5; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 4);
}

template <uint32_t IT, uint32_t COUNT = 16u>
ALWI void scale_and_mm_16(uint32_t q, uint32_t col_c, bool acc_l1) {
    const uint32_t g_base = q * 8u;
    reconfig_data_format(cb_wu, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(cb_wu, cb_s);
    cb_wait_front(cb_wu, 16);
    // Always reserve/push/pop a full 16-tile window on cb_wdeq (size 16) so
    // rd_ptr and wr_ptr stay at 0 across columns and buckets when COUNT < 16
    // (e.g. IT=40 REM=8); otherwise pack_tile on the next column overflows cb_wdeq into cb_acc.
    cb_reserve_back(cb_wdeq, 16);
    for (uint32_t k0 = 0; k0 < COUNT; k0 += 8u) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 8u; ++j) {
            mul_tiles_bcast_rows(cb_wu, cb_s, k0 + j, col_c, j, g_base + ((k0 + j) >> 1));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wdeq);
        tile_regs_release();
    }
    cb_push_back(cb_wdeq, 16);
    sm_ops::pop(cb_wu, 16);

    reconfig_data_format(cb_wdeq, cb_h);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_h, cb_wdeq, 1, IT);
    cb_wait_front(cb_wdeq, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < COUNT; ++k) {
        sm_ops::lofi_mm(cb_h, cb_wdeq, q * 16u + k, k, 1, IT);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(acc_l1 ? 1 : 0);
    pack_tile<true>(0, cb_acc, col_c);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    sm_ops::pop(cb_wdeq, 16);
}

}  // namespace smdn_mc

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);      // 64
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(1);  // 2
    constexpr uint32_t N_FULL16 = IT / 16u;                   // 4

    sm_ops::mm_init(cb_h, cb_wdeq, cb_acc, 1, 1, IT);

    cb_wait_front(cb_meta, 1);
    const uint32_t n_buckets = read_tile_value(cb_meta, 0, 0);
    const uint32_t ncols = read_tile_value(cb_meta, 0, 1);
    sm_ops::pop(cb_meta, 1);

    if (n_buckets == 0u || ncols == 0u) return;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        cb_wait_front(cb_meta, 1);
        const uint32_t codec = read_tile_value(cb_meta, 0, 0);
        sm_ops::pop(cb_meta, 1);

        cb_wait_front(cb_h, IT);
        cb_wait_front(cb_s, MAX_NC);
        cb_reserve_back(cb_acc, MAX_NC);

        constexpr uint32_t FULL16 = IT / 16u;
        constexpr uint32_t REM = IT % 16u;
        constexpr uint32_t BLOCKS = (IT + 15u) / 16u;
        for (uint32_t c = 0; c < ncols; ++c) {
            for (uint32_t q = 0; q < BLOCKS; ++q) {
                cb_wait_front(cb_code, 3);
                if (codec == CODEC_S2K) smdn_mc::unpack_s2k_to_wu();
                else smdn_mc::unpack_s3k_to_wu<0>(1);
                sm_ops::pop(cb_code, 3);
                if constexpr (REM != 0u) {
                    if (q == FULL16) smdn_mc::scale_and_mm_16<IT, REM>(q, c, q > 0u);
                    else smdn_mc::scale_and_mm_16<IT>(q, c, q > 0u);
                } else {
                    smdn_mc::scale_and_mm_16<IT>(q, c, q > 0u);
                }
            }
        }

        sm_ops::pop(cb_s, MAX_NC);
        sm_ops::pop(cb_h, IT);
        cb_push_back(cb_acc, MAX_NC);

        // Convert FP32 cb_acc[0..ncols-1] -> BF16 cb_out[0..ncols-1]!
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_out);
        sm_ops::copy_init(cb_acc);
        cb_wait_front(cb_acc, MAX_NC);
        cb_reserve_back(cb_out, ncols);
        tile_regs_acquire();
        for (uint32_t c = 0; c < ncols; ++c) copy_tile(cb_acc, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < ncols; ++c) pack_tile(c, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_acc, MAX_NC);
    }
}

#endif
