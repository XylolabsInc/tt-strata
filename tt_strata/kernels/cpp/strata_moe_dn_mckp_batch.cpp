// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// strata_moe_dn_mckp_batch.cpp: Batched 32-row mixed S2_K + S3_K down_proj kernel for Blackhole prefill.
//
// Reads the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 mixed S2_K/S3_K down_proj DRAM layout as decode!
// Targets GLM-5.3-Flash (H=4096 HT=128, I=2048 IT=64 N_FULL16=4 NP=1, 8 banks x 10 cores = 80 cores).

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t U32_TILE = 4096;
constexpr uint32_t BFP8_TB = 1088;

constexpr uint32_t CODEC_S2K = 2;
constexpr uint32_t CODEC_S3K = 3;
constexpr uint32_t CODEC_S15_5TRIT = 4;
constexpr uint32_t S15_5TRIT_TB = 208;

constexpr uint32_t cb_h = 0;
constexpr uint32_t cb_code = 4;
constexpr uint32_t cb_wu = 5;
constexpr uint32_t cb_wu_s15 = 13;
constexpr uint32_t cb_s = 6;
constexpr uint32_t cb_wdeq = 7;
constexpr uint32_t cb_acc = 8;
constexpr uint32_t cb_meta = 10;
constexpr uint32_t cb_scr = 11;
constexpr uint32_t cb_wscr = 12;
constexpr uint32_t cb_out = 16;

#if !defined(STRATA_BMDN_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_BMDN_COMPACT_SCALES || STRATA_CB_BMDN_BUCKETS || STRATA_CB_BMDN_BUCKET_META || \
    STRATA_CB_BMDN_5TRIT_FULL || STRATA_CB_BMDN_5TRIT_TAIL)
#include "strata_store_done.h"
#endif

namespace smdn_m {
inline void copy_words(uint32_t dst, uint32_t src, uint32_t nwords) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < nwords; ++i) d[i] = s[i];
}
inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}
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
inline void unpack_compact_scales(uint32_t src_l1, uint32_t dst_cb, uint32_t cols, uint32_t r_act) {
    const uint32_t tile_bytes = r_act * 64u;
    if (r_act <= 16u) {
        const uint32_t strip_b = r_act * 32u;
        const uint32_t strip_w = r_act * 8u;
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t s = src_l1 + c * tile_bytes;
            const uint32_t d = dst_cb + c * BF_TILE;
            copy_words(d, s, strip_w);
            copy_words(d + 512u, s + strip_b, strip_w);
        }
    } else {
        const uint32_t rem_r = r_act - 16u;
        const uint32_t rem_b = rem_r * 32u;
        const uint32_t rem_w = rem_r * 8u;
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t s = src_l1 + c * tile_bytes;
            const uint32_t d = dst_cb + c * BF_TILE;
            copy_words(d, s, 128u);
            copy_words(d + 512u, s + 512u, 128u);
            copy_words(d + 1024u, s + 1024u, rem_w);
            copy_words(d + 1536u, s + 1024u + rem_b, rem_w);
        }
    }
#if STRATA_CB_BMDN_COMPACT_SCALES
    if (cols > 0u && r_act > 0u) {
        const uint32_t row = r_act - 1u;
        const uint32_t right = row < 16u ? 512u : 1536u;
        strata::store_done(dst_cb + (cols - 1u) * BF_TILE + right + (row & 15u) * 32u + 28u);
    }
#endif
}
inline void init_s15_bfp8_lut(volatile tt_l1_ptr uint8_t* lut) {
    static constexpr uint8_t kM[3] = {0xC0u, 0x00u, 0x40u};
    uint32_t idx = 0u;
    for (uint32_t d4 = 0u; d4 < 3u; ++d4)
        for (uint32_t d3 = 0u; d3 < 3u; ++d3)
            for (uint32_t d2 = 0u; d2 < 3u; ++d2)
                for (uint32_t d1 = 0u; d1 < 3u; ++d1)
                    for (uint32_t d0 = 0u; d0 < 3u; ++d0) {
                        lut[idx * 5u + 0u] = kM[d0];
                        lut[idx * 5u + 1u] = kM[d1];
                        lut[idx * 5u + 2u] = kM[d2];
                        lut[idx * 5u + 3u] = kM[d3];
                        lut[idx * 5u + 4u] = kM[d4];
                        ++idx;
                    }
}
inline void unpack_s15_5trit_tile_to_bfp8(uint32_t src_addr, uint32_t dst_addr, const volatile tt_l1_ptr uint8_t* lut) {
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    constexpr uint32_t EXP_WORD = 0x7F7F7F7Fu;
#pragma GCC unroll 8
    for (uint32_t i = 0u; i < 16u; ++i) ep[i] = EXP_WORD;
    const volatile tt_l1_ptr uint8_t* src = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(src_addr);
    volatile tt_l1_ptr uint8_t* dst = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst_addr + 64u);
    uint32_t di = 0u;
    for (uint32_t si = 0u; si < 204u; ++si) {
        const volatile tt_l1_ptr uint8_t* p = lut + static_cast<uint32_t>(src[si]) * 5u;
        dst[di]      = p[0];
        dst[di + 1u] = p[1];
        dst[di + 2u] = p[2];
        dst[di + 3u] = p[3];
        dst[di + 4u] = p[4];
        di += 5u;
    }
    const volatile tt_l1_ptr uint8_t* p = lut + static_cast<uint32_t>(src[204u]) * 5u;
    dst[1020u] = p[0];
    dst[1021u] = p[1];
    dst[1022u] = p[2];
    dst[1023u] = p[3];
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
    constexpr uint32_t GT = get_compile_time_arg_val(3);      // 2 (G=64) or 4 (G=128)
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto meta_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t G_CNT = IT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t R_ACT_LAST = G_CNT - (NP - 1u) * 32u;
    constexpr uint32_t N_FULL16 = IT / 16u;
    constexpr uint32_t REM16 = IT % 16u;
    constexpr uint32_t N_FULL32 = IT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;
    constexpr uint32_t C_PER_LO = (REM16 > 0u) ? (16u / REM16) : 1u;
    constexpr uint32_t C_PER_HI = (REM16 > 0u) ? (32u / REM16) : 1u;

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
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 4);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = scr;
    const uint32_t desc_l1 = scr + 128u;
    const uint32_t dm_l1 = scr + 256u;
    const uint32_t scale_stg_l1 = scr + 1024u;
    volatile tt_l1_ptr uint8_t* const lut_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scr + 12288u);
    bool lut_ready = false;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];

    cb_reserve_back(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* mp0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
    mp0[0] = n_buckets;
    mp0[1] = ncols;
    mp0[2] = coff;
#if STRATA_CB_BMDN_BUCKETS
    strata::store_done(mp0 + 2u);
#else
    asm volatile("fence" ::: "memory");
#endif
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
#if STRATA_CB_BMDN_BUCKET_META
        strata::store_done(get_write_ptr(cb_meta));
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_meta, 1);

        // Scales: NP passes of <=32 groups, unpacking Fix-A compact tail pass when R_ACT_LAST < 32
        cb_reserve_back(cb_s, NP * MAX_NC);
        const uint32_t sp_base = get_write_ptr(cb_s);
        for (uint32_t pass = 0; pass < NP; ++pass) {
            const uint32_t pass_off = pass * bcols * BF_TILE;
            const uint32_t dst_pass = sp_base + pass * MAX_NC * BF_TILE;
            if (pass + 1u == NP && R_ACT_LAST < 32u) {
                const uint32_t rb = R_ACT_LAST * 64u;
                smdn_m::zero_l1(z, dst_pass, ncols * BF_TILE);
                smdn_m::read_dram_chunked(bank, sbase + pass_off + coff * rb, scale_stg_l1, ncols * rb, vc);
                noc_async_read_barrier();
                invalidate_l1_cache();
                smdn_m::unpack_compact_scales(scale_stg_l1, dst_pass, ncols, R_ACT_LAST);
#if !STRATA_CB_BMDN_COMPACT_SCALES
                asm volatile("fence" ::: "memory");
#endif
            } else {
                smdn_m::read_dram_chunked(bank, sbase + pass_off + coff * BF_TILE, dst_pass, ncols * BF_TILE, vc);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_s, NP * MAX_NC);

        const uint32_t lo_tail_base = wbase + N_FULL16 * bcols * U32_TILE;
        if (codec == CODEC_S2K) {
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t gc = coff + c;
                for (uint32_t q = 0; q < N_FULL16; ++q) {
                    cb_reserve_back(cb_code, 3);
                    const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
                }
                if constexpr (REM16 > 0u) {
                    cb_reserve_back(cb_code, 3);
                    const uint32_t src = lo_tail_base + (gc / C_PER_LO) * U32_TILE;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
                }
            }
        } else if (codec == CODEC_S15_5TRIT) {
            if (!lut_ready) {
                smdn_m::init_s15_bfp8_lut(lut_ptr);
                lut_ready = true;
            }
            const uint32_t slice_wbase = wbase + coff * IT * S15_5TRIT_TB;
            const uint32_t blk8_bytes = 8u * ncols * S15_5TRIT_TB;
            for (uint32_t c = 0; c < ncols; ++c) {
                for (uint32_t q = 0; q < N_FULL16; ++q) {
                    cb_reserve_back(cb_wu_s15, 16);
                    const uint32_t dst_wu = get_write_ptr(cb_wu_s15);
                    for (uint32_t h = 0; h < 2u; ++h) {
                        const uint32_t k_off = (q * 16u + h * 8u) * ncols * S15_5TRIT_TB;
                        smdn_m::read_dram_chunked(bank, slice_wbase + k_off, scale_stg_l1, blk8_bytes, vc);
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        for (uint32_t j = 0; j < 8u; ++j) {
                            smdn_m::unpack_s15_5trit_tile_to_bfp8(
                                scale_stg_l1 + (j * ncols + c) * S15_5TRIT_TB,
                                dst_wu + (h * 8u + j) * BFP8_TB,
                                lut_ptr);
                        }
                    }
#if STRATA_CB_BMDN_5TRIT_FULL
                    strata::store_done(dst_wu + 16u * BFP8_TB - 4u);
#else
                    asm volatile("fence" ::: "memory");
#endif
                    cb_push_back(cb_wu_s15, 16);
                }
                if constexpr (REM16 == 8u) {
                    const uint32_t k_off = (N_FULL16 * 16u) * ncols * S15_5TRIT_TB;
                    smdn_m::read_dram_chunked(bank, slice_wbase + k_off, scale_stg_l1, blk8_bytes, vc);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    cb_reserve_back(cb_wu_s15, 16);
                    const uint32_t dst_wu = get_write_ptr(cb_wu_s15);
                    for (uint32_t j = 0; j < 8u; ++j) {
                        smdn_m::unpack_s15_5trit_tile_to_bfp8(
                            scale_stg_l1 + (j * ncols + c) * S15_5TRIT_TB,
                            dst_wu + j * BFP8_TB,
                            lut_ptr);
                    }
#if STRATA_CB_BMDN_5TRIT_TAIL
                    strata::store_done(dst_wu + 8u * BFP8_TB - 4u);
#else
                    asm volatile("fence" ::: "memory");
#endif
                    cb_push_back(cb_wu_s15, 16);
                }
            }
        } else {
            const uint32_t h_half_base = hbase + N_FULL32 * bcols * U32_TILE;
            const uint32_t h_tail_base = h_half_base + (HAS_HALF16 ? ((bcols + 1u) / 2u) : 0u) * U32_TILE;
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t gc = coff + c;
                for (uint32_t h = 0; h < N_FULL32; ++h) {
                    cb_reserve_back(cb_code, 3);
                    const uint32_t dst = get_write_ptr(cb_code);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
                }
                if constexpr (HAS_HALF16) {
                    const uint32_t q_odd = 2u * N_FULL32;
                    cb_reserve_back(cb_code, 3);
                    const uint32_t dst = get_write_ptr(cb_code);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
                }
                if constexpr (REM16 > 0u) {
                    cb_reserve_back(cb_code, 3);
                    const uint32_t dst = get_write_ptr(cb_code);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_tail_base + (gc / C_PER_HI) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo_tail_base + (gc / C_PER_LO) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
                }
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

// Fast 8-tile in-place DST unpack + folded SFPSTORE (eliminates 7/8 SFPNOPs per row-group).
// Keep unrolling disabled to limit the instruction footprint. The next code shift
// separates the preceding MAD and store. The final store retains a NOP for that gap.
template <int K0>
inline void smdn_m_s2k_pass_fast8() {
    TTI_SFPLOADI(5, 0, 0x4000);
    TTI_SFPLOADI(6, 0, 0xC040);
    constexpr int sh0 = 30 - 2 * (K0 + 0);
    constexpr int sh1 = 30 - 2 * (K0 + 1);
    constexpr int sh2 = 30 - 2 * (K0 + 2);
    constexpr int sh3 = 30 - 2 * (K0 + 3);
    constexpr int sh4 = 30 - 2 * (K0 + 4);
    constexpr int sh5 = 30 - 2 * (K0 + 5);
    constexpr int sh6 = 30 - 2 * (K0 + 6);
    constexpr int sh7 = 30 - 2 * (K0 + 7);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        // k = 1 -> DST[1]
        TTI_SFPSHFT(sh1, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 2 -> DST[2] (store k=1)
        TTI_SFPSHFT(sh2, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 3 -> DST[3] (store k=2)
        TTI_SFPSHFT(sh3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 4 -> DST[4] (store k=3)
        TTI_SFPSHFT(sh4, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 5 -> DST[5] (store k=4)
        TTI_SFPSHFT(sh5, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 6 -> DST[6] (store k=5)
        TTI_SFPSHFT(sh6, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 7 -> DST[7] (store k=6)
        TTI_SFPSHFT(sh7, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 0 -> DST[0] last (store k=7)
        TTI_SFPSHFT(sh0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 0);
        sfpi::dst_reg++;
    }
}

// Fast 8-tile in-place DST unpack for S3_K (prefill: DST[0]=hi -> LReg[3], DST[1]=lo -> LReg[4]).
template <int K0, int H0>
inline void smdn_m_s3k_pass_fast8() {
    TTI_SFPLOADI(5, 0, 0x4000);
    TTI_SFPLOADI(6, 0, 0xC0E0);
    TTI_SFPLOADI(7, 0, 0x4100);
    constexpr int slo0 = 30 - 2 * (K0 + 0), shi0 = 31 - (H0 + 0);
    constexpr int slo1 = 30 - 2 * (K0 + 1), shi1 = 31 - (H0 + 1);
    constexpr int slo2 = 30 - 2 * (K0 + 2), shi2 = 31 - (H0 + 2);
    constexpr int slo3 = 30 - 2 * (K0 + 3), shi3 = 31 - (H0 + 3);
    constexpr int slo4 = 30 - 2 * (K0 + 4), shi4 = 31 - (H0 + 4);
    constexpr int slo5 = 30 - 2 * (K0 + 5), shi5 = 31 - (H0 + 5);
    constexpr int slo6 = 30 - 2 * (K0 + 6), shi6 = 31 - (H0 + 6);
    constexpr int slo7 = 30 - 2 * (K0 + 7), shi7 = 31 - (H0 + 7);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 64 * 1);
        // k = 2 -> DST[2]
        TTI_SFPSHFT(slo2, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi2, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 3 -> DST[3] (store k=2)
        TTI_SFPSHFT(slo3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi3, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 4 -> DST[4] (store k=3)
        TTI_SFPSHFT(slo4, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi4, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 5 -> DST[5] (store k=4)
        TTI_SFPSHFT(slo5, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi5, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 6 -> DST[6] (store k=5)
        TTI_SFPSHFT(slo6, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi6, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 7 -> DST[7] (store k=6)
        TTI_SFPSHFT(slo7, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi7, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 0 -> DST[0] (store k=7)
        TTI_SFPSHFT(slo0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi0, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        // k = 1 -> DST[1] last (store k=0)
        TTI_SFPSHFT(slo1, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 0);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi1, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1);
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

#ifdef TRISC_MATH
template <int K0>
static __attribute__((noinline)) void run_s2k_fast8_math() {
    SMDN_M_UPARAMS_RC((ckernel::sfpu::smdn_m_s2k_pass_fast8<K0>), 0);
}

template <int K0, int H0>
static __attribute__((noinline)) void run_s3k_fast8_math() {
    SMDN_M_UPARAMS_RC((ckernel::sfpu::smdn_m_s3k_pass_fast8<K0, H0>), 0);
}
#endif

template <int K0>
ALWI void run_s2k_fast8() { MATH((run_s2k_fast8_math<K0>())); }

template <int K0, int H0>
ALWI void run_s3k_fast8() { MATH((run_s3k_fast8_math<K0, H0>())); }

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

template <int K0>
ALWI void unpack_s2k_8_to_wu() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<K0 + 0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<K0 + 6, 2>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 10); tile_regs_wait(); for (uint32_t j = 1; j <= 2; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 10);
}

template <int K0, int H0>
ALWI void unpack_s3k_8_to_wu() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, 1, 1); run_s3k<K0 + 0, H0 + 0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait(); for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 6);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, 1, 1); run_s3k<K0 + 6, H0 + 6, 2>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 10); tile_regs_wait(); for (uint32_t j = 2; j <= 3; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 10);
}

static __attribute__((noinline)) void unpack_s2k_body_fast() {
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k_fast8<0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 8);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k_fast8<8>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 8);
}

ALWI void unpack_s2k_to_wu_fast() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    unpack_s2k_body_fast();
}

template <int HBASE>
static __attribute__((noinline)) void unpack_s3k_body_fast(uint32_t lo_slot) {
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k_fast8<0, HBASE + 0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 8);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k_fast8<8, HBASE + 8>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 8);
}

template <int HBASE>
ALWI void unpack_s3k_to_wu_fast(uint32_t lo_slot) {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    unpack_s3k_body_fast<HBASE>(lo_slot);
}

template <int K0>
ALWI void unpack_s2k_8_to_wu_fast() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k_fast8<K0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 16); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 16);
}

template <int K0, int H0>
ALWI void unpack_s3k_8_to_wu_fast() {
    reconfig_data_format_srca(cb_code); pack_reconfig_data_format(cb_wu); sm_ops::copy_init(cb_code);
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, 1, 1); run_s3k_fast8<K0, H0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 16); tile_regs_wait(); for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu); tile_regs_release(); cb_push_back(cb_wu, 16);
}

template <uint32_t IT, uint32_t MAX_NC, uint32_t GT = 2u, uint32_t CB_WU = cb_wu>
ALWI void scale_and_mm_8(uint32_t q, uint32_t col_c, bool acc_l1) {
    const uint32_t g0 = (q * 16u) / GT;
    const uint32_t pass = g0 >> 5;
    const uint32_t g_base = g0 & 31u;
    const uint32_t s_idx = pass * MAX_NC + col_c;
    reconfig_data_format(CB_WU, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(CB_WU, cb_s);
    cb_wait_front(CB_WU, 16);
    cb_reserve_back(cb_wdeq, 16);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 8u; ++j) {
        mul_tiles_bcast_rows(CB_WU, cb_s, j, s_idx, j, g_base + (j / GT));
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wdeq);
    tile_regs_release();
    cb_push_back(cb_wdeq, 16);
    sm_ops::pop(CB_WU, 16);

    reconfig_data_format(cb_wdeq, cb_h);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_h, cb_wdeq, 1, IT);
    cb_wait_front(cb_wdeq, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 8u; ++k) {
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

template <uint32_t IT, uint32_t MAX_NC, uint32_t GT = 2u, uint32_t CB_WU = cb_wu>
ALWI void scale_and_mm_16(uint32_t q, uint32_t col_c, bool acc_l1) {
    const uint32_t g0 = (q * 16u) / GT;
    const uint32_t pass = g0 >> 5;
    const uint32_t g_base = g0 & 31u;
    const uint32_t s_idx = pass * MAX_NC + col_c;
    reconfig_data_format(CB_WU, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(CB_WU, cb_s);
    cb_wait_front(CB_WU, 16);
    cb_reserve_back(cb_wdeq, 16);
    for (uint32_t k0 = 0; k0 < 16u; k0 += 8u) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 8u; ++j) {
            mul_tiles_bcast_rows(CB_WU, cb_s, k0 + j, s_idx, j, g_base + ((k0 + j) / GT));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wdeq);
        tile_regs_release();
    }
    cb_push_back(cb_wdeq, 16);
    sm_ops::pop(CB_WU, 16);

    reconfig_data_format(cb_wdeq, cb_h);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_h, cb_wdeq, 1, IT);
    cb_wait_front(cb_wdeq, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 16u; ++k) {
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

// Coalesced 32-tile scale + matmul over 32-page cb_wu & cb_wdeq (consumes contiguous 16-tile halves: zero wrap, bit-exact L1 acc).
template <uint32_t IT, uint32_t MAX_NC, uint32_t GT = 2u>
static __attribute__((noinline)) void scale_and_mm_32(uint32_t q_base, uint32_t col_c, bool acc_l1) {
    reconfig_data_format(cb_wu, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(cb_wu, cb_s);
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t q_cur = q_base + sub;
        const uint32_t g0 = (q_cur * 16u) / GT;
        const uint32_t pass = g0 >> 5;
        const uint32_t g_base = g0 & 31u;
        const uint32_t s_idx = pass * MAX_NC + col_c;

        cb_wait_front(cb_wu, 16);
        cb_reserve_back(cb_wdeq, 16);
        for (uint32_t k0 = 0; k0 < 16u; k0 += 8u) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 8u; ++j) {
                mul_tiles_bcast_rows(cb_wu, cb_s, k0 + j, s_idx, j, g_base + ((k0 + j) / GT));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wdeq);
            tile_regs_release();
        }
        cb_push_back(cb_wdeq, 16);
        sm_ops::pop(cb_wu, 16);
    }

    reconfig_data_format(cb_wdeq, cb_h);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_h, cb_wdeq, 1, IT);
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t q_cur = q_base + sub;
        cb_wait_front(cb_wdeq, 16);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 16u; ++k) {
            sm_ops::lofi_mm(cb_h, cb_wdeq, q_cur * 16u + k, k, 1, IT);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc((acc_l1 || sub > 0u) ? 1 : 0);
        pack_tile<true>(0, cb_acc, col_c);
        pack_reconfig_l1_acc(0);
        tile_regs_release();
        sm_ops::pop(cb_wdeq, 16);
    }
}

}  // namespace smdn_mc

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(1);
    constexpr uint32_t GT = get_compile_time_arg_val(2);
#if defined(STRATA_MCKP_FAST)
    constexpr uint32_t FAST_MODE = get_compile_time_arg_val(3);
#else
    constexpr uint32_t FAST_MODE = 0u;
#endif
    constexpr uint32_t UNPACK_BIT = 1u;
    constexpr uint32_t COALESCE_BIT = 2u;
    constexpr bool FAST_UNPACK = (FAST_MODE & UNPACK_BIT) != 0u;
    constexpr bool COALESCE_32 = (FAST_MODE & COALESCE_BIT) != 0u;
    constexpr uint32_t NP = ((IT / GT) + 31u) / 32u;
    constexpr uint32_t N_FULL16 = IT / 16u;
    constexpr uint32_t REM16 = IT % 16u;
    constexpr uint32_t N_FULL32 = IT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;

    sm_ops::mm_init(cb_h, cb_wdeq, cb_acc, 1, 1, IT);

    cb_wait_front(cb_meta, 1);
    const uint32_t n_buckets = read_tile_value(cb_meta, 0, 0);
    const uint32_t ncols = read_tile_value(cb_meta, 0, 1);
    const uint32_t coff = read_tile_value(cb_meta, 0, 2);
    sm_ops::pop(cb_meta, 1);

    if (n_buckets == 0u || ncols == 0u) return;

    for (uint32_t b = 0; b < n_buckets; ++b) {
        cb_wait_front(cb_meta, 1);
        const uint32_t codec = read_tile_value(cb_meta, 0, 0);
        sm_ops::pop(cb_meta, 1);

        cb_wait_front(cb_h, IT);
        cb_wait_front(cb_s, NP * MAX_NC);
        cb_reserve_back(cb_acc, MAX_NC);

        if (codec == CODEC_S2K) {
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t gc = coff + c;
                if constexpr (FAST_UNPACK) {
                    if constexpr (COALESCE_32) {
                        for (uint32_t q = 0; q < 2u * N_FULL32; q += 2u) {
                            reconfig_data_format_srca(cb_code);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(cb_code);

                            cb_wait_front(cb_code, 3);
                            smdn_mc::unpack_s2k_body_fast();
                            sm_ops::pop(cb_code, 3);

                            cb_wait_front(cb_code, 3);
                            smdn_mc::unpack_s2k_body_fast();
                            sm_ops::pop(cb_code, 3);

                            smdn_mc::scale_and_mm_32<IT, MAX_NC, GT>(q, c, q > 0u);
                        }
                        if constexpr (HAS_HALF16) {
                            const uint32_t q = 2u * N_FULL32;
                            cb_wait_front(cb_code, 3);
                            smdn_mc::unpack_s2k_to_wu_fast();
                            sm_ops::pop(cb_code, 3);
                            smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(q, c, q > 0u);
                        }
                    } else {
                        for (uint32_t q = 0; q < N_FULL16; ++q) {
                            cb_wait_front(cb_code, 3);
                            smdn_mc::unpack_s2k_to_wu_fast();
                            sm_ops::pop(cb_code, 3);
                            smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(q, c, q > 0u);
                        }
                    }
                    if constexpr (REM16 == 8u) {
                        cb_wait_front(cb_code, 3);
                        if ((gc & 1u) == 0u) smdn_mc::unpack_s2k_8_to_wu_fast<0>();
                        else smdn_mc::unpack_s2k_8_to_wu_fast<8>();
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_8<IT, MAX_NC, GT>(N_FULL16, c, N_FULL16 > 0u);
                    }
                } else {
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        cb_wait_front(cb_code, 3);
                        smdn_mc::unpack_s2k_to_wu();
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(q, c, q > 0u);
                    }
                    if constexpr (REM16 == 8u) {
                        cb_wait_front(cb_code, 3);
                        if ((gc & 1u) == 0u) smdn_mc::unpack_s2k_8_to_wu<0>();
                        else smdn_mc::unpack_s2k_8_to_wu<8>();
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_8<IT, MAX_NC, GT>(N_FULL16, c, N_FULL16 > 0u);
                    }
                }
            }
        } else if (codec == CODEC_S15_5TRIT) {
            for (uint32_t c = 0; c < ncols; ++c) {
                for (uint32_t q = 0; q < N_FULL16; ++q) {
                    smdn_mc::scale_and_mm_16<IT, MAX_NC, GT, cb_wu_s15>(q, c, q > 0u);
                }
                if constexpr (REM16 == 8u) {
                    smdn_mc::scale_and_mm_8<IT, MAX_NC, GT, cb_wu_s15>(N_FULL16, c, N_FULL16 > 0u);
                }
            }
        } else {
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t gc = coff + c;
                if constexpr (FAST_UNPACK) {
                    for (uint32_t h = 0; h < N_FULL32; ++h) {
                        cb_wait_front(cb_code, 3);
                        if constexpr (COALESCE_32) {
                            reconfig_data_format_srca(cb_code);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(cb_code);
                            smdn_mc::unpack_s3k_body_fast<0>(1);
                            smdn_mc::unpack_s3k_body_fast<16>(2);
                            sm_ops::pop(cb_code, 3);
                            smdn_mc::scale_and_mm_32<IT, MAX_NC, GT>(2u * h, c, h > 0u);
                        } else {
                            smdn_mc::unpack_s3k_to_wu_fast<0>(1);
                            smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(2u * h, c, h > 0u);
                            smdn_mc::unpack_s3k_to_wu_fast<16>(2);
                            sm_ops::pop(cb_code, 3);
                            smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(2u * h + 1u, c, true);
                        }
                    }
                    if constexpr (HAS_HALF16) {
                        const uint32_t q_odd = 2u * N_FULL32;
                        cb_wait_front(cb_code, 3);
                        if ((gc & 1u) == 0u) smdn_mc::unpack_s3k_to_wu_fast<0>(1);
                        else smdn_mc::unpack_s3k_to_wu_fast<16>(1);
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(q_odd, c, N_FULL32 > 0u);
                    }
                    if constexpr (REM16 == 8u) {
                        cb_wait_front(cb_code, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_mc::unpack_s3k_8_to_wu_fast<0, 0>(); break;
                            case 1u: smdn_mc::unpack_s3k_8_to_wu_fast<8, 8>(); break;
                            case 2u: smdn_mc::unpack_s3k_8_to_wu_fast<0, 16>(); break;
                            default: smdn_mc::unpack_s3k_8_to_wu_fast<8, 24>(); break;
                        }
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_8<IT, MAX_NC, GT>(N_FULL16, c, N_FULL16 > 0u);
                    }
                } else {
                    for (uint32_t h = 0; h < N_FULL32; ++h) {
                        cb_wait_front(cb_code, 3);
                        smdn_mc::unpack_s3k_to_wu<0>(1);
                        smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(2u * h, c, h > 0u);
                        smdn_mc::unpack_s3k_to_wu<16>(2);
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(2u * h + 1u, c, true);
                    }
                    if constexpr (HAS_HALF16) {
                        const uint32_t q_odd = 2u * N_FULL32;
                        cb_wait_front(cb_code, 3);
                        if ((gc & 1u) == 0u) smdn_mc::unpack_s3k_to_wu<0>(1);
                        else smdn_mc::unpack_s3k_to_wu<16>(1);
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_16<IT, MAX_NC, GT>(q_odd, c, N_FULL32 > 0u);
                    }
                    if constexpr (REM16 == 8u) {
                        cb_wait_front(cb_code, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_mc::unpack_s3k_8_to_wu<0, 0>(); break;
                            case 1u: smdn_mc::unpack_s3k_8_to_wu<8, 8>(); break;
                            case 2u: smdn_mc::unpack_s3k_8_to_wu<0, 16>(); break;
                            default: smdn_mc::unpack_s3k_8_to_wu<8, 24>(); break;
                        }
                        sm_ops::pop(cb_code, 3);
                        smdn_mc::scale_and_mm_8<IT, MAX_NC, GT>(N_FULL16, c, N_FULL16 > 0u);
                    }
                }
            }
        }

        sm_ops::pop(cb_s, NP * MAX_NC);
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
