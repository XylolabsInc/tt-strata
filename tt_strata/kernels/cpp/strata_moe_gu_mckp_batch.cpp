// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// strata_moe_gu_mckp_batch.cpp: Batched 32-row mixed S2_K + S3_K gate_up + SwiGLU kernel for Blackhole prefill.
//
// Reads the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 mixed S2_K/S3_K DRAM weight & scale layout as decode!
// For each local expert bucket (<=32 tokens), unpacks each 16-k-tile block once, pre-scales unpacked
// BFP8 tiles by exact G=64 row scales via mul_tiles_bcast_rows, and runs full 32-row matmul_block!
// Targets GLM-5.3-Flash (H=4096 KT=128 NP=2, I=2048 PAIRS=64 GU_PS=4, 8*4*3=96 cores).

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t U32_TILE = 4096;
constexpr uint32_t BFP8_TB = 1088;

constexpr uint32_t CODEC_S2K = 2;
constexpr uint32_t CODEC_S3K = 3;
constexpr uint32_t CODEC_S15_5TRIT = 4;
constexpr uint32_t S15_5TRIT_TB = 208;

constexpr uint32_t cb_x = 0;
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

#if !defined(STRATA_BMGU_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_BMGU_COMPACT_SCALES || STRATA_CB_BMGU_BUCKETS || STRATA_CB_BMGU_BUCKET_META || \
    STRATA_CB_BMGU_INPUT || STRATA_CB_BMGU_5TRIT)
#include "strata_store_done.h"
#endif

namespace smoe_m {

inline uint32_t row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
}

inline void copy32(uint32_t dst, uint32_t src) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) d[i] = s[i];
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

inline void copy_words(uint32_t dst, uint32_t src, uint32_t nwords) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < nwords; ++i) d[i] = s[i];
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
#if STRATA_CB_BMGU_COMPACT_SCALES
    if (cols > 0u && r_act > 0u) {
        strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u);
    }
#endif
}

template <uint32_t BANKS>
inline uint32_t rank_of(uint32_t bank, uint32_t e) {
    return (bank + BANKS - (e % BANKS)) % BANKS;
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

}  // namespace smoe_m
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_BMGU_READER)
#include "strata_gu_tail.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 128
    constexpr uint32_t NC = get_compile_time_arg_val(1);       // 6
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(2);  // 3
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);    // 8
    constexpr uint32_t PAIRS = get_compile_time_arg_val(4);    // 64
    constexpr uint32_t GU_PS = get_compile_time_arg_val(5);    // 4
    constexpr uint32_t GT = get_compile_time_arg_val(6);       // 2 (G=64) or 4 (G=128)
    static_assert(KT % 16u == 0 || (KT == 24u && GU_PS == 1u && PAIRS == 2u * BANKS));
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto meta_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t G_CNT = KT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t R_ACT_LAST = G_CNT - (NP - 1u) * 32u;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;
    constexpr uint32_t Q_P = PAIRS / BANKS;
    constexpr uint32_t R_P = PAIRS % BANKS;
    constexpr uint32_t X_ROW_BYTES = KT * 64u;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t ps = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto x_acc = TensorAccessor(x_args, x_addr, X_ROW_BYTES);
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, 64u);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch: [0..128) hdr, [128..256) desc, [256..320) gm, [1024..13312) scale_stg, [13312..17408) lut, [17408..) 16-row X staging
    constexpr uint32_t SCALE_STG_BYTES = 12288u;
    constexpr uint32_t SCR_PAGES = (1024u + SCALE_STG_BYTES + 4096u + 16u * X_ROW_BYTES + 4095u) / 4096u;
    cb_reserve_back(cb_scr, SCR_PAGES);
    const uint32_t scr_base = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = scr_base;
    const uint32_t desc_l1 = scr_base + 128u;
    const uint32_t gm_l1 = scr_base + 256u;
    const uint32_t scale_stg_l1 = scr_base + 1024u;
    volatile tt_l1_ptr uint8_t* const lut_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scale_stg_l1 + SCALE_STG_BYTES);
    const uint32_t xbuf_l1 = scale_stg_l1 + SCALE_STG_BYTES + 4096u;
    bool lut_ready = false;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    uint32_t my_nb = 0u;
    if (j_exp < n_buckets) my_nb = 1u + (n_buckets - 1u - j_exp) / EXP_CPB;

    cb_reserve_back(cb_meta, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = my_nb;
#if STRATA_CB_BMGU_BUCKETS
    strata::store_done(get_write_ptr(cb_meta));
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_meta, 1);

    if (my_nb == 0u) return;

    for (uint32_t b = j_exp; b < n_buckets; b += EXP_CPB) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1, 128u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint16_t* dp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1);
        const uint32_t e = dp[0];
        const uint32_t m = dp[1];

        noc_async_read(meta_acc.get_noc_addr(e * BANKS + bank), gm_l1, 64u);
        cb_reserve_back(cb_x, KT);
        const uint32_t x_ptr = get_write_ptr(cb_x);
        if (m < 32u) smoe_m::zero_l1(z, x_ptr, KT * BF_TILE);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* gm = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gm_l1);
        const uint32_t codec = gm[0];
        const uint32_t wbase = gu_addr + gm[1];
        const uint32_t sbase = gu_addr + gm[2];
        const uint32_t hbase = gu_addr + gm[3];

        const uint32_t rk = smoe_m::rank_of<BANKS>(bank, e);
        const uint32_t bp_bank = Q_P + ((rk < R_P) ? 1u : 0u);
        const uint32_t bcols = 2u * bp_bank;
        // Partition bp_bank across GU_PS splits (ps in 0..GU_PS-1)
        const uint32_t qps = bp_bank / GU_PS;
        const uint32_t rps = bp_bank % GU_PS;
        const uint32_t ps_p0 = ps * qps + ((ps < rps) ? ps : rps);
        const uint32_t ps_pc = qps + ((ps < rps) ? 1u : 0u);

        cb_reserve_back(cb_meta, 1);
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        mp[0] = codec;
        mp[1] = ps_pc;
#if STRATA_CB_BMGU_BUCKET_META
        strata::store_done(mp + 1u);
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_meta, 1);

        // Gather m rows in <=2 halves of 16 rows into xbuf_l1 and scatter into cb_x!
        for (uint32_t r0 = 0; r0 < m; r0 += 16u) {
            const uint32_t r1 = (r0 + 16u < m) ? (r0 + 16u) : m;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t tok = dp[32u + r];
                noc_async_read(x_acc.get_noc_addr(tok), xbuf_l1 + (r - r0) * X_ROW_BYTES, X_ROW_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t ro = smoe_m::row_off(r);
                const uint32_t src = xbuf_l1 + (r - r0) * X_ROW_BYTES;
                for (uint32_t kt = 0; kt < KT; ++kt) {
                    const uint32_t dst = x_ptr + kt * BF_TILE + ro;
                    smoe_m::copy32(dst, src + kt * 64u);
                    smoe_m::copy32(dst + 512u, src + kt * 64u + 32u);
                }
            }
        }
#if STRATA_CB_BMGU_INPUT
        if (m > 0u && KT > 0u) {
            strata::store_done(x_ptr + (KT - 1u) * BF_TILE + smoe_m::row_off(m - 1u) + 540u);
        }
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_x, KT);

        // Process ps_pc pairs in chunks of <=3 pairs (<=6 cols)
        for (uint32_t lp = 0; lp < ps_pc; lp += 3u) {
            const uint32_t pc = (lp + 3u <= ps_pc) ? 3u : (ps_pc - lp);
            const uint32_t cols = 2u * pc;
            const uint32_t col_off = 2u * (ps_p0 + lp);

            // Load all NP passes of scales for these cols into cb_s (NP * NC tiles), unpacking compact Fix-A tail pass
            cb_reserve_back(cb_s, NP * NC);
            const uint32_t sp_base = get_write_ptr(cb_s);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t pass_off = pass * bcols * BF_TILE;
                const uint32_t dst_pass = sp_base + pass * NC * BF_TILE;
                if (pass + 1u == NP && R_ACT_LAST < 32u) {
                    const uint32_t rb = R_ACT_LAST * 64u;
                    smoe_m::zero_l1(z, dst_pass, cols * BF_TILE);
                    smoe_m::read_dram_chunked(bank, sbase + pass_off + col_off * rb, scale_stg_l1, cols * rb, vc);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    smoe_m::unpack_compact_scales(scale_stg_l1, dst_pass, cols, R_ACT_LAST);
#if !STRATA_CB_BMGU_COMPACT_SCALES
                    asm volatile("fence" ::: "memory");
#endif
                } else {
                    const uint32_t src = sbase + pass_off + col_off * BF_TILE;
                    smoe_m::read_dram_chunked(bank, src, dst_pass, cols * BF_TILE, vc);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_s, NP * NC);

            if (codec == CODEC_S2K) {
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t gc = col_off + c;
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        cb_reserve_back(cb_code, 3);
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
                    }
                }
            } else if (codec == CODEC_S15_5TRIT) {
                if (!lut_ready) {
                    smoe_m::init_s15_bfp8_lut(lut_ptr);
                    lut_ready = true;
                }
                const uint32_t ps_cols = 2u * ps_pc;
                const uint32_t ps_wbase = wbase + (2u * ps_p0) * KT * S15_5TRIT_TB;
                const uint32_t blk8_bytes = 8u * ps_cols * S15_5TRIT_TB;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t lc = 2u * lp + c;
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        cb_reserve_back(cb_wu_s15, 16);
                        const uint32_t dst_wu = get_write_ptr(cb_wu_s15);
                        for (uint32_t h = 0; h < 2u; ++h) {
                            const uint32_t k_off = (q * 16u + h * 8u) * ps_cols * S15_5TRIT_TB;
                            smoe_m::read_dram_chunked(bank, ps_wbase + k_off, scale_stg_l1, blk8_bytes, vc);
                            noc_async_read_barrier();
                            invalidate_l1_cache();
                            for (uint32_t j = 0; j < 8u; ++j) {
                                smoe_m::unpack_s15_5trit_tile_to_bfp8(
                                    scale_stg_l1 + (j * ps_cols + lc) * S15_5TRIT_TB,
                                    dst_wu + (h * 8u + j) * BFP8_TB,
                                    lut_ptr);
                            }
                        }
#if STRATA_CB_BMGU_5TRIT
                        strata::store_done(dst_wu + 16u * BFP8_TB - 4u);
#else
                        asm volatile("fence" ::: "memory");
#endif
                        cb_push_back(cb_wu_s15, 16);
                    }
                }
            } else {
                const uint32_t h_half_base = hbase + N_FULL32 * bcols * U32_TILE;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t gc = col_off + c;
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
                }
            }
            if constexpr (KT == 24u) {
                read_gu_tail_pairs(bank, vc, codec, wbase, hbase);
            }
        }
    }
}

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_BMGU_WRITER)

void kernel_main() {
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(0);
    constexpr uint32_t BANKS = get_compile_time_arg_val(1);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(2);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(3);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(4);  // 0=SwiGLU, 1=ClampedReLU2Pair
    constexpr auto h_args = TensorAccessorArgs<5>();
    constexpr auto hdr_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t Q_P = PAIRS / BANKS;
    constexpr uint32_t R_P = PAIRS % BANKS;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t ps = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);

    cb_reserve_back(cb_wscr, 1);
    const uint32_t scr = get_write_ptr(cb_wscr);
    const uint32_t hdr_l1 = scr;
    const uint32_t desc_l1 = scr + 128u;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    for (uint32_t b = j_exp; b < n_buckets; b += EXP_CPB) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1, 128u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t e = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1)[0];
        const uint32_t rk = smoe_m::rank_of<BANKS>(bank, e);
        const uint32_t bp_bank = Q_P + ((rk < R_P) ? 1u : 0u);
        const uint32_t bp0_bank = rk * Q_P + ((rk < R_P) ? rk : R_P);
        const uint32_t qps = bp_bank / GU_PS;
        const uint32_t rps = bp_bank % GU_PS;
        const uint32_t ps_p0 = ps * qps + ((ps < rps) ? ps : rps);
        const uint32_t ps_pc = qps + ((ps < rps) ? 1u : 0u);

        for (uint32_t lp = 0; lp < ps_pc; lp += 3u) {
            const uint32_t pc = (lp + 3u <= ps_pc) ? 3u : (ps_pc - lp);
            cb_wait_front(cb_out, OUT_STEP);
            const uint32_t rd = get_read_ptr(cb_out);
            if constexpr (ACT_MODE == 0u) {
                for (uint32_t p = 0; p < pc; ++p) {
                    noc_async_write_page(b * PAIRS + bp0_bank + ps_p0 + lp + p, h_acc, rd + p * BF_TILE);
                }
            } else {
                const uint32_t cols = 2u * pc;
                const uint32_t col_base = b * (2u * PAIRS) + 2u * (bp0_bank + ps_p0 + lp);
                for (uint32_t c = 0; c < cols; ++c) {
                    noc_async_write_page(col_base + c, h_acc, rd + c * BF_TILE);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, OUT_STEP);
        }
    }
}

// ============================================================================
// 3. Compute (Unpack S2_K/S3_K -> mul_tiles_bcast_rows -> 32-row matmul_block -> SwiGLU!)
// ============================================================================
#elif defined(STRATA_BMGU_COMPUTE)

#include "strata_compat.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER, uint32_t LIM_BITS>
inline void smoe_m_clamp_face(uint32_t hp) {
    if constexpr (LIM_BITS != 0u) {
        constexpr uint T = 32;
        const sfpi::vFloat lim = sfpi::as<sfpi::vFloat>(sfpi::vInt(LIM_BITS));
        const sfpi::vFloat nlim = sfpi::setsgn(lim, 1);
#pragma GCC unroll 4
        for (int d = 0; d < ITER; ++d) {
            sfpi::vFloat g0 = sfpi::dst_reg[0];
            sfpi::vFloat u0 = sfpi::dst_reg[1 * T];
            sfpi::dst_reg[0] = sfpi::min(g0, lim);
            sfpi::dst_reg[1 * T] = sfpi::clamp(u0, nlim, lim);
            if (hp >= 2u) {
                sfpi::vFloat g1 = sfpi::dst_reg[2 * T];
                sfpi::vFloat u1 = sfpi::dst_reg[3 * T];
                sfpi::dst_reg[2 * T] = sfpi::min(g1, lim);
                sfpi::dst_reg[3 * T] = sfpi::clamp(u1, nlim, lim);
            }
            if (hp >= 3u) {
                sfpi::vFloat g2 = sfpi::dst_reg[4 * T];
                sfpi::vFloat u2 = sfpi::dst_reg[5 * T];
                sfpi::dst_reg[4 * T] = sfpi::min(g2, lim);
                sfpi::dst_reg[5 * T] = sfpi::clamp(u2, nlim, lim);
            }
            sfpi::dst_reg++;
        }
    }
}

template <int ITER>
inline void smoe_m_mul_pairs_face(uint32_t hp) {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::dst_reg[0] = sfpi::dst_reg[0] * sfpi::dst_reg[1 * T];
        if (hp >= 2u) sfpi::dst_reg[1 * T] = sfpi::dst_reg[2 * T] * sfpi::dst_reg[3 * T];
        if (hp >= 3u) sfpi::dst_reg[2 * T] = sfpi::dst_reg[4 * T] * sfpi::dst_reg[5 * T];
        sfpi::dst_reg++;
    }
}

template <int ITER, uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS>
inline void smoe_m_clamped_relu2_tile() {
    const sfpi::vFloat lim = sfpi::as<sfpi::vFloat>(sfpi::vInt(LIM_BITS));
    const sfpi::vFloat two_inv_lim = sfpi::as<sfpi::vFloat>(sfpi::vInt(TWO_INV_LIM_BITS));
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        if constexpr (LIM_BITS != 0u) {
            sfpi::vFloat s = _sfpu_sigmoid_<true>(x * two_inv_lim);
            sfpi::vFloat y = lim * (2.0f * s - 1.0f);
            v_if(x <= 0.0f) { y = 0.0f; }
            v_endif;
            sfpi::dst_reg[0] = y * y;
        } else {
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            sfpi::dst_reg[0] = x * x;
        }
        sfpi::dst_reg++;
    }
}

template <int K0, int CNT>
inline void smoe_m_s2k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC040);  // -3.0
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
inline void smoe_m_s3k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC0E0);  // -7.0
    TTI_SFPLOADI(7, 0, 0x4100);  // +8.0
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
inline void smoe_m_s2k_pass_fast8() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC040);  // -3.0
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
inline void smoe_m_s3k_pass_fast8() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC0E0);  // -7.0
    TTI_SFPLOADI(7, 0, 0x4100);  // +8.0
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

namespace smoe_mc {

#define SMOE_M_UPARAMS_RC(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::RC, ##__VA_ARGS__)

template <int K0, int CNT>
ALWI void run_s2k() { MATH((SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_s2k_pass<K0, CNT>), 0))); }

template <int K0, int H0, int CNT>
ALWI void run_s3k() { MATH((SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_s3k_pass<K0, H0, CNT>), 0))); }

#ifdef TRISC_MATH
template <int K0>
static __attribute__((noinline)) void run_s2k_fast8_math() {
    SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_s2k_pass_fast8<K0>), 0);
}

template <int K0, int H0>
static __attribute__((noinline)) void run_s3k_fast8_math() {
    SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_s3k_pass_fast8<K0, H0>), 0);
}
#endif

template <int K0>
ALWI void run_s2k_fast8() { MATH((run_s2k_fast8_math<K0>())); }

template <int K0, int H0>
ALWI void run_s3k_fast8() { MATH((run_s3k_fast8_math<K0, H0>())); }

template <uint32_t LIM_BITS>
ALWI void clamp_gu_full([[maybe_unused]] uint32_t hp) {
    if constexpr (LIM_BITS != 0u) {
        MATH((SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_clamp_face<8, LIM_BITS>), 0, hp)));
    }
}

ALWI void mul_pairs_full([[maybe_unused]] uint32_t hp) {
    MATH((SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_mul_pairs_face<8>), 0, hp)));
}

template <uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS>
ALWI void clamped_relu2_full([[maybe_unused]] uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        MATH((SMOE_M_UPARAMS_RC((ckernel::sfpu::smoe_m_clamped_relu2_tile<8, LIM_BITS, TWO_INV_LIM_BITS>), j)));
    }
}

ALWI void unpack_s2k_to_wu() {
    reconfig_data_format_srca(cb_code);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(cb_code);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 6);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<6, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 6);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k<12, 4>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 4); tile_regs_wait();
    for (uint32_t j = 1; j <= 4; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 4);
}

template <int HBASE>
ALWI void unpack_s3k_to_wu(uint32_t lo_slot) {
    reconfig_data_format_srca(cb_code);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(cb_code);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<0, HBASE + 0, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait();
    for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 6);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<6, HBASE + 6, 6>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 6); tile_regs_wait();
    for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 6);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k<12, HBASE + 12, 4>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 4); tile_regs_wait();
    for (uint32_t j = 2; j <= 5; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 4);
}

static __attribute__((noinline)) void unpack_s2k_body_fast() {
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k_fast8<0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 8);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); run_s2k_fast8<8>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 8);
}

ALWI void unpack_s2k_to_wu_fast() {
    reconfig_data_format_srca(cb_code);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(cb_code);
    unpack_s2k_body_fast();
}

template <int HBASE>
static __attribute__((noinline)) void unpack_s3k_body_fast(uint32_t lo_slot) {
    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k_fast8<0, HBASE + 0>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 8);

    tile_regs_acquire(); copy_tile(cb_code, 0, 0); copy_tile(cb_code, lo_slot, 1); run_s3k_fast8<8, HBASE + 8>(); tile_regs_commit();
    cb_reserve_back(cb_wu, 8); tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release(); cb_push_back(cb_wu, 8);
}

template <int HBASE>
ALWI void unpack_s3k_to_wu_fast(uint32_t lo_slot) {
    reconfig_data_format_srca(cb_code);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(cb_code);
    unpack_s3k_body_fast<HBASE>(lo_slot);
}

#include "strata_gu_tail.h"

template <uint32_t KT, uint32_t NC, uint32_t GT = 2u, uint32_t CB_WU = cb_wu, bool PAIR_TAIL = false>
ALWI void scale_and_mm_16(uint32_t q, uint32_t col_c, bool acc_l1) {
    const uint32_t g0 = (q * 16u) / GT;
    const uint32_t pass = g0 >> 5;
    const uint32_t g_base = g0 & 31u;
    const uint32_t s_idx = pass * NC + col_c;

    reconfig_data_format(CB_WU, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(CB_WU, cb_s);
    cb_wait_front(CB_WU, 16);
    cb_reserve_back(cb_wdeq, 16);
    for (uint32_t k0 = 0; k0 < 16u; k0 += 8u) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t sc = s_idx + (PAIR_TAIL ? k0 / 8u : 0u);
            const uint32_t group = g_base + ((PAIR_TAIL ? j : k0 + j) / GT);
            mul_tiles_bcast_rows(CB_WU, cb_s, k0 + j, sc, j, group);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wdeq);
        tile_regs_release();
    }
    cb_push_back(cb_wdeq, 16);
    sm_ops::pop(CB_WU, 16);

    if constexpr (PAIR_TAIL) {
        accumulate_gu_tail_pair<cb_x, cb_wdeq, cb_acc>(col_c);
        return;
    }
    reconfig_data_format(cb_wdeq, cb_x);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_x, cb_wdeq, 1, KT);
    cb_wait_front(cb_wdeq, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 16u; ++k) {
        sm_ops::lofi_mm(cb_x, cb_wdeq, q * 16u + k, k, 1, KT);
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
template <uint32_t KT, uint32_t NC, uint32_t GT = 2u>
static __attribute__((noinline)) void scale_and_mm_32(uint32_t q_base, uint32_t col_c, bool acc_l1) {
    reconfig_data_format(cb_wu, cb_s);
    pack_reconfig_data_format(cb_wdeq);
    mul_bcast_rows_init(cb_wu, cb_s);
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t q_cur = q_base + sub;
        const uint32_t g0 = (q_cur * 16u) / GT;
        const uint32_t pass = g0 >> 5;
        const uint32_t g_base = g0 & 31u;
        const uint32_t s_idx = pass * NC + col_c;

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

    reconfig_data_format(cb_wdeq, cb_x);
    pack_reconfig_data_format(cb_acc);
    sm_ops::lofi_mm_init(cb_x, cb_wdeq, 1, KT);
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t q_cur = q_base + sub;
        cb_wait_front(cb_wdeq, 16);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 16u; ++k) {
            sm_ops::lofi_mm(cb_x, cb_wdeq, q_cur * 16u + k, k, 1, KT);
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

}  // namespace smoe_mc

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t TWO_INV_LIM_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(3);  // 0=SwiGLU, 1=ClampedReLU2Pair
    constexpr uint32_t GT = get_compile_time_arg_val(4);
#if defined(STRATA_MCKP_FAST)
    constexpr uint32_t FAST_MODE = get_compile_time_arg_val(5);
#else
    constexpr uint32_t FAST_MODE = 0u;
#endif
    constexpr uint32_t UNPACK_BIT = 1u;
    constexpr uint32_t COALESCE_BIT = 2u;
    constexpr bool FAST_UNPACK = (FAST_MODE & UNPACK_BIT) != 0u;
    constexpr bool COALESCE_32 = (FAST_MODE & COALESCE_BIT) != 0u;
    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    constexpr uint32_t NP = ((KT / GT) + 31u) / 32u;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;

    sm_ops::mm_init(cb_x, cb_wdeq, cb_acc, 1, 1, KT);
    silu_tile_init();

    cb_wait_front(cb_meta, 1);
    const uint32_t my_nb = read_tile_value(cb_meta, 0, 0);
    sm_ops::pop(cb_meta, 1);

    for (uint32_t bi = 0; bi < my_nb; ++bi) {
        cb_wait_front(cb_meta, 1);
        const uint32_t codec = read_tile_value(cb_meta, 0, 0);
        const uint32_t ps_pc = read_tile_value(cb_meta, 0, 1);
        sm_ops::pop(cb_meta, 1);

        cb_wait_front(cb_x, KT);
        for (uint32_t lp = 0; lp < ps_pc; lp += 3u) {
            const uint32_t pc = (lp + 3u <= ps_pc) ? 3u : (ps_pc - lp);
            const uint32_t cols = 2u * pc;

            cb_wait_front(cb_s, NP * NC_FIXED);
            cb_reserve_back(cb_acc, NC_FIXED);

            if (codec == CODEC_S2K) {
                for (uint32_t c = 0; c < cols; ++c) {
                    if constexpr (FAST_UNPACK) {
                        if constexpr (COALESCE_32) {
                            for (uint32_t q = 0; q < 2u * N_FULL32; q += 2u) {
                                reconfig_data_format_srca(cb_code);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(cb_code);

                                cb_wait_front(cb_code, 3);
                                smoe_mc::unpack_s2k_body_fast();
                                sm_ops::pop(cb_code, 3);

                                cb_wait_front(cb_code, 3);
                                smoe_mc::unpack_s2k_body_fast();
                                sm_ops::pop(cb_code, 3);

                                smoe_mc::scale_and_mm_32<KT, NC_FIXED, GT>(q, c, q > 0u);
                            }
                            if constexpr (HAS_HALF16) {
                                const uint32_t q = 2u * N_FULL32;
                                cb_wait_front(cb_code, 3);
                                smoe_mc::unpack_s2k_to_wu_fast();
                                sm_ops::pop(cb_code, 3);
                                smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(q, c, q > 0u);
                            }
                        } else {
                            for (uint32_t q = 0; q < N_FULL16; ++q) {
                                cb_wait_front(cb_code, 3);
                                smoe_mc::unpack_s2k_to_wu_fast();
                                sm_ops::pop(cb_code, 3);
                                smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(q, c, q > 0u);
                            }
                        }
                    } else {
                        for (uint32_t q = 0; q < N_FULL16; ++q) {
                            cb_wait_front(cb_code, 3);
                            smoe_mc::unpack_s2k_to_wu();
                            sm_ops::pop(cb_code, 3);
                            smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(q, c, q > 0u);
                        }
                    }
                }
            } else if (codec == CODEC_S15_5TRIT) {
                for (uint32_t c = 0; c < cols; ++c) {
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT, cb_wu_s15>(q, c, q > 0u);
                    }
                }
            } else {
                for (uint32_t c = 0; c < cols; ++c) {
                    if constexpr (FAST_UNPACK) {
                        for (uint32_t h = 0; h < N_FULL32; ++h) {
                            cb_wait_front(cb_code, 3);
                            if constexpr (COALESCE_32) {
                                reconfig_data_format_srca(cb_code);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(cb_code);
                                smoe_mc::unpack_s3k_body_fast<0>(1);
                                smoe_mc::unpack_s3k_body_fast<16>(2);
                                sm_ops::pop(cb_code, 3);
                                smoe_mc::scale_and_mm_32<KT, NC_FIXED, GT>(2u * h, c, h > 0u);
                            } else {
                                smoe_mc::unpack_s3k_to_wu_fast<0>(1);
                                smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(2u * h, c, h > 0u);
                                smoe_mc::unpack_s3k_to_wu_fast<16>(2);
                                sm_ops::pop(cb_code, 3);
                                smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(2u * h + 1u, c, true);
                            }
                        }
                        if constexpr (HAS_HALF16) {
                            const uint32_t q_odd = 2u * N_FULL32;
                            cb_wait_front(cb_code, 3);
                            if ((c & 1u) == 0u) smoe_mc::unpack_s3k_to_wu_fast<0>(1);
                            else smoe_mc::unpack_s3k_to_wu_fast<16>(1);
                            sm_ops::pop(cb_code, 3);
                            smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(q_odd, c, N_FULL32 > 0u);
                        }
                    } else {
                        for (uint32_t h = 0; h < N_FULL32; ++h) {
                            cb_wait_front(cb_code, 3);
                            smoe_mc::unpack_s3k_to_wu<0>(1);
                            smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(2u * h, c, h > 0u);
                            smoe_mc::unpack_s3k_to_wu<16>(2);
                            sm_ops::pop(cb_code, 3);
                            smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(2u * h + 1u, c, true);
                        }
                        if constexpr (HAS_HALF16) {
                            const uint32_t q_odd = 2u * N_FULL32;
                            cb_wait_front(cb_code, 3);
                            if ((c & 1u) == 0u) smoe_mc::unpack_s3k_to_wu<0>(1);
                            else smoe_mc::unpack_s3k_to_wu<16>(1);
                            sm_ops::pop(cb_code, 3);
                            smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT>(q_odd, c, N_FULL32 > 0u);
                        }
                    }
                }
            }

            if constexpr (KT == 24u) {
                for (uint32_t pair = 0; pair < 2u; ++pair) {
                    smoe_mc::unpack_gu_tail_pair<FAST_UNPACK>(codec, pair);
                    smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT, cb_wu, true>(1, 2u * pair, true);
                }
            }
            sm_ops::pop(cb_s, NP * NC_FIXED);
            cb_push_back(cb_acc, NC_FIXED);

            // Copy cb_acc[0..cols-1] into DST -> full 32-row clamp + silu + mul_pairs -> pack pc BF16 tiles!
            reconfig_data_format_srca(cb_acc);
            pack_reconfig_data_format(cb_out);
            sm_ops::copy_init(cb_acc);
            cb_wait_front(cb_acc, NC_FIXED);
            cb_reserve_back(cb_out, OUT_STEP);
            tile_regs_acquire();
            for (uint32_t c = 0; c < cols; ++c) copy_tile(cb_acc, c, c);
            if constexpr (ACT_MODE == 0u) {
                smoe_mc::clamp_gu_full<SWIGLU_LIMIT_BITS>(pc);
                silu_tile_init();
                for (uint32_t p = 0; p < pc; ++p) silu_tile(2u * p);
                smoe_mc::mul_pairs_full(pc);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t p = 0; p < pc; ++p) pack_tile(p, cb_out);
            } else {
                silu_tile_init();
                smoe_mc::clamped_relu2_full<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS>(cols);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < cols; ++c) pack_tile(c, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, OUT_STEP);
            sm_ops::pop(cb_acc, NC_FIXED);
        }
        sm_ops::pop(cb_x, KT);
    }
}

#endif
