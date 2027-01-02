// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// strata_moe_dn.cpp: Generalized 100% on-NPU mixed-precision Strata v1.2 down_proj + expert reduction
// for Blackhole (8 DRAM banks, 11x10 grid) supporting arbitrary (H, I, E, k):
//   - Qwen4-35B-A3B:      I=512  (IT=16, KW=8,  REM16=0, R_ACT=8)
//   - Qwen3.8-Flash-Next: I=640  (IT=20, KW=10, REM16=4, R_ACT=10)
//   - Ling-3.2-air:       I=768  (IT=24, KW=6,  REM16=8, R_ACT=12)
//   - GLM-5.3-Flash:      I=2048 (IT=64, KW=8,  REM16=0, R_ACT=32)
// Includes Fix A (compact G=64 scale tiles) and zero-waste shared S2_K/S3_K tail tiles!

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t U32_TILE = 4096;
constexpr uint32_t BFP4_TB = 576;
constexpr uint32_t BFP2_TB = 320;
constexpr uint32_t BFP2_DB = 256;
constexpr uint32_t S15_5TRIT_DB = 208;

constexpr uint32_t CODEC_BFP4_R = 0;
constexpr uint32_t CODEC_S15 = 1;
constexpr uint32_t CODEC_S2K = 2;
constexpr uint32_t CODEC_S3K = 3;
constexpr uint32_t CODEC_S15_5TRIT = 4;
constexpr uint32_t CODEC_SKIP = 255;

constexpr uint32_t cb_x = 0;
constexpr uint32_t cb_xs = 1;
constexpr uint32_t cb_w4 = 2;
constexpr uint32_t cb_w2 = 3;
constexpr uint32_t cb_code = 4;
constexpr uint32_t cb_wu = 5;
constexpr uint32_t cb_s = 6;
constexpr uint32_t cb_d = 7;
constexpr uint32_t cb_ds = 8;
constexpr uint32_t cb_one = 9;
constexpr uint32_t cb_meta = 10;
constexpr uint32_t cb_scr = 11;
constexpr uint32_t cb_acc = 12;
constexpr uint32_t cb_w4b = 13;
constexpr uint32_t cb_w2b = 14;
constexpr uint32_t cb_wscr = 15;
constexpr uint32_t cb_out = 16;
#ifdef STRATA_GLIM_DN_DUAL_NOC
constexpr uint32_t cb_wu2 = 19;
#endif
#ifdef STRATA_CODE_DUAL_NOC
constexpr uint32_t cb_code2 = 20;
#endif
#if defined(STRATA_DN_SPLIT)
constexpr uint32_t cb_part = 18;
// Bit c is set if the pack holds experts in codec c. A loop that leaves the other codecs out here
// doesn't compile their branches: all five together don't fit the kernel config buffer.
constexpr bool dn_routed(uint32_t c) {
    constexpr uint32_t m = STRATA_DN_SPLIT;
    return ((m & 1u) && c == CODEC_BFP4_R) || ((m & 2u) && c == CODEC_S15) || ((m & 4u) && c == CODEC_S2K) ||
           ((m & 8u) && c == CODEC_S3K) || ((m & 16u) && c == CODEC_S15_5TRIT);
}
#endif

#if !defined(STRATA_DN_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_DN_S15_EXP || STRATA_CB_DN_COMPACT_SCALES || STRATA_CB_DN_ONES || \
    STRATA_CB_DN_META || STRATA_CB_DN_5TRIT_READER || STRATA_CB_DN_5TRIT_WRITER || \
    defined(STRATA_DN_SPLIT) || defined(STRATA_PAIR_DN_CODES) || defined(STRATA_GLIM_DOWN_PACK))
#include "strata_store_done.h"
#endif
#if defined(STRATA_CODE_TRID) && (defined(STRATA_DN_READER) || (defined(STRATA_DN_WRITER) && defined(STRATA_CODE_DUAL_NOC)))
#include "strata_store_done.h"
#include "strata_code_pipe.h"
#endif

#if defined(STRATA_GLIM_DUAL_NOC) && (defined(STRATA_DN_WRITER) || (defined(STRATA_DN_READER) && defined(STRATA_GLIM_DN_DUAL_NOC)))
#include "glimmer_weight_stream.h"
#endif

namespace smdn {

inline uint32_t row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
}

inline void fill_words(uint32_t dst, uint32_t word, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t q = 0; q < bytes / 4u; ++q) {
        d[q] = word;
    }
}

inline void copy_words(uint32_t dst, uint32_t src, uint32_t n_words) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < n_words; ++i) {
        d[i] = s[i];
    }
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

inline void init_bfp2_exponents(uint32_t cb, uint32_t pages) {
    const uint32_t base = get_write_ptr(cb);
    const uint32_t word = 127u * 0x01010101u;
    for (uint32_t p = 0; p < pages; ++p) {
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + p * BFP2_TB);
        for (uint32_t q = 0; q < 16; ++q) {
            e[q] = word;
        }
    }
    // The ordinary S15 path writes only mantissas by NoC before pushing.
#if STRATA_CB_DN_S15_EXP
    if (pages > 0u) strata::store_done(base + (pages - 1u) * BFP2_TB + 60u);
#endif
}

inline void init_s15_5trit_lut(uint16_t* lut) {
    static constexpr uint16_t kD[3] = {3u, 0u, 1u};
    uint32_t idx = 0u;
    for (uint32_t d4 = 0u; d4 < 3u; ++d4) {
        const uint16_t b4 = kD[d4] << 8u;
        for (uint32_t d3 = 0u; d3 < 3u; ++d3) {
            const uint16_t b34 = b4 | (kD[d3] << 6u);
            for (uint32_t d2 = 0u; d2 < 3u; ++d2) {
                const uint16_t b234 = b34 | (kD[d2] << 4u);
                for (uint32_t d1 = 0u; d1 < 3u; ++d1) {
                    const uint16_t b1234 = b234 | (kD[d1] << 2u);
                    for (uint32_t d0 = 0u; d0 < 3u; ++d0) {
                        lut[idx++] = b1234 | kD[d0];
                    }
                }
            }
        }
    }
}

inline void unpack_s15_5trit_tile_to_bfp2_mant(uint32_t src_addr, uint32_t dst_addr, const uint16_t* lut243) {
    const volatile tt_l1_ptr uint8_t* src = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(src_addr);
    volatile tt_l1_ptr uint8_t* dst = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst_addr);
    uint32_t si = 0u;
    uint32_t di = 0u;
    for (uint32_t g = 0u; g < 51u; ++g) {
        const uint32_t v0 = lut243[src[si]];
        const uint32_t v1 = lut243[src[si + 1u]];
        const uint32_t v2 = lut243[src[si + 2u]];
        const uint32_t v3 = lut243[src[si + 3u]];
        si += 4u;
        dst[di]      = static_cast<uint8_t>(v0 & 0xFFu);
        dst[di + 1u] = static_cast<uint8_t>((v0 >> 8u) | ((v1 & 0x3Fu) << 2u));
        dst[di + 2u] = static_cast<uint8_t>((v1 >> 6u) | ((v2 & 0x0Fu) << 4u));
        dst[di + 3u] = static_cast<uint8_t>((v2 >> 4u) | ((v3 & 0x03u) << 6u));
        dst[di + 4u] = static_cast<uint8_t>(v3 >> 2u);
        di += 5u;
    }
    dst[255u] = static_cast<uint8_t>(lut243[src[204u]] & 0xFFu);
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
#if STRATA_CB_DN_COMPACT_SCALES
    if (cols > 0u && r_act > 0u) {
        strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u);
    }
#endif
}

#if defined(STRATA_DN_SPLIT)
inline void assign_expert_split(uint32_t* s_codec, uint32_t k, uint32_t split_id, uint32_t split_cnt) {
    if (split_cnt <= 1u) return;
    // Four-class round-robin across active experts so every worker gets
    // floor(n_active / split_cnt) or ceil(n_active / split_cnt) experts
    // and each codec class differs by at most 1 across the split group.
    uint32_t cur = 0u;
    for (uint32_t cls = 0u; cls < 4u; ++cls) {
        for (uint32_t s = 0u; s < k; ++s) {
            const uint32_t c = s_codec[s];
            if (c == CODEC_SKIP) continue;
            uint32_t c_cls = 3u;
            if (c == CODEC_S3K) {
                c_cls = 0u;
            } else if (c == CODEC_S2K) {
                c_cls = 1u;
            } else if (c == CODEC_S15 || c == CODEC_S15_5TRIT) {
                c_cls = 2u;
            }
            if (c_cls != cls) continue;
            if (cur != split_id) {
                s_codec[s] = CODEC_SKIP;
            }
            ++cur;
            if (cur == split_cnt) cur = 0u;
        }
    }
}

inline bool is_orig_slice_match(uint32_t col_in_bank, uint32_t ncols, uint32_t bank_cols, uint32_t orig_cpb) {
    const uint32_t q = bank_cols / orig_cpb;
    const uint32_t r = bank_cols % orig_cpb;
    uint32_t orig_coff = 0u;
    for (uint32_t j = 0u; j < orig_cpb; ++j) {
        const uint32_t orig_nc = q + (j < r ? 1u : 0u);
        if (orig_coff == col_in_bank && orig_nc == ncols) return true;
        orig_coff += orig_nc;
    }
    return false;
}

template <uint32_t TILE_B>
inline void read_resliced_tiles(
    uint32_t bank,
    uint32_t wbase,
    uint32_t ch,
    uint32_t col_in_bank,
    uint32_t ncols,
    uint32_t bank_cols,
    uint32_t orig_cpb,
    uint32_t it,
    uint32_t kw,
    uint32_t dst_l1,
    uint32_t vc) {
    const uint32_t q = bank_cols / orig_cpb;
    const uint32_t r = bank_cols % orig_cpb;
    const uint32_t c_end = col_in_bank + ncols;
    uint32_t orig_coff = 0u;
    for (uint32_t j = 0u; j < orig_cpb; ++j) {
        const uint32_t orig_nc = q + (j < r ? 1u : 0u);
        if (orig_nc > 0u) {
            const uint32_t orig_end = orig_coff + orig_nc;
            const uint32_t ov_lo = (orig_coff > col_in_bank) ? orig_coff : col_in_bank;
            const uint32_t ov_hi = (orig_end < c_end) ? orig_end : c_end;
            if (ov_lo < ov_hi) {
                const uint32_t run_bytes = (ov_hi - ov_lo) * TILE_B;
                const uint32_t slice_base = wbase + orig_coff * it * TILE_B;
                const uint32_t src_col_off = (ov_lo - orig_coff) * TILE_B;
                const uint32_t dst_col_off = (ov_lo - col_in_bank) * TILE_B;
                for (uint32_t k = 0u; k < kw; ++k) {
                    const uint32_t src_off = slice_base + (ch * kw + k) * orig_nc * TILE_B + src_col_off;
                    const uint32_t dst_off = dst_l1 + k * ncols * TILE_B + dst_col_off;
                    read_dram_chunked(bank, src_off, dst_off, run_bytes, vc);
                }
            }
            orig_coff = orig_end;
        }
    }
}

inline void read_resliced_5trit_chunk(
    uint32_t bank,
    uint32_t wbase,
    uint32_t ch,
    uint32_t col_in_bank,
    uint32_t ncols,
    uint32_t bank_cols,
    uint32_t orig_cpb,
    uint32_t it,
    uint32_t kw,
    uint32_t stg_l1,
    uint32_t vc) {
    const uint32_t q = bank_cols / orig_cpb;
    const uint32_t r = bank_cols % orig_cpb;
    const uint32_t c_end = col_in_bank + ncols;
    uint32_t orig_coff = 0u;
    uint32_t stg_off = 0u;
    for (uint32_t j = 0u; j < orig_cpb; ++j) {
        const uint32_t orig_nc = q + (j < r ? 1u : 0u);
        if (orig_nc > 0u) {
            const uint32_t orig_end = orig_coff + orig_nc;
            const uint32_t ov_lo = (orig_coff > col_in_bank) ? orig_coff : col_in_bank;
            const uint32_t ov_hi = (orig_end < c_end) ? orig_end : c_end;
            if (ov_lo < ov_hi) {
                const uint32_t chunk_bytes = kw * orig_nc * S15_5TRIT_DB;
                const uint32_t src_off = wbase + orig_coff * it * S15_5TRIT_DB + ch * chunk_bytes;
                read_dram_chunked(bank, src_off, stg_l1 + stg_off, chunk_bytes, vc);
                stg_off += chunk_bytes;
            }
            orig_coff = orig_end;
        }
    }
}

inline void unpack_resliced_5trit_chunk(
    uint32_t stg_l1,
    uint32_t dst_l1,
    uint32_t col_in_bank,
    uint32_t ncols,
    uint32_t bank_cols,
    uint32_t orig_cpb,
    uint32_t kw,
    const uint16_t* lut243) {
    const uint32_t q = bank_cols / orig_cpb;
    const uint32_t r = bank_cols % orig_cpb;
    const uint32_t c_end = col_in_bank + ncols;
    uint32_t orig_coff = 0u;
    uint32_t stg_off = 0u;
    for (uint32_t j = 0u; j < orig_cpb; ++j) {
        const uint32_t orig_nc = q + (j < r ? 1u : 0u);
        if (orig_nc > 0u) {
            const uint32_t orig_end = orig_coff + orig_nc;
            const uint32_t ov_lo = (orig_coff > col_in_bank) ? orig_coff : col_in_bank;
            const uint32_t ov_hi = (orig_end < c_end) ? orig_end : c_end;
            if (ov_lo < ov_hi) {
                for (uint32_t k = 0u; k < kw; ++k) {
                    for (uint32_t gc = ov_lo; gc < ov_hi; ++gc) {
                        const uint32_t src_tile = stg_l1 + stg_off + (k * orig_nc + (gc - orig_coff)) * S15_5TRIT_DB;
                        const uint32_t dst_tile = dst_l1 + (k * ncols + (gc - col_in_bank)) * BFP2_TB + 64u;
                        unpack_s15_5trit_tile_to_bfp2_mant(src_tile, dst_tile, lut243);
                    }
                }
                stg_off += kw * orig_nc * S15_5TRIT_DB;
            }
            orig_coff = orig_end;
        }
    }
}
#endif

}  // namespace smdn
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_DN_READER)

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t IT = get_compile_time_arg_val(1);
    constexpr uint32_t KW = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t BANKS = get_compile_time_arg_val(4);
    constexpr bool IDS32 = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(6);
    constexpr uint32_t S_PAGES = get_compile_time_arg_val(7);
    constexpr uint32_t STAGE_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t GT = get_compile_time_arg_val(9);  // 2 (G=64) or 4 (G=128)
    constexpr auto h_args = TensorAccessorArgs<10>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
#if defined(STRATA_DN_SPLIT)
    constexpr uint32_t ORIG_CPB = get_compile_time_arg_val(m_args.next_compile_time_args_offset());
#endif

    constexpr uint32_t NCH = IT / KW;
    constexpr uint32_t M = NCH / 2u;
    constexpr uint32_t R_ACT = IT / GT;  // <= 32
    constexpr uint32_t N_FULL16 = IT / 16u;
    constexpr uint32_t REM16 = IT % 16u;  // 0, 4, or 8
    constexpr uint32_t N_FULL32 = IT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;
#ifdef STRATA_PAIR_DN_CODES
    static_assert(IT % 64u == 0u, "paired down reads require complete S2K and S3K packets");
#endif
    constexpr uint32_t C_PER_LO = (REM16 > 0u) ? (16u / REM16) : 1u;
    constexpr uint32_t C_PER_HI = (REM16 > 0u) ? (32u / REM16) : 1u;
    static_assert(IT % 4u == 0 && R_ACT <= 32u && IT % KW == 0 && (NCH % 2u == 0) && NC <= 6 && K <= 16 && (GT == 2u || GT == 4u), "strata_dn dims");

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t col_in_bank = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t bank_cols = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
#if defined(STRATA_DN_SPLIT)
    const uint32_t split_id = get_arg_val<uint32_t>(a++);
    const uint32_t split_cnt = get_arg_val<uint32_t>(a++);
    const bool orig_match = smdn::is_orig_slice_match(col_in_bank, ncols, bank_cols, ORIG_CPB);
#endif

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    constexpr uint32_t SCR_PAGES = 22u;
    cb_reserve_back(cb_scr, SCR_PAGES);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t ids_l1 = scr;
    const uint32_t meta_l1 = scr + 64u;
    const uint32_t scale_stg_l1 = (scr + 1088u + 63u) & ~63u;
    const uint32_t stage0_l1 = (scale_stg_l1 + 6144u + 63u) & ~63u;
    const uint32_t stage1_l1 = stage0_l1 + STAGE_BYTES;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + STAGE_BYTES);

    noc_async_read(i_acc.get_noc_addr(0), ids_l1, 64);

    cb_reserve_back(cb_one, 1);
    {
        const uint32_t o = get_write_ptr(cb_one);
        smdn::fill_words(o, 0, BF_TILE);
        smdn::fill_words(o, 0x3F803F80u, 32);
        smdn::fill_words(o + 512u, 0x3F803F80u, 32);
#if STRATA_CB_DN_ONES
        strata::store_done(o + 540u);
#endif
    }
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);

    uint32_t s_eid[16];
    for (uint32_t s = 0; s < K; ++s) {
#if defined(STRATA_DN_STAGE)
        // TP4_I has all ten experts on this chip. The writer publishes
        // five individual products and scales in ascending slot order.
        if (s / 5u != get_arg_val<uint32_t>(9)) {
            s_eid[s] = 0xFFFFu;
            continue;
        }
#endif
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        s_eid[s] = e;
        if (e != 0xFFFFu) {
            noc_async_read_page(e * BANKS + bank, m_acc, meta_l1 + s * 64u);
        }
    }
    noc_async_read_barrier();

    uint32_t s_codec[16], s_woff[16], s_soff[16], s_hoff[16];
    bool need_x = false, need_xs = false, need_s15 = false, need_5trit = false;
    uint32_t n_active = 0;
#if defined(STRATA_DN_SPLIT)
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = s_soff[s] = s_hoff[s] = 0u;
            continue;
        }
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
        const uint32_t c = m[0];
        if (c == CODEC_SKIP) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = s_soff[s] = s_hoff[s] = 0u;
            continue;
        }
        s_codec[s] = c;
        s_woff[s] = m[1];
        s_soff[s] = m[2];
        s_hoff[s] = m[3];
    }
    smdn::assign_expert_split(s_codec, K, split_id, split_cnt);
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t c = s_codec[s];
        if (!dn_routed(c)) continue;
        ++n_active;
        if (c == CODEC_BFP4_R) {
            need_x = true;
        } else {
            need_xs = true;
            if (c == CODEC_S15 || c == CODEC_S15_5TRIT) need_s15 = true;
            if (c == CODEC_S15_5TRIT) need_5trit = true;
        }
    }
#else
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = s_soff[s] = s_hoff[s] = 0u;
            continue;
        }
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
        const uint32_t c = m[0];
        if (c == CODEC_SKIP) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = s_soff[s] = s_hoff[s] = 0u;
            continue;
        }
        ++n_active;
        s_codec[s] = c;
        s_woff[s] = m[1];
        s_soff[s] = m[2];
        s_hoff[s] = m[3];
        if (c == CODEC_BFP4_R) {
            need_x = true;
        } else {
            need_xs = true;
            if (c == CODEC_S15 || c == CODEC_S15_5TRIT) need_s15 = true;
            if (c == CODEC_S15_5TRIT) need_5trit = true;
        }
    }
#endif

    cb_reserve_back(cb_meta, 1);
    {
        volatile tt_l1_ptr uint32_t* md = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        md[0] = ncols;
        for (uint32_t s = 0; s < K; ++s) {
            md[4u + s] = s_codec[s];
        }
#if STRATA_CB_DN_META
        strata::store_done(md + (K > 0u ? K + 3u : 0u));
#endif
    }
    cb_push_back(cb_meta, 1);

    if (n_active == 0u) {
        smdn::zero_l1(z, get_write_ptr(cb_x), BF_TILE);
    }
    if (need_xs) {
#if defined(STRATA_DN_PREFETCH)
        // Both activation slots have the same live rows for every expert.
        smdn::zero_l1(z, get_write_ptr(cb_xs), 2u * IT * BF_TILE);
#else
        smdn::zero_l1(z, get_write_ptr(cb_xs), IT * BF_TILE);
#endif
        if constexpr (R_ACT < 32u) {
            smdn::zero_l1(z, get_write_ptr(cb_s), S_PAGES * BF_TILE);
        }
    }
    if (need_s15) {
        smdn::init_bfp2_exponents(cb_w2, W2_PAGES);
    }
    if (need_5trit) {
        smdn::init_s15_5trit_lut(lut243);
    }
    if (need_xs || n_active == 0u) {
        noc_async_read_barrier();
    }
    if (n_active == 0u) {
        cb_reserve_back(cb_x, 1);
        cb_push_back(cb_x, 1);
    }

#if defined(STRATA_CODE_TRID)
#if defined(STRATA_PAIR_DN_CODES)
    StrataCodePipe<cb_code, 6u, U32_TILE, true> code_pipe;
#else
    StrataCodePipe<cb_code, 3u, U32_TILE, false> code_pipe;
#endif
    code_pipe.init();
#endif
#if defined(STRATA_GLIM_DN_DUAL_NOC)
    GlimmerWeights<48, cb_wu2> weights_r;
#endif
    const uint32_t w4_base = get_write_ptr(cb_w4);
    const uint32_t w4_lim = w4_base + W2_PAGES * BFP4_TB;
    const uint32_t ntiles = KW * ncols;
    const uint32_t stages[2] = {stage0_l1, stage1_l1};
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t codec = s_codec[s];
        if (codec == CODEC_SKIP) continue;
#if defined(STRATA_DN_SPLIT)
        if (!dn_routed(codec)) continue;
#endif
        const uint32_t wbase = dn_addr + s_woff[s];

        if (codec == CODEC_BFP4_R) {
            cb_reserve_back(cb_x, IT);
            const uint32_t x_ptr = get_write_ptr(cb_x);
            for (uint32_t kt = 0; kt < IT; ++kt) {
                const uint64_t sa = h_acc.get_noc_addr(s * IT + kt);
                const uint32_t dx = x_ptr + kt * BF_TILE;
                noc_async_read(sa, dx, 32);
                noc_async_read(sa + 512u, dx + 512u, 32);
            }
            const uint32_t cbase = wbase + col_in_bank * IT * BFP4_TB;
            const uint32_t nbytes = ntiles * BFP4_TB;
            cb_reserve_back(cb_w4, ntiles);
#if defined(STRATA_DN_SPLIT)
            if (!orig_match) {
                smdn::read_resliced_tiles<BFP4_TB>(
                    bank, wbase, 0u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, get_write_ptr(cb_w4), vc);
            } else
#endif
            smdn::read_dram_chunked(bank, cbase, get_write_ptr(cb_w4), nbytes, vc);
            noc_async_read_barrier();
            cb_push_back(cb_x, IT);
            cb_push_back(cb_w4, ntiles);

            uint32_t p = 1u;
            for (; p + 1u < M; p += 2u) {
                cb_reserve_back(cb_w4, 2u * ntiles);
                const uint32_t dst0 = get_write_ptr(cb_w4);
                const uint32_t dst1 = (dst0 + ntiles * BFP4_TB >= w4_lim) ? w4_base : (dst0 + ntiles * BFP4_TB);
                noc_async_read_set_trid(1);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, dst0, vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p) * nbytes, dst0, nbytes, vc);
                noc_async_read_set_trid(2);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p + 2u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, dst1, vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p + 2u) * nbytes, dst1, nbytes, vc);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4, ntiles);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4, ntiles);
            }
            noc_async_read_set_trid(0);
            if (p < M) {
                cb_reserve_back(cb_w4, ntiles);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, get_write_ptr(cb_w4), vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p) * nbytes, get_write_ptr(cb_w4), nbytes, vc);
                noc_async_read_barrier();
                cb_push_back(cb_w4, ntiles);
            }
            noc_async_read_set_trid(0);
        } else {
#if defined(STRATA_GLIM_DN_DUAL_NOC)
            noc_async_read_set_trid(3);
#endif
            cb_reserve_back(cb_xs, IT);
            const uint32_t xs_ptr = get_write_ptr(cb_xs);
            for (uint32_t kt = 0; kt < IT; ++kt) {
                const uint64_t sa = h_acc.get_noc_addr(s * IT + kt);
                const uint32_t ro = smdn::row_off(kt / GT);
                const uint32_t dxs = xs_ptr + kt * BF_TILE;
                noc_async_read(sa, dxs + ro, 32);
                noc_async_read(sa + 512u, dxs + ro + 512u, 32);
            }
            cb_reserve_back(cb_s, ncols);
            const uint32_t s_dst = get_write_ptr(cb_s);
            if constexpr (R_ACT == 32u) {
                smdn::read_dram_chunked(bank, dn_addr + s_soff[s] + col_in_bank * BF_TILE, s_dst, ncols * BF_TILE, vc);
            } else {
                smdn::read_dram_chunked(
                    bank, dn_addr + s_soff[s] + col_in_bank * (R_ACT * 64u), scale_stg_l1, ncols * (R_ACT * 64u), vc);
            }

            if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
                const bool is_5trit = (codec == CODEC_S15_5TRIT);
                const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
                const uint32_t cbase = wbase + col_in_bank * IT * db;
                const uint32_t nbytes = ntiles * db;
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    if (is_5trit) {
                        smdn::read_resliced_5trit_chunk(
                            bank, wbase, 0u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[0], vc);
                    } else {
                        smdn::read_resliced_tiles<BFP2_DB>(
                            bank, wbase, 0u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[0], vc);
                    }
                } else
#endif
                smdn::read_dram_chunked(bank, cbase, stages[0], nbytes, vc);
                noc_async_read_barrier();
                cb_push_back(cb_xs, IT);
                if constexpr (R_ACT < 32u) {
                    smdn::unpack_compact_scales(scale_stg_l1, s_dst, ncols, R_ACT);
                }
                cb_push_back(cb_s, ncols);

                for (uint32_t p = 0; p < M; ++p) {
                    const uint32_t cur = p & 1u;
                    const uint32_t nxt = cur ^ 1u;
                    if (p + 1u < M) {
                        noc_async_read_set_trid(nxt + 1u);
#if defined(STRATA_DN_SPLIT)
                        if (!orig_match) {
                            const uint32_t ch_nxt = (p + 1u) * 2u;
                            if (is_5trit) {
                                smdn::read_resliced_5trit_chunk(
                                    bank, wbase, ch_nxt, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[nxt], vc);
                            } else {
                                smdn::read_resliced_tiles<BFP2_DB>(
                                    bank, wbase, ch_nxt, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[nxt], vc);
                            }
                        } else
#endif
                        smdn::read_dram_chunked(bank, cbase + ((p + 1u) * 2u) * nbytes, stages[nxt], nbytes, vc);
                    }
                    cb_reserve_back(cb_w2, ntiles);
                    const uint32_t dst = get_write_ptr(cb_w2);
                    if (p > 0u) {
                        noc_async_read_barrier_with_trid(cur + 1u);
                    }
                    const uint32_t stg = stages[cur];
                    if (is_5trit) {
#if defined(STRATA_DN_SPLIT)
                        if (!orig_match) {
                            smdn::unpack_resliced_5trit_chunk(
                                stg, dst, col_in_bank, ncols, bank_cols, ORIG_CPB, KW, lut243);
                        } else
#endif
                        for (uint32_t t = 0; t < ntiles; ++t) {
                            smdn::unpack_s15_5trit_tile_to_bfp2_mant(stg + t * S15_5TRIT_DB, dst + t * BFP2_TB + 64u, lut243);
                        }
#if STRATA_CB_DN_5TRIT_READER
                        if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
#endif
                    } else {
                        noc_async_read_set_trid(3);
                        for (uint32_t t = 0; t < ntiles; ++t) {
                            noc_async_read<BFP2_DB>(
                                get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                        }
                        noc_async_read_barrier_with_trid(3);
                    }
                    cb_push_back(cb_w2, ntiles);
                }
                noc_async_read_set_trid(0);
            } else {
#if defined(STRATA_GLIM_DN_DUAL_NOC)
                noc_async_read_barrier_with_trid(3);
#else
                noc_async_read_barrier();
#endif
                cb_push_back(cb_xs, IT);
                if constexpr (R_ACT < 32u) {
                    smdn::unpack_compact_scales(scale_stg_l1, s_dst, ncols, R_ACT);
                }
                cb_push_back(cb_s, ncols);

#ifndef STRATA_PAIR_DN_CODES
                const uint32_t lo_tail_base = wbase + N_FULL16 * bank_cols * U32_TILE;
#endif
#if defined(STRATA_GLIM_NATIVE)
                if (codec == CODEC_S2K || codec == CODEC_S3K) {
#if defined(STRATA_GLIM_DN_DUAL_NOC)
                    static_assert(IT == 40 && GT == 2);
                    for (uint32_t c = 0; c < ncols; c += 2u) {
                        const uint32_t src = wbase + (col_in_bank + c) * IT * BFP4_TB;
                        smdn::read_dram_chunked(bank, src, weights_r.begin(), IT * BFP4_TB, vc);
                        weights_r.end();
                    }
#elif !defined(STRATA_GLIM_DUAL_NOC)
                    static_assert(IT == 40 && GT == 2);
                    for (uint32_t c = 0; c < ncols; ++c) {
                        for (uint32_t k = 0; k < IT; k += 16u) {
                            const uint32_t tile = (col_in_bank + c) * IT + k;
                            // Advance by 16 even when the product uses only eight.
                            const uint32_t count = IT - k < 16u ? IT - k : 16u;
                            cb_reserve_back(cb_wu, 16);
                            smdn::read_dram_chunked(bank, wbase + tile * BFP4_TB,
                                                    get_write_ptr(cb_wu), count * BFP4_TB, vc);
                            noc_async_read_barrier();
                            cb_push_back(cb_wu, 16);
                        }
                    }
#endif
                } else
#endif
                if (codec == CODEC_S2K) {
#ifdef STRATA_CODE_DUAL_NOC
                    for (uint32_t c = 0; c < ncols; c += 2u) {
#else
                    for (uint32_t c = 0; c < ncols; ++c) {
#endif
                        const uint32_t gc = col_in_bank + c;
#ifdef STRATA_PAIR_DN_CODES
                        for (uint32_t q = 0; q < N_FULL16; q += 2u) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
#else
                            cb_reserve_back(cb_code, 6);
                            const uint32_t dst = get_write_ptr(cb_code);
#endif
                            const uint32_t src = wbase + (q * bank_cols + gc) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src + bank_cols * U32_TILE),
                                           dst + 3u * U32_TILE, U32_TILE, noc_index, vc);
#if defined(STRATA_CODE_TRID)
                            code_pipe.end(dst + 3u * U32_TILE);
#else
                            noc_async_read_barrier();
                            strata::store_done(dst + 3u * U32_TILE);
                            cb_push_back(cb_code, 6);
#endif
                        }
#else
                        for (uint32_t q = 0; q < N_FULL16; ++q) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
                            const uint32_t src = wbase + (q * bank_cols + gc) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                            code_pipe.end();
#else
                            cb_reserve_back(cb_code, 3);
                            const uint32_t src = wbase + (q * bank_cols + gc) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                            noc_async_read_barrier();
                            cb_push_back(cb_code, 3);
#endif
                        }
                        if constexpr (REM16 > 0u) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
                            const uint32_t src = lo_tail_base + (gc / C_PER_LO) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                            code_pipe.end();
#else
                            cb_reserve_back(cb_code, 3);
                            const uint32_t src = lo_tail_base + (gc / C_PER_LO) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                            noc_async_read_barrier();
                            cb_push_back(cb_code, 3);
#endif
                        }
#endif
                    }
#if defined(STRATA_CODE_TRID)
                    code_pipe.finish();
#endif
                } else if (codec == CODEC_S3K) {
                    const uint32_t hbase = dn_addr + s_hoff[s];
#ifndef STRATA_PAIR_DN_CODES
                    const uint32_t h_half_base = hbase + N_FULL32 * bank_cols * U32_TILE;
                    const uint32_t h_tail_base = h_half_base + (HAS_HALF16 ? ((bank_cols + 1u) / 2u) : 0u) * U32_TILE;
#endif
#ifdef STRATA_CODE_DUAL_NOC
                    for (uint32_t c = 0; c < ncols; c += 2u) {
#else
                    for (uint32_t c = 0; c < ncols; ++c) {
#endif
                        const uint32_t gc = col_in_bank + c;
#ifdef STRATA_PAIR_DN_CODES
                        for (uint32_t h = 0; h < N_FULL32; h += 2u) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
#else
                            cb_reserve_back(cb_code, 6);
                            const uint32_t dst = get_write_ptr(cb_code);
#endif
                            for (uint32_t p = 0; p < 2u; ++p) {
                                const uint32_t hp = h + p;
                                const uint32_t at = dst + 3u * p * U32_TILE;
                                const uint32_t hi = hbase + (hp * bank_cols + gc) * U32_TILE;
                                const uint32_t lo = wbase + (2u * hp * bank_cols + gc) * U32_TILE;
                                noc_async_read(get_noc_addr_from_bank_id<true>(bank, hi), at, U32_TILE, noc_index, vc);
                                noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo), at + U32_TILE, U32_TILE, noc_index, vc);
                                noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo + bank_cols * U32_TILE),
                                               at + 2u * U32_TILE, U32_TILE, noc_index, vc);
                            }
#if defined(STRATA_CODE_TRID)
                            code_pipe.end(dst + 5u * U32_TILE);
#else
                            noc_async_read_barrier();
                            strata::store_done(dst + 5u * U32_TILE);
                            cb_push_back(cb_code, 6);
#endif
                        }
#else
                        for (uint32_t h = 0; h < N_FULL32; ++h) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
#else
                            cb_reserve_back(cb_code, 3);
                            const uint32_t dst = get_write_ptr(cb_code);
#endif
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bank_cols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bank_cols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bank_cols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
#if defined(STRATA_CODE_TRID)
                            code_pipe.end();
#else
                            noc_async_read_barrier();
                            cb_push_back(cb_code, 3);
#endif
                        }
                        if constexpr (HAS_HALF16) {
                            const uint32_t q_odd = 2u * N_FULL32;
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
#else
                            cb_reserve_back(cb_code, 3);
                            const uint32_t dst = get_write_ptr(cb_code);
#endif
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bank_cols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
#if defined(STRATA_CODE_TRID)
                            code_pipe.end();
#else
                            noc_async_read_barrier();
                            cb_push_back(cb_code, 3);
#endif
                        }
                        if constexpr (REM16 > 0u) {
#if defined(STRATA_CODE_TRID)
                            const uint32_t dst = code_pipe.begin();
#else
                            cb_reserve_back(cb_code, 3);
                            const uint32_t dst = get_write_ptr(cb_code);
#endif
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_tail_base + (gc / C_PER_HI) * U32_TILE), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo_tail_base + (gc / C_PER_LO) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
#if defined(STRATA_CODE_TRID)
                            code_pipe.end();
#else
                            noc_async_read_barrier();
                            cb_push_back(cb_code, 3);
#endif
                        }
#endif
                    }
#if defined(STRATA_CODE_TRID)
                    code_pipe.finish();
#endif
                }
            }
        }
    }
#if defined(STRATA_GLIM_DN_DUAL_NOC)
    weights_r.finish();
#endif
}

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_DN_WRITER)

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t IT = get_compile_time_arg_val(1);
    constexpr uint32_t KW = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr bool IDS32 = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(5);
    constexpr uint32_t STAGE_BYTES = get_compile_time_arg_val(6);
    constexpr auto y_args = TensorAccessorArgs<7>();
    constexpr auto i_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
#if defined(STRATA_DN_SPLIT)
    constexpr uint32_t ORIG_CPB = get_compile_time_arg_val(m_args.next_compile_time_args_offset());
#endif

    constexpr uint32_t NCH = IT / KW;
    constexpr uint32_t M = NCH / 2u;
#ifdef STRATA_CODE_DUAL_NOC
    constexpr uint32_t N_FULL16 = IT / 16u;
    constexpr uint32_t REM16 = IT % 16u;
    constexpr uint32_t N_FULL32 = IT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;
    constexpr uint32_t C_PER_LO = (REM16 > 0u) ? (16u / REM16) : 1u;
    constexpr uint32_t C_PER_HI = (REM16 > 0u) ? (32u / REM16) : 1u;
#endif

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t col_in_bank = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
#if defined(STRATA_DN_SPLIT)
    const uint32_t bank_cols = get_arg_val<uint32_t>(a++);
    const uint32_t split_id = get_arg_val<uint32_t>(a++);
    const uint32_t split_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t recv_xy = get_arg_val<uint32_t>(a++);
    const bool orig_match = smdn::is_orig_slice_match(col_in_bank, ncols, bank_cols, ORIG_CPB);
#elif defined(STRATA_CODE_DUAL_NOC)
    const uint32_t bank_cols = get_arg_val<uint32_t>(a++);
#endif

    const auto y_acc = TensorAccessor(y_args, y_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);

    constexpr uint32_t WSCR_PAGES = 18u;
    cb_reserve_back(cb_wscr, WSCR_PAGES);
    const uint32_t scr = get_write_ptr(cb_wscr);
    const uint32_t ids_l1 = scr;
    const uint32_t meta_l1 = scr + 64u;
    const uint32_t stage0_l1 = (scr + 1088u + 63u) & ~63u;
    const uint32_t stage1_l1 = stage0_l1 + STAGE_BYTES;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + STAGE_BYTES);

    noc_async_read(i_acc.get_noc_addr(0), ids_l1, 64);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);

    uint32_t s_eid[16];
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        s_eid[s] = e;
        if (e != 0xFFFFu) {
            noc_async_read_page(e * BANKS + bank, m_acc, meta_l1 + s * 64u);
        }
    }
    noc_async_read_barrier();

    uint32_t s_codec[16], s_woff[16];
#ifdef STRATA_CODE_DUAL_NOC
    uint32_t s_hoff[16];
#endif
    bool need_s15 = false, need_5trit = false;
#if defined(STRATA_DN_SPLIT)
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = 0u;
#ifdef STRATA_CODE_DUAL_NOC
            s_hoff[s] = 0u;
#endif
            continue;
        }
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
        s_codec[s] = m[0];
        s_woff[s] = m[1];
#ifdef STRATA_CODE_DUAL_NOC
        s_hoff[s] = m[3];
#endif
    }
    smdn::assign_expert_split(s_codec, K, split_id, split_cnt);
    for (uint32_t s = 0; s < K; ++s) {
        if (!dn_routed(s_codec[s])) continue;
        if (s_codec[s] == CODEC_S15 || s_codec[s] == CODEC_S15_5TRIT) need_s15 = true;
        if (s_codec[s] == CODEC_S15_5TRIT) need_5trit = true;
    }
#else
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
            s_woff[s] = 0u;
#ifdef STRATA_CODE_DUAL_NOC
            s_hoff[s] = 0u;
#endif
            continue;
        }
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
        s_codec[s] = m[0];
        s_woff[s] = m[1];
#ifdef STRATA_CODE_DUAL_NOC
        s_hoff[s] = m[3];
#endif
        if (m[0] == CODEC_S15 || m[0] == CODEC_S15_5TRIT) need_s15 = true;
        if (m[0] == CODEC_S15_5TRIT) need_5trit = true;
    }
#endif
    if (need_s15) {
        smdn::init_bfp2_exponents(cb_w2b, W2_PAGES);
    }
    if (need_5trit) {
        smdn::init_s15_5trit_lut(lut243);
    }

#if defined(STRATA_GLIM_DUAL_NOC)
    // Stream whole native columns on the bank-facing NoC while the
    // reader fetches X and scales. Compute pops 16, 16, 16 pages and
    // uses just the first eight pages of the last group.
    static_assert(IT == 40 && K == 4);
    GlimmerWeights<48> weights;
    for (uint32_t s = 0; s < K; ++s) {
        if (s_codec[s] == CODEC_SKIP) continue;
#if defined(STRATA_GLIM_DN_DUAL_NOC)
        for (uint32_t c = 1u; c < ncols; c += 2u) {
#else
        for (uint32_t c = 0u; c < ncols; ++c) {
#endif
            const uint32_t src = dn_addr + s_woff[s] + (col_in_bank + c) * IT * BFP4_TB;
            smdn::read_dram_chunked(bank, src, weights.begin(), IT * BFP4_TB, vc);
            weights.end();
        }
    }
    weights.finish();
#else
    const uint32_t w4b_base = get_write_ptr(cb_w4b);
    const uint32_t w4b_lim = w4b_base + W2_PAGES * BFP4_TB;
    const uint32_t ntiles = KW * ncols;
    const uint32_t stages[2] = {stage0_l1, stage1_l1};
#ifdef STRATA_CODE_DUAL_NOC
#if defined(STRATA_PAIR_DN_CODES)
    StrataCodePipe<cb_code2, 6u, U32_TILE, true> code_pipe2;
#else
    StrataCodePipe<cb_code2, 3u, U32_TILE, false> code_pipe2;
#endif
    code_pipe2.init();
#endif
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t codec = s_codec[s];
#if defined(STRATA_DN_SPLIT)
        if (!dn_routed(codec)) continue;
#endif
        const uint32_t wbase = dn_addr + s_woff[s];
        if (codec == CODEC_BFP4_R) {
            const uint32_t cbase = wbase + col_in_bank * IT * BFP4_TB;
            const uint32_t nbytes = ntiles * BFP4_TB;
            uint32_t p = 0;
            for (; p + 1u < M; p += 2u) {
                cb_reserve_back(cb_w4b, 2u * ntiles);
                const uint32_t dst0 = get_write_ptr(cb_w4b);
                const uint32_t dst1 = (dst0 + ntiles * BFP4_TB >= w4b_lim) ? w4b_base : (dst0 + ntiles * BFP4_TB);
                noc_async_read_set_trid(1);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p + 1u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, dst0, vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p + 1u) * nbytes, dst0, nbytes, vc);
                noc_async_read_set_trid(2);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p + 3u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, dst1, vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p + 3u) * nbytes, dst1, nbytes, vc);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4b, ntiles);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4b, ntiles);
            }
            noc_async_read_set_trid(0);
            if (p < M) {
                cb_reserve_back(cb_w4b, ntiles);
#if defined(STRATA_DN_SPLIT)
                if (!orig_match) {
                    smdn::read_resliced_tiles<BFP4_TB>(
                        bank, wbase, 2u * p + 1u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, get_write_ptr(cb_w4b), vc);
                } else
#endif
                smdn::read_dram_chunked(bank, cbase + (2u * p + 1u) * nbytes, get_write_ptr(cb_w4b), nbytes, vc);
                noc_async_read_barrier();
                cb_push_back(cb_w4b, ntiles);
            }
            noc_async_read_set_trid(0);
        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
            const bool is_5trit = (codec == CODEC_S15_5TRIT);
            const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
            const uint32_t cbase = wbase + col_in_bank * IT * db;
            const uint32_t nbytes = ntiles * db;
            noc_async_read_set_trid(1);
#if defined(STRATA_DN_SPLIT)
            if (!orig_match) {
                if (is_5trit) {
                    smdn::read_resliced_5trit_chunk(
                        bank, wbase, 1u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[0], vc);
                } else {
                    smdn::read_resliced_tiles<BFP2_DB>(
                        bank, wbase, 1u, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[0], vc);
                }
            } else
#endif
            smdn::read_dram_chunked(bank, cbase + nbytes, stages[0], nbytes, vc);
            for (uint32_t p = 0; p < M; ++p) {
                const uint32_t cur = p & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (p + 1u < M) {
                    noc_async_read_set_trid(nxt + 1u);
#if defined(STRATA_DN_SPLIT)
                    if (!orig_match) {
                        const uint32_t ch_nxt = (p + 1u) * 2u + 1u;
                        if (is_5trit) {
                            smdn::read_resliced_5trit_chunk(
                                bank, wbase, ch_nxt, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[nxt], vc);
                        } else {
                            smdn::read_resliced_tiles<BFP2_DB>(
                                bank, wbase, ch_nxt, col_in_bank, ncols, bank_cols, ORIG_CPB, IT, KW, stages[nxt], vc);
                        }
                    } else
#endif
                    smdn::read_dram_chunked(bank, cbase + ((p + 1u) * 2u + 1u) * nbytes, stages[nxt], nbytes, vc);
                }
                cb_reserve_back(cb_w2b, ntiles);
                const uint32_t dst = get_write_ptr(cb_w2b);
                noc_async_read_barrier_with_trid(cur + 1u);
                const uint32_t stg = stages[cur];
                if (is_5trit) {
#if defined(STRATA_DN_SPLIT)
                    if (!orig_match) {
                        smdn::unpack_resliced_5trit_chunk(
                            stg, dst, col_in_bank, ncols, bank_cols, ORIG_CPB, KW, lut243);
                    } else
#endif
                    for (uint32_t t = 0; t < ntiles; ++t) {
                        smdn::unpack_s15_5trit_tile_to_bfp2_mant(stg + t * S15_5TRIT_DB, dst + t * BFP2_TB + 64u, lut243);
                    }
#if STRATA_CB_DN_5TRIT_WRITER
                    if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
#endif
                } else {
                    noc_async_read_set_trid(3);
                    for (uint32_t t = 0; t < ntiles; ++t) {
                        noc_async_read<BFP2_DB>(
                            get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                    }
                    noc_async_read_barrier_with_trid(3);
                }
                cb_push_back(cb_w2b, ntiles);
            }
            noc_async_read_set_trid(0);
#ifdef STRATA_CODE_DUAL_NOC
        } else if (codec == CODEC_S2K) {
#ifndef STRATA_PAIR_DN_CODES
            const uint32_t lo_tail_base = wbase + N_FULL16 * bank_cols * U32_TILE;
#endif
            for (uint32_t c = 1; c < ncols; c += 2u) {
                const uint32_t gc = col_in_bank + c;
#ifdef STRATA_PAIR_DN_CODES
                for (uint32_t q = 0; q < N_FULL16; q += 2u) {
                    const uint32_t dst = code_pipe2.begin();
                    const uint32_t src = wbase + (q * bank_cols + gc) * U32_TILE;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src + bank_cols * U32_TILE),
                                   dst + 3u * U32_TILE, U32_TILE, noc_index, vc);
                    code_pipe2.end(dst + 3u * U32_TILE);
                }
#else
                for (uint32_t q = 0; q < N_FULL16; ++q) {
                    const uint32_t dst = code_pipe2.begin();
                    const uint32_t src = wbase + (q * bank_cols + gc) * U32_TILE;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                    code_pipe2.end();
                }
                if constexpr (REM16 > 0u) {
                    const uint32_t dst = code_pipe2.begin();
                    const uint32_t src = lo_tail_base + (gc / C_PER_LO) * U32_TILE;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                    code_pipe2.end();
                }
#endif
            }
            code_pipe2.finish();
        } else if (codec == CODEC_S3K) {
            const uint32_t hbase = dn_addr + s_hoff[s];
#ifndef STRATA_PAIR_DN_CODES
            const uint32_t lo_tail_base = wbase + N_FULL16 * bank_cols * U32_TILE;
            const uint32_t h_half_base = hbase + N_FULL32 * bank_cols * U32_TILE;
            const uint32_t h_tail_base = h_half_base + (HAS_HALF16 ? ((bank_cols + 1u) / 2u) : 0u) * U32_TILE;
#endif
            for (uint32_t c = 1; c < ncols; c += 2u) {
                const uint32_t gc = col_in_bank + c;
#ifdef STRATA_PAIR_DN_CODES
                for (uint32_t h = 0; h < N_FULL32; h += 2u) {
                    const uint32_t dst = code_pipe2.begin();
                    for (uint32_t p = 0; p < 2u; ++p) {
                        const uint32_t hp = h + p;
                        const uint32_t at = dst + 3u * p * U32_TILE;
                        const uint32_t hi = hbase + (hp * bank_cols + gc) * U32_TILE;
                        const uint32_t lo = wbase + (2u * hp * bank_cols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hi), at, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo), at + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo + bank_cols * U32_TILE),
                                       at + 2u * U32_TILE, U32_TILE, noc_index, vc);
                    }
                    code_pipe2.end(dst + 5u * U32_TILE);
                }
#else
                for (uint32_t h = 0; h < N_FULL32; ++h) {
                    const uint32_t dst = code_pipe2.begin();
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bank_cols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bank_cols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bank_cols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                    code_pipe2.end();
                }
                if constexpr (HAS_HALF16) {
                    const uint32_t q_odd = 2u * N_FULL32;
                    const uint32_t dst = code_pipe2.begin();
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bank_cols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    code_pipe2.end();
                }
                if constexpr (REM16 > 0u) {
                    const uint32_t dst = code_pipe2.begin();
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_tail_base + (gc / C_PER_HI) * U32_TILE), dst, U32_TILE, noc_index, vc);
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, lo_tail_base + (gc / C_PER_LO) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                    code_pipe2.end();
                }
#endif
            }
            code_pipe2.finish();
#endif
        }
    }

#endif
#if defined(STRATA_DN_SPLIT)
    if (split_cnt > 1u) {
        const uint32_t sem_addr = get_semaphore(0);
        if (split_id > 0u) {
            const uint32_t recv_x = recv_xy >> 16;
            const uint32_t recv_y = recv_xy & 0xFFFFu;
            const uint32_t part_dst = get_write_ptr(cb_part) + (split_id - 1u) * ncols * FP32_TILE;
            cb_wait_front(cb_acc, ncols);
            const uint32_t src = get_read_ptr(cb_acc);
            for (uint32_t c = 0; c < ncols; ++c) {
                noc_async_write(
                    src + c * FP32_TILE,
                    get_noc_addr(recv_x, recv_y, part_dst + c * FP32_TILE),
                    FP32_TILE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(recv_x, recv_y, sem_addr), 1u);
            noc_async_atomic_barrier();
            cb_pop_front(cb_acc, ncols);
            return;
        }
        const uint32_t n_recv = (split_cnt - 1u) * ncols;
        cb_reserve_back(cb_part, n_recv);
        volatile tt_l1_ptr uint32_t* sem_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem_ptr, split_cnt - 1u);
        noc_semaphore_set(sem_ptr, 0u);
        strata::store_done(sem_ptr);
        invalidate_l1_cache();
        cb_push_back(cb_part, n_recv);
    }
#endif

#if defined(STRATA_GLIM_DOWN_PACK)
    // 208 output tiles fill six pages and the top two faces of page 6.
    // Only the first slice clears the two unused faces. No local stores.
    if (col0 == 0u) {
        const uint64_t tail = y_acc.get_noc_addr(6u) + 1024u;
        for (uint32_t off = 0; off < 1024u; off += MEM_ZEROS_SIZE) {
            const uint32_t n = 1024u - off < MEM_ZEROS_SIZE ? 1024u - off : MEM_ZEROS_SIZE;
            strata::store_done(MEM_ZEROS_BASE + n - 4u);
            noc_async_write(MEM_ZEROS_BASE, tail + off, n);
        }
    }
#endif
    cb_wait_front(cb_out, ncols);
    const uint32_t rd = get_read_ptr(cb_out);
    for (uint32_t c = 0; c < ncols; ++c) {
#if defined(STRATA_GLIM_DOWN_PACK)
        const uint32_t t = col0 + c;
        const uint64_t dst = y_acc.get_noc_addr(t / 32u) + smdn::row_off(t % 32u);
        const uint32_t src = rd + c * BF_TILE;
        strata::store_done(src + 540u);
        noc_async_write(src, dst, 32u);
        noc_async_write(src + 512u, dst + 512u, 32u);
#else
        noc_async_write_page(col0 + c, y_acc, rd + c * BF_TILE);
#endif
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, ncols);
}

// ============================================================================
// 3. Compute
// ============================================================================
#elif defined(STRATA_DN_COMPUTE)

#include "strata_compat.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int K0, int CNT>
inline void smdn_s2k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC040);  // -3.0
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        if constexpr (CNT >= 1) {
            constexpr int sh0 = 30 - 2 * K0;
            TTI_SFPSHFT(sh0, 4, 0, 5);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            if constexpr (CNT == 1) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1); }
        }
        if constexpr (CNT >= 2) {
            constexpr int sh1 = 30 - 2 * (K0 + 1);
            TTI_SFPSHFT(sh1, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            if constexpr (CNT == 2) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2); }
        }
        if constexpr (CNT >= 3) {
            constexpr int sh2 = 30 - 2 * (K0 + 2);
            TTI_SFPSHFT(sh2, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            if constexpr (CNT == 3) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3); }
        }
        if constexpr (CNT >= 4) {
            constexpr int sh3 = 30 - 2 * (K0 + 3);
            TTI_SFPSHFT(sh3, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            if constexpr (CNT == 4) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4); }
        }
        if constexpr (CNT >= 5) {
            constexpr int sh4 = 30 - 2 * (K0 + 4);
            TTI_SFPSHFT(sh4, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            if constexpr (CNT == 5) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5); }
        }
        if constexpr (CNT >= 6) {
            constexpr int sh5 = 30 - 2 * (K0 + 5);
            TTI_SFPSHFT(sh5, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 1, 0);
            TTI_SFPNOP;
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
        }
        sfpi::dst_reg++;
    }
}

template <int K0, int H0, int CNT>
inline void smdn_s3k_pass() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC0E0);  // -7.0
    TTI_SFPLOADI(7, 0, 0x4100);  // +8.0
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 64);
        if constexpr (CNT >= 1) {
            constexpr int slo = 30 - 2 * (K0 + 0), shi = 31 - (H0 + 0);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            if constexpr (CNT == 1) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2); }
        }
        if constexpr (CNT >= 2) {
            constexpr int slo = 30 - 2 * (K0 + 1), shi = 31 - (H0 + 1);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            if constexpr (CNT == 2) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3); }
        }
        if constexpr (CNT >= 3) {
            constexpr int slo = 30 - 2 * (K0 + 2), shi = 31 - (H0 + 2);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            if constexpr (CNT == 3) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4); }
        }
        if constexpr (CNT >= 4) {
            constexpr int slo = 30 - 2 * (K0 + 3), shi = 31 - (H0 + 3);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            if constexpr (CNT == 4) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5); }
        }
        if constexpr (CNT >= 5) {
            constexpr int slo = 30 - 2 * (K0 + 4), shi = 31 - (H0 + 4);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            if constexpr (CNT == 5) { TTI_SFPNOP; TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6); }
        }
        if constexpr (CNT >= 6) {
            constexpr int slo = 30 - 2 * (K0 + 5), shi = 31 - (H0 + 5);
            TTI_SFPSHFT(slo, 4, 0, 5);
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
            TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
            TTI_SFPCAST(0, 0, 0);
            TTI_SFPMAD(0, 5, 6, 0, 0);
            TTI_SFPSHFT(shi, 3, 2, 5);
            TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
            TTI_SFPCAST(2, 2, 0);
            TTI_SFPMAD(2, 7, 0, 1, 0);
            TTI_SFPNOP;
            TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7);
        }
        sfpi::dst_reg++;
    }
}

// Fast 8-tile in-place DST unpack (STRATA_FAST_MCKP_DEQUANT=1):
// Reads DST[0] once into LReg[4], writes outputs K0+1..K0+7 to DST[1..7], and K0+0 to DST[0] last.
// Keep unrolling disabled to limit the instruction footprint. The next code shift
// separates the preceding MAD and store. The final store retains a NOP for that gap.
template <int K0>
inline void smdn_s2k_pass_fast8() {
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

// Fast 8-tile in-place DST unpack for S3_K (decode: DST[0]=lo -> LReg[4], DST[1]=hi -> LReg[3]).
#if defined(STRATA_S3K_V3)
template <int K0, int H0>
inline void smdn_s3k_pass_fast8() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC0E0);  // -7.0
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_USHORT, 4);  // 0b100 mask for hi << 2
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
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 64);
        TTI_SFPSHFT(slo2, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi2, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi3, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo4, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi4, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo5, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi5, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo6, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi6, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo7, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi7, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi0, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(slo1, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 0);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi1, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1);
        sfpi::dst_reg++;
    }
}
#else
template <int K0, int H0>
inline void smdn_s3k_pass_fast8() {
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
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 64);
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
#endif

// Fast 4-tile unpack for REM16==4 tail (unrolling is disabled to limit the code footprint).
template <int K0>
inline void smdn_s2k_pass_fast4() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC040);  // -3.0
    constexpr int sh0 = 30 - 2 * (K0 + 0);
    constexpr int sh1 = 30 - 2 * (K0 + 1);
    constexpr int sh2 = 30 - 2 * (K0 + 2);
    constexpr int sh3 = 30 - 2 * (K0 + 3);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        TTI_SFPSHFT(sh1, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(sh2, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 1);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(sh3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPSHFT(sh0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 0);
        sfpi::dst_reg++;
    }
}

template <int K0, int H0>
inline void smdn_s3k_pass_fast4() {
    TTI_SFPLOADI(5, 0, 0x4000);  // +2.0
    TTI_SFPLOADI(6, 0, 0xC0E0);  // -7.0
    TTI_SFPLOADI(7, 0, 0x4100);  // +8.0
    constexpr int slo0 = 30 - 2 * (K0 + 0), shi0 = 31 - (H0 + 0);
    constexpr int slo1 = 30 - 2 * (K0 + 1), shi1 = 31 - (H0 + 1);
    constexpr int slo2 = 30 - 2 * (K0 + 2), shi2 = 31 - (H0 + 2);
    constexpr int slo3 = 30 - 2 * (K0 + 3), shi3 = 31 - (H0 + 3);
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        TTI_SFPLOAD(3, 4, ADDR_MOD_7, 64);
        TTI_SFPSHFT(slo2, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi2, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        TTI_SFPSHFT(slo3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi3, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
        TTI_SFPSHFT(slo0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 0, 0);
        TTI_SFPSHFT(shi0, 3, 2, 5);
        TTI_SFPSHFT((-31) & 0xFFF, 2, 2, 1);
        TTI_SFPCAST(2, 2, 0);
        TTI_SFPMAD(2, 7, 0, 1, 0);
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

namespace smdn_c {

#define SMDN_UPARAMS_RC(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::RC, ##__VA_ARGS__)

template <int K0, int CNT>
ALWI void run_s2k() { MATH((SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s2k_pass<K0, CNT>), 0))); }

template <int K0, int H0, int CNT>
ALWI void run_s3k() { MATH((SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s3k_pass<K0, H0, CNT>), 0))); }

#ifdef TRISC_MATH
template <int K0>
static __attribute__((noinline)) void run_s2k_fast8_math() {
    SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s2k_pass_fast8<K0>), 0);
}

template <int K0, int H0>
static __attribute__((noinline)) void run_s3k_fast8_math() {
    SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s3k_pass_fast8<K0, H0>), 0);
}

template <int K0>
static __attribute__((noinline)) void run_s2k_fast4_math() {
    SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s2k_pass_fast4<K0>), 0);
}

template <int K0, int H0>
static __attribute__((noinline)) void run_s3k_fast4_math() {
    SMDN_UPARAMS_RC((ckernel::sfpu::smdn_s3k_pass_fast4<K0, H0>), 0);
}
#endif

template <int K0>
ALWI void run_s2k_fast8() { MATH((run_s2k_fast8_math<K0>())); }

template <int K0, int H0>
ALWI void run_s3k_fast8() { MATH((run_s3k_fast8_math<K0, H0>())); }

template <int K0>
ALWI void run_s2k_fast4() { MATH((run_s2k_fast4_math<K0>())); }

template <int K0, int H0>
ALWI void run_s3k_fast4() { MATH((run_s3k_fast4_math<K0, H0>())); }

ALWI void unpack_s2k_16(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);

    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<0, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<6, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<12, 4>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 4);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 4; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 4);
}

// Tail unpacks ALWAYS push 16 pages to cb_wu so rd_ptr/wr_ptr stay aligned at 0!
template <int K0>
ALWI void unpack_s2k_4(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<K0, 4>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 4; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

template <int K0>
ALWI void unpack_s2k_8(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<K0, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k<K0 + 6, 2>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 10);
    tile_regs_wait();
    for (uint32_t j = 1; j <= 2; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 10);
}

template <int H_BASE>
ALWI void unpack_s3k_16(uint32_t lo_idx, uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);

    tile_regs_acquire();
    copy_tile(code_cb, lo_idx, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<0, H_BASE + 0, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, lo_idx, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<6, H_BASE + 6, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, lo_idx, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<12, H_BASE + 12, 4>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 4);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 5; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 4);
}

template <int K0, int H0>
ALWI void unpack_s3k_4(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 1, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<K0, H0, 4>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 5; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

template <int K0, int H0>
ALWI void unpack_s3k_8(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 1, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<K0, H0, 6>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 6);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 7; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 6);

    tile_regs_acquire();
    copy_tile(code_cb, 1, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k<K0 + 6, H0 + 6, 2>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 10);
    tile_regs_wait();
    for (uint32_t j = 2; j <= 3; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 10);
}

static __attribute__((noinline)) void unpack_s2k_16_body_fast(uint32_t code_cb = cb_code) {
    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k_fast8<0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);

    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k_fast8<8>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);
}

ALWI void unpack_s2k_16_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    unpack_s2k_16_body_fast(code_cb);
}

template <int K0>
ALWI void unpack_s2k_4_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k_fast4<K0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 0; j < 4u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

template <int K0>
ALWI void unpack_s2k_8_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 0, 0);
    run_s2k_fast8<K0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

template <int H_BASE>
static __attribute__((noinline)) void unpack_s3k_16_body_fast(uint32_t lo_idx, uint32_t code_cb = cb_code) {
    tile_regs_acquire();
    copy_tile(code_cb, lo_idx, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k_fast8<0, H_BASE + 0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);

    tile_regs_acquire();
    copy_tile(code_cb, lo_idx, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k_fast8<8, H_BASE + 8>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);
}

template <int H_BASE>
ALWI void unpack_s3k_16_fast(uint32_t lo_idx, uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    unpack_s3k_16_body_fast<H_BASE>(lo_idx, code_cb);
}

template <int K0, int H0>
ALWI void unpack_s3k_4_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 1, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k_fast4<K0, H0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 0; j < 4u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

template <int K0, int H0>
ALWI void unpack_s3k_8_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    tile_regs_acquire();
    copy_tile(code_cb, 1, 0);
    copy_tile(code_cb, 0, 1);
    run_s3k_fast8<K0, H0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 16);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 16);
}

#if defined(STRATA_DST_FUSE_Q)
template <uint32_t IT>
ALWI void matmul_wu_multi(uint32_t x_k0, uint32_t n_q, uint32_t c, bool acc) {
    tile_regs_acquire();
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        cb_wait_front(cb_wu, 16);
        for (uint32_t k = 0; k < 16u; ++k) {
            sm_ops::lofi_mm(cb_xs, cb_wu, x_k0 + qi * 16u + k, k, 1, IT);
        }
        sm_ops::pop(cb_wu, 16);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(acc ? 1 : 0);
    pack_tile<true>(0, cb_d, c);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
}
#endif

template <uint32_t IT, uint32_t K_TILES>
ALWI void matmul_wu(uint32_t x_k0, uint32_t c, bool acc) {
    cb_wait_front(cb_wu, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K_TILES; ++k) {
        sm_ops::lofi_mm(cb_xs, cb_wu, x_k0 + k, k, 1, IT);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(acc ? 1 : 0);
    pack_tile<true>(0, cb_d, c);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    sm_ops::pop(cb_wu, 16);
}

ALWI void accum_ds(uint32_t ncols, bool ds_acc) {
    reconfig_data_format(cb_d, cb_s);
    pack_reconfig_data_format(cb_ds);
    sm_ops::mul_init(cb_d, cb_s);
    cb_wait_front(cb_d, ncols);
    cb_wait_front(cb_s, ncols);
    tile_regs_acquire();
    for (uint32_t j = 0; j < ncols; ++j) {
        mul_tiles(cb_d, cb_s, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(ds_acc ? 1 : 0);
    for (uint32_t j = 0; j < ncols; ++j) {
        pack_tile<true>(j, cb_ds, j);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    sm_ops::pop(cb_d, ncols);
    sm_ops::pop(cb_s, ncols);
}

}  // namespace smdn_c

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t IT = get_compile_time_arg_val(1);
    constexpr uint32_t KW = get_compile_time_arg_val(2);
#if defined(STRATA_MCKP_FAST)
    constexpr uint32_t FAST_MODE = get_compile_time_arg_val(3);
#else
    constexpr uint32_t FAST_MODE = 0u;
#endif
    constexpr uint32_t UNPACK_BIT = 1u;
    constexpr uint32_t COALESCE_BIT = 2u;
    constexpr bool FAST_UNPACK = (FAST_MODE & UNPACK_BIT) != 0u;
    constexpr bool COALESCE_32 = (FAST_MODE & COALESCE_BIT) != 0u;
    constexpr uint32_t NCH = IT / KW;
    constexpr uint32_t N_FULL16 = IT / 16u;
    constexpr uint32_t REM16 = IT % 16u;
    constexpr uint32_t N_FULL32 = IT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;

    const uint32_t col_in_bank = get_arg_val<uint32_t>(0);
#if defined(STRATA_DN_SPLIT)
    const uint32_t split_id = get_arg_val<uint32_t>(1);
    const uint32_t split_cnt = get_arg_val<uint32_t>(2);
#endif

    sm_ops::mm_init(cb_x, cb_w4, cb_acc, 6, 1, IT);
    silu_tile_init();

    cb_wait_front(cb_one, 1);
#if defined(STRATA_DN_REDUCE)
    constexpr uint32_t ncols = 1;
    constexpr bool has_bfp4 = false, has_strata = true;
    cb_reserve_back(cb_ds, 1);
    for (uint32_t s = 0; s < K; ++s) smdn_c::accum_ds(1, s != 0);
#else
    cb_wait_front(cb_meta, 1);
    uint32_t ncols = read_tile_value(cb_meta, 0, 0);
    uint32_t s_codec[16];
    for (uint32_t s = 0; s < K; ++s) {
        s_codec[s] = read_tile_value(cb_meta, 0, 4u + s);
    }
    sm_ops::pop(cb_meta, 1);

    cb_reserve_back(cb_acc, ncols);
    cb_reserve_back(cb_ds, ncols);
    bool has_bfp4 = false;
    bool has_strata = false;

    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t codec = s_codec[s];
        if (codec == CODEC_SKIP) continue;
#if defined(STRATA_DN_STAGE)
        if (codec != CODEC_S2K && codec != CODEC_S3K) continue;
#endif
#if defined(STRATA_DN_SPLIT)
        if (!dn_routed(codec)) continue;
#endif

        if (codec == CODEC_BFP4_R) {
            reconfig_data_format(cb_w4, cb_x);
            pack_reconfig_data_format(cb_acc);
            sm_ops::lofi_mm_init(cb_x, cb_w4, ncols, IT);
            cb_wait_front(cb_x, IT);
            tile_regs_acquire();
            for (uint32_t ch = 0; ch < NCH; ++ch) {
                const uint32_t ntiles = KW * ncols;
                const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
                cb_wait_front(wcb, ntiles);
                for (uint32_t k = 0; k < KW; ++k) {
                    sm_ops::lofi_mm(cb_x, wcb, ch * KW + k, k * ncols, ncols, IT);
                }
                sm_ops::pop(wcb, ntiles);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(has_bfp4 ? 1 : 0);
            for (uint32_t j = 0; j < ncols; ++j) {
                pack_tile<true>(j, cb_acc, j);
            }
            pack_reconfig_l1_acc(0);
            tile_regs_release();
            sm_ops::pop(cb_x, IT);
            has_bfp4 = true;
        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
            reconfig_data_format(cb_w2, cb_xs);
            sm_ops::srca_bfp2(cb_w2);
            pack_reconfig_data_format(cb_d);
            sm_ops::lofi_mm_init(cb_xs, cb_w2, ncols, IT);
            cb_wait_front(cb_xs, IT);
            cb_reserve_back(cb_d, ncols);
            tile_regs_acquire();
            for (uint32_t ch = 0; ch < NCH; ++ch) {
                const uint32_t ntiles = KW * ncols;
                const uint32_t wcb = (ch & 1u) ? cb_w2b : cb_w2;
                cb_wait_front(wcb, ntiles);
                for (uint32_t k = 0; k < KW; ++k) {
                    sm_ops::lofi_mm(cb_xs, wcb, ch * KW + k, k * ncols, ncols, IT);
                }
                sm_ops::pop(wcb, ntiles);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < ncols; ++j) {
                pack_tile(j, cb_d);
            }
            tile_regs_release();
            cb_push_back(cb_d, ncols);
            sm_ops::pop(cb_xs, IT);

#if !defined(STRATA_DN_STAGE)
            smdn_c::accum_ds(ncols, has_strata);
            has_strata = true;
#endif
#if defined(STRATA_GLIM_NATIVE)
        } else if (codec == CODEC_S2K || codec == CODEC_S3K) {
            cb_wait_front(cb_xs, IT);
            cb_reserve_back(cb_d, ncols);
            reconfig_data_format(cb_wu, cb_xs);
            pack_reconfig_data_format(cb_d);
            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
#if defined(STRATA_GLIM_DN_DUAL_NOC)
            uint32_t c = 0;
            for (; c + 1u < ncols; c += 2u) {
                tile_regs_acquire();
                cb_wait_front(cb_wu2, 16);
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 16u; ++k) {
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu2, k, k, 0, 1, IT);
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu, k, k, 1, 1, IT);
                }
                sm_ops::pop(cb_wu2, 16);
                sm_ops::pop(cb_wu, 16);
                cb_wait_front(cb_wu2, 16);
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 16u; ++k) {
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu2, 16u + k, k, 0, 1, IT);
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu, 16u + k, k, 1, 1, IT);
                }
                sm_ops::pop(cb_wu2, 16);
                sm_ops::pop(cb_wu, 16);
                cb_wait_front(cb_wu2, 16);
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 8u; ++k) {
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu2, 32u + k, k, 0, 1, IT);
                    sm_ops::lofi_mm_dst(cb_xs, cb_wu, 32u + k, k, 1, 1, IT);
                }
                sm_ops::pop(cb_wu2, 16);
                sm_ops::pop(cb_wu, 16);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(0);
                pack_tile<true>(0, cb_d, c);
                pack_tile<true>(1, cb_d, c + 1u);
                tile_regs_release();
            }
            if (c < ncols) {
                tile_regs_acquire();
                cb_wait_front(cb_wu2, 16);
                for (uint32_t k = 0; k < 16u; ++k) sm_ops::lofi_mm_dst(cb_xs, cb_wu2, k, k, 0, 1, IT);
                sm_ops::pop(cb_wu2, 16);
                cb_wait_front(cb_wu2, 16);
                for (uint32_t k = 0; k < 16u; ++k) sm_ops::lofi_mm_dst(cb_xs, cb_wu2, 16u + k, k, 0, 1, IT);
                sm_ops::pop(cb_wu2, 16);
                cb_wait_front(cb_wu2, 16);
                for (uint32_t k = 0; k < 8u; ++k) sm_ops::lofi_mm_dst(cb_xs, cb_wu2, 32u + k, k, 0, 1, IT);
                sm_ops::pop(cb_wu2, 16);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(0);
                pack_tile<true>(0, cb_d, c);
                tile_regs_release();
            }
#else
            for (uint32_t c = 0; c < ncols; ++c) {
#if defined(STRATA_DST_FUSE_Q)
                tile_regs_acquire();
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 16u; ++k) {
                    sm_ops::lofi_mm(cb_xs, cb_wu, k, k, 1, IT);
                }
                sm_ops::pop(cb_wu, 16);
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 16u; ++k) {
                    sm_ops::lofi_mm(cb_xs, cb_wu, 16u + k, k, 1, IT);
                }
                sm_ops::pop(cb_wu, 16);
                cb_wait_front(cb_wu, 16);
                for (uint32_t k = 0; k < 8u; ++k) {
                    sm_ops::lofi_mm(cb_xs, cb_wu, 32u + k, k, 1, IT);
                }
                sm_ops::pop(cb_wu, 16);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(0);
                pack_tile<true>(0, cb_d, c);
                tile_regs_release();
#else
                smdn_c::matmul_wu<IT, 16u>(0, c, false);
                smdn_c::matmul_wu<IT, 16u>(16, c, true);
                smdn_c::matmul_wu<IT, 8u>(32, c, true);
#endif
            }
#endif
            cb_push_back(cb_d, ncols);
            sm_ops::pop(cb_xs, IT);
            smdn_c::accum_ds(ncols, has_strata);
            has_strata = true;
#endif
        } else if (codec == CODEC_S2K) {
            cb_wait_front(cb_xs, IT);
            cb_reserve_back(cb_d, ncols);
            for (uint32_t c = 0; c < ncols; ++c) {
#ifdef STRATA_CODE_DUAL_NOC
                const uint32_t code_cb = (c & 1u) ? cb_code2 : cb_code;
#else
                constexpr uint32_t code_cb = cb_code;
#endif
                const uint32_t gc = col_in_bank + c;
                if constexpr (FAST_UNPACK) {
                    if constexpr (COALESCE_32) {
                        uint32_t q = 0;
#if defined(STRATA_COALESCE_64) && defined(STRATA_DST_FUSE_Q)
                        for (; q + 3u < 2u * N_FULL32; q += 4u) {
                            reconfig_data_format_srca(code_cb);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(code_cb);
                            for (uint32_t jj = 0; jj < 4u; ++jj) {
                                cb_wait_front(code_cb, 3);
                                smdn_c::unpack_s2k_16_body_fast(code_cb);
                                sm_ops::pop(code_cb, 3);
                            }
                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu_multi<IT>(q * 16u, 4u, c, q > 0u);
                        }
#endif
                        for (; q < 2u * N_FULL32; q += 2u) {
                            reconfig_data_format_srca(code_cb);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(code_cb);

                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s2k_16_body_fast(code_cb);
                            sm_ops::pop(code_cb, 3);

                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s2k_16_body_fast(code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
#if defined(STRATA_DST_FUSE_Q)
                            smdn_c::matmul_wu_multi<IT>(q * 16u, 2u, c, q > 0u);
#else
                            smdn_c::matmul_wu<IT, 16u>(q * 16u, c, q > 0u);
                            smdn_c::matmul_wu<IT, 16u>((q + 1u) * 16u, c, true);
#endif
                        }
                        if constexpr (HAS_HALF16) {
                            const uint32_t q = 2u * N_FULL32;
                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s2k_16_fast(code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu<IT, 16u>(q * 16u, c, q > 0u);
                        }
                    } else {
                        for (uint32_t q = 0; q < N_FULL16; ++q) {
                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s2k_16_fast(code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu<IT, 16u>(q * 16u, c, q > 0u);
                        }
                    }
                    if constexpr (REM16 == 4u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_c::unpack_s2k_4_fast<0>(code_cb); break;
                            case 1u: smdn_c::unpack_s2k_4_fast<4>(code_cb); break;
                            case 2u: smdn_c::unpack_s2k_4_fast<8>(code_cb); break;
                            default: smdn_c::unpack_s2k_4_fast<12>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        smdn_c::matmul_wu<IT, 4u>(N_FULL16 * 16u, c, N_FULL16 != 0u);
                    } else if constexpr (REM16 == 8u) {
                        cb_wait_front(code_cb, 3);
                        if ((gc & 1u) == 0u) {
                            smdn_c::unpack_s2k_8_fast<0>(code_cb);
                        } else {
                            smdn_c::unpack_s2k_8_fast<8>(code_cb);
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        smdn_c::matmul_wu<IT, 8u>(N_FULL16 * 16u, c, N_FULL16 != 0u);
                    }
                } else {
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        cb_wait_front(code_cb, 3);
                        smdn_c::unpack_s2k_16(code_cb);
                        sm_ops::pop(code_cb, 3);

                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 16; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, q * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(q > 0u ? 1 : 0);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    }
                    if constexpr (REM16 == 4u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_c::unpack_s2k_4<0>(code_cb); break;
                            case 1u: smdn_c::unpack_s2k_4<4>(code_cb); break;
                            case 2u: smdn_c::unpack_s2k_4<8>(code_cb); break;
                            default: smdn_c::unpack_s2k_4<12>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4u; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, N_FULL16 * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(N_FULL16 != 0u ? 1 : 0);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    } else if constexpr (REM16 == 8u) {
                        cb_wait_front(code_cb, 3);
                        if ((gc & 1u) == 0u) {
                            smdn_c::unpack_s2k_8<0>(code_cb);
                        } else {
                            smdn_c::unpack_s2k_8<8>(code_cb);
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 8u; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, N_FULL16 * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(N_FULL16 != 0u ? 1 : 0);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    }
                }
            }
            cb_push_back(cb_d, ncols);
            sm_ops::pop(cb_xs, IT);

#if !defined(STRATA_DN_STAGE)
            smdn_c::accum_ds(ncols, has_strata);
            has_strata = true;
#endif
        } else if (codec == CODEC_S3K) {
            cb_wait_front(cb_xs, IT);
            cb_reserve_back(cb_d, ncols);
            for (uint32_t c = 0; c < ncols; ++c) {
#ifdef STRATA_CODE_DUAL_NOC
                const uint32_t code_cb = (c & 1u) ? cb_code2 : cb_code;
#else
                constexpr uint32_t code_cb = cb_code;
#endif
                const uint32_t gc = col_in_bank + c;
                bool first_q = true;
                if constexpr (FAST_UNPACK) {
                    uint32_t h = 0;
#if defined(STRATA_COALESCE_64) && defined(STRATA_DST_FUSE_Q)
                    if constexpr (COALESCE_32) {
                        for (; h + 1u < N_FULL32; h += 2u) {
                            reconfig_data_format_srca(code_cb);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(code_cb);
                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s3k_16_body_fast<0>(1, code_cb);
                            smdn_c::unpack_s3k_16_body_fast<16>(2, code_cb);
                            sm_ops::pop(code_cb, 3);
                            cb_wait_front(code_cb, 3);
                            smdn_c::unpack_s3k_16_body_fast<0>(1, code_cb);
                            smdn_c::unpack_s3k_16_body_fast<16>(2, code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu_multi<IT>((2u * h) * 16u, 4u, c, !first_q);
                            first_q = false;
                        }
                    }
#endif
                    for (; h < N_FULL32; ++h) {
                        cb_wait_front(code_cb, 3);
                        if constexpr (COALESCE_32) {
                            reconfig_data_format_srca(code_cb);
                            pack_reconfig_data_format(cb_wu);
                            sm_ops::copy_init(code_cb);
                            smdn_c::unpack_s3k_16_body_fast<0>(1, code_cb);
                            smdn_c::unpack_s3k_16_body_fast<16>(2, code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
#if defined(STRATA_DST_FUSE_Q)
                            smdn_c::matmul_wu_multi<IT>((2u * h) * 16u, 2u, c, !first_q);
                            first_q = false;
#else
                            smdn_c::matmul_wu<IT, 16u>((2u * h) * 16u, c, !first_q);
                            first_q = false;
                            smdn_c::matmul_wu<IT, 16u>((2u * h + 1u) * 16u, c, true);
#endif
                        } else {
                            smdn_c::unpack_s3k_16_fast<0>(1, code_cb);
                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu<IT, 16u>((2u * h) * 16u, c, !first_q);
                            first_q = false;

                            smdn_c::unpack_s3k_16_fast<16>(2, code_cb);
                            sm_ops::pop(code_cb, 3);
                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                            smdn_c::matmul_wu<IT, 16u>((2u * h + 1u) * 16u, c, true);
                        }
                    }
                    if constexpr (HAS_HALF16) {
                        const uint32_t q_odd = 2u * N_FULL32;
                        cb_wait_front(code_cb, 3);
                        if ((gc & 1u) == 0u) {
                            smdn_c::unpack_s3k_16_fast<0>(1, code_cb);
                        } else {
                            smdn_c::unpack_s3k_16_fast<16>(1, code_cb);
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        smdn_c::matmul_wu<IT, 16u>(q_odd * 16u, c, !first_q);
                    }
                    if constexpr (REM16 == 4u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 7u) {
                            case 0u: smdn_c::unpack_s3k_4_fast<0, 0>(code_cb); break;
                            case 1u: smdn_c::unpack_s3k_4_fast<4, 4>(code_cb); break;
                            case 2u: smdn_c::unpack_s3k_4_fast<8, 8>(code_cb); break;
                            case 3u: smdn_c::unpack_s3k_4_fast<12, 12>(code_cb); break;
                            case 4u: smdn_c::unpack_s3k_4_fast<0, 16>(code_cb); break;
                            case 5u: smdn_c::unpack_s3k_4_fast<4, 20>(code_cb); break;
                            case 6u: smdn_c::unpack_s3k_4_fast<8, 24>(code_cb); break;
                            default: smdn_c::unpack_s3k_4_fast<12, 28>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        smdn_c::matmul_wu<IT, 4u>(N_FULL16 * 16u, c, N_FULL16 != 0u);
                    } else if constexpr (REM16 == 8u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_c::unpack_s3k_8_fast<0, 0>(code_cb); break;
                            case 1u: smdn_c::unpack_s3k_8_fast<8, 8>(code_cb); break;
                            case 2u: smdn_c::unpack_s3k_8_fast<0, 16>(code_cb); break;
                            default: smdn_c::unpack_s3k_8_fast<8, 24>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        smdn_c::matmul_wu<IT, 8u>(N_FULL16 * 16u, c, N_FULL16 != 0u);
                    }
                } else {
                    for (uint32_t h = 0; h < N_FULL32; ++h) {
                        cb_wait_front(code_cb, 3);
                        smdn_c::unpack_s3k_16<0>(1, code_cb);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 16; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, (2u * h) * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(first_q ? 0 : 1);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                        first_q = false;

                        smdn_c::unpack_s3k_16<16>(2, code_cb);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 16; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, (2u * h + 1u) * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(1);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                        sm_ops::pop(code_cb, 3);
                    }
                    if constexpr (HAS_HALF16) {
                        const uint32_t q_odd = 2u * N_FULL32;
                        cb_wait_front(code_cb, 3);
                        if ((gc & 1u) == 0u) {
                            smdn_c::unpack_s3k_16<0>(1, code_cb);
                        } else {
                            smdn_c::unpack_s3k_16<16>(1, code_cb);
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 16; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, q_odd * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(first_q ? 0 : 1);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    }
                    if constexpr (REM16 == 4u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 7u) {
                            case 0u: smdn_c::unpack_s3k_4<0, 0>(code_cb); break;
                            case 1u: smdn_c::unpack_s3k_4<4, 4>(code_cb); break;
                            case 2u: smdn_c::unpack_s3k_4<8, 8>(code_cb); break;
                            case 3u: smdn_c::unpack_s3k_4<12, 12>(code_cb); break;
                            case 4u: smdn_c::unpack_s3k_4<0, 16>(code_cb); break;
                            case 5u: smdn_c::unpack_s3k_4<4, 20>(code_cb); break;
                            case 6u: smdn_c::unpack_s3k_4<8, 24>(code_cb); break;
                            default: smdn_c::unpack_s3k_4<12, 28>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4u; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, N_FULL16 * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(N_FULL16 != 0u ? 1 : 0);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    } else if constexpr (REM16 == 8u) {
                        cb_wait_front(code_cb, 3);
                        switch (gc & 3u) {
                            case 0u: smdn_c::unpack_s3k_8<0, 0>(code_cb); break;
                            case 1u: smdn_c::unpack_s3k_8<8, 8>(code_cb); break;
                            case 2u: smdn_c::unpack_s3k_8<0, 16>(code_cb); break;
                            default: smdn_c::unpack_s3k_8<8, 24>(code_cb); break;
                        }
                        sm_ops::pop(code_cb, 3);
                        reconfig_data_format(cb_wu, cb_xs);
                        pack_reconfig_data_format(cb_d);
                        sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, IT);
                        cb_wait_front(cb_wu, 16);
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 8u; ++k) {
                            sm_ops::lofi_mm(cb_xs, cb_wu, N_FULL16 * 16u + k, k, 1, IT);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(N_FULL16 != 0u ? 1 : 0);
                        pack_tile<true>(0, cb_d, c);
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        sm_ops::pop(cb_wu, 16);
                    }
                }
            }
            cb_push_back(cb_d, ncols);
            sm_ops::pop(cb_xs, IT);

#if !defined(STRATA_DN_STAGE)
            smdn_c::accum_ds(ncols, has_strata);
            has_strata = true;
#endif
        }
    }

#if defined(STRATA_DN_STAGE)
    // D and S are consumed by the writer. Do not add a pair of subtotals.
    sm_ops::pop(cb_one, 1);
    return;
#endif
#endif

#if defined(STRATA_DN_SPLIT)
    if (split_cnt > 1u) {
        if (!has_strata && !has_bfp4) {
            reconfig_data_format_srca(cb_x);
            pack_reconfig_data_format(cb_acc);
            sm_ops::copy_init(cb_x);
            cb_wait_front(cb_x, 1);
            tile_regs_acquire();
            for (uint32_t j = 0; j < ncols; ++j) {
                copy_tile(cb_x, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            for (uint32_t j = 0; j < ncols; ++j) {
                pack_tile<true>(j, cb_acc, j);
            }
            tile_regs_release();
            cb_push_back(cb_acc, ncols);
            sm_ops::pop(cb_x, 1);
        } else if (has_strata && !has_bfp4) {
            cb_push_back(cb_ds, ncols);
            reconfig_data_format(cb_ds, cb_one);
            pack_reconfig_data_format(cb_acc);
            sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
            cb_wait_front(cb_ds, ncols);
            tile_regs_acquire();
            for (uint32_t j = 0; j < ncols; ++j) {
                matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            for (uint32_t j = 0; j < ncols; ++j) {
                pack_tile<true>(j, cb_acc, j);
            }
            tile_regs_release();
            cb_push_back(cb_acc, ncols);
            sm_ops::pop(cb_ds, ncols);
        } else {
            if (has_strata) {
                cb_push_back(cb_ds, ncols);
                reconfig_data_format(cb_ds, cb_one);
                pack_reconfig_data_format(cb_acc);
                sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
                cb_wait_front(cb_ds, ncols);
                tile_regs_acquire();
                for (uint32_t j = 0; j < ncols; ++j) {
                    matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(1);
                for (uint32_t j = 0; j < ncols; ++j) {
                    pack_tile<true>(j, cb_acc, j);
                }
                pack_reconfig_l1_acc(0);
                tile_regs_release();
                sm_ops::pop(cb_ds, ncols);
            }
            cb_push_back(cb_acc, ncols);
        }

        if (split_id > 0u) {
            sm_ops::pop(cb_one, 1);
            return;
        }

        const uint32_t n_peers = split_cnt - 1u;
        const uint32_t n_recv = n_peers * ncols;
        cb_wait_front(cb_acc, ncols);
        cb_wait_front(cb_part, n_recv);
        cb_reserve_back(cb_out, ncols);
        pack_reconfig_data_format(cb_out);
        for (uint32_t j = 0; j < ncols; ++j) {
            reconfig_data_format_srca(cb_acc);
            sm_ops::copy_init(cb_acc);
            tile_regs_acquire();
            copy_tile(cb_acc, j, 0);
            for (uint32_t p = 0; p < n_peers; ++p) {
                copy_tile(cb_part, p * ncols + j, 1u + p);
            }
            add_binary_tile_init();
            for (uint32_t p = 0; p < n_peers; ++p) {
                add_binary_tile(0, 1u + p, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_part, n_recv);
        sm_ops::pop(cb_acc, ncols);
        sm_ops::pop(cb_one, 1);
        return;
    }
#endif

    if (!has_strata && !has_bfp4) {
        reconfig_data_format_srca(cb_x);
        pack_reconfig_data_format(cb_out);
        sm_ops::copy_init(cb_x);
        cb_wait_front(cb_x, 1);
        cb_reserve_back(cb_out, ncols);
        tile_regs_acquire();
        for (uint32_t j = 0; j < ncols; ++j) {
            copy_tile(cb_x, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < ncols; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_x, 1);
    } else if (has_strata && !has_bfp4) {
        cb_push_back(cb_ds, ncols);
        reconfig_data_format(cb_ds, cb_one);
        pack_reconfig_data_format(cb_out);
        sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
        cb_wait_front(cb_ds, ncols);
        cb_reserve_back(cb_out, ncols);
        tile_regs_acquire();
        for (uint32_t j = 0; j < ncols; ++j) {
            matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < ncols; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_ds, ncols);
    } else {
        if (has_strata) {
            cb_push_back(cb_ds, ncols);
            reconfig_data_format(cb_ds, cb_one);
            pack_reconfig_data_format(cb_acc);
            sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
            cb_wait_front(cb_ds, ncols);
            tile_regs_acquire();
            for (uint32_t j = 0; j < ncols; ++j) {
                matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_l1_acc(1);
            for (uint32_t j = 0; j < ncols; ++j) {
                pack_tile<true>(j, cb_acc, j);
            }
            pack_reconfig_l1_acc(0);
            tile_regs_release();
            sm_ops::pop(cb_ds, ncols);
        }
        cb_push_back(cb_acc, ncols);
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_out);
        sm_ops::copy_init(cb_acc);
        cb_wait_front(cb_acc, ncols);
        cb_reserve_back(cb_out, ncols);
        tile_regs_acquire();
        for (uint32_t j = 0; j < ncols; ++j) {
            copy_tile(cb_acc, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < ncols; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, ncols);
        sm_ops::pop(cb_acc, ncols);
    }
    sm_ops::pop(cb_one, 1);
}

#endif
