// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#if defined(STRATA_TRIT_HOST)
#include <stddef.h>
#include <stdint.h>

// For each of five adjacent face lanes, move the corresponding base-three
// digit into a byte of a uint64. Adding five such lookups transposes a 5x5
// patch of trits without division. The same transform verifies the inverse.
static inline uint64_t trit_transpose_word(
    const uint64_t lut[5][256], unsigned a, unsigned b, unsigned c, unsigned d, unsigned e
) {
    return lut[0][a] + lut[1][b] + lut[2][c] + lut[3][d] + lut[4][e];
}

static int transpose_trit_group(
    const uint8_t *base, size_t stride, size_t live, uint8_t *byte, const uint64_t lut[5][256]
) {
    const uint8_t zeros[208] = {0};
    const uint8_t *tile[5];
    for (unsigned t = 0; t < 5; ++t) {
        tile[t] = t < live ? base + t * stride : zeros;
        if (t < live && (tile[t][204] < 81 || tile[t][204] >= 162 ||
                         tile[t][205] || tile[t][206] || tile[t][207])) {
            return 1;
        }
    }
    unsigned invalid = 0;
    for (unsigned p = 0; p < 205; ++p) {
        unsigned a = tile[0][p], b = tile[1][p], c = tile[2][p], d = tile[3][p], e = tile[4][p];
        invalid |= (a >= 243) | (b >= 243) | (c >= 243) | (d >= 243) | (e >= 243);
        uint64_t word = trit_transpose_word(lut, a, b, c, d, e);
        uint8_t *out = byte + p * 20u;
        out[0] = word;
        out[4] = word >> 8;
        out[8] = word >> 16;
        out[12] = word >> 24;
        if (p < 204) out[16] = word >> 32;
    }
    if (invalid) return 1;

    // The missing 1,025th lane has digit 1 in each live source tile.
    const unsigned pad = (unsigned[]){0, 1, 4, 13, 40, 121}[live];
    uint64_t unequal = 0;
    for (unsigned p = 0; p < 205; ++p) {
        const uint8_t *out = byte + p * 20u;
        const uint64_t back = trit_transpose_word(lut, out[0], out[4], out[8], out[12], p < 204 ? out[16] : pad);
        const uint64_t want = tile[0][p] | ((uint64_t)tile[1][p] << 8) | ((uint64_t)tile[2][p] << 16) |
                              ((uint64_t)tile[3][p] << 24) | ((uint64_t)tile[4][p] << 32);
        unequal |= back ^ want;
    }
    return unequal != 0;
}

// Source is one contiguous split or core slice of the original bank.
// Destination is the entire transposed bank blob for this expert.
int transpose_strata_5trit_checked(
    const uint8_t *src, size_t src_bytes, uint8_t *pages, size_t page_bytes,
    const uint64_t lut[5][256], size_t lut_bytes,
    size_t kt, size_t bank_cols, size_t col0, size_t slice_cols
) {
    const size_t full = kt / 20, rem = kt % 20;
    if (!src || !pages || !lut || lut_bytes < 5 * sizeof(*lut) ||
        !kt || !slice_cols || col0 > bank_cols || slice_cols > bank_cols - col0 ||
        (rem != 0 && rem != 8 && rem != 12) || slice_cols > SIZE_MAX / 208) {
        return 1;
    }

    const size_t stride = slice_cols * 208;
    const size_t pairs = bank_cols / 2 + (bank_cols % 2 != 0);
    const size_t groups_of_four = bank_cols / 4 + (bank_cols % 4 != 0);
    const size_t tail_pages = rem ? pairs + (rem == 12 ? groups_of_four : 0) : 0;
    const size_t page_capacity = page_bytes / 4096;
    if (kt > src_bytes / stride || tail_pages > page_capacity ||
        full > (page_capacity - tail_pages) / bank_cols) {
        return 1;
    }

    for (size_t c = 0; c < slice_cols; ++c) {
        const size_t col = col0 + c;
        for (size_t k = 0; k < kt;) {
            size_t page = k / 20 * bank_cols + col;
            size_t byte = k % 20 / 5;
            if (k >= full * 20) {
                page = full * bank_cols + col / 2;
                byte += (col % 2) * 2;
                if (rem == 12 && k % 20 == 10) {
                    page = full * bank_cols + pairs + col / 4;
                    byte = col % 4;
                }
            }
            const size_t live = kt - k < 5 ? kt - k : 5;
            if (transpose_trit_group(src + k * stride + c * 208, stride, live,
                                     pages + page * 4096 + byte, lut)) {
                return 1;
            }
            k += live;
        }
    }
    return 0;
}

#else

// The adapter splices these fragments at verified sites in the stock kernel.
// @begin-support
#include "api/debug/assert.h"

namespace strata_trit {
constexpr uint32_t CODEC_S15_5TRIT_T = 5;
constexpr uint32_t code_cb = 4;
constexpr uint32_t decode_weights = 17;
constexpr uint32_t page_bytes = 4096;
constexpr uint32_t code_step = 3;

// A full page has four successive groups of five K tiles. A tail page
// serves two columns, followed by one page per four columns for digits 10–11.
template <uint32_t K>
constexpr uint32_t page_end(uint32_t k) {
    static_assert(K % 20u == 0u || K % 20u == 8u || K % 20u == 12u);
    constexpr uint32_t full = K / 20u * 20u;
    if (k < full) return (k / 20u + 1u) * 20u;
    if constexpr (K % 20u == 12u) {
        if (k < full + 10u) return full + 10u;
    }
    return K;
}

template <uint32_t K>
constexpr uint32_t page_index(uint32_t k, uint32_t cols, uint32_t col) {
    constexpr uint32_t groups = K / 20u;
    if (k < groups * 20u) return k / 20u * cols + col;
    if constexpr (K % 20u == 12u) {
        if (k >= groups * 20u + 10u) return groups * cols + (cols + 1u) / 2u + col / 4u;
    }
    return groups * cols + col / 2u;
}

template <uint32_t K>
constexpr uint32_t byte_index(uint32_t k, uint32_t col) {
    constexpr uint32_t full = K / 20u * 20u;
    if (k < full) return (k % 20u) / 5u;
    if constexpr (K % 20u == 12u) {
        if (k >= full + 10u) return col % 4u;
    }
    return 2u * (col % 2u) + (k - full) / 5u;
}
// Count page ends in [0, k], independently of the page-walking loop.
template <uint32_t K>
constexpr uint32_t closed_pages(uint32_t k) {
    constexpr uint32_t full = K / 20u;
    constexpr uint32_t tail = K % 20u;
    return k / 20u + (tail == 12u && k >= full * 20u + 10u) + (tail != 0u && k == K);
}
}  // namespace strata_trit

#if defined(STRATA_GU_COMPUTE) || defined(STRATA_DN_COMPUTE) || defined(STRATA_BMGU_COMPUTE) || defined(STRATA_BMDN_COMPUTE)
#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Copy byte B from DST0 and expand it into DST1–5. For x <= 242,
// (x * 171) >> 9 is floor(x / 3), and x - 3*q - 1 is the signed trit.
template <int B_IDX>
inline void expand_strata_trit_byte() {
    TTI_SFPLOADI(5, 2, 171);      // L5 = 171 (USHORT)
    TTI_SFPLOADI(6, 0, 0xC040);   // L6 = -3.0f
    TTI_SFPLOADI(7, 0, 0xBF80);   // L7 = -1.0f
#pragma GCC unroll 0
    for (int it = 0; it < 8; ++it) {
        TTI_SFPLOAD(4, 4, ADDR_MOD_7, 0);
        if constexpr (B_IDX == 3) {
            TTI_SFPSHFT((-24) & 0xFFF, 4, 0, 5);
        } else {
            constexpr int shl = 24 - 8 * B_IDX;
            TTI_SFPSHFT(shl, 4, 0, 5);
            TTI_SFPSHFT((-24) & 0xFFF, 0, 0, 1);
        }
        // Trit 0
        TTI_SFPMUL24(0, 5, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPCAST(0, 1, 0);
        TTI_SFPSHFT((-9) & 0xFFF, 2, 0, 5);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(2, 6, 1, 4, 0);
        // Trit 1 (interleaves trit 0 finish + store)
        TTI_SFPMUL24(0, 5, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPMAD(4, p_sfpu::LCONST_1, 7, 4, 0);
        TTI_SFPCAST(0, 1, 0);
        TTI_SFPSTORE(4, 3, ADDR_MOD_7, 64 * 1);
        TTI_SFPSHFT((-9) & 0xFFF, 2, 0, 5);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(2, 6, 1, 4, 0);
        // Trit 2
        TTI_SFPMUL24(0, 5, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPMAD(4, p_sfpu::LCONST_1, 7, 4, 0);
        TTI_SFPCAST(0, 1, 0);
        TTI_SFPSTORE(4, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-9) & 0xFFF, 2, 0, 5);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(2, 6, 1, 4, 0);
        // Trit 3
        TTI_SFPMUL24(0, 5, p_sfpu::LCONST_0, 2, 0);
        TTI_SFPMAD(4, p_sfpu::LCONST_1, 7, 4, 0);
        TTI_SFPCAST(0, 1, 0);
        TTI_SFPSTORE(4, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-9) & 0xFFF, 2, 0, 5);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(2, 6, 1, 4, 0);
        // Trit 4 (L2 already holds float(x4)!)
        TTI_SFPMAD(2, p_sfpu::LCONST_1, 7, 3, 0);
        TTI_SFPMAD(4, p_sfpu::LCONST_1, 7, 4, 0);
        TTI_SFPSTORE(3, 3, ADDR_MOD_7, 64 * 5);
        TTI_SFPSTORE(4, 3, ADDR_MOD_7, 64 * 4);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace strata_trit {
template <int Byte>
ALWI void expand_byte() {
    MATH((_llk_math_eltwise_unary_sfpu_params_((ckernel::sfpu::expand_strata_trit_byte<Byte>), 0, ckernel::VectorMode::RC)));
}

template <uint32_t K, uint32_t Output>
static __attribute__((noinline)) void unpack_range(
    uint32_t col, uint32_t begin, uint32_t end, uint32_t& front_end) {
    ASSERT(begin < end && end <= K && front_end >= begin);
#if ASSERT_ENABLED
    uint32_t waited = 0, popped = 0, packed = 0;
    const bool has_front = front_end > begin;
#endif
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(Output);
    sm_ops::copy_init(code_cb);
    for (uint32_t k = begin; k < end;) {
        if (k == front_end) {
            cb_wait_front(code_cb, code_step);
            front_end = page_end<K>(k);
#if ASSERT_ENABLED
            ++waited;
#endif
        }
        const uint32_t first = k / 5u * 5u;
        const uint32_t last = first + 5u < end ? first + 5u : end;
        const uint32_t slot = byte_index<K>(k, col);
        if constexpr (K % 20u != 0u) {
            constexpr uint32_t full = K / 20u * 20u;
            if (k >= full) {
                ASSERT(K % 20u == 12u && k >= full + 10u ? slot == col % 4u : slot / 2u == col % 2u);
            }
        }
        tile_regs_acquire();
        copy_tile(code_cb, 0, 0);
        switch (slot) {
            case 0u: expand_byte<0>(); break;
            case 1u: expand_byte<1>(); break;
            case 2u: expand_byte<2>(); break;
            default: expand_byte<3>(); break;
        }
        tile_regs_commit();
        tile_regs_wait();
#if ASSERT_ENABLED
        packed += last - k;
#endif
        for (; k < last; ++k) pack_tile<true>(1u + k - first, Output, k - begin);
        tile_regs_release();
        if (k == front_end) {
            sm_ops::pop(code_cb, code_step);
#if ASSERT_ENABLED
            ++popped;
#endif
        }
    }
#if ASSERT_ENABLED
    const uint32_t completed = closed_pages<K>(end) - closed_pages<K>(begin);
    ASSERT(packed == end - begin);
    ASSERT(popped == completed);
    ASSERT(waited + has_front == completed + (end < front_end));
#endif
}

template <uint32_t K, uint32_t Capacity, uint32_t X, uint32_t Partial>
static __attribute__((noinline)) void decode_column(
    uint32_t col, uint32_t begin, uint32_t end, uint32_t partial_col) {
    cb_reserve_back(decode_weights, Capacity);
    uint32_t front_end = begin;
    unpack_range<K, decode_weights>(col, begin, end, front_end);
    // A GU scale pass can end inside a page. The reader sends it again for
    // the next pass, which starts at the appropriate digit of that page.
    if (end < front_end) sm_ops::pop(code_cb, code_step);
    cb_push_back(decode_weights, Capacity);
    cb_wait_front(decode_weights, Capacity);

    reconfig_data_format(decode_weights, X);
    pack_reconfig_data_format(Partial);
    sm_ops::lofi_mm_init(X, decode_weights, 1, K);
    tile_regs_acquire();
    for (uint32_t k = begin; k < end; ++k) {
        sm_ops::lofi_mm(X, decode_weights, k, k - begin, 1, K);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(0);
    pack_tile<true>(0, Partial, partial_col);
    tile_regs_release();
    sm_ops::pop(decode_weights, Capacity);
}

template <uint32_t K, uint32_t Output>
ALWI void prefill_block(uint32_t col, uint32_t q, uint32_t& front_end) {
    // Stock scale_and_mm_16 and scale_and_mm_8 leave pack L1 accumulation disabled.
    const uint32_t begin = 16u * q;
    const uint32_t end = begin + 16u < K ? begin + 16u : K;
    cb_reserve_back(Output, 16);
    unpack_range<K, Output>(col, begin, end, front_end);
    // The stock eight-tile tail consumes 16 CB slots and reads only eight.
    cb_push_back(Output, 16);
}
}  // namespace strata_trit
#else
namespace strata_trit {
template <uint32_t K>
__attribute__((noinline)) void read_columns(
    uint32_t bank, uint32_t addr, uint32_t bank_cols, uint32_t col0, uint32_t cols,
    uint32_t begin, uint32_t end, uint32_t vc) {
    ASSERT(begin < end && end <= K && col0 + cols <= bank_cols);
    for (uint32_t col = col0; col < col0 + cols; ++col) {
#if ASSERT_ENABLED
        uint32_t published = 0;
#endif
        for (uint32_t k = begin; k < end; k = page_end<K>(k)) {
            cb_reserve_back(code_cb, code_step);
            const uint32_t src = addr + page_index<K>(k, bank_cols, col) * page_bytes;
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src),
                           get_write_ptr(code_cb), page_bytes, noc_index, vc);
            noc_async_read_barrier();
            cb_push_back(code_cb, code_step);
#if ASSERT_ENABLED
            ++published;
#endif
        }
#if ASSERT_ENABLED
        const uint32_t expected = closed_pages<K>(end) - closed_pages<K>(begin) + (end < page_end<K>(end - 1u));
        ASSERT(published == expected);
#endif
    }
}
}  // namespace strata_trit
#endif
// @end-support

// @trit {"kernel":"gu","name":"reader_support","left":"#include \"strata_cb_order.h\"\n","right":"#if (STRATA_CB_","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"gu","name":"reader_legacy_exponents","left":"    }\n","right":"    if (need_5trit) {\n","size":78,"sha256":"fc9316e26cd6f75718acf9697af62607cd669730473aafdc768de2c5b28f77cd"}
// @end-trit

// @trit {"kernel":"gu","name":"reader_legacy_buffer","left":"\n","right":"    for (uint32_t u = 0; u < n_units; ++u) {\n","size":51,"sha256":"73d29ddbc5c5c7f6c58fd545ca5d3e9e701e7b311a592c68aaa5ec330cf6984c"}
// @end-trit

// @trit {"kernel":"gu","name":"reader_codecs","left":"\n","right":"            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);\n","size":3754,"sha256":"ea834a1b8e4ddeef8a61351896227981e44a49d7aa74318a60f9f9870bf7dbf5"}
        if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t begin = pass * KT_PER_PASS;
                const uint32_t end = begin + KT_PER_PASS < KT ? begin + KT_PER_PASS : KT;
                strata_trit::read_columns<KT>(bank, wbase, bcols, col_off, cols, begin, end, vc);
            }
        } else if (codec == CODEC_S2K) {
// @end-trit

// @trit {"kernel":"gu","name":"writer_legacy_exponents","left":"    }\n","right":"    if (need_5trit) {\n","size":79,"sha256":"208edca96aa0e2dfc7d4244266e5c218126e467597f6af0f6f9cf7b9885d83a2"}
// @end-trit

// @trit {"kernel":"gu","name":"writer_legacy_buffer","left":"\n","right":"    const uint32_t stages[2] = {stage0_l1, stage1_l1};\n","size":53,"sha256":"ef0f4bfcafd2fe00c4de0a6cab8c0fa0bb39ed71f0946519de6393c506028b03"}
// @end-trit

// @trit {"kernel":"gu","name":"writer_legacy_io","left":"\n","right":"        cb_wait_front(cb_out, OUT_STEP);\n","size":3461,"sha256":"94ab8e2c2a708bd7bca936dae104f2a387cbb557c155f30cda801957f2057c16"}
// @end-trit

// @trit {"kernel":"gu","name":"compute_support","left":"#include \"strata_compat.h\"\n","right":"#include \"api/compute/eltwise_unary/eltwise_unary.h\"\n","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"gu","name":"compute_init","left":"\n","right":"    silu_tile_init();\n","size":52,"sha256":"4d345b5466927078097005c766244a2b725d48208e5b12ef93ecb7c1b90312a5"}
    sm_ops::mm_init(cb_xs, cb_wu, cb_out, 6, 1, KT);
// @end-trit

// @trit {"kernel":"gu","name":"compute_codecs","left":"\n","right":"            cb_reserve_back(cb_ds, NC_FIXED);\n","size":3454,"sha256":"b82ca9636073556aec3a27ac924f07e8bcb016e12adb2c4db13ec633b264f67c"}
        if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            constexpr uint32_t PASS_TILES = 32u * GT;
            static_assert(KT % 20u != 12u, "five-trit GU compute only receives column parity");
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t begin = pass * PASS_TILES;
                const uint32_t end = begin + PASS_TILES < KT ? begin + PASS_TILES : KT;
                cb_reserve_back(cb_d, NC_FIXED);
                for (uint32_t c = 0; c < cols; ++c) {
                    // GU split offsets are even. Tail bytes use only column parity.
                    strata_trit::decode_column<KT, 128, cb_xs, cb_d>(c, begin, end, c);
                }
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > 0u);
            }
            smoe_c::finalize_ds_act<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits);
        } else if (codec == CODEC_S2K) {
// @end-trit

#endif
