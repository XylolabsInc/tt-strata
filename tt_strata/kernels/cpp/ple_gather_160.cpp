// SPDX-License-Identifier: Apache-2.0
// Blackhole PLE gather + RNE BF16 unpacker for ROW_DIM=160 (Qwen3.8-Flash-Next).
//
// Supports:
//   - IS_INT4 == 1: INT4-b32 symmetric [-7..+7] stored as nibble (q+8 in 1..15).
//       32 rows/page -> 2560 B codes (32*80 B) + 320 B scales (32*10 B) = 2880 B = 45 * 64 B.
//   - IS_INT4 == 0: INT2-b32 symmetric {-1.5,-0.5,+0.5,+1.5}.
//       32 rows/page -> 1280 B codes (32*40 B) + 320 B scales (32*10 B) = 1600 B = 25 * 64 B.
//   - Two interleaved DRAM tensors (dram_lo for page < SPLIT_PAGES, dram_hi for page >= SPLIT_PAGES)
//     so every uint32 tensor stays strictly < 2^31 elements (works up to 16+ GiB per chip!).
//   - Runtime per-chip cfg tensor (64 B): [h_start, row_base, local_rows] so the SAME ProgramDescriptor
//     runs on MeshShape(1, 2) with chip 0 serving heads 0..7 (rows 0..160M) and chip 1 serving
//     heads 8..15 (rows 160M..320M)!
//   - HASH_MODE == 0 (prefill S tokens): reads [S, 16] uint32 global row_ids, outputs [S, H_COUNT*160] BF16.
//   - HASH_MODE == 1 (decode S=1, trace-safe): reads tok_u32 + 64B history + 320B meta, updates history,
//     hashes global row_ids[h_start..h_start+H_COUNT-1], gathers & unpacks [1, H_COUNT*160] BF16.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

constexpr uint32_t ROW_DIM = 160u;
constexpr uint32_t BLOCKS = 5u;
constexpr uint32_t ROWS_PER_PAGE = 32u;

static inline uint16_t mul_u3_bf16(uint16_t s, uint32_t k) {
    // Exact RNE BF16 multiplication s * k for integer k in [1..7]. Proven 0 mismatches / 458,752 cases.
    const uint16_t sign = static_cast<uint16_t>(s & 0x8000u);
    const uint32_t exp = (s >> 7) & 0xFFu;
    const uint32_t mant = s & 0x7Fu;
    if (exp == 0xFFu) {
        return mant ? static_cast<uint16_t>(s | 0x0040u) : s;
    }
    uint32_t v, new_exp, shift;
    if (exp == 0u) {
        v = k * mant;
        if (v == 0u) return sign;
        if (v < 128u) return static_cast<uint16_t>(sign | v);
        uint32_t msb = 7u;
        while ((v >> (msb + 1u)) != 0u) ++msb;
        shift = msb - 7u;
        new_exp = 1u + shift;
    } else {
        v = k * (0x80u | mant);
        uint32_t msb = 7u;
        while ((v >> (msb + 1u)) != 0u) ++msb;
        shift = msb - 7u;
        new_exp = exp + shift;
    }
    uint32_t q;
    if (shift == 0u) {
        q = v;
    } else {
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = v & ((1u << shift) - 1u);
        q = v >> shift;
        if (rem > half || (rem == half && (q & 1u))) {
            q += 1u;
            if (q == 256u) {
                q = 128u;
                new_exp += 1u;
            }
        }
    }
    if (new_exp >= 255u) return static_cast<uint16_t>(sign | 0x7F80u);
    return static_cast<uint16_t>(sign | (new_exp << 7) | (q & 0x7Fu));
}

static inline uint16_t mul_half_bf16(uint16_t s) {
    const uint16_t sign = static_cast<uint16_t>(s & 0x8000u);
    const uint32_t exp = (s >> 7) & 0xFFu;
    const uint32_t mant = s & 0x7Fu;
    if (exp == 0xFFu) return mant ? static_cast<uint16_t>(s | 0x0040u) : s;
    if (exp > 1u) return static_cast<uint16_t>(sign | ((exp - 1u) << 7) | mant);
    const uint32_t m = (exp == 1u) ? (0x80u | mant) : mant;
    uint32_t h = m >> 1;
    if ((m & 3u) == 3u) h += 1u;
    return static_cast<uint16_t>(sign | h);
}

static inline uint16_t mul_1p5_bf16(uint16_t s) {
    const uint16_t sign = static_cast<uint16_t>(s & 0x8000u);
    const uint32_t exp = (s >> 7) & 0xFFu;
    const uint32_t mant = s & 0x7Fu;
    if (exp == 0xFFu) return mant ? static_cast<uint16_t>(s | 0x0040u) : s;
    if (exp == 0u) {
        const uint32_t v = 3u * mant;
        uint32_t q = v >> 1;
        if ((v & 1u) && (q & 1u)) q += 1u;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t m = 0x80u | mant;
    const uint32_t v = 3u * m;
    if (v < 512u) {
        uint32_t q = v >> 1;
        if ((v & 1u) && (q & 1u)) q += 1u;
        return static_cast<uint16_t>(sign | (exp << 7) | (q & 0x7Fu));
    }
    if (exp == 254u) return static_cast<uint16_t>(sign | 0x7F80u);
    uint32_t q = v >> 2;
    const uint32_t rem = v & 3u;
    if (rem > 2u || (rem == 2u && (q & 1u))) q += 1u;
    return static_cast<uint16_t>(sign | ((exp + 1u) << 7) | (q & 0x7Fu));
}

static inline uint64_t umod64(uint64_t n, uint64_t d) {
    uint64_t r = 0;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1) | ((n >> i) & 1ULL);
        if (r >= d) r -= d;
    }
    return r;
}

static inline uint64_t euclid_mod64(int64_t a, int64_t b) {
    const uint64_t ub = static_cast<uint64_t>(b);
    if (a >= 0) return umod64(static_cast<uint64_t>(a), ub);
    const uint64_t mag = ~static_cast<uint64_t>(a) + 1ULL;
    const uint64_t r = umod64(mag, ub);
    return (r == 0ULL) ? 0ULL : (ub - r);
}

static inline void unpack_row_int4_160(
    const volatile tt_l1_ptr uint32_t* code_words,
    const volatile tt_l1_ptr uint16_t* scales,
    volatile tt_l1_ptr uint32_t* out32) {
    // 5 blocks of 32 elements: each block = 4 uint32 code words (8 nibbles/word) + 1 bf16 scale.
    uint16_t lut[16];
    for (uint32_t b = 0; b < BLOCKS; ++b) {
        const uint16_t s = scales[b];
        lut[8] = 0u;
        lut[0] = 0u;
        for (uint32_t k = 1u; k <= 7u; ++k) {
            const uint16_t pos = mul_u3_bf16(s, k);
            lut[8u + k] = pos;
            lut[8u - k] = static_cast<uint16_t>(pos ^ 0x8000u);
        }
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t cw = code_words[b * 4u + w];
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint16_t v0 = lut[cw & 0xFu];
                const uint16_t v1 = lut[(cw >> 4) & 0xFu];
                out32[b * 16u + w * 4u + p] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                cw >>= 8;
            }
        }
    }
}

static inline void unpack_row_int2_160(
    const volatile tt_l1_ptr uint32_t* code_words,
    const volatile tt_l1_ptr uint16_t* scales,
    volatile tt_l1_ptr uint32_t* out32) {
    // 5 blocks of 32 elements: each block = 2 uint32 code words (16 2-bit codes/word) + 1 bf16 scale.
    uint16_t lut[4];
    for (uint32_t b = 0; b < BLOCKS; ++b) {
        const uint16_t s = scales[b];
        const uint16_t h = mul_half_bf16(s);
        const uint16_t t = mul_1p5_bf16(s);
        lut[0] = static_cast<uint16_t>(t ^ 0x8000u);
        lut[1] = static_cast<uint16_t>(h ^ 0x8000u);
        lut[2] = h;
        lut[3] = t;
        for (uint32_t w = 0; w < 2u; ++w) {
            uint32_t cw = code_words[b * 2u + w];
            for (uint32_t p = 0; p < 8u; ++p) {
                const uint16_t v0 = lut[cw & 3u];
                const uint16_t v1 = lut[(cw >> 2) & 3u];
                out32[b * 16u + w * 8u + p] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                cw >>= 4;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t IS_INT4 = get_compile_time_arg_val(0);
    constexpr uint32_t H_COUNT = get_compile_time_arg_val(1);      // 8 (TP2) or 16 (PP4)
    constexpr uint32_t HASH_MODE = get_compile_time_arg_val(2);    // 0 = prefill ids, 1 = on-device decode hash
    constexpr uint32_t SPLIT_PAGES = get_compile_time_arg_val(3);  // pages in dram_lo

    constexpr auto lo_args = TensorAccessorArgs<4>();
    constexpr auto hi_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto cfg_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<cfg_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();

    constexpr uint32_t CODE_BYTES_PER_ROW = IS_INT4 ? 80u : 40u;
    constexpr uint32_t SCALES_OFF = ROWS_PER_PAGE * CODE_BYTES_PER_ROW;  // 2560 or 1280
    constexpr uint32_t PAGE_BYTES = SCALES_OFF + ROWS_PER_PAGE * 10u;    // 2880 or 1600
    constexpr uint32_t OUT_ROW_BYTES = H_COUNT * ROW_DIM * 2u;           // 2560 (H=8) or 5120 (H=16)
    constexpr uint32_t OUT_HEAD_WORDS = ROW_DIM / 2u;                    // 80 uint32

    uint32_t a = 0;
    const uint32_t lo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hi_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cfg_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tok_start = get_arg_val<uint32_t>(a++);
    const uint32_t tok_count = get_arg_val<uint32_t>(a++);

    const auto lo_acc = TensorAccessor(lo_args, lo_addr, PAGE_BYTES);
    const auto hi_acc = TensorAccessor(hi_args, hi_addr, PAGE_BYTES);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, HASH_MODE ? 32u : 64u);
    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_ROW_BYTES);
    const auto cfg_acc = TensorAccessor(cfg_args, cfg_addr, 64u);

    constexpr uint32_t cb_pages = 0;
    constexpr uint32_t cb_ids = 1;
    constexpr uint32_t cb_out = 2;
    constexpr uint32_t cb_cfg = 3;
    constexpr uint32_t cb_tok = 4;
    constexpr uint32_t cb_meta = 5;

    cb_reserve_back(cb_pages, H_COUNT);
    const uint32_t pages_l1 = get_write_ptr(cb_pages);
    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
    cb_reserve_back(cb_out, 2);
    const uint32_t out_l1_base = get_write_ptr(cb_out);
    cb_reserve_back(cb_cfg, 1);
    const uint32_t cfg_l1 = get_write_ptr(cb_cfg);

    noc_async_read(cfg_acc.get_noc_addr(0), cfg_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* cfg32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cfg_l1);
    const uint32_t h_start = cfg32[0];
    const uint32_t row_base = cfg32[1];
    const uint32_t local_rows = cfg32[2];

    uint32_t local_ids[16];

    auto gather_and_unpack = [&](uint32_t out_slot_l1) {
        for (uint32_t h = 0; h < H_COUNT; ++h) {
            const uint32_t lid = local_ids[h];
            if (lid >= local_rows) continue;
            const uint32_t page_idx = lid >> 5;
            const uint32_t dst_l1 = pages_l1 + h * PAGE_BYTES;
            if (page_idx < SPLIT_PAGES) {
                noc_async_read(lo_acc.get_noc_addr(page_idx), dst_l1, PAGE_BYTES);
            } else {
                noc_async_read(hi_acc.get_noc_addr(page_idx - SPLIT_PAGES), dst_l1, PAGE_BYTES);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_slot_l1);
        for (uint32_t h = 0; h < H_COUNT; ++h) {
            volatile tt_l1_ptr uint32_t* head_out = out32 + h * OUT_HEAD_WORDS;
            const uint32_t lid = local_ids[h];
            if (lid >= local_rows) {
                for (uint32_t j = 0; j < OUT_HEAD_WORDS; ++j) head_out[j] = 0u;
                continue;
            }
            const uint32_t r = lid & 31u;
            const uint32_t pbase = pages_l1 + h * PAGE_BYTES;
            const volatile tt_l1_ptr uint32_t* cptr =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pbase + r * CODE_BYTES_PER_ROW);
            const volatile tt_l1_ptr uint16_t* sptr =
                reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pbase + SCALES_OFF + r * 10u);
            if constexpr (IS_INT4) {
                unpack_row_int4_160(cptr, sptr, head_out);
            } else {
                unpack_row_int2_160(cptr, sptr, head_out);
            }
        }
        if constexpr (H_COUNT > 0u) strata::store_done(out32 + H_COUNT * OUT_HEAD_WORDS - 1u);
    };

    if constexpr (HASH_MODE) {
        const auto hist_acc = TensorAccessor(hist_args, hist_addr, 64u);
        const auto meta_acc = TensorAccessor(meta_args, meta_addr, 320u);
        cb_reserve_back(cb_tok, 1);
        const uint32_t tok_l1 = get_write_ptr(cb_tok);
        cb_reserve_back(cb_meta, 1);
        const uint32_t meta_l1 = get_write_ptr(cb_meta);

        noc_async_read(ids_acc.get_noc_addr(0), tok_l1, 32u);
        noc_async_read(hist_acc.get_noc_addr(0), ids_l1, 64u);
        noc_async_read(meta_acc.get_noc_addr(0), meta_l1, 320u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* tok_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tok_l1);
        volatile tt_l1_ptr uint32_t* hist_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        const volatile tt_l1_ptr int64_t* meta64 = reinterpret_cast<const volatile tt_l1_ptr int64_t*>(meta_l1);

        const uint32_t tok = tok_ptr[0];
        const uint32_t prev_p2 = hist_ptr[0];
        const uint32_t prev_p1 = hist_ptr[1];
        const uint32_t eos = hist_ptr[2];

        hist_ptr[0] = prev_p1;
        hist_ptr[1] = tok;
        strata::store_done(hist_ptr + 1u);
        noc_async_write(ids_l1, hist_acc.get_noc_addr(0), 64u);

        const uint64_t s0 = static_cast<uint64_t>(tok);
        const uint64_t s1 = static_cast<uint64_t>(prev_p1);
        const uint64_t s2 = static_cast<uint64_t>((prev_p1 == eos) ? eos : prev_p2);

        const uint64_t p0 = s0 * static_cast<uint64_t>(meta64[0]);
        const uint64_t p1 = s1 * static_cast<uint64_t>(meta64[1]);
        const uint64_t p2 = s2 * static_cast<uint64_t>(meta64[2]);
        const int64_t mix2 = static_cast<int64_t>(p0 ^ p1);
        const int64_t mix3 = static_cast<int64_t>(p0 ^ p1 ^ p2);

        for (uint32_t h = 0; h < H_COUNT; ++h) {
            const uint32_t gh = h_start + h;
            const int64_t mix = (gh < 8u) ? mix2 : mix3;
            const int64_t v = meta64[4u + gh];
            const int64_t off = meta64[20u + gh];
            const uint32_t gid = static_cast<uint32_t>(static_cast<int64_t>(euclid_mod64(mix, v)) + off);
            local_ids[h] = (gid >= row_base) ? (gid - row_base) : 0xFFFFFFFFu;
        }

        gather_and_unpack(out_l1_base);
        noc_async_write(out_l1_base, out_acc.get_noc_addr(0), OUT_ROW_BYTES);
        noc_async_write_barrier();
    } else {
        for (uint32_t i = 0; i < tok_count; ++i) {
            const uint32_t t = tok_start + i;
            noc_async_read(ids_acc.get_noc_addr(t), ids_l1, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* id_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
            for (uint32_t h = 0; h < H_COUNT; ++h) {
                const uint32_t gid = id_ptr[h_start + h];
                local_ids[h] = (gid >= row_base) ? (gid - row_base) : 0xFFFFFFFFu;
            }
            if (i >= 2u) noc_async_write_barrier();
            const uint32_t out_slot = out_l1_base + (i & 1u) * OUT_ROW_BYTES;
            gather_and_unpack(out_slot);
            noc_async_write(out_slot, out_acc.get_noc_addr(t), OUT_ROW_BYTES);
        }
        noc_async_write_barrier();
    }
}
