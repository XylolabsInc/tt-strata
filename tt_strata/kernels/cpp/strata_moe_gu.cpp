// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// strata_moe_gu.cpp: Generalized 100% on-NPU mixed-precision Strata v1.2 gate_up + SwiGLU * w_s kernel
// for Blackhole (8 DRAM banks, 11x10 grid) supporting arbitrary (H, I, E, k):
//   - Qwen4-35B-A3B:     H=2048 (KT=64,  NP=1), I=512  (PAIRS=16, PS=1)
//   - Qwen3.8-Flash-Next: H=2560 (KT=80,  NP=2), I=640  (PAIRS=20, PS=1)
//   - Ling-3.2-air:      H=2560 (KT=80,  NP=2), I=768  (PAIRS=24, PS=1)
//   - GLM-5.3-Flash:     H=4096 (KT=128, NP=2), I=2048 (PAIRS=64, PS=4)
// Includes Fix A (compact G=64 scale tiles with zero padding waste on partial passes).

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
constexpr uint32_t cb_wscr = 12;
constexpr uint32_t cb_w4b = 13;
constexpr uint32_t cb_w2b = 14;
#ifdef STRATA_GU_ROW_SPLIT
constexpr uint32_t cb_mail = 15;
#endif
constexpr uint32_t cb_out = 16;
#ifdef STRATA_GLIM_GU_DUAL_NOC
constexpr uint32_t cb_wu2 = 19;
#endif
#ifdef STRATA_CODE_DUAL_NOC
constexpr uint32_t cb_code2 = 20;
#endif
#ifdef STRATA_GU_ROW_SPLIT
constexpr uint32_t cb_part = 17;
constexpr uint32_t cb_hpart = 18;
constexpr uint32_t RS_MAX_TASKS = 32u;
constexpr uint32_t RS_MAX_HELPERS = 16u;
constexpr uint32_t RS_PART_SLOT_BYTES = 768u;  // up to 6 cols * 128 B (FP32 row 0)
// Bit c is set if the pack holds experts in codec c. Branches of other codecs aren't compiled:
// all five together don't fit the kernel config buffer.
constexpr uint32_t RS_CODECS = STRATA_GU_ROW_SPLIT;
constexpr bool RS_ONLY_MCKP = (RS_CODECS & ~((1u << CODEC_S2K) | (1u << CODEC_S3K))) == 0u;
inline __attribute__((always_inline)) constexpr bool rs_is(uint32_t codec, uint32_t want) {
    return ((RS_CODECS >> want) & 1u) != 0u && codec == want;
}
#endif

#if !defined(STRATA_GU_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_GU_S15_EXP || STRATA_CB_GU_COMPACT_SCALES || STRATA_CB_GU_ONES || \
    STRATA_CB_GU_META || STRATA_CB_GU_SHIFTED_INPUT || STRATA_CB_GU_5TRIT_READER || \
    STRATA_CB_GU_5TRIT_WRITER || defined(STRATA_GU_ROW_SPLIT))
#include "strata_store_done.h"
#endif

#if defined(STRATA_GLIM_GU_STREAM) && (defined(STRATA_GU_WRITER) || (defined(STRATA_GU_READER) && defined(STRATA_GLIM_GU_DUAL_NOC)))
#include "glimmer_weight_stream.h"
#endif
#if defined(STRATA_CODE_TRID) && (defined(STRATA_GU_READER) || (defined(STRATA_GU_WRITER) && defined(STRATA_CODE_DUAL_NOC)))
#include "strata_code_pipe.h"
#endif

namespace smoe {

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

inline void copy32(uint32_t dst, uint32_t src) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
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
#if STRATA_CB_GU_S15_EXP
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

// Fix A: unpack compact G=64 scale tiles ([cols, R_act * 64 B]) into pre-zeroed cb_s ([cols, 2048 B])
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
#if STRATA_CB_GU_COMPACT_SCALES
    if (cols > 0u && r_act > 0u) {
        strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u);
    }
#endif
}

inline uint32_t bf16_to_f32_bits(uint16_t b) {
    return static_cast<uint32_t>(b) << 16;
}

template <uint32_t BANKS>
inline uint32_t rank_of(uint32_t bank, uint32_t e) {
    return (bank + BANKS - (e % BANKS)) % BANKS;
}

// Reader and writer see the same metadata after the NoC barrier. A rank
// with at most three local experts can spend twice as many workers per
// expert. Only MCKP pages allow changing the column split after packing.
template <uint32_t K>
inline bool split_local_pairs(const uint32_t* ids, uint32_t meta) {
    uint32_t local = 0;
    for (uint32_t i = 0; i < K; ++i) {
        if (ids[i] == 0xFFFFu) continue;
        const auto codec = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta + i * 64u);
        if (codec == CODEC_SKIP) continue;
        if ((codec != CODEC_S2K && codec != CODEC_S3K) || ++local > 3) return false;
    }
    return true;
}

struct Assignment {
    uint32_t ps, slot, splits, slots;
};

template <uint32_t K, uint32_t PS, uint32_t SLOTS, bool BALANCE>
inline Assignment assign(uint32_t ps, uint32_t slot, const uint32_t* ids, uint32_t meta) {
    if constexpr (BALANCE) {
        static_assert(PS == 2 && SLOTS == 6);
        if (split_local_pairs<K>(ids, meta)) return {ps * 2u + slot / 3u, slot % 3u, 4u, 3u};
    }
    return {ps, slot, PS, SLOTS};
}

#ifdef STRATA_GU_ROW_SPLIT
constexpr uint32_t RS_ROLE_SOLO = 0u;
constexpr uint32_t RS_ROLE_OWNER = 1u;
constexpr uint32_t RS_ROLE_HELPER = 2u;

struct RowSplitTask {
    uint32_t bank;
    uint32_t slot;
    uint32_t codec;
    uint32_t b_pairs;
    uint32_t local_p0;
    uint32_t pc;
    uint32_t out_p0;
    uint32_t q0;
    uint32_t q1;
    uint32_t role;
    uint32_t owner_w;
    uint32_t helper_idx;
    uint32_t n_helpers;
};

inline uint32_t rs_codec_weight(uint32_t codec, uint32_t pc) {
    if (rs_is(codec, CODEC_S3K)) return 11u * pc;
    if (rs_is(codec, CODEC_S2K) || rs_is(codec, CODEC_S15_5TRIT)) return 8u * pc;
    if (rs_is(codec, CODEC_BFP4_R) || rs_is(codec, CODEC_S15)) return 2u * pc;
    return 8u * pc;
}

template <uint32_t K, uint32_t BANKS, uint32_t PAIRS, uint32_t GU_PS, uint32_t N_FULL16, uint32_t N_WORKERS>
inline uint32_t plan_row_split(
    uint32_t my_wid,
    const uint32_t* s_eid,
    const uint32_t* s_codec,
    RowSplitTask* out_tasks
) {
    constexpr uint32_t Q = PAIRS / BANKS;
    constexpr uint32_t R = PAIRS % BANKS;

    uint32_t total_q = 0u;
    uint32_t total_cost = 0u;
    uint32_t min_u = 0xFFFFFFFFu;
    uint32_t max_u = 0u;

    for (uint32_t b = 0; b < BANKS; ++b) {
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = s_eid[s];
            if (e == 0xFFFFu) continue;
            const uint32_t c = s_codec[s];
            if (c == CODEC_SKIP) continue;
            const uint32_t rank = rank_of<BANKS>(b, e);
            const uint32_t b_pairs = Q + (rank < R ? 1u : 0u);
            if (RS_ONLY_MCKP || rs_is(c, CODEC_S2K) || rs_is(c, CODEC_S3K)) {
                const uint32_t u = rs_codec_weight(c, 1u);
                if (u < min_u) min_u = u;
                if (u > max_u) max_u = u;
                total_q += b_pairs * N_FULL16;
                total_cost += b_pairs * N_FULL16 * u;
            } else {
                const uint32_t sub_q = b_pairs / GU_PS;
                const uint32_t sub_r = b_pairs % GU_PS;
                for (uint32_t ps = 0; ps < GU_PS; ++ps) {
                    const uint32_t pc = sub_q + (ps < sub_r ? 1u : 0u);
                    if (pc == 0u) continue;
                    const uint32_t u = rs_codec_weight(c, pc);
                    if (u < min_u) min_u = u;
                    if (u > max_u) max_u = u;
                    total_q += N_FULL16;
                    total_cost += N_FULL16 * u;
                }
            }
        }
    }
    if (total_q == 0u) return 0u;

    uint32_t n_tasks = 0u;
    const bool uniform = (min_u == max_u);

    auto emit_item = [&](
        uint32_t& w,
        uint32_t& rem,
        uint32_t base_q,
        uint32_t rem_q,
        uint32_t cap,
        uint32_t b,
        uint32_t s,
        uint32_t c,
        uint32_t b_pairs,
        uint32_t lp,
        uint32_t pc,
        uint32_t out_p0,
        uint32_t u
    ) {
        uint32_t q = 0u;
        uint32_t cur_owner = 0u;
        uint32_t cur_owner_tidx = 0u;
        uint32_t cur_hidx = 0u;
        while (q < N_FULL16) {
            uint32_t take = 0u;
            if (uniform) {
                if (rem == 0u) {
                    ++w;
                    rem = base_q + (w < rem_q ? 1u : 0u);
                }
                take = (rem < (N_FULL16 - q)) ? rem : (N_FULL16 - q);
                rem -= take;
            } else {
                take = rem / u;
                if (take == 0u) {
                    ++w;
                    rem = cap;
                    take = rem / u;
                }
                if (take > N_FULL16 - q) take = N_FULL16 - q;
                rem -= take * u;
            }
            const uint32_t q0 = q;
            const uint32_t q1 = q + take;
            uint32_t role = RS_ROLE_SOLO;
            uint32_t owner_w = w;
            uint32_t hidx = 0u;
            if (q0 == 0u && q1 < N_FULL16) {
                role = RS_ROLE_OWNER;
                cur_owner = w;
                cur_owner_tidx = n_tasks;
                cur_hidx = 0u;
            } else if (q0 > 0u) {
                role = RS_ROLE_HELPER;
                owner_w = cur_owner;
                hidx = cur_hidx++;
                if (cur_owner == my_wid && cur_owner_tidx < RS_MAX_TASKS) {
                    ++out_tasks[cur_owner_tidx].n_helpers;
                }
            }
            if (w == my_wid && n_tasks < RS_MAX_TASKS) {
                out_tasks[n_tasks++] = {
                    b, s, c, b_pairs, lp, pc, out_p0, q0, q1, role, owner_w, hidx, 0u
                };
            }
            q = q1;
        }
    };

    uint32_t base_q = 0u, rem_q = 0u, cap = 0u;
    uint32_t w = 0u, rem = 0u;
    if (uniform) {
        base_q = total_q / N_WORKERS;
        rem_q = total_q % N_WORKERS;
        rem = base_q + (0u < rem_q ? 1u : 0u);
    } else {
        uint32_t lo = (total_cost + N_WORKERS - 1u) / N_WORKERS;
        if (lo < max_u) lo = max_u;
        uint32_t hi = lo + max_u;
        auto feasible = [&](uint32_t cand) -> bool {
            uint32_t wc = 0u;
            uint32_t rc = cand;
            for (uint32_t b = 0; b < BANKS; ++b) {
                for (uint32_t s = 0; s < K; ++s) {
                    const uint32_t e = s_eid[s];
                    if (e == 0xFFFFu) continue;
                    const uint32_t c = s_codec[s];
                    if (c == CODEC_SKIP) continue;
                    const uint32_t rank = rank_of<BANKS>(b, e);
                    const uint32_t b_pairs = Q + (rank < R ? 1u : 0u);
                    if (RS_ONLY_MCKP || rs_is(c, CODEC_S2K) || rs_is(c, CODEC_S3K)) {
                        const uint32_t u = rs_codec_weight(c, 1u);
                        for (uint32_t lp = 0; lp < b_pairs; ++lp) {
                            uint32_t q = 0u;
                            while (q < N_FULL16) {
                                uint32_t tk = rc / u;
                                if (tk == 0u) {
                                    ++wc;
                                    if (wc >= N_WORKERS) return false;
                                    rc = cand;
                                    tk = rc / u;
                                }
                                if (tk > N_FULL16 - q) tk = N_FULL16 - q;
                                rc -= tk * u;
                                q += tk;
                            }
                        }
                    } else {
                        const uint32_t sub_q = b_pairs / GU_PS;
                        const uint32_t sub_r = b_pairs % GU_PS;
                        for (uint32_t ps = 0; ps < GU_PS; ++ps) {
                            const uint32_t pc = sub_q + (ps < sub_r ? 1u : 0u);
                            if (pc == 0u) continue;
                            const uint32_t u = rs_codec_weight(c, pc);
                            uint32_t q = 0u;
                            while (q < N_FULL16) {
                                uint32_t tk = rc / u;
                                if (tk == 0u) {
                                    ++wc;
                                    if (wc >= N_WORKERS) return false;
                                    rc = cand;
                                    tk = rc / u;
                                }
                                if (tk > N_FULL16 - q) tk = N_FULL16 - q;
                                rc -= tk * u;
                                q += tk;
                            }
                        }
                    }
                }
            }
            return wc < N_WORKERS;
        };
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (feasible(mid)) hi = mid;
            else lo = mid + 1u;
        }
        cap = lo;
        rem = cap;
    }

    for (uint32_t b = 0; b < BANKS; ++b) {
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = s_eid[s];
            if (e == 0xFFFFu) continue;
            const uint32_t c = s_codec[s];
            if (c == CODEC_SKIP) continue;
            const uint32_t rank = rank_of<BANKS>(b, e);
            const uint32_t b_pairs = Q + (rank < R ? 1u : 0u);
            const uint32_t b_p0 = rank * Q + (rank < R ? rank : R);
            if (RS_ONLY_MCKP || rs_is(c, CODEC_S2K) || rs_is(c, CODEC_S3K)) {
                const uint32_t u = rs_codec_weight(c, 1u);
                for (uint32_t lp = 0; lp < b_pairs; ++lp) {
                    emit_item(w, rem, base_q, rem_q, cap, b, s, c, b_pairs, lp, 1u, b_p0 + lp, u);
                }
            } else {
                const uint32_t sub_q = b_pairs / GU_PS;
                const uint32_t sub_r = b_pairs % GU_PS;
                for (uint32_t ps = 0; ps < GU_PS; ++ps) {
                    const uint32_t pc = sub_q + (ps < sub_r ? 1u : 0u);
                    const uint32_t lp = ps * sub_q + (ps < sub_r ? ps : sub_r);
                    if (pc == 0u) continue;
                    const uint32_t u = rs_codec_weight(c, pc);
                    emit_item(w, rem, base_q, rem_q, cap, b, s, c, b_pairs, lp, pc, b_p0 + lp, u);
                }
            }
        }
    }
    return n_tasks;
}
#endif

constexpr uint32_t MAX_UNITS = 16;
constexpr uint32_t SPREAD_META_BYTES = MAX_UNITS * 64u;
constexpr uint32_t FIVE_TRIT_PAIR_BYTES = 2u * S15_5TRIT_DB;
constexpr uint32_t FIVE_TRIT_PAIR_STRIDE = 448u;

struct SpreadUnit {
    uint32_t slot, bank, local_p0, pairs;
};

template <uint32_t K, uint32_t BANKS, uint32_t PAIRS>
[[gnu::noinline]] uint32_t assign_spread(
    const uint32_t* ids, uint32_t meta, uint32_t worker, uint32_t workers, SpreadUnit* units) {
    constexpr uint32_t Q = PAIRS / BANKS, R = PAIRS % BANKS;
    uint32_t slots[K], rotations[K], local = 0;
    for (uint32_t s = 0; s < K; ++s) {
        if (ids[s] == 0xFFFFu) continue;
        const auto codec = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta + s * 64u);
        if (codec == CODEC_SKIP) continue;
        slots[local] = s;
        rotations[local] = ids[s] % BANKS;
        ++local;
    }

    const uint32_t total = local * PAIRS;
    const uint32_t first = worker * total / workers;
    const uint32_t last = (worker + 1u) * total / workers;
    if (first == last) return 0;

    // A unit has at least one pair and the host gives a worker at most 16 pairs.
    uint32_t n = 0, end = 0;
    for (uint32_t b = 0; b < BANKS; ++b) {
        for (uint32_t j = 0; j < local; ++j) {
            const uint32_t rank = b >= rotations[j] ? b - rotations[j] : b + BANKS - rotations[j];
            const uint32_t start = end;
            end += Q + (rank < R ? 1u : 0u);
            uint32_t p = first > start ? first : start;
            const uint32_t limit = last < end ? last : end;
            while (p < limit) {
                const uint32_t count = limit - p < 3u ? limit - p : 3u;
                units[n++] = {slots[j], b, p - start, count};
                p += count;
            }
            if (end >= last) return n;
        }
    }
    return n;
}

template <uint32_t BANKS, typename Accessor>
void read_spread_meta(
    const uint32_t* ids, uint32_t bank, const SpreadUnit* units, uint32_t count, uint32_t fresh,
    const Accessor& meta) {
    for (uint32_t u = 0; u < count; ++u) {
        if (units[u].bank != bank) {
            noc_async_read_page(ids[units[u].slot] * BANKS + units[u].bank, meta, fresh + u * 64u);
        }
    }
    if (count != 0u) noc_async_read_barrier();
}

// Legacy blobs are K-major inside each packed split. Gather the requested columns.
template <uint32_t KT, uint32_t KW, uint32_t PS>
[[gnu::noinline]] uint32_t read_spread_pass(
    uint32_t bank, uint32_t vc, uint32_t base, uint32_t dst, uint32_t pass,
    uint32_t bcols, uint32_t col, uint32_t cols, uint32_t tile_bytes) {
    const uint32_t q = bcols / 2u / PS, r = (bcols / 2u) % PS;
    const uint32_t row_bytes = cols * tile_bytes;
    const uint32_t limit = col + cols;
    uint32_t offset = 0, prefixes = 0;
    for (uint32_t s = 0, start = 0; start < limit; ++s) {
        const uint32_t width = 2u * (q + (s < r ? 1u : 0u));
        const uint32_t end = start + width;
        if (col < end) {
            const uint32_t stop = limit < end ? limit : end;
            const uint32_t take = stop - col;
            uint32_t src = base + (start * KT + pass * KW * width + col - start) * tile_bytes;
            if (take == width && take == cols && tile_bytes != S15_5TRIT_DB) {
                read_dram_chunked(bank, src, dst, KW * row_bytes, vc);
                return 0;
            }
            for (uint32_t k = 0; k < KW; ++k, src += width * tile_bytes) {
                if (tile_bytes == S15_5TRIT_DB) {
                    // Each pair starts at offset 0 or 32 in a 64-byte DRAM block.
                    for (uint32_t c = 0; c < take; c += 2u) {
                        const uint32_t p = (k * cols + offset + c) / 2u;
                        const uint32_t at = src + c * S15_5TRIT_DB;
                        const uint32_t prefix = at & 63u;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, at - prefix),
                                       dst + p * FIVE_TRIT_PAIR_STRIDE, FIVE_TRIT_PAIR_BYTES + prefix, noc_index, vc);
                        prefixes |= (prefix >> 5u) << p;
                    }
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src),
                                   dst + k * row_bytes + offset * tile_bytes, take * tile_bytes, noc_index, vc);
                }
            }
            offset += take;
            col = stop;
        }
        start = end;
    }
    return prefixes;
}

template <bool SPREAD, uint32_t KT, uint32_t KW, uint32_t PS>
[[gnu::always_inline]] inline uint32_t read_gu_pass(
    uint32_t bank, uint32_t vc, uint32_t base, uint32_t dst, uint32_t pass,
    uint32_t bcols, uint32_t col, uint32_t cols, uint32_t tile_bytes) {
    if constexpr (SPREAD) {
        return read_spread_pass<KT, KW, PS>(bank, vc, base, dst, pass, bcols, col, cols, tile_bytes);
    } else {
        const uint32_t sbase = base + col * KT * tile_bytes;
        const uint32_t nbytes = KW * cols * tile_bytes;
        read_dram_chunked(bank, sbase + pass * nbytes, dst, nbytes, vc);
        return 0;
    }
}

template <bool SPREAD>
[[gnu::always_inline]] inline uint32_t five_trit_offset(uint32_t tile, uint32_t prefixes) {
    if constexpr (SPREAD) {
        const uint32_t pair = tile / 2u;
        return pair * FIVE_TRIT_PAIR_STRIDE + ((prefixes >> pair) & 1u) * 32u + (tile & 1u) * S15_5TRIT_DB;
    }
    return tile * S15_5TRIT_DB;
}

}  // namespace smoe
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_GU_READER)
#include "strata_gu_tail.h"

#if defined(STRATA_GU_ROW_SPLIT)
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t N_WORKERS = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(8);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(9);
    constexpr uint32_t GT = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t G_CNT = KT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t KT_PER_PASS = 32u * GT;
    constexpr uint32_t Q_PER_PASS = 2u * GT;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
    static_assert(KT % 16u == 0u && KT >= 32u && KT % KW == 0u && NP <= 4u && K <= 16u &&
                  N_FULL16 <= RS_MAX_HELPERS && (GT == 2u || GT == 4u) &&
                  N_WORKERS >= 1u && N_WORKERS <= 128u, "strata_gu_rs dims");

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wid = get_arg_val<uint32_t>(a++);
    const uint32_t home_bank = get_arg_val<uint32_t>(a++);
    (void)get_arg_val<uint32_t>(a++);

    const auto x_acc = TensorAccessor(x_args, x_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 14);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t ids_l1 = scr;
    const uint32_t w_l1 = scr + 64u;
    const uint32_t meta_l1 = scr + 128u;
    const uint32_t stage0_l1 = (scr + 1152u + 63u) & ~63u;
    const uint32_t stage1_l1 = stage0_l1 + 12288u;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + 12288u);
    const uint32_t task_meta_l1 = (stage1_l1 + 12288u + 486u + 63u) & ~63u;

    noc_async_read(i_acc.get_noc_addr(0), ids_l1, 64);
    noc_async_read(w_acc.get_noc_addr(0), w_l1, 64);

    cb_reserve_back(cb_one, 1);
    {
        const uint32_t o = get_write_ptr(cb_one);
        smoe::fill_words(o, 0, BF_TILE);
        smoe::fill_words(o, 0x3F803F80u, 32);
        smoe::fill_words(o + 512u, 0x3F803F80u, 32);
        strata::store_done(o + 540u);
    }
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
    const volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(w_l1);

    uint32_t s_eid[16];
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        s_eid[s] = e;
        if (e != 0xFFFFu) {
            noc_async_read_page(e * BANKS + home_bank, m_acc, meta_l1 + s * 64u);
        }
    }
    noc_async_read_barrier();

    uint32_t s_codec[16];
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
        } else {
            const volatile tt_l1_ptr uint32_t* m =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
            s_codec[s] = m[0];
        }
    }

    smoe::RowSplitTask tasks[RS_MAX_TASKS];
    const uint32_t n_tasks =
        smoe::plan_row_split<K, BANKS, PAIRS, GU_PS, N_FULL16, N_WORKERS>(wid, s_eid, s_codec, tasks);

    bool need_extra_meta = false;
    bool need_x = false, need_xs = false, need_s15 = false, need_5trit = false, need_part = false;
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t c = tasks[t].codec;
        if (tasks[t].bank != home_bank) {
            noc_async_read_page(s_eid[tasks[t].slot] * BANKS + tasks[t].bank, m_acc, task_meta_l1 + t * 64u);
            need_extra_meta = true;
        }
        if (rs_is(c, CODEC_BFP4_R)) {
            need_x = true;
        } else {
            need_xs = true;
            if (rs_is(c, CODEC_S15) || rs_is(c, CODEC_S15_5TRIT)) need_s15 = true;
            if (rs_is(c, CODEC_S15_5TRIT)) need_5trit = true;
        }
        if (tasks[t].role == smoe::RS_ROLE_OWNER && tasks[t].n_helpers > 0u) {
            need_part = true;
        }
    }
    if (need_extra_meta) {
        noc_async_read_barrier();
    }

    uint32_t t_woff[RS_MAX_TASKS], t_soff[RS_MAX_TASKS], t_hoff[RS_MAX_TASKS];
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t m_addr =
            (tasks[t].bank == home_bank) ? (meta_l1 + tasks[t].slot * 64u) : (task_meta_l1 + t * 64u);
        const volatile tt_l1_ptr uint32_t* m = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(m_addr);
        t_woff[t] = m[1];
        t_soff[t] = m[2];
        t_hoff[t] = m[3];
    }

    cb_reserve_back(cb_meta, 1);
    {
        volatile tt_l1_ptr uint32_t* md = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        md[0] = n_tasks;
        md[1] = (need_x ? 1u : 0u) | (need_xs ? 2u : 0u);
        for (uint32_t t = 0; t < n_tasks; ++t) {
            const uint32_t base = 4u + t * 8u;
            md[base + 0u] = tasks[t].codec;
            md[base + 1u] = tasks[t].pc;
            md[base + 2u] = smoe::bf16_to_f32_bits(w16[tasks[t].slot]);
            md[base + 3u] = tasks[t].q0;
            md[base + 4u] = tasks[t].q1;
            md[base + 5u] = tasks[t].role;
            md[base + 6u] = tasks[t].n_helpers;
        }
        strata::store_done(md + (n_tasks > 0u ? (4u + (n_tasks - 1u) * 8u + 6u) : 1u));
    }
    cb_push_back(cb_meta, 1);

    uint32_t x_ptr = 0, xs_ptr = 0;
    if (need_x) {
        cb_reserve_back(cb_x, KT);
        x_ptr = get_write_ptr(cb_x);
    }
    if (need_xs) {
        cb_reserve_back(cb_xs, KT);
        xs_ptr = get_write_ptr(cb_xs);
        smoe::zero_l1(z, xs_ptr, KT * BF_TILE);
        smoe::zero_l1(z, get_write_ptr(cb_s), NP * NC * BF_TILE);
    }
    if (need_part) {
        smoe::zero_l1(z, get_write_ptr(cb_part), 2u * FP32_TILE);
    }
    if (need_s15) {
        smoe::init_bfp2_exponents(cb_w2, W2_PAGES);
        if (W2_PAGES > 0u) {
            strata::store_done(get_write_ptr(cb_w2) + (W2_PAGES - 1u) * BFP2_TB + 60u);
        }
    }
    if (need_5trit) {
        smoe::init_s15_5trit_lut(lut243);
    }
    if (need_xs || need_part) {
        noc_async_read_barrier();
    }

    if (need_x) {
        for (uint32_t kt = 0; kt < KT; ++kt) {
            const uint64_t sa = x_acc.get_noc_addr(kt);
            const uint32_t dx = x_ptr + kt * BF_TILE;
            noc_async_read(sa, dx, 32);
            noc_async_read(sa + 512u, dx + 512u, 32);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        if (need_xs) {
            for (uint32_t kt = 0; kt < KT; ++kt) {
                const uint32_t ro = smoe::row_off((kt % KT_PER_PASS) / GT);
                const uint32_t sx = x_ptr + kt * BF_TILE;
                const uint32_t dxs = xs_ptr + kt * BF_TILE;
                smoe::copy32(dxs + ro, sx);
                smoe::copy32(dxs + ro + 512u, sx + 512u);
            }
            if constexpr (KT > 0u) {
                constexpr uint32_t row = ((KT - 1u) % KT_PER_PASS) / GT;
                strata::store_done(xs_ptr + (KT - 1u) * BF_TILE + smoe::row_off(row) + 540u);
            }
            cb_push_back(cb_xs, KT);
        }
    } else if (need_xs) {
        for (uint32_t kt = 0; kt < KT; ++kt) {
            const uint64_t sa = x_acc.get_noc_addr(kt);
            const uint32_t ro = smoe::row_off((kt % KT_PER_PASS) / GT);
            const uint32_t dxs = xs_ptr + kt * BF_TILE;
            noc_async_read(sa, dxs + ro, 32);
            noc_async_read(sa + 512u, dxs + ro + 512u, 32);
        }
        noc_async_read_barrier();
        cb_push_back(cb_xs, KT);
    }

    auto load_scales_range = [&](
        uint32_t bank, uint32_t vc, uint32_t sbase, uint32_t bcols, uint32_t col_off, uint32_t cols,
        uint32_t p_begin, uint32_t p_end
    ) {
        for (uint32_t p = p_begin; p < p_end; ++p) {
            const uint32_t r_act = (p + 1u < NP) ? 32u : (G_CNT - p * 32u);
            const uint32_t p_off = sbase + p * bcols * BF_TILE + col_off * (r_act * 64u);
            cb_reserve_back(cb_s, NC);
            const uint32_t dst = get_write_ptr(cb_s);
            if (r_act == 32u) {
                smoe::read_dram_chunked(bank, p_off, dst, cols * BF_TILE, vc);
                noc_async_read_barrier();
            } else {
                if constexpr (NP > 1u) {
                    smoe::zero_l1(z, dst, cols * BF_TILE);
                }
                smoe::read_dram_chunked(bank, p_off, stage0_l1, cols * r_act * 64u, vc);
                noc_async_read_barrier();
                invalidate_l1_cache();
                smoe::unpack_compact_scales(stage0_l1, dst, cols, r_act);
                if (cols > 0u && r_act > 0u) {
                    strata::store_done(dst + (cols - 1u) * BF_TILE + smoe::row_off(r_act - 1u) + 540u);
                }
            }
            cb_push_back(cb_s, NC);
        }
    };

    const uint32_t mail_base = get_write_ptr(cb_mail);
    const uint32_t w4_base = get_write_ptr(cb_w4);
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        const uint32_t bank = tk.bank;
        const uint32_t vc = bank & 3u;
        const uint32_t codec = tk.codec;
        const uint32_t cols = tk.pc * 2u;
        const uint32_t bcols = tk.b_pairs * 2u;
        const uint32_t col_off = tk.local_p0 * 2u;
        const uint32_t wbase = gu_addr + t_woff[t];
        const uint32_t q0 = tk.q0;
        const uint32_t q1 = tk.q1;
        const uint32_t p_begin = q0 / Q_PER_PASS;
        const uint32_t p_end = (q1 + Q_PER_PASS - 1u) / Q_PER_PASS;

        if (rs_is(codec, CODEC_BFP4_R)) {
            constexpr uint32_t CB_STEP = KW * NC;
            const uint32_t sbase = wbase + col_off * KT * BFP4_TB;
            const uint32_t ntiles = KW * cols;
            const uint32_t nbytes = ntiles * BFP4_TB;
            const uint32_t ch0 = 2u * q0;
            const uint32_t m_cnt = q1 - q0;
            uint32_t p = 0;
            for (; p + 1u < m_cnt; p += 2u) {
                cb_reserve_back(cb_w4, 2u * CB_STEP);
                const uint32_t dst0 = get_write_ptr(cb_w4);
                const uint32_t dst1 = (dst0 == w4_base) ? (w4_base + CB_STEP * BFP4_TB) : w4_base;
                noc_async_read_set_trid(1);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p) * nbytes, dst0, nbytes, vc);
                noc_async_read_set_trid(2);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p + 2u) * nbytes, dst1, nbytes, vc);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4, CB_STEP);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4, CB_STEP);
            }
            noc_async_read_set_trid(0);
            if (p < m_cnt) {
                cb_reserve_back(cb_w4, CB_STEP);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p) * nbytes, get_write_ptr(cb_w4), nbytes, vc);
                noc_async_read_barrier();
                cb_push_back(cb_w4, CB_STEP);
            }
            noc_async_read_set_trid(0);
        } else if (rs_is(codec, CODEC_S15) || rs_is(codec, CODEC_S15_5TRIT)) {
            load_scales_range(bank, vc, gu_addr + t_soff[t], bcols, col_off, cols, p_begin, p_end);

            constexpr uint32_t CB_STEP = KW * NC;
            const bool is_5trit = rs_is(codec, CODEC_S15_5TRIT);
            const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
            const uint32_t sbase = wbase + col_off * KT * db;
            const uint32_t ntiles = KW * cols;
            const uint32_t nbytes = ntiles * db;
            const uint32_t stages[2] = {stage0_l1, stage1_l1};
            const uint32_t ch0 = 2u * q0;
            const uint32_t m_cnt = q1 - q0;
            noc_async_read_set_trid(1);
            smoe::read_dram_chunked(bank, sbase + ch0 * nbytes, stages[0], nbytes, vc);
            for (uint32_t p = 0; p < m_cnt; ++p) {
                const uint32_t cur = p & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (p + 1u < m_cnt) {
                    noc_async_read_set_trid(nxt + 1u);
                    smoe::read_dram_chunked(bank, sbase + (ch0 + (p + 1u) * 2u) * nbytes, stages[nxt], nbytes, vc);
                }
                cb_reserve_back(cb_w2, CB_STEP);
                const uint32_t dst = get_write_ptr(cb_w2);
                noc_async_read_barrier_with_trid(cur + 1u);
                const uint32_t stg = stages[cur];
                if (is_5trit) {
                    invalidate_l1_cache();
                    for (uint32_t ti = 0; ti < ntiles; ++ti) {
                        smoe::unpack_s15_5trit_tile_to_bfp2_mant(stg + ti * S15_5TRIT_DB, dst + ti * BFP2_TB + 64u, lut243);
                    }
                    if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                } else {
                    noc_async_read_set_trid(3);
                    for (uint32_t ti = 0; ti < ntiles; ++ti) {
                        noc_async_read<BFP2_DB>(
                            get_noc_addr(stg + ti * BFP2_DB), dst + ti * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                    }
                    noc_async_read_barrier_with_trid(3);
                }
                cb_push_back(cb_w2, CB_STEP);
            }
            noc_async_read_set_trid(0);
        } else if (rs_is(codec, CODEC_S2K)) {
            load_scales_range(bank, vc, gu_addr + t_soff[t], bcols, col_off, cols, p_begin, p_end);

            for (uint32_t pass = p_begin; pass < p_end; ++pass) {
                const uint32_t p_lo = pass * Q_PER_PASS;
                const uint32_t p_hi = (p_lo + Q_PER_PASS < N_FULL16) ? (p_lo + Q_PER_PASS) : N_FULL16;
                const uint32_t pq0 = (q0 > p_lo) ? q0 : p_lo;
                const uint32_t pq1 = (q1 < p_hi) ? q1 : p_hi;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t gc = col_off + c;
                    for (uint32_t q = pq0; q < pq1; ++q) {
                        cb_reserve_back(cb_code, 3);
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
                    }
                }
            }
        } else if (rs_is(codec, CODEC_S3K)) {
            load_scales_range(bank, vc, gu_addr + t_soff[t], bcols, col_off, cols, p_begin, p_end);

            const uint32_t hbase = gu_addr + t_hoff[t];
            const uint32_t h_half_base = hbase + N_FULL32 * bcols * U32_TILE;
            for (uint32_t pass = p_begin; pass < p_end; ++pass) {
                const uint32_t p_lo = pass * Q_PER_PASS;
                const uint32_t p_hi = (p_lo + Q_PER_PASS < N_FULL16) ? (p_lo + Q_PER_PASS) : N_FULL16;
                const uint32_t pq0 = (q0 > p_lo) ? q0 : p_lo;
                const uint32_t pq1 = (q1 < p_hi) ? q1 : p_hi;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t gc = col_off + c;
                    uint32_t q = pq0;
                    if (q < pq1 && (q & 1u) != 0u) {
                        cb_reserve_back(cb_code, 3);
                        const uint32_t dst = get_write_ptr(cb_code);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + ((q >> 1) * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
                        ++q;
                    }
                    for (; q + 1u < pq1; q += 2u) {
                        const uint32_t h = q >> 1;
                        cb_reserve_back(cb_code, 3);
                        const uint32_t dst = get_write_ptr(cb_code);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((q + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
                    }
                    if (q < pq1) {
                        cb_reserve_back(cb_code, 3);
                        const uint32_t dst = get_write_ptr(cb_code);
                        const uint32_t hi_src = (q < 2u * N_FULL32)
                            ? (hbase + ((q >> 1) * bcols + gc) * U32_TILE)
                            : (h_half_base + (gc >> 1) * U32_TILE);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hi_src), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
                    }
                }
            }
        }

        if (tk.role == smoe::RS_ROLE_OWNER && tk.n_helpers > 0u) {
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            noc_semaphore_wait(sem, tk.n_helpers);
            noc_semaphore_set(sem, 0u);
            strata::store_done(sem);
            invalidate_l1_cache();
            for (uint32_t h = 0; h < tk.n_helpers; ++h) {
                const uint32_t src_slot = mail_base + h * RS_PART_SLOT_BYTES;
                for (uint32_t j = 0; j < cols; ++j) {
                    cb_reserve_back(cb_part, 1);
                    const uint32_t dst = get_write_ptr(cb_part);
                    const uint32_t src = src_slot + j * 128u;
                    smoe::copy_words(dst, src, 16u);
                    smoe::copy_words(dst + 1024u, src + 64u, 16u);
                    strata::store_done(dst + 1024u + 60u);
                    cb_push_back(cb_part, 1);
                }
            }
        }
    }
    noc_async_read_barrier();
}
#else
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 64, 80, 128
    constexpr uint32_t KW = get_compile_time_arg_val(1);       // 8
    constexpr uint32_t NC = get_compile_time_arg_val(2);       // 6
    constexpr uint32_t K = get_compile_time_arg_val(3);        // 8 or 10
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(4);  // expert splits per bank
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);    // 8 on Blackhole
    constexpr uint32_t PAIRS = get_compile_time_arg_val(6);    // I / 32
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(8);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(9);    // pair splits per bank (1 or 4)
    constexpr uint32_t GT = get_compile_time_arg_val(10);      // 2 (G=64) or 4 (G=128)
    constexpr bool BALANCE = get_compile_time_arg_val(11) == 1u;
    constexpr bool SPREAD = get_compile_time_arg_val(11) == 2u;
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t Q = PAIRS / BANKS, R = PAIRS % BANKS;
    constexpr uint32_t NCH = KT / KW;
    constexpr uint32_t G_CNT = KT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t KT_PER_PASS = 32u * GT;
    constexpr uint32_t Q_PER_PASS = 2u * GT;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
    constexpr bool HAS_HALF16 = (N_FULL16 & 1u) != 0u;
    static_assert((KT % 16u == 0 || (KT == 24u && GU_PS == 1u && PAIRS == 2u * BANKS)) &&
                  KT % KW == 0 && NP <= 4u && K <= 16u && (GT == 2u || GT == 4u), "strata_gu dims");

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t split = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);
    uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto x_acc = TensorAccessor(x_args, x_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 14);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t ids_l1 = scr;
    const uint32_t w_l1 = scr + 64u;
    const uint32_t meta_l1 = scr + 128u;
    // Keep weight DMA clear of metadata pages the RISC has read.
    const uint32_t spread_meta_l1 = (scr + 1152u + 63u) & ~63u;
    const uint32_t stage0_l1 = spread_meta_l1 + (SPREAD ? smoe::SPREAD_META_BYTES : 0u);
    const uint32_t stage1_l1 = stage0_l1 + 12288u;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + 12288u);

    noc_async_read(i_acc.get_noc_addr(0), ids_l1, 64);
    noc_async_read(w_acc.get_noc_addr(0), w_l1, 64);
#if defined(STRATA_GLIM_GU_STREAM)
    static_assert(KT == 208 && GT == 2 && NP == 4 && NC == 6);
    // Two alternating 64-tile slots use the same row offsets. Every unit
    // advances cb_s by four slots, so only slot three needs zero padding.
    smoe::zero_l1(z, get_write_ptr(cb_xs), 128u * BF_TILE);
    smoe::zero_l1(z, get_write_ptr(cb_s) + 3u * NC * BF_TILE, NC * BF_TILE);
#endif

    cb_reserve_back(cb_one, 1);
    {
        const uint32_t o = get_write_ptr(cb_one);
        smoe::fill_words(o, 0, BF_TILE);
        smoe::fill_words(o, 0x3F803F80u, 32);
        smoe::fill_words(o + 512u, 0x3F803F80u, 32);
#if STRATA_CB_GU_ONES
        strata::store_done(o + 540u);
#endif
    }
    cb_push_back(cb_one, 1);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
    const volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(w_l1);

    uint32_t s_eid[16];
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        s_eid[s] = e;
        if (e != 0xFFFFu) {
            noc_async_read_page(e * BANKS + bank, m_acc, meta_l1 + s * 64u);
        }
    }
    noc_async_read_barrier();

    uint32_t u_slot[16], u_codec[16], u_pc[16], u_bcols[16], u_coloff[16];
    uint32_t u_woff[16], u_soff[16], u_hoff[16], u_wbits[16];
    uint32_t u_bank[smoe::MAX_UNITS];
    smoe::SpreadUnit units[smoe::MAX_UNITS];
    uint32_t entries = K;
    if constexpr (SPREAD) {
        entries = smoe::assign_spread<K, BANKS, PAIRS>(s_eid, meta_l1, split, j_exp, units);
        smoe::read_spread_meta<BANKS>(s_eid, bank, units, entries, spread_meta_l1, m_acc);
    }
    bool need_x = false, need_xs = false, need_s15 = false, need_5trit = false;
    uint32_t n_units = 0;
    const auto work = smoe::assign<K, GU_PS, EXP_CPB, BALANCE>(split, j_exp, s_eid, meta_l1);
    const uint32_t ps = work.ps;
    uint32_t act_idx = 0;
    for (uint32_t i = 0; i < entries; ++i) {
        const uint32_t s = SPREAD ? units[i].slot : i;
        const uint32_t unit_bank = SPREAD ? units[i].bank : bank;
        const uint32_t e = s_eid[s];
        if constexpr (!SPREAD) {
            if (e == 0xFFFFu) continue;
        }
        const uint32_t page = unit_bank == bank ? meta_l1 + s * 64u : spread_meta_l1 + i * 64u;
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(page);
        const uint32_t c = m[0];
        if constexpr (!SPREAD) {
            if (c == CODEC_SKIP) continue;
            const uint32_t cur_act = act_idx++;
            if ((cur_act % work.slots) != work.slot) continue;
        }
        const uint32_t rank = smoe::rank_of<BANKS>(unit_bank, e);
        const uint32_t b_pairs = Q + (rank < R ? 1u : 0u);
        uint32_t pc, local_p0;
        if constexpr (SPREAD) {
            pc = units[i].pairs;
            local_p0 = units[i].local_p0;
            u_bank[n_units] = unit_bank;
        } else {
            const uint32_t sub_q = b_pairs / work.splits;
            const uint32_t sub_r = b_pairs % work.splits;
            pc = sub_q + (ps < sub_r ? 1u : 0u);
            local_p0 = ps * sub_q + (ps < sub_r ? ps : sub_r);
            if (pc == 0u) continue;
        }
        u_slot[n_units] = s;
        u_pc[n_units] = pc;
        u_bcols[n_units] = b_pairs * 2u;
        u_coloff[n_units] = local_p0 * 2u;
        u_wbits[n_units] = smoe::bf16_to_f32_bits(w16[s]);
        u_codec[n_units] = c;
        u_woff[n_units] = m[1];
        u_soff[n_units] = m[2];
        u_hoff[n_units] = m[3];
        if (c == CODEC_BFP4_R) {
            need_x = true;
        } else {
            need_xs = true;
            if (c == CODEC_S15 || c == CODEC_S15_5TRIT) need_s15 = true;
            if (c == CODEC_S15_5TRIT) need_5trit = true;
        }
        ++n_units;
    }

    cb_reserve_back(cb_meta, 1);
    {
        volatile tt_l1_ptr uint32_t* md = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        md[0] = n_units;
        md[1] = (need_x ? 1u : 0u) | (need_xs ? 2u : 0u);
        for (uint32_t u = 0; u < n_units; ++u) {
            md[4u + u * 4u + 0u] = u_codec[u];
            md[4u + u * 4u + 1u] = u_pc[u];
            md[4u + u * 4u + 2u] = u_wbits[u];
            md[4u + u * 4u + 3u] = u_slot[u];
        }
#if STRATA_CB_GU_META
        strata::store_done(md + (n_units > 0u ? 4u * n_units + 3u : 1u));
#else
        if constexpr (SPREAD) {  // read the last word back before compute may start (strata_store_done.h)
            asm volatile("" ::: "memory");
            const uint32_t last = md[n_units > 0u ? 4u * n_units + 3u : 1u];
            asm volatile("addi zero, %0, 0" :: "r"(last) : "memory");
        }
#endif
    }
    cb_push_back(cb_meta, 1);

#if defined(STRATA_GLIM_GU_STREAM)
#if defined(STRATA_GLIM_GU_DUAL_NOC)
    GlimmerWeights<32, cb_wu2> weights_r;
#endif
    for (uint32_t u = 0; u < n_units; ++u) {
        if constexpr (SPREAD) {
            bank = u_bank[u];
            vc = bank & 3u;
        }
        const uint32_t cols = 2u * u_pc[u];
        for (uint32_t p = 0; p < NP; ++p) {
            const bool tail = p == NP - 1;
#if defined(STRATA_GLIM_GU_PAIR_NOC)
            noc_async_read_set_trid(3);
#endif
            cb_reserve_back(cb_xs, KT_PER_PASS);
            cb_reserve_back(cb_s, NC);
            const uint32_t xs = get_write_ptr(cb_xs);
            const uint32_t scales = get_write_ptr(cb_s);
            const uint32_t src = gu_addr + u_soff[u] + p * u_bcols[u] * BF_TILE
                               + u_coloff[u] * (tail ? 512u : BF_TILE);
            if (tail) {
                // The eight live scale rows are stored as two compact faces.
                for (uint32_t c = 0; c < cols; ++c) {
                    smoe::read_dram_chunked(bank, src + c * 512u, scales + c * BF_TILE, 256u, vc);
                    smoe::read_dram_chunked(bank, src + c * 512u + 256u, scales + c * BF_TILE + 512u, 256u, vc);
                }
            } else {
                smoe::read_dram_chunked(bank, src, scales, cols * BF_TILE, vc);
            }
            for (uint32_t t = 0; t < (tail ? 16u : KT_PER_PASS); ++t) {
                const uint64_t x = x_acc.get_noc_addr(p * KT_PER_PASS + t);
                const uint32_t dst = xs + t * BF_TILE + smoe::row_off(t / GT);
                noc_async_read(x, dst, 32);
                noc_async_read(x + 512u, dst + 512u, 32);
            }
#if defined(STRATA_GLIM_GU_PAIR_NOC)
            noc_async_read_barrier_with_trid(3);
#else
            noc_async_read_barrier();
#endif
            cb_push_back(cb_xs, KT_PER_PASS);
            cb_push_back(cb_s, NC);
#if defined(STRATA_GLIM_GU_PAIR_NOC)
            {
                const uint32_t w_base = gu_addr + u_woff[u] + u_coloff[u] * KT * BFP4_TB;
                if (!tail) {
                    for (uint32_t c = 0; c < cols; c += 2u) {
                        const uint32_t t0 = c * KT + p * 64u;
                        smoe::read_dram_chunked(bank, w_base + t0 * BFP4_TB, weights_r.begin(), 32u * BFP4_TB, vc);
                        weights_r.end();
                        smoe::read_dram_chunked(bank, w_base + (t0 + 32u) * BFP4_TB, weights_r.begin(), 32u * BFP4_TB, vc);
                        weights_r.end();
                    }
                } else {
                    for (uint32_t c = 0; c < cols; c += 2u) {
                        const uint32_t t0 = c * KT + 192u;
                        smoe::read_dram_chunked(bank, w_base + t0 * BFP4_TB, weights_r.begin(), 16u * BFP4_TB, vc);
                        weights_r.end();
                    }
                }
            }
#elif defined(STRATA_GLIM_GU_DUAL_NOC)
            if (!tail) {
                const uint32_t w_base = gu_addr + u_woff[u] + u_coloff[u] * KT * BFP4_TB;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint32_t tile = c * KT + p * 64u;
                    smoe::read_dram_chunked(bank, w_base + tile * BFP4_TB, weights_r.begin(), 32u * BFP4_TB, vc);
                    weights_r.end();
                }
                weights_r.finish();
            }
#endif
        }
    }
#if defined(STRATA_GLIM_GU_PAIR_NOC)
    weights_r.finish();
#endif
#else

#if defined(STRATA_CODE_TRID)
#if defined(STRATA_PAIR_GU)
    StrataCodePipe<cb_code, 6u, U32_TILE, false> code_pipe;
#else
    StrataCodePipe<cb_code, 3u, U32_TILE, false> code_pipe;
#endif
    code_pipe.init();
#endif
    uint32_t xs_ptr = 0;
#if !defined(STRATA_GLIM_NATIVE)
    // Native images have no CODEC_BFP4_R. Their cb_x is an init-only page.
    uint32_t x_ptr = 0;
    if (need_x) {
        cb_reserve_back(cb_x, KT);
        x_ptr = get_write_ptr(cb_x);
    }
#endif
    if (need_xs) {
        cb_reserve_back(cb_xs, KT);
        xs_ptr = get_write_ptr(cb_xs);
        smoe::zero_l1(z, xs_ptr, KT * BF_TILE);
        // Pre-zero ALL NP * NC scale slots ONCE so partial Fix A passes stay zero in inactive rows!
        smoe::zero_l1(z, get_write_ptr(cb_s), NP * NC * BF_TILE);
    }
    if (need_s15) {
        smoe::init_bfp2_exponents(cb_w2, W2_PAGES);
    }
    if (need_5trit) {
        smoe::init_s15_5trit_lut(lut243);
    }
    if (need_xs) {
        noc_async_read_barrier();
    }

#if !defined(STRATA_GLIM_NATIVE)
    if (need_x) {
        for (uint32_t kt = 0; kt < KT; ++kt) {
            const uint64_t sa = x_acc.get_noc_addr(kt);
            const uint32_t dx = x_ptr + kt * BF_TILE;
            noc_async_read(sa, dx, 32);
            noc_async_read(sa + 512u, dx + 512u, 32);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        if (need_xs) {
            for (uint32_t kt = 0; kt < KT; ++kt) {
                const uint32_t ro = smoe::row_off((kt % KT_PER_PASS) / GT);
                const uint32_t sx = x_ptr + kt * BF_TILE;
                const uint32_t dxs = xs_ptr + kt * BF_TILE;
                smoe::copy32(dxs + ro, sx);
                smoe::copy32(dxs + ro + 512u, sx + 512u);
            }
#if STRATA_CB_GU_SHIFTED_INPUT
            if constexpr (KT > 0u) {
                constexpr uint32_t row = ((KT - 1u) % KT_PER_PASS) / GT;
                strata::store_done(xs_ptr + (KT - 1u) * BF_TILE + smoe::row_off(row) + 540u);
            }
#endif
            cb_push_back(cb_xs, KT);
        }
    } else
#endif
    if (need_xs) {
        for (uint32_t kt = 0; kt < KT; ++kt) {
            const uint64_t sa = x_acc.get_noc_addr(kt);
            const uint32_t ro = smoe::row_off((kt % KT_PER_PASS) / GT);
            const uint32_t dxs = xs_ptr + kt * BF_TILE;
            noc_async_read(sa, dxs + ro, 32);
            noc_async_read(sa + 512u, dxs + ro + 512u, 32);
        }
        noc_async_read_barrier();
        cb_push_back(cb_xs, KT);
    }

    auto load_scales_all_passes = [&](uint32_t sbase, uint32_t bcols, uint32_t col_off, uint32_t cols) {
        for (uint32_t p = 0; p < NP; ++p) {
            const uint32_t r_act = (p + 1u < NP) ? 32u : (G_CNT - p * 32u);
            const uint32_t p_off = sbase + p * bcols * BF_TILE + col_off * (r_act * 64u);
            cb_reserve_back(cb_s, NC);
            const uint32_t dst = get_write_ptr(cb_s);
            if (r_act == 32u) {
                smoe::read_dram_chunked(bank, p_off, dst, cols * BF_TILE, vc);
                noc_async_read_barrier();
            } else {
                smoe::read_dram_chunked(bank, p_off, stage0_l1, cols * r_act * 64u, vc);
                noc_async_read_barrier();
                if constexpr (SPREAD) invalidate_l1_cache();
                smoe::unpack_compact_scales(stage0_l1, dst, cols, r_act);
            }
            cb_push_back(cb_s, NC);
        }
    };

    const uint32_t w4_base = get_write_ptr(cb_w4);
    for (uint32_t u = 0; u < n_units; ++u) {
        if constexpr (SPREAD) {
            bank = u_bank[u];
            vc = bank & 3u;
        }
#ifdef STRATA_NEMO_GU_48
        constexpr uint32_t codec = CODEC_S2K;
#else
        const uint32_t codec = u_codec[u];
#endif
        const uint32_t cols = u_pc[u] * 2u;
        const uint32_t bcols = u_bcols[u];
        const uint32_t col_off = u_coloff[u];
        const uint32_t wbase = gu_addr + u_woff[u];

        if (codec == CODEC_BFP4_R) {
            constexpr uint32_t CB_STEP = KW * NC;
            constexpr uint32_t M = NCH / 2u;
            uint32_t p = 0;
            for (; p + 1u < M; p += 2u) {
                cb_reserve_back(cb_w4, 2u * CB_STEP);
                const uint32_t dst0 = get_write_ptr(cb_w4);
                const uint32_t dst1 = (dst0 == w4_base) ? (w4_base + CB_STEP * BFP4_TB) : w4_base;
                noc_async_read_set_trid(1);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(bank, vc, wbase, dst0, 2u * p, bcols, col_off, cols, BFP4_TB);
                noc_async_read_set_trid(2);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(bank, vc, wbase, dst1, 2u * p + 2u, bcols, col_off, cols, BFP4_TB);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4, CB_STEP);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4, CB_STEP);
            }
            noc_async_read_set_trid(0);
            if (p < M) {
                cb_reserve_back(cb_w4, CB_STEP);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                    bank, vc, wbase, get_write_ptr(cb_w4), 2u * p, bcols, col_off, cols, BFP4_TB);
                noc_async_read_barrier();
                cb_push_back(cb_w4, CB_STEP);
            }
            noc_async_read_set_trid(0);
        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);

            constexpr uint32_t CB_STEP = KW * NC;
            const bool is_5trit = (codec == CODEC_S15_5TRIT);
            const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
            const uint32_t ntiles = KW * cols;
            const uint32_t stages[2] = {stage0_l1, stage1_l1};
            uint32_t prefixes[2];
            constexpr uint32_t M = NCH / 2u;
            noc_async_read_set_trid(1);
            prefixes[0] = smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                bank, vc, wbase, stages[0], 0u, bcols, col_off, cols, db);
            for (uint32_t p = 0; p < M; ++p) {
                const uint32_t cur = p & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (p + 1u < M) {
                    noc_async_read_set_trid(nxt + 1u);
                    prefixes[nxt] = smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                        bank, vc, wbase, stages[nxt], (p + 1u) * 2u, bcols, col_off, cols, db);
                }
                cb_reserve_back(cb_w2, CB_STEP);
                const uint32_t dst = get_write_ptr(cb_w2);
                noc_async_read_barrier_with_trid(cur + 1u);
                const uint32_t stg = stages[cur];
                if (is_5trit) {
                    if constexpr (SPREAD) invalidate_l1_cache();
                    for (uint32_t t = 0; t < ntiles; ++t) {
                        const uint32_t off = smoe::five_trit_offset<SPREAD>(t, prefixes[cur]);
                        smoe::unpack_s15_5trit_tile_to_bfp2_mant(stg + off, dst + t * BFP2_TB + 64u, lut243);
                    }
#if STRATA_CB_GU_5TRIT_READER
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
                cb_push_back(cb_w2, CB_STEP);
            }
            noc_async_read_set_trid(0);
#if defined(STRATA_GLIM_NATIVE)
        } else if (codec == CODEC_S2K || codec == CODEC_S3K) {
            static_assert(KT == 208 && GT == 2 && Q_PER_PASS == 4 && NP == 4);
            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);
            // Four slots in cb_wu. Pair consecutive chunks in K, then pair
            // adjacent columns on the last pass. cols is always twice pc.
            constexpr uint32_t batch = STRATA_GLIM_GU_READS;
#if defined(STRATA_GLIM_TRID)
            constexpr uint32_t wu_step = 16u * batch;
            constexpr uint32_t wu_step_b = wu_step * BFP4_TB;
            constexpr uint32_t wu_cap =
#if defined(STRATA_GLIM_GU_STREAM)
                128u;
#else
                64u;
#endif
            const uint32_t wu_base = get_write_ptr(cb_wu);
            const uint32_t wu_end = wu_base + wu_cap * BFP4_TB;
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const bool tail = pass == NP - 1;
                const uint32_t chunks = tail ? cols : cols * Q_PER_PASS;
                uint32_t i = 0;
                for (; i + batch < chunks; i += 2u * batch) {
                    cb_reserve_back(cb_wu, 2u * wu_step);
                    const uint32_t dst0 = get_write_ptr(cb_wu);
                    const uint32_t dst1 = (dst0 + wu_step_b >= wu_end) ? wu_base : (dst0 + wu_step_b);
                    noc_async_read_set_trid(1);
                    for (uint32_t j = 0; j < batch; ++j) {
                        const uint32_t idx = i + j;
                        const uint32_t c = tail ? idx : idx / Q_PER_PASS;
                        const uint32_t q = tail ? q0 : q0 + idx % Q_PER_PASS;
                        const uint32_t tile = (col_off + c) * KT + q * 16u;
                        smoe::read_dram_chunked(bank, wbase + tile * BFP4_TB,
                                                dst0 + j * 16u * BFP4_TB, 16u * BFP4_TB, vc);
                    }
                    noc_async_read_set_trid(2);
                    for (uint32_t j = 0; j < batch; ++j) {
                        const uint32_t idx = i + batch + j;
                        const uint32_t c = tail ? idx : idx / Q_PER_PASS;
                        const uint32_t q = tail ? q0 : q0 + idx % Q_PER_PASS;
                        const uint32_t tile = (col_off + c) * KT + q * 16u;
                        smoe::read_dram_chunked(bank, wbase + tile * BFP4_TB,
                                                dst1 + j * 16u * BFP4_TB, 16u * BFP4_TB, vc);
                    }
                    noc_async_read_barrier_with_trid(1);
                    cb_push_back(cb_wu, wu_step);
                    noc_async_read_barrier_with_trid(2);
                    cb_push_back(cb_wu, wu_step);
                }
                noc_async_read_set_trid(0);
                if (i < chunks) {
                    cb_reserve_back(cb_wu, wu_step);
                    const uint32_t dst = get_write_ptr(cb_wu);
                    for (uint32_t j = 0; j < batch; ++j) {
                        const uint32_t c = tail ? i + j : (i + j) / Q_PER_PASS;
                        const uint32_t q = tail ? q0 : q0 + (i + j) % Q_PER_PASS;
                        const uint32_t tile = (col_off + c) * KT + q * 16u;
                        smoe::read_dram_chunked(bank, wbase + tile * BFP4_TB,
                                                dst + j * 16u * BFP4_TB, 16u * BFP4_TB, vc);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_wu, wu_step);
                }
            }
#else
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const bool tail = pass == NP - 1;
                const uint32_t chunks = tail ? cols : cols * Q_PER_PASS;
                for (uint32_t i = 0; i < chunks; i += batch) {
                    cb_reserve_back(cb_wu, 16u * batch);
                    const uint32_t dst = get_write_ptr(cb_wu);
                    for (uint32_t j = 0; j < batch; ++j) {
                        const uint32_t c = tail ? i + j : (i + j) / Q_PER_PASS;
                        const uint32_t q = tail ? q0 : q0 + (i + j) % Q_PER_PASS;
                        const uint32_t tile = (col_off + c) * KT + q * 16u;
                        smoe::read_dram_chunked(bank, wbase + tile * BFP4_TB,
                                                dst + j * 16u * BFP4_TB, 16u * BFP4_TB, vc);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_wu, 16u * batch);
                }
            }
#endif
#endif
        } else if (codec == CODEC_S2K) {
            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);

            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
#ifdef STRATA_CODE_DUAL_NOC
                for (uint32_t c = 0; c < cols; c += 2u) {
#else
                for (uint32_t c = 0; c < cols; ++c) {
#endif
                    const uint32_t gc = col_off + c;
#ifdef STRATA_NEMO_GU_48
                    static_assert(KT == 48 && GT == 2 && NP == 1);
#if defined(STRATA_CODE_TRID)
                    const uint32_t dst = code_pipe.begin();
                    for (uint32_t q = q0; q < q1; ++q) {
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src),
                                       dst + q * U32_TILE, U32_TILE, noc_index, vc);
                    }
                    code_pipe.end();
#else
                    cb_reserve_back(cb_code, 3);
                    for (uint32_t q = q0; q < q1; ++q) {
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src),
                                       get_write_ptr(cb_code) + q * U32_TILE, U32_TILE, noc_index, vc);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_code, 3);
#endif
#elif defined(STRATA_PAIR_GU)
                    static_assert(KT % 64u == 0u && GT % 2u == 0u);
                    for (uint32_t first = q0; first < q1; first += 2u) {
#if defined(STRATA_CODE_TRID)
                        const uint32_t base = code_pipe.begin();
#else
                        cb_reserve_back(cb_code, 6);
                        const uint32_t base = get_write_ptr(cb_code);
#endif
#pragma GCC unroll 2
                        for (uint32_t i = 0; i < 2u; ++i) {
                            const uint32_t q = first + i;
                            const uint32_t dst = base + i * 3u * U32_TILE;
                            const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                        }
#if defined(STRATA_CODE_TRID)
                        code_pipe.end();
#else
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 6);
#endif
                    }
#else
                    for (uint32_t q = q0; q < q1; ++q) {
#if defined(STRATA_CODE_TRID)
                        const uint32_t dst = code_pipe.begin();
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                        code_pipe.end();
#else
                        cb_reserve_back(cb_code, 3);
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), get_write_ptr(cb_code), U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
#endif
                    }
#endif
                }
            }
#if defined(STRATA_CODE_TRID)
            code_pipe.finish();
#endif
        } else if (codec == CODEC_S3K) {
            load_scales_all_passes(gu_addr + u_soff[u], bcols, col_off, cols);

            const uint32_t hbase = gu_addr + u_hoff[u];
            const uint32_t h_half_base = hbase + N_FULL32 * bcols * U32_TILE;
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
                const uint32_t h0 = q0 / 2u;
                const uint32_t h1 = q1 / 2u;  // full 32-blocks in this pass
                const bool pass_has_half = (q1 & 1u) != 0u;
#ifdef STRATA_CODE_DUAL_NOC
                for (uint32_t c = 0; c < cols; c += 2u) {
#else
                for (uint32_t c = 0; c < cols; ++c) {
#endif
                    const uint32_t gc = col_off + c;
#ifdef STRATA_PAIR_GU
                    static_assert(KT % 64u == 0u && GT % 2u == 0u);
                    for (uint32_t first = h0; first < h1; first += 2u) {
#if defined(STRATA_CODE_TRID)
                        const uint32_t base = code_pipe.begin();
#else
                        cb_reserve_back(cb_code, 6);
                        const uint32_t base = get_write_ptr(cb_code);
#endif
#pragma GCC unroll 2
                        for (uint32_t i = 0; i < 2u; ++i) {
                            const uint32_t h = first + i;
                            const uint32_t dst = base + i * 3u * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                        }
#if defined(STRATA_CODE_TRID)
                        code_pipe.end();
#else
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 6);
#endif
                    }
#else
                    for (uint32_t h = h0; h < h1; ++h) {
#if defined(STRATA_CODE_TRID)
                        const uint32_t dst = code_pipe.begin();
#else
                        cb_reserve_back(cb_code, 3);
                        const uint32_t dst = get_write_ptr(cb_code);
#endif
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
#if defined(STRATA_CODE_TRID)
                        code_pipe.end();
#else
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
#endif
                    }
#endif
                    if (pass_has_half) {
                        const uint32_t q_odd = q1 - 1u;
#if defined(STRATA_CODE_TRID) && !defined(STRATA_PAIR_GU)
                        const uint32_t dst = code_pipe.begin();
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        code_pipe.end();
#else
                        cb_reserve_back(cb_code, 3);
                        const uint32_t dst = get_write_ptr(cb_code);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code, 3);
#endif
                    }
                }
            }
#if defined(STRATA_CODE_TRID)
            code_pipe.finish();
#endif
            (void)HAS_HALF16;
        }
        if constexpr (KT == 24u) {
            read_gu_tail_pairs(bank, vc, codec, wbase, gu_addr + u_hoff[u]);
        }
    }
#endif
}
#endif

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_GU_WRITER)

#if defined(STRATA_GU_ROW_SPLIT)
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t N_WORKERS = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(8);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(9);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(10);
    constexpr auto h_args = TensorAccessorArgs<12>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto xy_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t CB_STEP = KW * NC;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t xy_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wid = get_arg_val<uint32_t>(a++);
    const uint32_t home_bank = get_arg_val<uint32_t>(a++);
    (void)get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);
    const auto xy_acc = TensorAccessor(xy_args, xy_addr, 512);

    cb_reserve_back(cb_wscr, 15);
    const uint32_t scr = get_write_ptr(cb_wscr);
    const uint32_t ids_l1 = scr;
    const uint32_t meta_l1 = scr + 64u;
    const uint32_t stage0_l1 = (scr + 1088u + 63u) & ~63u;
    const uint32_t stage1_l1 = stage0_l1 + 12288u;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + 12288u);
    const uint32_t xy_l1 = (stage1_l1 + 12288u + 486u + 63u) & ~63u;
    const uint32_t task_meta_l1 = xy_l1 + 512u;

    noc_async_read(i_acc.get_noc_addr(0), ids_l1, 64);
    noc_async_read(xy_acc.get_noc_addr(0), xy_l1, 512);
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
    const volatile tt_l1_ptr uint32_t* xy_tbl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(xy_l1);

    uint32_t s_eid[16];
    for (uint32_t s = 0; s < K; ++s) {
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        s_eid[s] = e;
        if (e != 0xFFFFu) {
            noc_async_read_page(e * BANKS + home_bank, m_acc, meta_l1 + s * 64u);
        }
    }
    noc_async_read_barrier();

    uint32_t s_codec[16];
    for (uint32_t s = 0; s < K; ++s) {
        if (s_eid[s] == 0xFFFFu) {
            s_codec[s] = CODEC_SKIP;
        } else {
            const volatile tt_l1_ptr uint32_t* m =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1 + s * 64u);
            s_codec[s] = m[0];
        }
    }

    smoe::RowSplitTask tasks[RS_MAX_TASKS];
    const uint32_t n_tasks =
        smoe::plan_row_split<K, BANKS, PAIRS, GU_PS, N_FULL16, N_WORKERS>(wid, s_eid, s_codec, tasks);

    bool need_extra_meta = false;
    bool need_s15 = false, need_5trit = false;
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t c = tasks[t].codec;
        if (tasks[t].bank != home_bank) {
            noc_async_read_page(s_eid[tasks[t].slot] * BANKS + tasks[t].bank, m_acc, task_meta_l1 + t * 64u);
            need_extra_meta = true;
        }
        if (rs_is(c, CODEC_S15) || rs_is(c, CODEC_S15_5TRIT)) need_s15 = true;
        if (rs_is(c, CODEC_S15_5TRIT)) need_5trit = true;
    }
    if (need_extra_meta) {
        noc_async_read_barrier();
    }

    uint32_t t_woff[RS_MAX_TASKS];
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t m_addr =
            (tasks[t].bank == home_bank) ? (meta_l1 + tasks[t].slot * 64u) : (task_meta_l1 + t * 64u);
        const volatile tt_l1_ptr uint32_t* m = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(m_addr);
        t_woff[t] = m[1];
    }

    if (need_s15) {
        smoe::init_bfp2_exponents(cb_w2b, W2_PAGES);
        if (W2_PAGES > 0u) {
            strata::store_done(get_write_ptr(cb_w2b) + (W2_PAGES - 1u) * BFP2_TB + 60u);
        }
    }
    if (need_5trit) {
        smoe::init_s15_5trit_lut(lut243);
    }

    const uint32_t mail_base = get_write_ptr(cb_mail);
    const uint32_t sem_addr = get_semaphore(0);
    const uint32_t stages[2] = {stage0_l1, stage1_l1};
    const uint32_t w4b_base = get_write_ptr(cb_w4b);
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        const uint32_t bank = tk.bank;
        const uint32_t vc = bank & 3u;
        const uint32_t codec = tk.codec;
        const uint32_t pc = tk.pc;
        const uint32_t cols = pc * 2u;
        const uint32_t wbase = gu_addr + t_woff[t];
        const uint32_t col_off = tk.local_p0 * 2u;
        const uint32_t ch0 = 2u * tk.q0;
        const uint32_t m_cnt = tk.q1 - tk.q0;

        if (rs_is(codec, CODEC_BFP4_R)) {
            const uint32_t sbase = wbase + col_off * KT * BFP4_TB;
            const uint32_t ntiles = KW * cols;
            const uint32_t nbytes = ntiles * BFP4_TB;
            uint32_t p = 0;
            for (; p + 1u < m_cnt; p += 2u) {
                cb_reserve_back(cb_w4b, 2u * CB_STEP);
                const uint32_t dst0 = get_write_ptr(cb_w4b);
                const uint32_t dst1 = (dst0 == w4b_base) ? (w4b_base + CB_STEP * BFP4_TB) : w4b_base;
                noc_async_read_set_trid(1);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p + 1u) * nbytes, dst0, nbytes, vc);
                noc_async_read_set_trid(2);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p + 3u) * nbytes, dst1, nbytes, vc);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4b, CB_STEP);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4b, CB_STEP);
            }
            noc_async_read_set_trid(0);
            if (p < m_cnt) {
                cb_reserve_back(cb_w4b, CB_STEP);
                smoe::read_dram_chunked(bank, sbase + (ch0 + 2u * p + 1u) * nbytes, get_write_ptr(cb_w4b), nbytes, vc);
                noc_async_read_barrier();
                cb_push_back(cb_w4b, CB_STEP);
            }
            noc_async_read_set_trid(0);
        } else if (rs_is(codec, CODEC_S15) || rs_is(codec, CODEC_S15_5TRIT)) {
            const bool is_5trit = rs_is(codec, CODEC_S15_5TRIT);
            const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
            const uint32_t sbase = wbase + col_off * KT * db;
            const uint32_t ntiles = KW * cols;
            const uint32_t nbytes = ntiles * db;
            noc_async_read_set_trid(1);
            smoe::read_dram_chunked(bank, sbase + (ch0 + 1u) * nbytes, stages[0], nbytes, vc);
            for (uint32_t p = 0; p < m_cnt; ++p) {
                const uint32_t cur = p & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (p + 1u < m_cnt) {
                    noc_async_read_set_trid(nxt + 1u);
                    smoe::read_dram_chunked(bank, sbase + (ch0 + (p + 1u) * 2u + 1u) * nbytes, stages[nxt], nbytes, vc);
                }
                cb_reserve_back(cb_w2b, CB_STEP);
                const uint32_t dst = get_write_ptr(cb_w2b);
                noc_async_read_barrier_with_trid(cur + 1u);
                const uint32_t stg = stages[cur];
                if (is_5trit) {
                    invalidate_l1_cache();
                    for (uint32_t ti = 0; ti < ntiles; ++ti) {
                        smoe::unpack_s15_5trit_tile_to_bfp2_mant(stg + ti * S15_5TRIT_DB, dst + ti * BFP2_TB + 64u, lut243);
                    }
                    if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                } else {
                    noc_async_read_set_trid(3);
                    for (uint32_t ti = 0; ti < ntiles; ++ti) {
                        noc_async_read<BFP2_DB>(
                            get_noc_addr(stg + ti * BFP2_DB), dst + ti * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                    }
                    noc_async_read_barrier_with_trid(3);
                }
                cb_push_back(cb_w2b, CB_STEP);
            }
            noc_async_read_set_trid(0);
        }

        if (tk.role == smoe::RS_ROLE_HELPER) {
            cb_wait_front(cb_hpart, cols);
            const uint32_t rd = get_read_ptr(cb_hpart);
            const uint32_t xy = xy_tbl[tk.owner_w];
            const uint32_t ox = xy >> 16;
            const uint32_t oy = xy & 0xFFFFu;
            const uint32_t dst_slot = mail_base + tk.helper_idx * RS_PART_SLOT_BYTES;
            for (uint32_t j = 0; j < cols; ++j) {
                const uint32_t tile = rd + j * FP32_TILE;
                const uint32_t dst = dst_slot + j * 128u;
                noc_async_write(tile, get_noc_addr(ox, oy, dst), 64u);
                noc_async_write(tile + 1024u, get_noc_addr(ox, oy, dst + 64u), 64u);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(ox, oy, sem_addr), 1u);
            noc_async_atomic_barrier();
            cb_pop_front(cb_hpart, cols);
        } else {
            cb_wait_front(cb_out, OUT_STEP);
            const uint32_t rd = get_read_ptr(cb_out);
            if constexpr (ACT_MODE == 0u) {
                for (uint32_t p = 0; p < pc; ++p) {
                    noc_async_write_page(tk.slot * PAIRS + tk.out_p0 + p, h_acc, rd + p * BF_TILE);
                }
            } else {
                for (uint32_t j = 0; j < cols; ++j) {
                    noc_async_write_page(tk.slot * (PAIRS * 2u) + tk.out_p0 * 2u + j, h_acc, rd + j * BF_TILE);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, OUT_STEP);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_read_barrier();
}
#else
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t W2_PAGES = get_compile_time_arg_val(8);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(9);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(10);  // 0=SwiGLU, 1=ClampedReLU2Pair
    constexpr bool BALANCE = get_compile_time_arg_val(11) == 1u;
    constexpr bool SPREAD = get_compile_time_arg_val(11) == 2u;
    constexpr auto h_args = TensorAccessorArgs<12>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

    constexpr uint32_t Q = PAIRS / BANKS, R = PAIRS % BANKS;
    constexpr uint32_t NCH = KT / KW;
    constexpr uint32_t CB_STEP = KW * NC;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
#ifdef STRATA_CODE_DUAL_NOC
    constexpr uint32_t GT = STRATA_WRITER_GT;
    constexpr uint32_t G_CNT = KT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t Q_PER_PASS = 2u * GT;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
#endif

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t split = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);
    uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto m_acc = TensorAccessor(m_args, meta_addr, 64);

    cb_reserve_back(cb_wscr, 14);
    const uint32_t scr = get_write_ptr(cb_wscr);
    const uint32_t ids_l1 = scr;
    const uint32_t meta_l1 = scr + 64u;
    const uint32_t spread_meta_l1 = (scr + 1088u + 63u) & ~63u;
    const uint32_t stage0_l1 = spread_meta_l1 + (SPREAD ? smoe::SPREAD_META_BYTES : 0u);
    const uint32_t stage1_l1 = stage0_l1 + 12288u;
    uint16_t* const lut243 = reinterpret_cast<uint16_t*>(stage1_l1 + 12288u);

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

    uint32_t u_slot[16], u_pc[16], u_p0[16], u_coloff[16], u_codec[16], u_woff[16];
#ifdef STRATA_CODE_DUAL_NOC
    uint32_t u_hoff[16];
#endif
    uint32_t u_bank[smoe::MAX_UNITS], u_bcols[smoe::MAX_UNITS];
    smoe::SpreadUnit units[smoe::MAX_UNITS];
    uint32_t entries = K;
    if constexpr (SPREAD) {
        entries = smoe::assign_spread<K, BANKS, PAIRS>(s_eid, meta_l1, split, j_exp, units);
        smoe::read_spread_meta<BANKS>(s_eid, bank, units, entries, spread_meta_l1, m_acc);
    }
    bool need_s15 = false, need_5trit = false;
    uint32_t n_units = 0;
    const auto work = smoe::assign<K, GU_PS, EXP_CPB, BALANCE>(split, j_exp, s_eid, meta_l1);
    const uint32_t ps = work.ps;
    uint32_t act_idx = 0;
    for (uint32_t i = 0; i < entries; ++i) {
        const uint32_t s = SPREAD ? units[i].slot : i;
        const uint32_t unit_bank = SPREAD ? units[i].bank : bank;
        const uint32_t e = s_eid[s];
        if constexpr (!SPREAD) {
            if (e == 0xFFFFu) continue;
        }
        const uint32_t page = unit_bank == bank ? meta_l1 + s * 64u : spread_meta_l1 + i * 64u;
        const volatile tt_l1_ptr uint32_t* m =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(page);
        const uint32_t c = m[0];
        if constexpr (!SPREAD) {
            if (c == CODEC_SKIP) continue;
            const uint32_t cur_act = act_idx++;
            if ((cur_act % work.slots) != work.slot) continue;
        }
        const uint32_t rank = smoe::rank_of<BANKS>(unit_bank, e);
        const uint32_t b_pairs = Q + (rank < R ? 1u : 0u);
        const uint32_t b_p0 = rank * Q + (rank < R ? rank : R);
        uint32_t pc, local_p0;
        if constexpr (SPREAD) {
            pc = units[i].pairs;
            local_p0 = units[i].local_p0;
            u_bank[n_units] = unit_bank;
            u_bcols[n_units] = b_pairs * 2u;
        } else {
            const uint32_t sub_q = b_pairs / work.splits;
            const uint32_t sub_r = b_pairs % work.splits;
            pc = sub_q + (ps < sub_r ? 1u : 0u);
            local_p0 = ps * sub_q + (ps < sub_r ? ps : sub_r);
            if (pc == 0u) continue;
        }
        u_slot[n_units] = s;
        u_pc[n_units] = pc;
        u_p0[n_units] = b_p0 + local_p0;
        u_coloff[n_units] = local_p0 * 2u;
        u_bcols[n_units] = b_pairs * 2u;
        u_codec[n_units] = c;
        u_woff[n_units] = m[1];
#ifdef STRATA_CODE_DUAL_NOC
        u_hoff[n_units] = m[3];
#endif
        if (c == CODEC_S15 || c == CODEC_S15_5TRIT) need_s15 = true;
        if (c == CODEC_S15_5TRIT) need_5trit = true;
        ++n_units;
    }
    if (need_s15) {
        smoe::init_bfp2_exponents(cb_w2b, W2_PAGES);
    }
    if (need_5trit) {
        smoe::init_s15_5trit_lut(lut243);
    }

#if defined(STRATA_GLIM_GU_STREAM)
    // EP4 has four local experts. cb_out can hold all four 3-page
    // results until the weight producer switches to draining output.
    static_assert(KT == 208 && PAIRS == 40 && BANKS == 8 && OUT_STEP == 3);
    GlimmerWeights<32> weights;
    for (uint32_t u = 0; u < n_units; ++u) {
        if constexpr (SPREAD) {
            bank = u_bank[u];
            vc = bank & 3u;
        }
        const uint32_t w = gu_addr + u_woff[u] + u_coloff[u] * KT * BFP4_TB;
        const uint32_t cols = 2u * u_pc[u];
#if defined(STRATA_GLIM_GU_PAIR_NOC)
        for (uint32_t pass = 0; pass < 3u; ++pass) {
            for (uint32_t c = 1u; c < cols; c += 2u) {
                const uint32_t t0 = c * KT + pass * 64u;
                smoe::read_dram_chunked(bank, w + t0 * BFP4_TB, weights.begin(), 32u * BFP4_TB, vc);
                weights.end();
                smoe::read_dram_chunked(bank, w + (t0 + 32u) * BFP4_TB, weights.begin(), 32u * BFP4_TB, vc);
                weights.end();
            }
        }
        for (uint32_t c = 1u; c < cols; c += 2u) {
            const uint32_t src = w + (c * KT + 192u) * BFP4_TB;
            smoe::read_dram_chunked(bank, src, weights.begin(), 16u * BFP4_TB, vc);
            weights.end();
        }
#else
        for (uint32_t pass = 0; pass < 3u; ++pass) {
            for (uint32_t c = 0; c < cols; ++c) {
#if defined(STRATA_GLIM_GU_DUAL_NOC)
                const uint32_t tile = c * KT + pass * 64u + 32u;
                smoe::read_dram_chunked(bank, w + tile * BFP4_TB, weights.begin(), 32u * BFP4_TB, vc);
                weights.end();
#else
                for (uint32_t t = 0; t < 64u; t += 32u) {
                    const uint32_t tile = c * KT + pass * 64u + t;
                    smoe::read_dram_chunked(bank, w + tile * BFP4_TB, weights.begin(), 32u * BFP4_TB, vc);
                    weights.end();
                }
#endif
            }
        }
        for (uint32_t c = 0; c < cols; c += 2u) {
            const uint32_t dst = weights.begin();
            const uint32_t src = w + (c * KT + 192u) * BFP4_TB;
            smoe::read_dram_chunked(bank, src, dst, 16u * BFP4_TB, vc);
            smoe::read_dram_chunked(bank, src + KT * BFP4_TB, dst + 16u * BFP4_TB, 16u * BFP4_TB, vc);
            weights.end();
        }
#endif
    }
    weights.finish();
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t pc = u_pc[u];
        const uint32_t cols = pc * 2u;
#else
    const uint32_t w4b_base = get_write_ptr(cb_w4b);
    const uint32_t stages[2] = {stage0_l1, stage1_l1};
    constexpr uint32_t M = NCH / 2u;
#ifdef STRATA_CODE_DUAL_NOC
#if defined(STRATA_PAIR_GU)
    StrataCodePipe<cb_code2, 6u, U32_TILE, false> code_pipe2;
#else
    StrataCodePipe<cb_code2, 3u, U32_TILE, false> code_pipe2;
#endif
    code_pipe2.init();
#endif
    for (uint32_t u = 0; u < n_units; ++u) {
        if constexpr (SPREAD) {
            bank = u_bank[u];
            vc = bank & 3u;
        }
#ifdef STRATA_NEMO_GU_48
        constexpr uint32_t codec = CODEC_S2K;
#else
        const uint32_t codec = u_codec[u];
#endif
        const uint32_t pc = u_pc[u];
        const uint32_t cols = pc * 2u;
        const uint32_t wbase = gu_addr + u_woff[u];
        const uint32_t col_off = u_coloff[u];
        [[maybe_unused]] const uint32_t bcols = u_bcols[u];

        if (codec == CODEC_BFP4_R) {
            uint32_t p = 0;
            for (; p + 1u < M; p += 2u) {
                cb_reserve_back(cb_w4b, 2u * CB_STEP);
                const uint32_t dst0 = get_write_ptr(cb_w4b);
                const uint32_t dst1 = (dst0 == w4b_base) ? (w4b_base + CB_STEP * BFP4_TB) : w4b_base;
                noc_async_read_set_trid(1);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                    bank, vc, wbase, dst0, 2u * p + 1u, bcols, col_off, cols, BFP4_TB);
                noc_async_read_set_trid(2);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                    bank, vc, wbase, dst1, 2u * p + 3u, bcols, col_off, cols, BFP4_TB);
                noc_async_read_barrier_with_trid(1);
                cb_push_back(cb_w4b, CB_STEP);
                noc_async_read_barrier_with_trid(2);
                cb_push_back(cb_w4b, CB_STEP);
            }
            noc_async_read_set_trid(0);
            if (p < M) {
                cb_reserve_back(cb_w4b, CB_STEP);
                smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                    bank, vc, wbase, get_write_ptr(cb_w4b), 2u * p + 1u, bcols, col_off, cols, BFP4_TB);
                noc_async_read_barrier();
                cb_push_back(cb_w4b, CB_STEP);
            }
            noc_async_read_set_trid(0);
        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
            const bool is_5trit = (codec == CODEC_S15_5TRIT);
            const uint32_t db = is_5trit ? S15_5TRIT_DB : BFP2_DB;
            const uint32_t ntiles = KW * cols;
            uint32_t prefixes[2];
            noc_async_read_set_trid(1);
            prefixes[0] = smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                bank, vc, wbase, stages[0], 1u, bcols, col_off, cols, db);
            for (uint32_t p = 0; p < M; ++p) {
                const uint32_t cur = p & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (p + 1u < M) {
                    noc_async_read_set_trid(nxt + 1u);
                    prefixes[nxt] = smoe::read_gu_pass<SPREAD, KT, KW, GU_PS>(
                        bank, vc, wbase, stages[nxt], (p + 1u) * 2u + 1u, bcols, col_off, cols, db);
                }
                cb_reserve_back(cb_w2b, CB_STEP);
                const uint32_t dst = get_write_ptr(cb_w2b);
                noc_async_read_barrier_with_trid(cur + 1u);
                const uint32_t stg = stages[cur];
                if (is_5trit) {
                    if constexpr (SPREAD) invalidate_l1_cache();
                    for (uint32_t t = 0; t < ntiles; ++t) {
                        const uint32_t off = smoe::five_trit_offset<SPREAD>(t, prefixes[cur]);
                        smoe::unpack_s15_5trit_tile_to_bfp2_mant(stg + off, dst + t * BFP2_TB + 64u, lut243);
                    }
#if STRATA_CB_GU_5TRIT_WRITER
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
                cb_push_back(cb_w2b, CB_STEP);
            }
            noc_async_read_set_trid(0);
#ifdef STRATA_CODE_DUAL_NOC
        } else if (codec == CODEC_S2K) {
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
                for (uint32_t c = 1; c < cols; c += 2u) {
                    const uint32_t gc = col_off + c;
#ifdef STRATA_NEMO_GU_48
                    static_assert(KT == 48 && GT == 2 && NP == 1);
                    const uint32_t dst = code_pipe2.begin();
                    for (uint32_t q = q0; q < q1; ++q) {
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src),
                                       dst + q * U32_TILE, U32_TILE, noc_index, vc);
                    }
                    code_pipe2.end();
#elif defined(STRATA_PAIR_GU)
                    static_assert(KT % 64u == 0u && GT % 2u == 0u);
                    for (uint32_t first = q0; first < q1; first += 2u) {
                        const uint32_t base = code_pipe2.begin();
#pragma GCC unroll 2
                        for (uint32_t i = 0; i < 2u; ++i) {
                            const uint32_t q = first + i;
                            const uint32_t dst = base + i * 3u * U32_TILE;
                            const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                        }
                        code_pipe2.end();
                    }
#else
                    for (uint32_t q = q0; q < q1; ++q) {
                        const uint32_t dst = code_pipe2.begin();
                        const uint32_t src = wbase + (q * bcols + gc) * U32_TILE;
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, U32_TILE, noc_index, vc);
                        code_pipe2.end();
                    }
#endif
                }
            }
            code_pipe2.finish();
        } else if (codec == CODEC_S3K) {
            const uint32_t hbase = gu_addr + u_hoff[u];
            const uint32_t h_half_base = hbase + N_FULL32 * bcols * U32_TILE;
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
                const uint32_t h0 = q0 / 2u;
                const uint32_t h1 = q1 / 2u;
                const bool pass_has_half = (q1 & 1u) != 0u;
                for (uint32_t c = 1; c < cols; c += 2u) {
                    const uint32_t gc = col_off + c;
#ifdef STRATA_PAIR_GU
                    static_assert(KT % 64u == 0u && GT % 2u == 0u);
                    for (uint32_t first = h0; first < h1; first += 2u) {
                        const uint32_t base = code_pipe2.begin();
#pragma GCC unroll 2
                        for (uint32_t i = 0; i < 2u; ++i) {
                            const uint32_t h = first + i;
                            const uint32_t dst = base + i * 3u * U32_TILE;
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                            noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                        }
                        code_pipe2.end();
                    }
#else
                    for (uint32_t h = h0; h < h1; ++h) {
                        const uint32_t dst = code_pipe2.begin();
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, hbase + (h * bcols + gc) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h) * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + ((2u * h + 1u) * bcols + gc) * U32_TILE), dst + 2u * U32_TILE, U32_TILE, noc_index, vc);
                        code_pipe2.end();
                    }
#endif
                    if (pass_has_half) {
                        const uint32_t q_odd = q1 - 1u;
#if !defined(STRATA_PAIR_GU)
                        const uint32_t dst = code_pipe2.begin();
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        code_pipe2.end();
#else
                        cb_reserve_back(cb_code2, 3);
                        const uint32_t dst = get_write_ptr(cb_code2);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, h_half_base + (gc >> 1) * U32_TILE), dst, U32_TILE, noc_index, vc);
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, wbase + (q_odd * bcols + gc) * U32_TILE), dst + U32_TILE, U32_TILE, noc_index, vc);
                        noc_async_read_barrier();
                        cb_push_back(cb_code2, 3);
#endif
                    }
                }
            }
            code_pipe2.finish();
#endif
        }

#endif
        cb_wait_front(cb_out, OUT_STEP);
        const uint32_t rd = get_read_ptr(cb_out);
        if constexpr (ACT_MODE == 0u) {
            for (uint32_t p = 0; p < pc; ++p) {
                noc_async_write_page(u_slot[u] * PAIRS + u_p0[u] + p, h_acc, rd + p * BF_TILE);
            }
        } else {
            for (uint32_t j = 0; j < cols; ++j) {
                noc_async_write_page(u_slot[u] * (PAIRS * 2u) + u_p0[u] * 2u + j, h_acc, rd + j * BF_TILE);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, OUT_STEP);
    }
}
#endif

// ============================================================================
// 3. Compute
// ============================================================================
#elif defined(STRATA_GU_COMPUTE)

#include "strata_compat.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER, uint32_t LIM_BITS>
inline void smoe_clamp_gu_face(uint32_t hp) {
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
inline void smoe_mul_pairs_face(uint32_t hp) {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::dst_reg[0] = sfpi::dst_reg[0] * sfpi::dst_reg[1 * T];
        if (hp >= 2u) {
            sfpi::dst_reg[1 * T] = sfpi::dst_reg[2 * T] * sfpi::dst_reg[3 * T];
        }
        if (hp >= 3u) {
            sfpi::dst_reg[2 * T] = sfpi::dst_reg[4 * T] * sfpi::dst_reg[5 * T];
        }
        sfpi::dst_reg++;
    }
}

template <int ITER, uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS>
inline void smoe_clamped_relu2_mul_s_tile(uint32_t w_bits) {
    const sfpi::vFloat w = sfpi::as<sfpi::vFloat>(sfpi::vInt(w_bits));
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
            sfpi::dst_reg[0] = (y * y) * w;
        } else {
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            sfpi::dst_reg[0] = (x * x) * w;
        }
        sfpi::dst_reg++;
    }
}

template <int K0, int CNT>
inline void smoe_s2k_pass() {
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
inline void smoe_s3k_pass() {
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
// Reads DST[0] once into LReg[4], writes outputs K0+1..K0+7 to DST[1..7] with folded SFPSTORE,
// and writes K0+0 in-place to DST[0] last so DST[0..7] hold K0+0..K0+7 with zero WAR hazard.
// Keep unrolling disabled to limit the instruction footprint. The next code shift
// separates the preceding MAD and store. The final store retains a NOP for that gap.
template <int K0>
inline void smoe_s2k_pass_fast8() {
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

// Fast 8-tile in-place DST unpack for S3_K (decode: DST[0]=lo -> LReg[4], DST[1]=hi -> LReg[3]):
// Writes outputs K0+2..K0+7 to DST[2..7], then K0+0 to DST[0] and K0+1 to DST[1] last.
#if defined(STRATA_S3K_V3)
// V3 bit-exact 1-cast/1-MAD S3_K unpack: combines hi bit into bit 2 of lo code via 1-cycle
// SFPAND+SFPOR so only ONE SFPCAST + ONE SFPMAD runs per output tile (exact for all 0..7 -> -7..+7).
template <int K0, int H0>
inline void smoe_s3k_pass_fast8() {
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
        // k = 2 -> DST[2]
        TTI_SFPSHFT(slo2, 4, 0, 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi2, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 3 -> DST[3] (store k=2)
        TTI_SFPSHFT(slo3, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 2);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi3, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 4 -> DST[4] (store k=3)
        TTI_SFPSHFT(slo4, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 3);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi4, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 5 -> DST[5] (store k=4)
        TTI_SFPSHFT(slo5, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 4);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi5, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 6 -> DST[6] (store k=5)
        TTI_SFPSHFT(slo6, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 5);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi6, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 7 -> DST[7] (store k=6)
        TTI_SFPSHFT(slo7, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 6);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi7, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 0 -> DST[0] (store k=7)
        TTI_SFPSHFT(slo0, 4, 0, 5);
        TTI_SFPSTORE(1, 3, ADDR_MOD_7, 64 * 7);
        TTI_SFPSHFT((-30) & 0xFFF, 0, 0, 1);
        TTI_SFPSHFT(shi0, 3, 2, 5);
        TTI_SFPSHFT((-29) & 0xFFF, 2, 2, 1);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPOR(0, 2, 0, 0);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPMAD(0, 5, 6, 1, 0);
        // k = 1 -> DST[1] last (store k=0)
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
inline void smoe_s3k_pass_fast8() {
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

}  // namespace ckernel::sfpu
#endif

namespace smoe_c {

#define SMOE_UPARAMS(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::R, ##__VA_ARGS__)
#define SMOE_UPARAMS_RC(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::RC, ##__VA_ARGS__)

template <int K0, int CNT>
ALWI void run_s2k() { MATH((SMOE_UPARAMS_RC((ckernel::sfpu::smoe_s2k_pass<K0, CNT>), 0))); }

template <int K0, int H0, int CNT>
ALWI void run_s3k() { MATH((SMOE_UPARAMS_RC((ckernel::sfpu::smoe_s3k_pass<K0, H0, CNT>), 0))); }

#ifdef TRISC_MATH
template <int K0>
static __attribute__((noinline)) void run_s2k_fast8_math() {
    SMOE_UPARAMS_RC((ckernel::sfpu::smoe_s2k_pass_fast8<K0>), 0);
}

template <int K0, int H0>
static __attribute__((noinline)) void run_s3k_fast8_math() {
    SMOE_UPARAMS_RC((ckernel::sfpu::smoe_s3k_pass_fast8<K0, H0>), 0);
}
#endif

template <int K0>
ALWI void run_s2k_fast8() { MATH((run_s2k_fast8_math<K0>())); }

template <int K0, int H0>
ALWI void run_s3k_fast8() { MATH((run_s3k_fast8_math<K0, H0>())); }

template <int ITER, uint32_t LIM_BITS>
ALWI void clamp_gu_rows([[maybe_unused]] uint32_t hp) {
    if constexpr (LIM_BITS != 0u) {
        MATH((SMOE_UPARAMS((ckernel::sfpu::smoe_clamp_gu_face<ITER, LIM_BITS>), 0, hp)));
    }
}

template <int ITER>
ALWI void mul_pairs_rows([[maybe_unused]] uint32_t hp) {
    MATH((SMOE_UPARAMS((ckernel::sfpu::smoe_mul_pairs_face<ITER>), 0, hp)));
}

template <int ITER, uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS>
ALWI void clamped_relu2_mul_s_rows([[maybe_unused]] uint32_t cols, [[maybe_unused]] uint32_t w_bits) {
    for (uint32_t j = 0; j < cols; ++j) {
        MATH((SMOE_UPARAMS(
            (ckernel::sfpu::smoe_clamped_relu2_mul_s_tile<ITER, LIM_BITS, TWO_INV_LIM_BITS>), j, w_bits)));
    }
}

template <int ITER>
ALWI void mul_s_rows([[maybe_unused]] uint32_t d, [[maybe_unused]] uint32_t w_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, ITER, DST_ACCUM_MODE),
        d,
        ckernel::VectorMode::R,
        w_bits));
}

ALWI void unpack_s2k_to_wu(uint32_t code_cb = cb_code) {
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

template <int H_BASE>
ALWI void unpack_s3k_to_wu(uint32_t lo_idx, uint32_t code_cb = cb_code) {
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

#ifdef STRATA_NEMO_GU_48
static __attribute__((noinline)) void unpack_s2k_body_fast(uint32_t page = 0, uint32_t code_cb = cb_code) {
#else
static __attribute__((noinline)) void unpack_s2k_body_fast(uint32_t code_cb = cb_code) {
#endif
    tile_regs_acquire();
#ifdef STRATA_NEMO_GU_48
    copy_tile(code_cb, page, 0);
#else
    copy_tile(code_cb, 0, 0);
#endif
    run_s2k_fast8<0>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);

    tile_regs_acquire();
#ifdef STRATA_NEMO_GU_48
    copy_tile(code_cb, page, 0);
#else
    copy_tile(code_cb, 0, 0);
#endif
    run_s2k_fast8<8>();
    tile_regs_commit();
    cb_reserve_back(cb_wu, 8);
    tile_regs_wait();
    for (uint32_t j = 0; j < 8u; ++j) pack_tile(j, cb_wu);
    tile_regs_release();
    cb_push_back(cb_wu, 8);
}

ALWI void unpack_s2k_to_wu_fast(uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
#ifdef STRATA_NEMO_GU_48
    unpack_s2k_body_fast(0, code_cb);
#else
    unpack_s2k_body_fast(code_cb);
#endif
}

template <int H_BASE>
static __attribute__((noinline)) void unpack_s3k_body_fast(uint32_t lo_idx, uint32_t code_cb = cb_code) {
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
ALWI void unpack_s3k_to_wu_fast(uint32_t lo_idx, uint32_t code_cb = cb_code) {
    reconfig_data_format_srca(code_cb);
    pack_reconfig_data_format(cb_wu);
    sm_ops::copy_init(code_cb);
    unpack_s3k_body_fast<H_BASE>(lo_idx, code_cb);
}

template <uint32_t KT>
ALWI void matmul_wu16(uint32_t x_k0, uint32_t c, bool acc) {
    cb_wait_front(cb_wu, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 16u; ++k) {
        sm_ops::lofi_mm(cb_xs, cb_wu, x_k0 + k, k, 1, KT);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(acc ? 1 : 0);
    pack_tile<true>(0, cb_d, c);
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    sm_ops::pop(cb_wu, 16);
}

template <uint32_t KT>
ALWI void matmul_wu_multi(uint32_t x_k0, uint32_t n_chunks, uint32_t c, bool acc) {
    tile_regs_acquire();
    for (uint32_t q = 0; q < n_chunks; ++q) {
        cb_wait_front(cb_wu, 16);
        for (uint32_t k = 0; k < 16u; ++k) {
            sm_ops::lofi_mm(cb_xs, cb_wu, x_k0 + q * 16u + k, k, 1, KT);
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

// Multiply current pass D * S -> accumulate into cb_ds (L1 fp32 acc for pass > 0!)
ALWI void accum_pass_ds(uint32_t cols, bool acc) {
    constexpr uint32_t NC_FIXED = 6u;
    reconfig_data_format(cb_d, cb_s);
    pack_reconfig_data_format(cb_ds);
    sm_ops::mul_init(cb_d, cb_s);
    cb_wait_front(cb_d, NC_FIXED);
    cb_wait_front(cb_s, NC_FIXED);
    tile_regs_acquire();
    for (uint32_t j = 0; j < cols; ++j) {
        mul_tiles(cb_d, cb_s, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_l1_acc(acc ? 1 : 0);
    for (uint32_t j = 0; j < cols; ++j) {
        pack_tile<true>(j, cb_ds, j);
    }
    pack_reconfig_l1_acc(0);
    tile_regs_release();
    sm_ops::pop(cb_d, NC_FIXED);
    sm_ops::pop(cb_s, NC_FIXED);
}

// Finalize cb_ds (sum across NP passes): ones @ cb_ds + activation * w_s -> cb_out
template <uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS, uint32_t ACT_MODE, bool CLAMP_AFTER_SILU>
ALWI void finalize_ds_act(uint32_t pc, uint32_t w_bits) {
    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    const uint32_t cols = pc * 2u;

    cb_push_back(cb_ds, NC_FIXED);
    reconfig_data_format(cb_ds, cb_one);
    pack_reconfig_data_format(cb_out);
    sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
    cb_wait_front(cb_ds, NC_FIXED);
    cb_reserve_back(cb_out, OUT_STEP);
    tile_regs_acquire();
    for (uint32_t j = 0; j < cols; ++j) {
        matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
    }
    if constexpr (ACT_MODE == 0u) {
        if constexpr (!CLAMP_AFTER_SILU) {
            clamp_gu_rows<2, LIM_BITS>(pc);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < pc; ++p) {
            sm_ops::silu_rows<2>(2u * p);
        }
        if constexpr (CLAMP_AFTER_SILU) {
            clamp_gu_rows<2, LIM_BITS>(pc);
        }
        mul_pairs_rows<2>(pc);
        binop_with_scalar_tile_init();
        for (uint32_t p = 0; p < pc; ++p) {
            mul_s_rows<2>(p, w_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t p = 0; p < pc; ++p) {
            pack_tile(p, cb_out);
        }
    } else {
        silu_tile_init();
        clamped_relu2_mul_s_rows<2, LIM_BITS, TWO_INV_LIM_BITS>(cols, w_bits);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cols; ++j) {
            pack_tile(j, cb_out);
        }
    }
    tile_regs_release();
    cb_push_back(cb_out, OUT_STEP);
    sm_ops::pop(cb_ds, NC_FIXED);
}

#include "strata_gu_tail.h"

template <uint32_t KT, bool FAST_UNPACK = false>
ALWI void accumulate_tails(uint32_t codec) {
    if constexpr (KT == 24u) {
        for (uint32_t pair = 0; pair < 2u; ++pair) {
            unpack_gu_tail_pair<FAST_UNPACK>(codec, pair);
            accumulate_gu_tail_pair<cb_xs, cb_wu, cb_d>(2u * pair);
        }
    }
}

#ifdef STRATA_GU_ROW_SPLIT
constexpr uint32_t RS_ROLE_SOLO = 0u;
constexpr uint32_t RS_ROLE_OWNER = 1u;
constexpr uint32_t RS_ROLE_HELPER = 2u;

// Add n_helpers FP32 partial rows from cb_part into DST[0..cols-1] using DST[6] as scratch.
static __attribute__((noinline)) void add_helper_partials(uint32_t cols, uint32_t n_helpers) {
    reconfig_data_format_srca(cb_part);
    for (uint32_t h = 0; h < n_helpers; ++h) {
        for (uint32_t j = 0; j < cols; ++j) {
            cb_wait_front(cb_part, 1);
            sm_ops::copy_init(cb_part);
            copy_tile(cb_part, 0, 6);
#ifdef STRATA_GU_ROW_SPLIT_DROP_PARTIAL
            if (h != 0u) {
                add_binary_tile_init();
                add_binary_tile(j, 6, j);
            }
#else
            add_binary_tile_init();
            add_binary_tile(j, 6, j);
#endif
            sm_ops::pop(cb_part, 1);
        }
    }
}

template <uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS, uint32_t ACT_MODE, bool CLAMP_AFTER_SILU>
static __attribute__((noinline)) void finish_dest_rs(uint32_t pc, uint32_t w_bits, uint32_t role, uint32_t n_helpers) {
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    const uint32_t cols = pc * 2u;
    if (role == RS_ROLE_HELPER) {
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cols; ++j) {
            pack_tile(j, cb_hpart);
        }
        tile_regs_release();
        cb_push_back(cb_hpart, cols);
        return;
    }
    if (role == RS_ROLE_OWNER && n_helpers > 0u) {
        add_helper_partials(cols, n_helpers);
    }
    if constexpr (ACT_MODE == 0u) {
        if constexpr (!CLAMP_AFTER_SILU && LIM_BITS != 0u) {
            if (role == RS_ROLE_OWNER && n_helpers > 0u) {
                silu_tile_init();
            }
            clamp_gu_rows<2, LIM_BITS>(pc);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < pc; ++p) {
            sm_ops::silu_rows<2>(2u * p);
        }
        if constexpr (CLAMP_AFTER_SILU) {
            clamp_gu_rows<2, LIM_BITS>(pc);
        }
        mul_pairs_rows<2>(pc);
        binop_with_scalar_tile_init();
        for (uint32_t p = 0; p < pc; ++p) {
            mul_s_rows<2>(p, w_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t p = 0; p < pc; ++p) {
            pack_tile(p, cb_out);
        }
    } else {
        silu_tile_init();
        clamped_relu2_mul_s_rows<2, LIM_BITS, TWO_INV_LIM_BITS>(cols, w_bits);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cols; ++j) {
            pack_tile(j, cb_out);
        }
    }
    tile_regs_release();
    cb_push_back(cb_out, OUT_STEP);
}

template <uint32_t LIM_BITS, uint32_t TWO_INV_LIM_BITS, uint32_t ACT_MODE, bool CLAMP_AFTER_SILU>
static __attribute__((noinline)) void finalize_ds_rs(uint32_t pc, uint32_t w_bits, uint32_t role, uint32_t n_helpers) {
    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    const uint32_t cols = pc * 2u;
    const bool is_helper = (role == RS_ROLE_HELPER);

    cb_push_back(cb_ds, NC_FIXED);
    reconfig_data_format(cb_ds, cb_one);
    sm_ops::mm_init_short(cb_one, cb_ds, 1, 1, 1);
    cb_wait_front(cb_ds, NC_FIXED);
    if (is_helper) {
        pack_reconfig_data_format(cb_hpart);
        cb_reserve_back(cb_hpart, cols);
    } else {
        pack_reconfig_data_format(cb_out);
        cb_reserve_back(cb_out, OUT_STEP);
    }
    tile_regs_acquire();
    for (uint32_t j = 0; j < cols; ++j) {
        matmul_block(cb_one, cb_ds, 0, j, j, 0, 1, 1, 1);
    }
    finish_dest_rs<LIM_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits, role, n_helpers);
    sm_ops::pop(cb_ds, NC_FIXED);
}

template <uint32_t KT>
static __attribute__((noinline)) void mm_wu16_rs(uint32_t x_k0, uint32_t c, bool acc) {
    reconfig_data_format(cb_wu, cb_xs);
    pack_reconfig_data_format(cb_d);
    sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
    matmul_wu16<KT>(x_k0, c, acc);
}

template <uint32_t KT>
static __attribute__((noinline)) void mm_wu32_rs(uint32_t x_k0, uint32_t c, bool acc) {
    reconfig_data_format(cb_wu, cb_xs);
    pack_reconfig_data_format(cb_d);
    sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
#if defined(STRATA_DST_FUSE_Q)
    matmul_wu_multi<KT>(x_k0, 2u, c, acc);
#else
    matmul_wu16<KT>(x_k0, c, acc);
    matmul_wu16<KT>(x_k0 + 16u, c, true);
#endif
}
#endif

}  // namespace smoe_c

#if defined(STRATA_GU_ROW_SPLIT)
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(3);
    constexpr uint32_t TWO_INV_LIM_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t GT = get_compile_time_arg_val(5);
    constexpr bool CLAMP_AFTER_SILU = get_compile_time_arg_val(6) != 0;
#if defined(STRATA_MCKP_FAST)
    constexpr uint32_t FAST_MODE = get_compile_time_arg_val(7);
#else
    constexpr uint32_t FAST_MODE = 0u;
#endif
    constexpr uint32_t UNPACK_BIT = 1u;
    constexpr uint32_t COALESCE_BIT = 2u;
    constexpr bool FAST_UNPACK = (FAST_MODE & UNPACK_BIT) != 0u;
    constexpr bool COALESCE_32 = (FAST_MODE & COALESCE_BIT) != 0u;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t N_FULL32 = KT / 32u;
    constexpr uint32_t Q_PER_PASS = 2u * GT;

    sm_ops::mm_init(cb_x, cb_w4, cb_out, 6u, 1u, KT);
    silu_tile_init();

    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_meta, 1);

    const uint32_t n_tasks = read_tile_value(cb_meta, 0, 0);
    const uint32_t x_mask = read_tile_value(cb_meta, 0, 1);
    uint32_t t_codec[RS_MAX_TASKS], t_pc[RS_MAX_TASKS], t_wbits[RS_MAX_TASKS];
    uint32_t t_q0[RS_MAX_TASKS], t_q1[RS_MAX_TASKS], t_role[RS_MAX_TASKS], t_nhelpers[RS_MAX_TASKS];
    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t base = 4u + t * 8u;
        t_codec[t] = read_tile_value(cb_meta, 0, base + 0u);
        t_pc[t] = read_tile_value(cb_meta, 0, base + 1u);
        t_wbits[t] = read_tile_value(cb_meta, 0, base + 2u);
        t_q0[t] = read_tile_value(cb_meta, 0, base + 3u);
        t_q1[t] = read_tile_value(cb_meta, 0, base + 4u);
        t_role[t] = read_tile_value(cb_meta, 0, base + 5u);
        t_nhelpers[t] = read_tile_value(cb_meta, 0, base + 6u);
    }
    sm_ops::pop(cb_meta, 1);

    if (x_mask & 1u) cb_wait_front(cb_x, KT);
    if (x_mask & 2u) cb_wait_front(cb_xs, KT);

    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    constexpr uint32_t CB_STEP = KW * NC_FIXED;

    for (uint32_t t = 0; t < n_tasks; ++t) {
        const uint32_t codec = t_codec[t];
        const uint32_t pc = t_pc[t];
        const uint32_t cols = pc * 2u;
        const uint32_t w_bits = t_wbits[t];
        const uint32_t q0 = t_q0[t];
        const uint32_t q1 = t_q1[t];
        const uint32_t role = t_role[t];
        const uint32_t n_helpers = t_nhelpers[t];
        const uint32_t p_begin = q0 / Q_PER_PASS;
        const uint32_t p_end = (q1 + Q_PER_PASS - 1u) / Q_PER_PASS;

        if (rs_is(codec, CODEC_BFP4_R)) {
            const bool is_helper = (role == smoe_c::RS_ROLE_HELPER);
            reconfig_data_format(cb_w4, cb_x);
            sm_ops::lofi_mm_init(cb_x, cb_w4, cols, KT);
            if (is_helper) {
                pack_reconfig_data_format(cb_hpart);
                cb_reserve_back(cb_hpart, cols);
            } else {
                pack_reconfig_data_format(cb_out);
                cb_reserve_back(cb_out, OUT_STEP);
            }
            tile_regs_acquire();
            for (uint32_t ch = 2u * q0; ch < 2u * q1; ++ch) {
                const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
                cb_wait_front(wcb, CB_STEP);
                for (uint32_t k = 0; k < KW; ++k) {
                    sm_ops::lofi_mm(cb_x, wcb, ch * KW + k, k * cols, cols, KT);
                }
                sm_ops::pop(wcb, CB_STEP);
            }
            smoe_c::finish_dest_rs<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(
                pc, w_bits, role, n_helpers);
        } else if (rs_is(codec, CODEC_S15) || rs_is(codec, CODEC_S15_5TRIT)) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = p_begin; pass < p_end; ++pass) {
                const uint32_t p_lo = pass * Q_PER_PASS;
                const uint32_t p_hi = (p_lo + Q_PER_PASS < N_FULL16) ? (p_lo + Q_PER_PASS) : N_FULL16;
                const uint32_t pq0 = (q0 > p_lo) ? q0 : p_lo;
                const uint32_t pq1 = (q1 < p_hi) ? q1 : p_hi;
                const uint32_t ch0 = 2u * pq0;
                const uint32_t ch1 = 2u * pq1;
                reconfig_data_format(cb_w2, cb_xs);
                sm_ops::srca_bfp2(cb_w2);
                pack_reconfig_data_format(cb_d);
                sm_ops::lofi_mm_init(cb_xs, cb_w2, cols, KT);

                cb_reserve_back(cb_d, NC_FIXED);
                tile_regs_acquire();
                for (uint32_t ch = ch0; ch < ch1; ++ch) {
                    const uint32_t wcb = (ch & 1u) ? cb_w2b : cb_w2;
                    cb_wait_front(wcb, CB_STEP);
                    for (uint32_t k = 0; k < KW; ++k) {
                        sm_ops::lofi_mm(cb_xs, wcb, ch * KW + k, k * cols, cols, KT);
                    }
                    sm_ops::pop(wcb, CB_STEP);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cols; ++j) {
                    pack_tile(j, cb_d);
                }
                tile_regs_release();
                cb_push_back(cb_d, NC_FIXED);

                smoe_c::accum_pass_ds(cols, pass > p_begin);
            }
            smoe_c::finalize_ds_rs<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(
                pc, w_bits, role, n_helpers);
        } else if (rs_is(codec, CODEC_S2K)) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = p_begin; pass < p_end; ++pass) {
                const uint32_t p_lo = pass * Q_PER_PASS;
                const uint32_t p_hi = (p_lo + Q_PER_PASS < N_FULL16) ? (p_lo + Q_PER_PASS) : N_FULL16;
                const uint32_t pq0 = (q0 > p_lo) ? q0 : p_lo;
                const uint32_t pq1 = (q1 < p_hi) ? q1 : p_hi;
                cb_reserve_back(cb_d, NC_FIXED);
                for (uint32_t c = 0; c < cols; ++c) {
                    if constexpr (FAST_UNPACK) {
                        if constexpr (COALESCE_32) {
                            uint32_t q = pq0;
                            for (; q + 1u < pq1; q += 2u) {
                                reconfig_data_format_srca(cb_code);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(cb_code);

                                cb_wait_front(cb_code, 3);
                                smoe_c::unpack_s2k_body_fast();
                                sm_ops::pop(cb_code, 3);

                                cb_wait_front(cb_code, 3);
                                smoe_c::unpack_s2k_body_fast();
                                sm_ops::pop(cb_code, 3);

                                smoe_c::mm_wu32_rs<KT>(q * 16u, c, q > pq0);
                            }
                            if (q < pq1) {
                                cb_wait_front(cb_code, 3);
                                smoe_c::unpack_s2k_to_wu_fast();
                                sm_ops::pop(cb_code, 3);

                                smoe_c::mm_wu16_rs<KT>(q * 16u, c, q > pq0);
                            }
                        } else {
                            for (uint32_t q = pq0; q < pq1; ++q) {
                                cb_wait_front(cb_code, 3);
                                smoe_c::unpack_s2k_to_wu_fast();
                                sm_ops::pop(cb_code, 3);

                                smoe_c::mm_wu16_rs<KT>(q * 16u, c, q > pq0);
                            }
                        }
                    } else {
                        for (uint32_t q = pq0; q < pq1; ++q) {
                            cb_wait_front(cb_code, 3);
                            smoe_c::unpack_s2k_to_wu();
                            sm_ops::pop(cb_code, 3);

                            smoe_c::mm_wu16_rs<KT>(q * 16u, c, q > pq0);
                        }
                    }
                }
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > p_begin);
            }
            smoe_c::finalize_ds_rs<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(
                pc, w_bits, role, n_helpers);
        } else if (rs_is(codec, CODEC_S3K)) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = p_begin; pass < p_end; ++pass) {
                const uint32_t p_lo = pass * Q_PER_PASS;
                const uint32_t p_hi = (p_lo + Q_PER_PASS < N_FULL16) ? (p_lo + Q_PER_PASS) : N_FULL16;
                const uint32_t pq0 = (q0 > p_lo) ? q0 : p_lo;
                const uint32_t pq1 = (q1 < p_hi) ? q1 : p_hi;

                cb_reserve_back(cb_d, NC_FIXED);
                for (uint32_t c = 0; c < cols; ++c) {
                    bool first_q = true;
                    uint32_t q = pq0;
                    if (q < pq1 && (q & 1u) != 0u) {
                        cb_wait_front(cb_code, 3);
                        if constexpr (FAST_UNPACK) {
                            smoe_c::unpack_s3k_to_wu_fast<16>(1);
                        } else {
                            smoe_c::unpack_s3k_to_wu<16>(1);
                        }
                        sm_ops::pop(cb_code, 3);
                        smoe_c::mm_wu16_rs<KT>(q * 16u, c, !first_q);
                        first_q = false;
                        ++q;
                    }
                    for (; q + 1u < pq1; q += 2u) {
                        cb_wait_front(cb_code, 3);
                        if constexpr (FAST_UNPACK) {
                            if constexpr (COALESCE_32) {
                                reconfig_data_format_srca(cb_code);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(cb_code);
                                smoe_c::unpack_s3k_body_fast<0>(1);
                                smoe_c::unpack_s3k_body_fast<16>(2);
                                sm_ops::pop(cb_code, 3);

                                smoe_c::mm_wu32_rs<KT>(q * 16u, c, !first_q);
                                first_q = false;
                            } else {
                                smoe_c::unpack_s3k_to_wu_fast<0>(1);
                                smoe_c::mm_wu16_rs<KT>(q * 16u, c, !first_q);
                                first_q = false;

                                smoe_c::unpack_s3k_to_wu_fast<16>(2);
                                sm_ops::pop(cb_code, 3);
                                smoe_c::mm_wu16_rs<KT>((q + 1u) * 16u, c, true);
                            }
                        } else {
                            smoe_c::unpack_s3k_to_wu<0>(1);
                            smoe_c::mm_wu16_rs<KT>(q * 16u, c, !first_q);
                            first_q = false;

                            smoe_c::unpack_s3k_to_wu<16>(2);
                            sm_ops::pop(cb_code, 3);
                            smoe_c::mm_wu16_rs<KT>((q + 1u) * 16u, c, true);
                        }
                    }
                    if (q < pq1) {
                        cb_wait_front(cb_code, 3);
                        const bool use_hi16 = (q >= 2u * N_FULL32) && ((c & 1u) != 0u);
                        if constexpr (FAST_UNPACK) {
                            if (use_hi16) smoe_c::unpack_s3k_to_wu_fast<16>(1);
                            else smoe_c::unpack_s3k_to_wu_fast<0>(1);
                        } else {
                            if (use_hi16) smoe_c::unpack_s3k_to_wu<16>(1);
                            else smoe_c::unpack_s3k_to_wu<0>(1);
                        }
                        sm_ops::pop(cb_code, 3);
                        smoe_c::mm_wu16_rs<KT>(q * 16u, c, !first_q);
                    }
                }
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > p_begin);
            }
            smoe_c::finalize_ds_rs<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(
                pc, w_bits, role, n_helpers);
        }
    }

    if (x_mask & 1u) sm_ops::pop(cb_x, KT);
    if (x_mask & 2u) sm_ops::pop(cb_xs, KT);
    sm_ops::pop(cb_one, 1);
}
#else
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t ACT_MODE = get_compile_time_arg_val(3);  // 0=SwiGLU, 1=ClampedReLU2Pair
    constexpr uint32_t TWO_INV_LIM_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t GT = get_compile_time_arg_val(5);
    constexpr bool CLAMP_AFTER_SILU = get_compile_time_arg_val(6) != 0;
#if defined(STRATA_MCKP_FAST)
    constexpr uint32_t FAST_MODE = get_compile_time_arg_val(7);
#else
    constexpr uint32_t FAST_MODE = 0u;
#endif
    constexpr uint32_t UNPACK_BIT = 1u;
    constexpr uint32_t COALESCE_BIT = 2u;
    constexpr bool FAST_UNPACK = (FAST_MODE & UNPACK_BIT) != 0u;
    constexpr bool COALESCE_32 = (FAST_MODE & COALESCE_BIT) != 0u;
    constexpr uint32_t NCH = KT / KW;
    constexpr uint32_t G_CNT = KT / GT;
    constexpr uint32_t NP = (G_CNT + 31u) / 32u;
    constexpr uint32_t N_FULL16 = KT / 16u;
    constexpr uint32_t CH_PER_PASS = (32u * GT) / KW;
    constexpr uint32_t Q_PER_PASS = 2u * GT;

    sm_ops::mm_init(cb_x, cb_w4, cb_out, 6, 1, KT);
    silu_tile_init();

    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_meta, 1);

    uint32_t n_units = read_tile_value(cb_meta, 0, 0);
    uint32_t x_mask = read_tile_value(cb_meta, 0, 1);
    uint32_t u_codec[16], u_pc[16], u_wbits[16];
    for (uint32_t u = 0; u < n_units; ++u) {
        u_codec[u] = read_tile_value(cb_meta, 0, 4u + u * 4u + 0u);
        u_pc[u] = read_tile_value(cb_meta, 0, 4u + u * 4u + 1u);
        u_wbits[u] = read_tile_value(cb_meta, 0, 4u + u * 4u + 2u);
    }
    sm_ops::pop(cb_meta, 1);

#if !defined(STRATA_GLIM_NATIVE)
    if (x_mask & 1u) cb_wait_front(cb_x, KT);
#endif
#if !defined(STRATA_GLIM_GU_STREAM)
    if (x_mask & 2u) cb_wait_front(cb_xs, KT);
#endif

    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = (ACT_MODE == 0u) ? 3u : 6u;
    constexpr uint32_t CB_STEP = KW * NC_FIXED;

    for (uint32_t u = 0; u < n_units; ++u) {
#ifdef STRATA_NEMO_GU_48
        constexpr uint32_t codec = CODEC_S2K;
#else
        const uint32_t codec = u_codec[u];
#endif
        const uint32_t pc = u_pc[u];
        const uint32_t cols = pc * 2u;
        const uint32_t w_bits = u_wbits[u];

        if (codec == CODEC_BFP4_R) {
            reconfig_data_format(cb_w4, cb_x);
            pack_reconfig_data_format(cb_out);
            sm_ops::lofi_mm_init(cb_x, cb_w4, cols, KT);
            cb_reserve_back(cb_out, OUT_STEP);
            tile_regs_acquire();
            for (uint32_t ch = 0; ch < NCH; ++ch) {
                const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
                cb_wait_front(wcb, CB_STEP);
                for (uint32_t k = 0; k < KW; ++k) {
                    sm_ops::lofi_mm(cb_x, wcb, ch * KW + k, k * cols, cols, KT);
                }
                sm_ops::pop(wcb, CB_STEP);
            }
            if constexpr (ACT_MODE == 0u) {
                if constexpr (!CLAMP_AFTER_SILU) {
                    smoe_c::clamp_gu_rows<2, SWIGLU_LIMIT_BITS>(pc);
                }
                silu_tile_init();
                for (uint32_t p = 0; p < pc; ++p) {
                    sm_ops::silu_rows<2>(2u * p);
                }
                if constexpr (CLAMP_AFTER_SILU) {
                    smoe_c::clamp_gu_rows<2, SWIGLU_LIMIT_BITS>(pc);
                }
                smoe_c::mul_pairs_rows<2>(pc);
                binop_with_scalar_tile_init();
                for (uint32_t p = 0; p < pc; ++p) {
                    smoe_c::mul_s_rows<2>(p, w_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t p = 0; p < pc; ++p) {
                    pack_tile(p, cb_out);
                }
            } else {
                silu_tile_init();
                smoe_c::clamped_relu2_mul_s_rows<2, SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS>(cols, w_bits);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cols; ++j) {
                    pack_tile(j, cb_out);
                }
            }
            tile_regs_release();
            cb_push_back(cb_out, OUT_STEP);
        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t ch0 = pass * CH_PER_PASS;
                const uint32_t ch1 = (ch0 + CH_PER_PASS < NCH) ? (ch0 + CH_PER_PASS) : NCH;
                reconfig_data_format(cb_w2, cb_xs);
                sm_ops::srca_bfp2(cb_w2);
                pack_reconfig_data_format(cb_d);
                sm_ops::lofi_mm_init(cb_xs, cb_w2, cols, KT);

                cb_reserve_back(cb_d, NC_FIXED);
                tile_regs_acquire();
                for (uint32_t ch = ch0; ch < ch1; ++ch) {
                    const uint32_t wcb = (ch & 1u) ? cb_w2b : cb_w2;
                    cb_wait_front(wcb, CB_STEP);
                    for (uint32_t k = 0; k < KW; ++k) {
                        sm_ops::lofi_mm(cb_xs, wcb, ch * KW + k, k * cols, cols, KT);
                    }
                    sm_ops::pop(wcb, CB_STEP);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < cols; ++j) {
                    pack_tile(j, cb_d);
                }
                tile_regs_release();
                cb_push_back(cb_d, NC_FIXED);

                smoe_c::accum_pass_ds(cols, pass > 0u);
            }
            smoe_c::finalize_ds_act<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits);
#if defined(STRATA_GLIM_NATIVE)
        } else if (codec == CODEC_S2K || codec == CODEC_S3K) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
#if defined(STRATA_GLIM_GU_STREAM)
                cb_wait_front(cb_xs, 64);
                const uint32_t first = q0;
#else
                constexpr uint32_t first = 0;
#endif
                cb_reserve_back(cb_d, NC_FIXED);
                reconfig_data_format(cb_wu, cb_xs);
                pack_reconfig_data_format(cb_d);
                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                const uint32_t q_end = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
#if defined(STRATA_GLIM_GU_STREAM) && defined(STRATA_GLIM_GU_PAIR_NOC)
                for (uint32_t c = 0; c < cols; c += 2u) {
                    tile_regs_acquire();
                    if (pass < 3u) {
                        for (uint32_t q = 0; q < 4u; ++q) {
                            cb_wait_front(cb_wu2, 16);
                            cb_wait_front(cb_wu, 16);
                            for (uint32_t k = 0; k < 16u; ++k) {
                                sm_ops::lofi_mm_dst(cb_xs, cb_wu2, q * 16u + k, k, 0, 1, KT);
                                sm_ops::lofi_mm_dst(cb_xs, cb_wu, q * 16u + k, k, 1, 1, KT);
                            }
                            sm_ops::pop(cb_wu2, 16);
                            sm_ops::pop(cb_wu, 16);
                        }
                    } else {
                        cb_wait_front(cb_wu2, 32);
                        cb_wait_front(cb_wu, 32);
                        for (uint32_t k = 0; k < 16u; ++k) {
                            sm_ops::lofi_mm_dst(cb_xs, cb_wu2, k, k, 0, 1, KT);
                            sm_ops::lofi_mm_dst(cb_xs, cb_wu, k, k, 1, 1, KT);
                        }
                        sm_ops::pop(cb_wu2, 32);
                        sm_ops::pop(cb_wu, 32);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(0);
                    pack_tile<true>(0, cb_d, c);
                    pack_tile<true>(1, cb_d, c + 1u);
                    tile_regs_release();
                }
#else
                for (uint32_t c = 0; c < cols; ++c) {
#if defined(STRATA_GLIM_GU_STREAM) && defined(STRATA_GLIM_GU_DUAL_NOC)
                    if (pass < 3u) {
                        tile_regs_acquire();
                        for (uint32_t q = 0; q < 2u; ++q) {
                            cb_wait_front(cb_wu2, 16);
                            for (uint32_t k = 0; k < 16u; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu2, q * 16u + k, k, 1, KT);
                            }
                            sm_ops::pop(cb_wu2, 16);
                        }
                        for (uint32_t q = 0; q < 2u; ++q) {
                            cb_wait_front(cb_wu, 16);
                            for (uint32_t k = 0; k < 16u; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu, (2u + q) * 16u + k, k, 1, KT);
                            }
                            sm_ops::pop(cb_wu, 16);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_l1_acc(0);
                        pack_tile<true>(0, cb_d, c);
                        tile_regs_release();
                    } else {
#if defined(STRATA_DST_FUSE_Q)
                        smoe_c::matmul_wu_multi<KT>((q0 - first) * 16u, q_end - q0, c, false);
#else
                        for (uint32_t q = q0; q < q_end; ++q) {
                            smoe_c::matmul_wu16<KT>((q - first) * 16u, c, q > q0);
                        }
#endif
                    }
#elif defined(STRATA_DST_FUSE_Q)
                    smoe_c::matmul_wu_multi<KT>((q0 - first) * 16u, q_end - q0, c, false);
#else
                    for (uint32_t q = q0; q < q_end; ++q) {
                        smoe_c::matmul_wu16<KT>((q - first) * 16u, c, q > q0);
                    }
#endif
                }
#endif
#if defined(STRATA_GLIM_GU_STREAM)
                sm_ops::pop(cb_xs, 64);
#endif
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > 0u);
            }
            smoe_c::finalize_ds_act<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits);
#endif
        } else if (codec == CODEC_S2K) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
                cb_reserve_back(cb_d, NC_FIXED);
                for (uint32_t c = 0; c < cols; ++c) {
#ifdef STRATA_CODE_DUAL_NOC
                    const uint32_t code_cb = (c & 1u) ? cb_code2 : cb_code;
#else
                    constexpr uint32_t code_cb = cb_code;
#endif
#ifdef STRATA_NEMO_GU_48
                    static_assert(KT == 48 && GT == 2 && NP == 1 && FAST_UNPACK);
                    reconfig_data_format_srca(code_cb);
                    pack_reconfig_data_format(cb_wu);
                    sm_ops::copy_init(code_cb);
                    cb_wait_front(code_cb, 3);
                    for (uint32_t q = q0; q < q1; ++q) smoe_c::unpack_s2k_body_fast(q, code_cb);
                    sm_ops::pop(code_cb, 3);

                    reconfig_data_format(cb_wu, cb_xs);
                    pack_reconfig_data_format(cb_d);
                    sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                    // Keep three independent 16-tile Dst reductions. The
                    // second and third add into L1 in the original order.
#if defined(STRATA_DST_FUSE_Q)
                    smoe_c::matmul_wu_multi<KT>(q0 * 16u, q1 - q0, c, false);
#else
                    for (uint32_t q = q0; q < q1; ++q)
                        smoe_c::matmul_wu16<KT>(q * 16u, c, q > q0);
#endif
#else
                    if constexpr (FAST_UNPACK) {
                        if constexpr (COALESCE_32) {
                            uint32_t q = q0;
#if defined(STRATA_COALESCE_64) && defined(STRATA_DST_FUSE_Q)
                            for (; q + 3u < q1; q += 4u) {
                                reconfig_data_format_srca(code_cb);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(code_cb);
                                for (uint32_t jj = 0; jj < 4u; ++jj) {
                                    cb_wait_front(code_cb, 3);
                                    smoe_c::unpack_s2k_body_fast(code_cb);
                                    sm_ops::pop(code_cb, 3);
                                }
                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu_multi<KT>(q * 16u, 4u, c, q > q0);
                            }
#endif
                            for (; q + 1u < q1; q += 2u) {
                                reconfig_data_format_srca(code_cb);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(code_cb);

                                cb_wait_front(code_cb, 3);
                                smoe_c::unpack_s2k_body_fast(code_cb);
                                sm_ops::pop(code_cb, 3);

                                cb_wait_front(code_cb, 3);
                                smoe_c::unpack_s2k_body_fast(code_cb);
                                sm_ops::pop(code_cb, 3);

                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
#if defined(STRATA_DST_FUSE_Q)
                                smoe_c::matmul_wu_multi<KT>(q * 16u, 2u, c, q > q0);
#else
                                smoe_c::matmul_wu16<KT>(q * 16u, c, q > q0);
                                smoe_c::matmul_wu16<KT>((q + 1u) * 16u, c, true);
#endif
                            }
                            if constexpr ((N_FULL16 & 1u) != 0u) {
                                if (q < q1) {
                                    cb_wait_front(code_cb, 3);
                                    smoe_c::unpack_s2k_to_wu_fast(code_cb);
                                    sm_ops::pop(code_cb, 3);

                                    reconfig_data_format(cb_wu, cb_xs);
                                    pack_reconfig_data_format(cb_d);
                                    sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                    smoe_c::matmul_wu16<KT>(q * 16u, c, q > q0);
                                }
                            }
                        } else {
                            for (uint32_t q = q0; q < q1; ++q) {
                                cb_wait_front(code_cb, 3);
                                smoe_c::unpack_s2k_to_wu_fast(code_cb);
                                sm_ops::pop(code_cb, 3);

                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu16<KT>(q * 16u, c, q > q0);
                            }
                        }
                    } else {
                        for (uint32_t q = q0; q < q1; ++q) {
                            cb_wait_front(code_cb, 3);
                            smoe_c::unpack_s2k_to_wu(code_cb);
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                            cb_wait_front(cb_wu, 16);
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < 16; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu, q * 16u + k, k, 1, KT);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_reconfig_l1_acc(q > q0 ? 1 : 0);
                            pack_tile<true>(0, cb_d, c);
                            pack_reconfig_l1_acc(0);
                            tile_regs_release();
                            sm_ops::pop(cb_wu, 16);
                        }
                    }
#endif
                }
                smoe_c::accumulate_tails<KT, FAST_UNPACK>(codec);
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > 0u);
            }
            smoe_c::finalize_ds_act<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits);
        } else if (codec == CODEC_S3K) {
            cb_reserve_back(cb_ds, NC_FIXED);
            for (uint32_t pass = 0; pass < NP; ++pass) {
                const uint32_t q0 = pass * Q_PER_PASS;
                const uint32_t q1 = (q0 + Q_PER_PASS < N_FULL16) ? (q0 + Q_PER_PASS) : N_FULL16;
                const uint32_t h0 = q0 / 2u;
                const uint32_t h1 = q1 / 2u;
                [[maybe_unused]] const bool pass_has_half = (q1 & 1u) != 0u;

                cb_reserve_back(cb_d, NC_FIXED);
                for (uint32_t c = 0; c < cols; ++c) {
#ifdef STRATA_CODE_DUAL_NOC
                    const uint32_t code_cb = (c & 1u) ? cb_code2 : cb_code;
#else
                    constexpr uint32_t code_cb = cb_code;
#endif
                    bool first_q = true;
                    if constexpr (FAST_UNPACK) {
                        uint32_t h = h0;
#if defined(STRATA_COALESCE_64) && defined(STRATA_DST_FUSE_Q)
                        if constexpr (COALESCE_32) {
                            for (; h + 1u < h1; h += 2u) {
                                reconfig_data_format_srca(code_cb);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(code_cb);
                                cb_wait_front(code_cb, 3);
                                smoe_c::unpack_s3k_body_fast<0>(1, code_cb);
                                smoe_c::unpack_s3k_body_fast<16>(2, code_cb);
                                sm_ops::pop(code_cb, 3);
                                cb_wait_front(code_cb, 3);
                                smoe_c::unpack_s3k_body_fast<0>(1, code_cb);
                                smoe_c::unpack_s3k_body_fast<16>(2, code_cb);
                                sm_ops::pop(code_cb, 3);

                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu_multi<KT>((2u * h) * 16u, 4u, c, !first_q);
                                first_q = false;
                            }
                        }
#endif
                        for (; h < h1; ++h) {
                            cb_wait_front(code_cb, 3);
                            if constexpr (COALESCE_32) {
                                reconfig_data_format_srca(code_cb);
                                pack_reconfig_data_format(cb_wu);
                                sm_ops::copy_init(code_cb);
                                smoe_c::unpack_s3k_body_fast<0>(1, code_cb);
                                smoe_c::unpack_s3k_body_fast<16>(2, code_cb);
                                sm_ops::pop(code_cb, 3);

                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
#if defined(STRATA_DST_FUSE_Q)
                                smoe_c::matmul_wu_multi<KT>((2u * h) * 16u, 2u, c, !first_q);
                                first_q = false;
#else
                                smoe_c::matmul_wu16<KT>((2u * h) * 16u, c, !first_q);
                                first_q = false;
                                smoe_c::matmul_wu16<KT>((2u * h + 1u) * 16u, c, true);
#endif
                            } else {
                                smoe_c::unpack_s3k_to_wu_fast<0>(1, code_cb);
                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu16<KT>((2u * h) * 16u, c, !first_q);
                                first_q = false;

                                smoe_c::unpack_s3k_to_wu_fast<16>(2, code_cb);
                                sm_ops::pop(code_cb, 3);
                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu16<KT>((2u * h + 1u) * 16u, c, true);
                            }
                        }
                        if constexpr ((N_FULL16 & 1u) != 0u) {
                            if (pass_has_half) {
                                const uint32_t q_odd = q1 - 1u;
                                cb_wait_front(code_cb, 3);
                                if ((c & 1u) == 0u) {
                                    smoe_c::unpack_s3k_to_wu_fast<0>(1, code_cb);
                                } else {
                                    smoe_c::unpack_s3k_to_wu_fast<16>(1, code_cb);
                                }
                                sm_ops::pop(code_cb, 3);

                                reconfig_data_format(cb_wu, cb_xs);
                                pack_reconfig_data_format(cb_d);
                                sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                                smoe_c::matmul_wu16<KT>(q_odd * 16u, c, !first_q);
                            }
                        }
                    } else {
                        for (uint32_t h = h0; h < h1; ++h) {
                            cb_wait_front(code_cb, 3);
                            smoe_c::unpack_s3k_to_wu<0>(1, code_cb);
                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                            cb_wait_front(cb_wu, 16);
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < 16; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu, (2u * h) * 16u + k, k, 1, KT);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_reconfig_l1_acc(first_q ? 0 : 1);
                            pack_tile<true>(0, cb_d, c);
                            pack_reconfig_l1_acc(0);
                            tile_regs_release();
                            sm_ops::pop(cb_wu, 16);
                            first_q = false;

                            smoe_c::unpack_s3k_to_wu<16>(2, code_cb);
                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                            cb_wait_front(cb_wu, 16);
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < 16; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu, (2u * h + 1u) * 16u + k, k, 1, KT);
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
                        if (pass_has_half) {
                            const uint32_t q_odd = q1 - 1u;
                            cb_wait_front(code_cb, 3);
                            if ((c & 1u) == 0u) {
                                smoe_c::unpack_s3k_to_wu<0>(1, code_cb);
                            } else {
                                smoe_c::unpack_s3k_to_wu<16>(1, code_cb);
                            }
                            sm_ops::pop(code_cb, 3);

                            reconfig_data_format(cb_wu, cb_xs);
                            pack_reconfig_data_format(cb_d);
                            sm_ops::lofi_mm_init(cb_xs, cb_wu, 1, KT);
                            cb_wait_front(cb_wu, 16);
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < 16; ++k) {
                                sm_ops::lofi_mm(cb_xs, cb_wu, q_odd * 16u + k, k, 1, KT);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_reconfig_l1_acc(first_q ? 0 : 1);
                            pack_tile<true>(0, cb_d, c);
                            pack_reconfig_l1_acc(0);
                            tile_regs_release();
                            sm_ops::pop(cb_wu, 16);
                        }
                    }
                }
                smoe_c::accumulate_tails<KT, FAST_UNPACK>(codec);
                cb_push_back(cb_d, NC_FIXED);
                smoe_c::accum_pass_ds(cols, pass > 0u);
            }
            smoe_c::finalize_ds_act<SWIGLU_LIMIT_BITS, TWO_INV_LIM_BITS, ACT_MODE, CLAMP_AFTER_SILU>(pc, w_bits);
        }
    }

#if !defined(STRATA_GLIM_NATIVE)
    if (x_mask & 1u) sm_ops::pop(cb_x, KT);
#endif
#if !defined(STRATA_GLIM_GU_STREAM)
    if (x_mask & 2u) sm_ops::pop(cb_xs, KT);
#endif
    sm_ops::pop(cb_one, 1);
}
#endif

#endif
