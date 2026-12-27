// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// bh_moe_scatter_mm.cpp: Matrix-engine (FPU HiFi4 + FP32 L1-acc + SFPU RNE) weighted scatter-add
// for batched Strata MoE prefill on Blackhole.
//
// Computes Y[rt, ct] = sum_{b=0}^{n_buckets-1} S[rt, b] x Y_bkt[b, ct] where S[rt, b] is built
// on the fly in L1 from desc and bw (never written to DRAM), incrementally cleared between reuses,
// and skipped whenever S[rt, b] has no entry.
//
// Roles selected by preprocessor define:
//   - STRATA_SCATTER_MM_READER  (BRISC): reads hdr/desc/bw, overlaps K_GRP-tile y_bkt reads with
//                                        NaN/Inf-safe row sanitization, builds sparse S tiles + masks.
//   - STRATA_SCATTER_MM_COMPUTE (TRISC): HiFi4 BF16xBF16 -> FP32 Dest (4 tiles/block, double-buffered)
//                                        -> FP32 L1-acc (cb_acc) -> UnpackToDestFp32 + SFPU RNE (+0).
//   - STRATA_SCATTER_MM_WRITER  (NCRISC): writes BF16 TILE_LAYOUT pages to Y_out.

#include <cstdint>

namespace scatter_mm {

constexpr uint32_t BF_TILE = 2048u;
constexpr uint32_t FP32_TILE = 4096u;
constexpr uint32_t SCR_PAGE = 4096u;

constexpr uint32_t S_SLOTS = 32u;   // Ring of BF16 S[rt, b] tiles in cb_s (64 KiB)
constexpr uint32_t K_GRP = 32u;     // Active buckets per pipelined y_bkt group (cb_y = 2*K_GRP = 128 KiB)

constexpr uint32_t cb_s = 0u;       // 32 BF16 tiles (BRISC -> TRISC)
constexpr uint32_t cb_y = 1u;       // 64 BF16 tiles (2 * K_GRP double-buffered, BRISC -> TRISC)
constexpr uint32_t cb_acc = 2u;     // MAX_SEG_RT FP32 tiles (TRISC L1-acc + UnpackToDestFp32)
constexpr uint32_t cb_meta = 10u;   // 4 BF16-sized pages (BRISC -> TRISC group masks)
constexpr uint32_t cb_scr = 11u;    // BRISC scratch (hdr, desc, bw, masks, dirty lists, staging)
constexpr uint32_t cb_out = 16u;    // 8 BF16 tiles (TRISC -> NCRISC)

constexpr uint32_t align64(uint32_t n) {
    return (n + 63u) & ~63u;
}

inline uint32_t face_row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
}

// Element index (0..1023) of (row, col) in a 32x32 4-face TT-Metal BF16 tile.
inline uint32_t bf16_tile_elem_idx(uint32_t row, uint32_t col) {
    return ((row & 16u) << 5) | ((col & 16u) << 4) | ((row & 15u) << 4) | (col & 15u);
}

}  // namespace scatter_mm

// ============================================================================
// 1. Reader (BRISC)
// ============================================================================
#if defined(STRATA_SCATTER_MM_READER)

#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace scatter_mm_r {

inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0u; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

// Read only active rows r < m (with tok < T) of y_bkt[b, ct] from DRAM/L1 and fill
// unused rows r >= m (and any r < m with tok >= T) from MEM_ZEROS_BASE so NaN/Inf in
// uninitialised/unused bucket rows never enter L1 or the matrix engine.
template <typename Acc>
inline void read_sanitized_y_tile(
    const Acc& yb_acc,
    uint64_t z,
    uint32_t page_id,
    const volatile tt_l1_ptr uint16_t* dp,
    uint8_t has_invalid,
    uint32_t T,
    uint32_t dst
) {
    uint32_t m = dp[1];
    if (m > 32u) m = 32u;
    const uint64_t src = yb_acc.get_noc_addr(page_id);
    if (!has_invalid) {
        if (m == 32u) {
            noc_async_read(src, dst, scatter_mm::BF_TILE);
        } else if (m <= 16u) {
            const uint32_t act_b = m * 32u;
            const uint32_t pad_b = (16u - m) * 32u;
            if (act_b > 0u) {
                noc_async_read(src, dst, act_b);
                noc_async_read(src + 512u, dst + 512u, act_b);
            }
            if (pad_b > 0u) {
                zero_l1(z, dst + act_b, pad_b);
                zero_l1(z, dst + 512u + act_b, pad_b);
            }
            zero_l1(z, dst + 1024u, 1024u);
        } else {
            const uint32_t act_b = (m - 16u) * 32u;
            const uint32_t pad_b = (32u - m) * 32u;
            noc_async_read(src, dst, 1024u);
            noc_async_read(src + 1024u, dst + 1024u, act_b);
            noc_async_read(src + 1536u, dst + 1536u, act_b);
            zero_l1(z, dst + 1024u + act_b, pad_b);
            zero_l1(z, dst + 1536u + act_b, pad_b);
        }
    } else {
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t fo = scatter_mm::face_row_off(r);
            if (r < m && dp[32u + r] < T) {
                noc_async_read(src + fo, dst + fo, 32u);
                noc_async_read(src + fo + 512u, dst + fo + 512u, 32u);
            } else {
                noc_async_read(z, dst + fo, 32u);
                noc_async_read(z, dst + fo + 512u, 32u);
            }
        }
    }
}

}  // namespace scatter_mm_r

void kernel_main() {
    using namespace scatter_mm;

    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_BUCKETS = get_compile_time_arg_val(1);
    constexpr uint32_t SCR_PAGES = get_compile_time_arg_val(2);
    constexpr auto yb_args = TensorAccessorArgs<3>();
    constexpr auto hdr_args = TensorAccessorArgs<yb_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();
    constexpr auto bw_args = TensorAccessorArgs<desc_args.next_compile_time_args_offset()>();

    uint32_t a = 0u;
    const uint32_t yb_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bw_addr = get_arg_val<uint32_t>(a++);
    const uint32_t T = get_arg_val<uint32_t>(a++);
    const uint32_t rt_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t tile_start = get_arg_val<uint32_t>(a++);
    const uint32_t tile_count = get_arg_val<uint32_t>(a++);

    if (tile_count == 0u) return;

    const auto yb_acc = TensorAccessor(yb_args, yb_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);
    const auto bw_acc = TensorAccessor(bw_args, bw_addr, 64u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch CB layout (matches scatter_mm_layout.scratch_layout_bytes):
    constexpr uint32_t HDR_OFF = 0u;
    constexpr uint32_t DESC_OFF = 128u;
    constexpr uint32_t BW_OFF = DESC_OFF + align64(MAX_BUCKETS * 128u);
    constexpr uint32_t MASK_OFF = BW_OFF + align64(MAX_BUCKETS * 64u);
    constexpr uint32_t ACT_OFF = MASK_OFF + align64(MAX_BUCKETS * 8u);
    constexpr uint32_t INV_OFF = ACT_OFF + align64(MAX_BUCKETS * 2u);
    constexpr uint32_t DCNT_OFF = INV_OFF + align64(MAX_BUCKETS);
    constexpr uint32_t DIDX_OFF = DCNT_OFF + align64(S_SLOTS * 4u);
    constexpr uint32_t STG_IDX_OFF = DIDX_OFF + align64(S_SLOTS * 64u);
    constexpr uint32_t STG_VAL_OFF = STG_IDX_OFF + 256u;

    cb_reserve_back(cb_scr, SCR_PAGES);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = base + HDR_OFF;
    const uint32_t desc_l1 = base + DESC_OFF;
    const uint32_t bw_l1 = base + BW_OFF;

    tt_l1_ptr uint64_t* const bkt_mask = reinterpret_cast<tt_l1_ptr uint64_t*>(base + MASK_OFF);
    tt_l1_ptr uint16_t* const act_bkts = reinterpret_cast<tt_l1_ptr uint16_t*>(base + ACT_OFF);
    tt_l1_ptr uint8_t* const has_inv = reinterpret_cast<tt_l1_ptr uint8_t*>(base + INV_OFF);
    tt_l1_ptr uint32_t* const dirty_cnt = reinterpret_cast<tt_l1_ptr uint32_t*>(base + DCNT_OFF);
    tt_l1_ptr uint16_t* const dirty_idx = reinterpret_cast<tt_l1_ptr uint16_t*>(base + DIDX_OFF);
    tt_l1_ptr uint16_t* const stg_idx = reinterpret_cast<tt_l1_ptr uint16_t*>(base + STG_IDX_OFF);
    tt_l1_ptr uint16_t* const stg_val = reinterpret_cast<tt_l1_ptr uint16_t*>(base + STG_VAL_OFF);

    // Zero the S ring buffer once up front while reading hdr[0].
    const uint32_t s_base = get_write_ptr(cb_s);
    scatter_mm_r::zero_l1(z, s_base, S_SLOTS * BF_TILE);
    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    for (uint32_t s = 0u; s < S_SLOTS; ++s) {
        dirty_cnt[s] = 0u;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    if (n_buckets > MAX_BUCKETS) n_buckets = MAX_BUCKETS;

    // Read only the n_buckets active descriptors and weights (never touch beyond n_buckets).
    for (uint32_t b = 0u; b < n_buckets; ++b) {
        noc_async_read(desc_acc.get_noc_addr(b), desc_l1 + b * 128u, 128u);
        noc_async_read(bw_acc.get_noc_addr(b), bw_l1 + b * 64u, 64u);
    }
    if (n_buckets > 0u) {
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    const volatile tt_l1_ptr uint16_t* const desc_all =
        reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(desc_l1);
    const volatile tt_l1_ptr uint16_t* const bw_all =
        reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(bw_l1);

    // Precompute 64-bit active-rt bitmask per bucket (covers T <= 2048 -> rt_cnt <= 64).
    for (uint32_t b = 0u; b < n_buckets; ++b) {
        const volatile tt_l1_ptr uint16_t* dp = desc_all + b * 64u;
        uint32_t m = dp[1];
        if (m > 32u) m = 32u;
        uint64_t mask = 0ULL;
        uint8_t inv = 0u;
        for (uint32_t r = 0u; r < m; ++r) {
            const uint32_t tok = dp[32u + r];
            if (tok < T) {
                mask |= (1ULL << (tok >> 5));
            } else {
                inv = 1u;
            }
        }
        bkt_mask[b] = mask;
        has_inv[b] = inv;
    }

    uint32_t pos = tile_start;
    const uint32_t end = tile_start + tile_count;
    while (pos < end) {
        const uint32_t ct = pos / rt_cnt;
        const uint32_t rt0 = pos % rt_cnt;
        const uint32_t rem_col = rt_cnt - rt0;
        const uint32_t rem_tot = end - pos;
        const uint32_t rt_len = (rem_col < rem_tot) ? rem_col : rem_tot;

        const uint64_t seg_mask =
            (rt_len >= 64u) ? ~0ULL : (((1ULL << rt_len) - 1ULL) << rt0);

        uint32_t n_act = 0u;
        for (uint32_t b = 0u; b < n_buckets; ++b) {
            if ((bkt_mask[b] & seg_mask) != 0ULL) {
                act_bkts[n_act++] = static_cast<uint16_t>(b);
            }
        }
        const uint32_t n_groups = (n_act + K_GRP - 1u) / K_GRP;

        // Notify compute of n_groups for this segment.
        cb_reserve_back(cb_meta, 1);
        volatile tt_l1_ptr uint32_t* seg_mp =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        seg_mp[0] = n_groups;
        strata::store_done(seg_mp);
        cb_push_back(cb_meta, 1);

        if (n_groups > 0u) {
            const uint32_t n_blks = (rt_len + 3u) >> 2;

            auto issue_group_y = [&](uint32_t g, uint32_t dst_base, uint32_t trid) {
                noc_async_read_set_trid(trid);
                const uint32_t i0 = g * K_GRP;
                const uint32_t i1 = (i0 + K_GRP < n_act) ? (i0 + K_GRP) : n_act;
                for (uint32_t i = i0; i < i1; ++i) {
                    const uint32_t b = act_bkts[i];
                    const uint32_t dst = dst_base + (i - i0) * BF_TILE;
                    scatter_mm_r::read_sanitized_y_tile(
                        yb_acc, z, b * HT + ct, desc_all + b * 64u, has_inv[b], T, dst);
                }
            };

            // Prologue: start group 0 y_bkt reads (up to K_GRP outstanding tiles).
            cb_reserve_back(cb_y, K_GRP);
            issue_group_y(0u, get_write_ptr(cb_y), 1u);

            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t cur_trid = (g & 1u) + 1u;
                noc_async_read_barrier_with_trid(cur_trid);
                cb_push_back(cb_y, K_GRP);

                // Overlap group g+1 DRAM reads with group g S-building and FPU matmul.
                if (g + 1u < n_groups) {
                    cb_reserve_back(cb_y, K_GRP);
                    issue_group_y(g + 1u, get_write_ptr(cb_y), ((g + 1u) & 1u) + 1u);
                }

                const uint32_t i0 = g * K_GRP;
                const uint32_t g_cnt = (i0 + K_GRP <= n_act) ? K_GRP : (n_act - i0);

                // Pack sparse non-empty (blk, bi, sr) masks for this group into one cb_meta page.
                cb_reserve_back(cb_meta, 1);
                volatile tt_l1_ptr uint32_t* mp =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
                uint32_t n_act_blks = 0u;
                for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                    const uint32_t rt_base = rt0 + blk * 4u;
                    const uint32_t valid_sub =
                        (blk * 4u + 4u <= rt_len) ? 0xFu : ((1u << (rt_len - blk * 4u)) - 1u);
                    uint32_t masks[4] = {0u, 0u, 0u, 0u};
                    uint32_t blk_rt_mask = 0u;
                    for (uint32_t bi = 0u; bi < g_cnt; ++bi) {
                        const uint32_t b = act_bkts[i0 + bi];
                        const uint32_t sm =
                            static_cast<uint32_t>((bkt_mask[b] >> rt_base) & 0xFULL) & valid_sub;
                        if (sm != 0u) {
                            masks[bi >> 3] |= (sm << ((bi & 7u) * 4u));
                            blk_rt_mask |= sm;
                        }
                    }
                    if (blk_rt_mask != 0u) {
                        const uint32_t wbase = 1u + n_act_blks * 5u;
                        mp[wbase] = blk | (blk_rt_mask << 8);
                        mp[wbase + 1u] = masks[0];
                        mp[wbase + 2u] = masks[1];
                        mp[wbase + 3u] = masks[2];
                        mp[wbase + 4u] = masks[3];
                        ++n_act_blks;
                    }
                }
                mp[0] = n_act_blks;
                strata::store_done(mp);
                cb_push_back(cb_meta, 1);

                // Build only non-empty S[rt, b] tiles in L1 (clearing only previously set entries).
                for (uint32_t blk = 0u; blk < n_blks; ++blk) {
                    const uint32_t rt_base = rt0 + blk * 4u;
                    const uint32_t rt_end_blk =
                        (blk * 4u + 4u <= rt_len) ? (rt_base + 4u) : (rt0 + rt_len);
                    const uint32_t valid_sub = (1u << (rt_end_blk - rt_base)) - 1u;
                    for (uint32_t bi = 0u; bi < g_cnt; ++bi) {
                        const uint32_t b = act_bkts[i0 + bi];
                        const uint32_t sm =
                            static_cast<uint32_t>((bkt_mask[b] >> rt_base) & 0xFULL) & valid_sub;
                        if (sm == 0u) continue;

                        uint32_t cnt[4] = {0u, 0u, 0u, 0u};
                        const volatile tt_l1_ptr uint16_t* dp = desc_all + b * 64u;
                        const volatile tt_l1_ptr uint16_t* wp = bw_all + b * 32u;
                        uint32_t m = dp[1];
                        if (m > 32u) m = 32u;
                        for (uint32_t r = 0u; r < m; ++r) {
                            const uint32_t tok = dp[32u + r];
                            if (tok >= T) continue;
                            const uint32_t rt = tok >> 5;
                            if (rt < rt_base || rt >= rt_end_blk) continue;
                            const uint32_t sr = rt - rt_base;
                            const uint32_t k = cnt[sr]++;
                            stg_idx[sr * 32u + k] =
                                static_cast<uint16_t>(bf16_tile_elem_idx(tok & 31u, r));
                            stg_val[sr * 32u + k] = wp[r];
                        }

                        for (uint32_t sr = 0u; sr < 4u; ++sr) {
                            if ((sm & (1u << sr)) == 0u) continue;
                            cb_reserve_back(cb_s, 1);
                            const uint32_t s_ptr = get_write_ptr(cb_s);
                            const uint32_t slot = (s_ptr - s_base) >> 11;
                            volatile tt_l1_ptr uint16_t* s_tile =
                                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_ptr);
                            tt_l1_ptr uint16_t* d_idx = dirty_idx + slot * 32u;
                            const uint32_t old_cnt = dirty_cnt[slot];
                            for (uint32_t j = 0u; j < old_cnt; ++j) {
                                s_tile[d_idx[j]] = 0u;
                            }
                            const uint32_t new_cnt = cnt[sr];
                            dirty_cnt[slot] = new_cnt;
                            uint32_t last_idx = 0u;
                            for (uint32_t j = 0u; j < new_cnt; ++j) {
                                const uint32_t idx = stg_idx[sr * 32u + j];
                                d_idx[j] = static_cast<uint16_t>(idx);
                                s_tile[idx] = stg_val[sr * 32u + j];
                                last_idx = idx;
                            }
                            strata::store_done((s_ptr + (last_idx << 1)) & ~3u);
                            cb_push_back(cb_s, 1);
                        }
                    }
                }
            }
            noc_async_read_set_trid(0);
        }

        pos += rt_len;
    }
}

// ============================================================================
// 2. Writer (NCRISC)
// ============================================================================
#elif defined(STRATA_SCATTER_MM_WRITER)

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    using namespace scatter_mm;

    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr auto yo_args = TensorAccessorArgs<1>();

    uint32_t a = 0u;
    const uint32_t yo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rt_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t tile_start = get_arg_val<uint32_t>(a++);
    const uint32_t tile_count = get_arg_val<uint32_t>(a++);

    if (tile_count == 0u) return;

    const auto yo_acc = TensorAccessor(yo_args, yo_addr, BF_TILE);

    uint32_t pos = tile_start;
    const uint32_t end = tile_start + tile_count;
    while (pos < end) {
        const uint32_t ct = pos / rt_cnt;
        const uint32_t rt0 = pos % rt_cnt;
        const uint32_t rem_col = rt_cnt - rt0;
        const uint32_t rem_tot = end - pos;
        const uint32_t rt_len = (rem_col < rem_tot) ? rem_col : rem_tot;

        for (uint32_t lrt = 0u; lrt < rt_len; ++lrt) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page((rt0 + lrt) * HT + ct, yo_acc, get_read_ptr(cb_out));
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }

        pos += rt_len;
    }
}

// ============================================================================
// 3. Compute (TRISC)
// ============================================================================
#elif defined(STRATA_SCATTER_MM_COMPUTE)

#include "dense_ops.h"

#if defined(TRISC_MATH)
#include "ckernel_sfpu_conversions.h"

namespace ckernel::sfpu {

// Round FP32 Dest tile to exact BF16 (round to nearest, ties to even) and
// canonicalize -0.0 to +0.0 so untouched rows are always +0.0 (0x0000).
template <bool FP32, int N>
inline void scatter_bf16_rne_poszero() {
#pragma GCC unroll 8
    for (int i = 0; i < N; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = float32_to_bf16_rne(x);
        v_if(y == 0.0f) {
            y = 0.0f;
        }
        v_endif;
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

template <bool FP32, int N>
inline void scatter_zero_tile() {
#pragma GCC unroll 8
    for (int i = 0; i < N; ++i) {
        sfpi::dst_reg[0] = 0.0f;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace scatter_mm_c {

ALWI void round_bf16_rne(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, scatter_bf16_rne_poszero, (DST_ACCUM_MODE, 8), idst, VectorMode::RC));
}

ALWI void zero_dest_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, scatter_zero_tile, (DST_ACCUM_MODE, 8), idst, VectorMode::RC));
}

}  // namespace scatter_mm_c

void kernel_main() {
    using namespace scatter_mm;

    constexpr uint32_t MAX_SEG_RT = get_compile_time_arg_val(0);

    uint32_t a = 0u;
    const uint32_t rt_cnt = get_arg_val<uint32_t>(a++);
    const uint32_t tile_start = get_arg_val<uint32_t>(a++);
    const uint32_t tile_count = get_arg_val<uint32_t>(a++);

    if (tile_count == 0u) return;

    // Initial HW setup: SrcA = cb_y (BF16), SrcB = cb_s (BF16), Pack = cb_acc (FP32).
    compute_kernel_hw_startup(cb_y, cb_s, cb_acc);
    pack_reconfig_l1_acc(0);

    uint32_t pos = tile_start;
    const uint32_t end = tile_start + tile_count;
    while (pos < end) {
        const uint32_t rt0 = pos % rt_cnt;
        const uint32_t rem_col = rt_cnt - rt0;
        const uint32_t rem_tot = end - pos;
        const uint32_t rt_len = (rem_col < rem_tot) ? rem_col : rem_tot;

        cb_wait_front(cb_meta, 1);
        const uint32_t n_groups = read_tile_value(cb_meta, 0, 0);
        cb_pop_front(cb_meta, 1);

        uint32_t acc_seen[2] = {0u, 0u};

        if (n_groups > 0u) {
            reconfig_data_format(cb_y, cb_s);
            pack_reconfig_data_format(cb_acc);
            matmul_init(cb_s, cb_y, 0);
            cb_reserve_back(cb_acc, MAX_SEG_RT);

            for (uint32_t g = 0u; g < n_groups; ++g) {
                cb_wait_front(cb_y, K_GRP);
                cb_wait_front(cb_meta, 1);
                const uint32_t n_act_blks = read_tile_value(cb_meta, 0, 0);

                for (uint32_t ab = 0u; ab < n_act_blks; ++ab) {
                    const uint32_t wbase = 1u + ab * 5u;
                    const uint32_t hdr_w = read_tile_value(cb_meta, 0, wbase);
                    const uint32_t blk = hdr_w & 0xFFu;
                    const uint32_t blk_rt_mask = (hdr_w >> 8) & 0xFu;
                    uint32_t masks[4];
                    masks[0] = read_tile_value(cb_meta, 0, wbase + 1u);
                    masks[1] = read_tile_value(cb_meta, 0, wbase + 2u);
                    masks[2] = read_tile_value(cb_meta, 0, wbase + 3u);
                    masks[3] = read_tile_value(cb_meta, 0, wbase + 4u);

                    tile_regs_acquire();
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        const uint32_t word = masks[w];
                        if (word == 0u) continue;
                        for (uint32_t sub = 0u; sub < 8u; ++sub) {
                            const uint32_t sm = (word >> (sub * 4u)) & 0xFu;
                            if (sm == 0u) continue;
                            const uint32_t bi = w * 8u + sub;
                            for (uint32_t sr = 0u; sr < 4u; ++sr) {
                                if ((sm & (1u << sr)) == 0u) continue;
                                cb_wait_front(cb_s, 1);
                                matmul_tiles(cb_s, cb_y, 0, bi, sr);
                                cb_pop_front(cb_s, 1);
                            }
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    {
                        uint32_t cur_l1_acc = 0u;
                        for (uint32_t sr = 0u; sr < 4u; ++sr) {
                            if ((blk_rt_mask & (1u << sr)) == 0u) continue;
                            const uint32_t lrt = blk * 4u + sr;
                            const uint32_t want = (acc_seen[lrt >> 5] >> (lrt & 31u)) & 1u;
                            if (want != cur_l1_acc) {
                                pack_reconfig_l1_acc(want);
                                cur_l1_acc = want;
                            }
                            pack_tile<true>(sr, cb_acc, lrt);
                            acc_seen[lrt >> 5] |= (1u << (lrt & 31u));
                        }
                        if (cur_l1_acc != 0u) {
                            pack_reconfig_l1_acc(0);
                        }
                    }
                    tile_regs_release();
                }

                cb_pop_front(cb_meta, 1);
                cb_pop_front(cb_y, K_GRP);
            }

            cb_push_back(cb_acc, MAX_SEG_RT);
            cb_wait_front(cb_acc, MAX_SEG_RT);

            reconfig_data_format_srca(cb_acc);
            copy_init(cb_acc);
        }

        // Convert FP32 cb_acc[0..rt_len-1] -> exact BF16 RNE (+0.0 for untouched) -> cb_out.
        pack_reconfig_data_format(cb_out);
        for (uint32_t lrt0 = 0u; lrt0 < rt_len; lrt0 += 4u) {
            const uint32_t cnt = (lrt0 + 4u <= rt_len) ? 4u : (rt_len - lrt0);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t lrt = lrt0 + j;
                const bool seen = ((acc_seen[lrt >> 5] >> (lrt & 31u)) & 1u) != 0u;
                if (seen) {
                    copy_tile(cb_acc, lrt, j);
                }
            }
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t lrt = lrt0 + j;
                const bool seen = ((acc_seen[lrt >> 5] >> (lrt & 31u)) & 1u) != 0u;
                if (seen) {
                    scatter_mm_c::round_bf16_rne(j);
                } else {
                    scatter_mm_c::zero_dest_tile(j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < cnt; ++j) {
                cb_reserve_back(cb_out, 1);
                pack_tile(j, cb_out);
                cb_push_back(cb_out, 1);
            }
            tile_regs_release();
        }

        if (n_groups > 0u) {
            cb_pop_front(cb_acc, MAX_SEG_RT);
        }

        pos += rt_len;
    }
}

#endif
