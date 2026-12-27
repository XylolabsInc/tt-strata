// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// strata_moe_gu_bfp4_batch.cpp: Batched 32-row BFP4_R gate_up + SwiGLU kernel for Blackhole prefill.
//
// Reads the EXACT SAME .bh_ep4/.bh_ep2/.bh_ep1 BFP4_R DRAM weight layout as decode!
// Processes up to 32 tokens per local expert in ONE DRAM weight read and ONE matmul_block pass
// across all 80 cores (8 DRAM banks x 10 cores/bank). Optional compile-time SWIGLU_LIMIT_BITS clamp.

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t BFP4_TB = 576;

constexpr uint32_t cb_x = 0;
constexpr uint32_t cb_w4 = 2;
constexpr uint32_t cb_meta = 10;
constexpr uint32_t cb_scr = 11;
constexpr uint32_t cb_w4b = 13;
constexpr uint32_t cb_out = 16;

#if !defined(STRATA_BGU_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#if (STRATA_CB_BGU_BUCKETS || STRATA_CB_BGU_BUCKET_META || STRATA_CB_BGU_INPUT)
#include "strata_store_done.h"
#endif

namespace smoe_b {

inline uint32_t row_off(uint32_t r) {
    return (r >> 4) * 1024u + (r & 15u) * 32u;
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

template <uint32_t BANKS>
inline uint32_t rank_of(uint32_t bank, uint32_t e) {
    return (bank + BANKS - (e % BANKS)) % BANKS;
}

}  // namespace smoe_b
#endif

// ============================================================================
// 1. Reader
// ============================================================================
#if defined(STRATA_BGU_READER)

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(3);
    constexpr uint32_t BANKS = get_compile_time_arg_val(4);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(5);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto meta_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto hdr_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t NCH = KT / KW;
    constexpr uint32_t Q_P = PAIRS / BANKS;
    constexpr uint32_t R_P = PAIRS % BANKS;
    constexpr uint32_t CB_STEP = KW * NC;
    constexpr uint32_t X_ROW_BYTES = KT * 64u;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto x_acc = TensorAccessor(x_args, x_addr, X_ROW_BYTES);
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, 64u);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch CB: [0..128) hdr, [128..256) desc, [256..320) gu_meta, [1024 .. 1024 + 32*X_ROW_BYTES) gathered X rows
    constexpr uint32_t SCR_PAGES = (1024u + 32u * X_ROW_BYTES + 4095u) / 4096u;
    cb_reserve_back(cb_scr, SCR_PAGES);
    const uint32_t scr_base = get_write_ptr(cb_scr);
    const uint32_t hdr_l1 = scr_base;
    const uint32_t desc_l1 = scr_base + 128u;
    const uint32_t gm_l1 = scr_base + 256u;
    const uint32_t xbuf_l1 = scr_base + 1024u;

    noc_async_read(hdr_acc.get_noc_addr(0), hdr_l1, 128u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t n_buckets = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hdr_l1)[0];
    uint32_t my_nb = 0u;
    if (j_exp < n_buckets) {
        my_nb = 1u + (n_buckets - 1u - j_exp) / EXP_CPB;
    }

    // Send my_nb in first cb_meta page
    cb_reserve_back(cb_meta, 1);
    const uint32_t hm = get_write_ptr(cb_meta);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hm)[0] = my_nb;
#if STRATA_CB_BGU_BUCKETS
    strata::store_done(hm);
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

        // Read gu_meta[e*BANKS + bank] and gather m rows of X_rot_rm in parallel!
        noc_async_read(meta_acc.get_noc_addr(e * BANKS + bank), gm_l1, 64u);
        for (uint32_t r = 0; r < m; ++r) {
            const uint32_t tok = dp[32u + r];
            noc_async_read(x_acc.get_noc_addr(tok), xbuf_l1 + r * X_ROW_BYTES, X_ROW_BYTES);
        }

        cb_reserve_back(cb_x, KT);
        const uint32_t x_ptr = get_write_ptr(cb_x);
        if (m < 32u) {
            smoe_b::zero_l1(z, x_ptr, KT * BF_TILE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t w_off = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gm_l1)[1];
        const uint32_t rk = smoe_b::rank_of<BANKS>(bank, e);
        const uint32_t bp = Q_P + ((rk < R_P) ? 1u : 0u);
        const uint32_t bcols = 2u * bp;

        // Notify compute of bp for this bucket
        cb_reserve_back(cb_meta, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = bp;
#if STRATA_CB_BGU_BUCKET_META
        strata::store_done(get_write_ptr(cb_meta));
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_meta, 1);

        // Pack m gathered rows into KT full [32, 32] BF16 tiles in cb_x!
        for (uint32_t r = 0; r < m; ++r) {
            const uint32_t ro = smoe_b::row_off(r);
            const uint32_t src = xbuf_l1 + r * X_ROW_BYTES;
            for (uint32_t kt = 0; kt < KT; ++kt) {
                const uint32_t dst = x_ptr + kt * BF_TILE + ro;
                smoe_b::copy32(dst, src + kt * 64u);
                smoe_b::copy32(dst + 512u, src + kt * 64u + 32u);
            }
        }
#if STRATA_CB_BGU_INPUT
        if (m > 0u && KT > 0u) {
            strata::store_done(x_ptr + (KT - 1u) * BF_TILE + smoe_b::row_off(m - 1u) + 540u);
        }
#else
        asm volatile("fence" ::: "memory");
#endif
        cb_push_back(cb_x, KT);

        // Stream all bp pairs of expert e's BFP4_R gate_up weights (supports GU_PS == 1 or GU_PS > 1!)
        const uint32_t wbase = gu_addr + w_off;
        if constexpr (GU_PS == 1u) {
            for (uint32_t p0 = 0; p0 < bp; p0 += 3u) {
                const uint32_t pc = (p0 + 3u <= bp) ? 3u : (bp - p0);
                const uint32_t cols = 2u * pc;
                const uint32_t col_off = 2u * p0;
                const uint32_t row_b = cols * BFP4_TB;
                const uint32_t stride_b = bcols * BFP4_TB;
                for (uint32_t ch = 0; ch < NCH; ++ch) {
                    const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
                    cb_reserve_back(wcb, CB_STEP);
                    const uint32_t dst0 = get_write_ptr(wcb);
                    const uint32_t k0 = ch * KW;
                    if (cols == bcols) {
                        const uint32_t src = wbase + k0 * stride_b;
                        smoe_b::read_dram_chunked(bank, src, dst0, KW * row_b, vc);
                    } else {
                        for (uint32_t k = 0; k < KW; ++k) {
                            const uint32_t src = wbase + ((k0 + k) * bcols + col_off) * BFP4_TB;
                            smoe_b::read_dram_chunked(bank, src, dst0 + k * row_b, row_b, vc);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(wcb, CB_STEP);
                }
            }
        } else {
            const uint32_t sub_q = bp / GU_PS;
            const uint32_t sub_r = bp % GU_PS;
            for (uint32_t ps = 0; ps < GU_PS; ++ps) {
                const uint32_t pc = sub_q + (ps < sub_r ? 1u : 0u);
                const uint32_t lp0 = ps * sub_q + (ps < sub_r ? ps : sub_r);
                if (pc == 0u) continue;
                const uint32_t cols = 2u * pc;
                const uint32_t sbase = wbase + (2u * lp0) * KT * BFP4_TB;
                const uint32_t nbytes = KW * cols * BFP4_TB;
                for (uint32_t ch = 0; ch < NCH; ++ch) {
                    const uint32_t wcb = (ch & 1u) ? cb_w4b : cb_w4;
                    cb_reserve_back(wcb, CB_STEP);
                    smoe_b::read_dram_chunked(bank, sbase + ch * nbytes, get_write_ptr(wcb), nbytes, vc);
                    noc_async_read_barrier();
                    cb_push_back(wcb, CB_STEP);
                }
            }
        }
    }
}

// ============================================================================
// 2. Writer
// ============================================================================
#elif defined(STRATA_BGU_WRITER)

void kernel_main() {
    constexpr uint32_t EXP_CPB = get_compile_time_arg_val(0);
    constexpr uint32_t BANKS = get_compile_time_arg_val(1);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(2);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(3);
    constexpr auto h_args = TensorAccessorArgs<4>();
    constexpr auto hdr_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto desc_args = TensorAccessorArgs<hdr_args.next_compile_time_args_offset()>();

    constexpr uint32_t Q_P = PAIRS / BANKS;
    constexpr uint32_t R_P = PAIRS % BANKS;
    constexpr uint32_t OUT_STEP = 3u;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hdr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t desc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j_exp = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto hdr_acc = TensorAccessor(hdr_args, hdr_addr, 128u);
    const auto desc_acc = TensorAccessor(desc_args, desc_addr, 128u);

    constexpr uint32_t cb_wscr = 12;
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
        const uint32_t rk = smoe_b::rank_of<BANKS>(bank, e);
        const uint32_t bp = Q_P + ((rk < R_P) ? 1u : 0u);
        const uint32_t bp0 = rk * Q_P + ((rk < R_P) ? rk : R_P);

        if constexpr (GU_PS == 1u) {
            for (uint32_t p0 = 0; p0 < bp; p0 += 3u) {
                const uint32_t pc = (p0 + 3u <= bp) ? 3u : (bp - p0);
                cb_wait_front(cb_out, OUT_STEP);
                const uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t p = 0; p < pc; ++p) {
                    noc_async_write_page(b * PAIRS + bp0 + p0 + p, h_acc, rd + p * BF_TILE);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, OUT_STEP);
            }
        } else {
            const uint32_t sub_q = bp / GU_PS;
            const uint32_t sub_r = bp % GU_PS;
            for (uint32_t ps = 0; ps < GU_PS; ++ps) {
                const uint32_t pc = sub_q + (ps < sub_r ? 1u : 0u);
                const uint32_t lp0 = ps * sub_q + (ps < sub_r ? ps : sub_r);
                if (pc == 0u) continue;
                cb_wait_front(cb_out, OUT_STEP);
                const uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t p = 0; p < pc; ++p) {
                    noc_async_write_page(b * PAIRS + bp0 + lp0 + p, h_acc, rd + p * BF_TILE);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, OUT_STEP);
            }
        }
    }
}

// ============================================================================
// 3. Compute (Full 32-row BFP4_R matmul_block and clamped SwiGLU)
// ============================================================================
#elif defined(STRATA_BGU_COMPUTE)

#include "strata_compat.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER, uint32_t LIM_BITS>
inline void smoe_b_clamp_face(uint32_t hp) {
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
inline void smoe_b_mul_pairs_face(uint32_t hp) {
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

}  // namespace ckernel::sfpu
#endif

namespace smoe_bc {

#define SMOE_B_UPARAMS_RC(FN, IDST, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, ckernel::VectorMode::RC, ##__VA_ARGS__)

template <uint32_t LIM_BITS>
ALWI void clamp_gu_full([[maybe_unused]] uint32_t hp) {
    if constexpr (LIM_BITS != 0u) {
        MATH((SMOE_B_UPARAMS_RC((ckernel::sfpu::smoe_b_clamp_face<8, LIM_BITS>), 0, hp)));
    }
}

ALWI void mul_pairs_full([[maybe_unused]] uint32_t hp) {
    MATH((SMOE_B_UPARAMS_RC((ckernel::sfpu::smoe_b_mul_pairs_face<8>), 0, hp)));
}

}  // namespace smoe_bc

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t GU_PS = get_compile_time_arg_val(3);
    constexpr bool CLAMP_AFTER_SILU = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t NCH = KT / KW;
    constexpr uint32_t NC_FIXED = 6u;
    constexpr uint32_t OUT_STEP = 3u;
    constexpr uint32_t CB_STEP = KW * NC_FIXED;

    sm_ops::mm_init(cb_x, cb_w4, cb_out, 6, 1, KT);
    silu_tile_init();

    cb_wait_front(cb_meta, 1);
    const uint32_t my_nb = read_tile_value(cb_meta, 0, 0);
    sm_ops::pop(cb_meta, 1);

    for (uint32_t bi = 0; bi < my_nb; ++bi) {
        cb_wait_front(cb_meta, 1);
        const uint32_t bp = read_tile_value(cb_meta, 0, 0);
        sm_ops::pop(cb_meta, 1);

        cb_wait_front(cb_x, KT);
        const uint32_t n_passes = (GU_PS == 1u) ? ((bp + 2u) / 3u) : GU_PS;
        const uint32_t sub_q = (GU_PS > 1u) ? (bp / GU_PS) : 0u;
        const uint32_t sub_r = (GU_PS > 1u) ? (bp % GU_PS) : 0u;
        for (uint32_t pi = 0; pi < n_passes; ++pi) {
            const uint32_t pc = (GU_PS == 1u)
                ? (((pi * 3u + 3u) <= bp) ? 3u : (bp - pi * 3u))
                : (sub_q + (pi < sub_r ? 1u : 0u));
            if (pc == 0u) continue;
            const uint32_t cols = 2u * pc;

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
            if constexpr (!CLAMP_AFTER_SILU) {
                smoe_bc::clamp_gu_full<SWIGLU_LIMIT_BITS>(pc);
            }
            silu_tile_init();
            for (uint32_t p = 0; p < pc; ++p) {
                silu_tile(2u * p);
            }
            if constexpr (CLAMP_AFTER_SILU) {
                smoe_bc::clamp_gu_full<SWIGLU_LIMIT_BITS>(pc);
            }
            smoe_bc::mul_pairs_full(pc);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t p = 0; p < pc; ++p) {
                pack_tile(p, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, OUT_STEP);
        }
        sm_ops::pop(cb_x, KT);
    }
}

#endif
