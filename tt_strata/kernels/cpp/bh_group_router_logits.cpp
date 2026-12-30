// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 1-core 0-semaphore Fused Sigmoid + Bias + Group-Limited Top-K Router from L1 FP32 logits.
// Packs E <= 512 row-0 logits into 1 single dense 32x32 FP32 tile (faces 0 & 1 ONLY!),
// runs hardware SFPU sigmoid_tile<VectorMode::R> + add_binary_tile, then runs a ZERO-copy 1-pass
// register-threshold top-k directly over cb_choice (16x fewer L1 loads than K*E scans!) -> L1 ids & w!

#include <cstdint>

constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t cb_logits = 0;
constexpr uint32_t cb_bias   = 1;
constexpr uint32_t cb_scores = 2;
constexpr uint32_t cb_choice = 3;
constexpr uint32_t cb_scr    = 4;

#if defined(STRATA_GRL_READER)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t NT = E / 32u;  // <= 16 -> fits in faces 0 & 1 (rows 0..15)
    constexpr auto logits_args = TensorAccessorArgs<1>();
    constexpr auto bias_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();

    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t bias_addr = get_arg_val<uint32_t>(1);

    const auto logits_acc = TensorAccessor(logits_args, logits_addr, FP32_TILE);
    const auto bias_acc = TensorAccessor(bias_args, bias_addr, FP32_TILE);

#ifdef STRATA_GRL_SPLIT4
    cb_reserve_back(cb_logits, 4);
    cb_reserve_back(cb_bias, 1);
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read_page(i, logits_acc, get_write_ptr(cb_logits) + i * FP32_TILE);
    }
    noc_async_read_page(0, bias_acc, get_write_ptr(cb_bias));
    noc_async_read_barrier();
    cb_push_back(cb_logits, 4);
#else
    cb_reserve_back(cb_logits, 1);
    cb_reserve_back(cb_bias, 1);
    const uint32_t l_dst = get_write_ptr(cb_logits);
    const uint32_t b_dst = get_write_ptr(cb_bias);

#if !defined(STRATA_GRL_LOGIT_BIAS)
    noc_async_read(bias_acc.get_noc_addr(0), b_dst, FP32_TILE);
#endif
    for (uint32_t t = 0; t < NT; ++t) {
#if defined(STRATA_GRL_LOGIT_BIAS)
        const uint64_t ba = bias_acc.get_noc_addr(t);
        noc_async_read(ba, b_dst + t * 64u, 64u);
        noc_async_read(ba + 1024u, b_dst + 1024u + t * 64u, 64u);
#endif
        const uint64_t la = logits_acc.get_noc_addr(t);
        noc_async_read(la, l_dst + t * 64u, 64u);
        noc_async_read(la + 1024u, l_dst + 1024u + t * 64u, 64u);
    }
    noc_async_read_barrier();

    cb_push_back(cb_logits, 1);
#endif
    cb_push_back(cb_bias, 1);
}

#elif defined(STRATA_GRL_COMPUTE)
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#if defined(STRATA_GRL_SQRT_SOFTPLUS)
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#endif
#include "api/compute/compute_kernel_api.h"

#if defined(STRATA_GRL_SQRT_SOFTPLUS) && defined(TRISC_MATH)
#include "sfpi.h"
namespace ckernel::sfpu {
inline void bh_grl_prep_sqrt_face() {
    // Copy Dst 0 (softplus) to Dst 1, guarding zero/subnormal lanes (< 2^-126)
    // so rsqrt(Dst 1) stays finite and Dst 0 * rsqrt(Dst 1) gives 0.0f without NaN.
    // 8 iterations in VectorMode::R cover all 16 rows of faces 0 and 1 (E <= 512).
    constexpr uint T = 32;
    const sfpi::vFloat min_norm = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x00800000u));
    const sfpi::vFloat max_fin = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x7F7FFFFFu));
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat sp = sfpi::dst_reg[0];
        sfpi::vFloat safe = sp;
        v_if(sp < min_norm) {
            sp = 0.0f;
            safe = 1.0f;
        }
        v_endif;
        v_if(sp > max_fin) {
            safe = 1.0f;
        }
        v_endif;
        sfpi::dst_reg[0] = sp;
        sfpi::dst_reg[1 * T] = safe;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    compute_kernel_hw_startup(cb_logits, cb_bias, cb_scores);

#ifdef STRATA_GRL_SPLIT4
    cb_wait_front(cb_logits, 4);
#else
    cb_wait_front(cb_logits, 1);
#endif
    cb_wait_front(cb_bias, 1);
    cb_reserve_back(cb_scores, 1);
    cb_reserve_back(cb_choice, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_logits);
    copy_init(cb_logits);
    copy_tile(cb_logits, 0, 0);
#ifdef STRATA_GRL_SPLIT4
    // Leave tile 1 for bias. Finish all direct FP32 unpacks before SFPU.
    copy_tile(cb_logits, 1, 2);
    copy_tile(cb_logits, 2, 3);
    copy_tile(cb_logits, 3, 4);
#endif
#if defined(STRATA_GRL_SQRT_SOFTPLUS)
    // Unpack bias into Dst 2 before any SFPU op so UnpackToDestFp32 never overlaps SFPU.
    reconfig_data_format_srca(cb_logits, cb_bias);
    copy_init(cb_bias);
    copy_tile(cb_bias, 0, 2);

    // Exact FP32 softplus (beta=1.0, threshold=20.0), then sqrt(sp) = sp * rsqrt(sp).
    softplus_tile_init();
    softplus_tile(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::bh_grl_prep_sqrt_face, 0, ckernel::VectorMode::R)));
    rsqrt_tile_init();
    rsqrt_tile(1, VectorMode::R);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    add_binary_tile_init();
    add_binary_tile(0, 2, 1);
    tile_regs_commit();

    tile_regs_wait();
    pack_reconfig_data_format(cb_scores);
    pack_tile(0, cb_scores);
    pack_tile(1, cb_choice);
    tile_regs_release();
#else
#if defined(STRATA_GRL_FULL_BITS)
    // Unpack bias into Dst 1 before any SFPU op so UnpackToDestFp32 never overlaps SFPU.
    reconfig_data_format_srca(cb_logits, cb_bias);
    copy_init(cb_bias);
    copy_tile(cb_bias, 0, 1);
#ifdef STRATA_GRL_SPLIT4
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    add_binary_tile(3, 4, 3);
    add_binary_tile(0, 3, 0);
#endif
#endif
#if defined(STRATA_GRL_LOGIT_BIAS)
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
#endif
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::R, false, true>(0);

#if !defined(STRATA_GRL_FULL_BITS)
    reconfig_data_format_srca(cb_logits, cb_bias);
    copy_init(cb_bias);
    copy_tile(cb_bias, 0, 1);
#endif
#if !defined(STRATA_GRL_LOGIT_BIAS)
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
#endif
    tile_regs_commit();

    tile_regs_wait();
    pack_reconfig_data_format(cb_scores);
    pack_tile(0, cb_scores);
    pack_tile(2, cb_choice);
    tile_regs_release();
#endif

#ifdef STRATA_GRL_SPLIT4
    cb_pop_front(cb_logits, 4);
#else
    cb_pop_front(cb_logits, 1);
#endif
    cb_pop_front(cb_bias, 1);
    cb_push_back(cb_scores, 1);
    cb_push_back(cb_choice, 1);
}

#elif defined(STRATA_GRL_WRITER)
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {

inline uint32_t f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

inline float u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

inline int32_t f32_bits_to_ord(uint32_t u) {
    int32_t mask = static_cast<int32_t>(u) >> 31;
    return static_cast<int32_t>(u ^ (static_cast<uint32_t>(mask) >> 1));
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Tile offset for expert e in dense single tile (row t = e>>5, col c = e&31 -> face0 [0..15] or face1 [16..31])
inline uint32_t tile_word_idx(uint32_t e) {
    const uint32_t t = e >> 5;
    const uint32_t c = e & 31u;
    return ((c & 16u) << 4) + (t << 4) + (c & 15u);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t TOP_K = get_compile_time_arg_val(1);
    constexpr uint32_t N_GROUP = get_compile_time_arg_val(2);
    constexpr uint32_t TOPK_GROUP = get_compile_time_arg_val(3);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t EXTRA_CNT = get_compile_time_arg_val(5);
    constexpr uint32_t EXTRA_ID0 = get_compile_time_arg_val(6);
    constexpr auto ids_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();

    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);

    constexpr uint32_t OUT_PAGE = 64u;
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, OUT_PAGE);
    const auto w_acc = TensorAccessor(w_args, w_addr, OUT_PAGE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t ids_l1 = scr;
    const uint32_t w_l1   = scr + 64u;

    cb_wait_front(cb_scores, 1);
    cb_wait_front(cb_choice, 1);
    invalidate_l1_cache();

    const uint32_t* __restrict__ sc_u = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_scores));
    const uint32_t* __restrict__ ch_u = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_choice));

    constexpr int32_t MIN_ORD = -2147483647 - 1;
    const float scale = u32_to_f32(SCALE_BITS);

    // Maintain sorted top-K (descending) directly in stack/registers!
    int32_t tk_ord[TOP_K];
    uint16_t tk_id[TOP_K];
    for (uint32_t k = 0; k < TOP_K; ++k) {
        tk_ord[k] = MIN_ORD;
        tk_id[k] = 0u;
    }
    int32_t thresh = MIN_ORD;

    auto insert_cand = [&](int32_t v, uint32_t e) __attribute__((always_inline)) {
        if (v <= thresh) return;
        // Insertion sort into descending [0..TOP_K-1] (only runs ~20 times out of 512!)
        uint32_t pos = TOP_K - 1u;
        while (pos > 0u && v > tk_ord[pos - 1u]) {
            tk_ord[pos] = tk_ord[pos - 1u];
            tk_id[pos] = tk_id[pos - 1u];
            --pos;
        }
        tk_ord[pos] = v;
        tk_id[pos] = static_cast<uint16_t>(e);
        thresh = tk_ord[TOP_K - 1u];
    };

    if constexpr (N_GROUP > 1u && TOPK_GROUP < N_GROUP) {
        constexpr uint32_t G_SZ = E / N_GROUP;  // 64 = 2 tiles per group
        constexpr uint32_t T_PER_G = G_SZ / 32u;
        int32_t g_ord[N_GROUP];
        for (uint32_t g = 0; g < N_GROUP; ++g) {
            int32_t m1 = MIN_ORD, m2 = MIN_ORD;
            uint32_t u1 = 0u, u2 = 0u;
            const uint32_t t0 = g * T_PER_G;
            for (uint32_t dt = 0; dt < T_PER_G; ++dt) {
                const uint32_t f0 = (t0 + dt) * 16u;
                const uint32_t f1 = 256u + f0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    uint32_t u = ch_u[f0 + j];
                    int32_t v = f32_bits_to_ord(u);
                    if (v > m1) { m2 = m1; u2 = u1; m1 = v; u1 = u; }
                    else if (v > m2) { m2 = v; u2 = u; }
                }
                for (uint32_t j = 0; j < 16u; ++j) {
                    uint32_t u = ch_u[f1 + j];
                    int32_t v = f32_bits_to_ord(u);
                    if (v > m1) { m2 = m1; u2 = u1; m1 = v; u1 = u; }
                    else if (v > m2) { m2 = v; u2 = u; }
                }
            }
            float gs = u32_to_f32(u1) + u32_to_f32(u2);
            g_ord[g] = f32_bits_to_ord(f32_to_u32(gs));
        }
        uint8_t keep[N_GROUP];
        for (uint32_t g = 0; g < N_GROUP; ++g) keep[g] = 0u;
        for (uint32_t k = 0; k < TOPK_GROUP; ++k) {
            int32_t best = MIN_ORD;
            uint32_t bg = 0;
            for (uint32_t g = 0; g < N_GROUP; ++g) {
                if (!keep[g] && g_ord[g] > best) { best = g_ord[g]; bg = g; }
            }
            keep[bg] = 1u;
        }
        // Scan ONLY the TOPK_GROUP winning groups (256 experts!) in ONE pass!
        for (uint32_t g = 0; g < N_GROUP; ++g) {
            if (!keep[g]) continue;
            const uint32_t t0 = g * T_PER_G;
            for (uint32_t dt = 0; dt < T_PER_G; ++dt) {
                const uint32_t t = t0 + dt;
                const uint32_t e0 = t * 32u;
                const uint32_t f0 = t * 16u;
                const uint32_t f1 = 256u + f0;
                for (uint32_t j = 0; j < 16u; ++j) {
                    int32_t v = f32_bits_to_ord(ch_u[f0 + j]);
                    insert_cand(v, e0 + j);
                }
                for (uint32_t j = 0; j < 16u; ++j) {
                    int32_t v = f32_bits_to_ord(ch_u[f1 + j]);
                    insert_cand(v, e0 + 16u + j);
                }
            }
        }
    } else {
        constexpr uint32_t NT = E / 32u;
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t e0 = t * 32u;
            const uint32_t f0 = t * 16u;
            const uint32_t f1 = 256u + f0;
            for (uint32_t j = 0; j < 16u; ++j) {
                int32_t v = f32_bits_to_ord(ch_u[f0 + j]);
                insert_cand(v, e0 + j);
            }
            for (uint32_t j = 0; j < 16u; ++j) {
                int32_t v = f32_bits_to_ord(ch_u[f1 + j]);
                insert_cand(v, e0 + 16u + j);
            }
        }
    }

    float top_w[TOP_K];
    float denom = 1e-20f;
    for (uint32_t k = 0; k < TOP_K; ++k) {
        float sv = u32_to_f32(sc_u[tile_word_idx(tk_id[k])]);
        top_w[k] = sv;
        denom += sv;
    }

    const float inv_d = scale / denom;
    auto* o_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1);
    auto* o_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_l1);
    for (uint32_t i = 0; i < 32u; ++i) {
        if (i < TOP_K) {
            o_ids[i] = tk_id[i];
            o_w[i] = f32_to_bf16_rne(top_w[i] * inv_d);
        } else if (i < TOP_K + EXTRA_CNT) {
            o_ids[i] = static_cast<uint16_t>(EXTRA_ID0 + (i - TOP_K));
            o_w[i] = 0x3F80u;
        } else {
            o_ids[i] = 0u;
            o_w[i] = 0u;
        }
    }
    strata::store_done(o_w + 30u);
    noc_async_write(ids_l1, ids_acc.get_noc_addr(0), OUT_PAGE);
    noc_async_write(w_l1, w_acc.get_noc_addr(0), OUT_PAGE);
    noc_async_write_barrier();

    cb_pop_front(cb_scores, 1);
    cb_pop_front(cb_choice, 1);
}
#endif
