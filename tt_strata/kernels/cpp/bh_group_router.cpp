// SPDX-License-Identifier: Apache-2.0
// Ultra-fast 1-core BRISC Group-Limited Top-K Router kernel for Blackhole.
// Hardware SFPU computes scores=sigmoid(logits) & choice=scores+bias; this kernel reads ONLY row-0
// (64 B x 2 per tile = 2 KB total!) in ONE pipelined NOC burst, runs 1-cycle integer-ordered IEEE-754
// top-k (ZERO soft-float compares!), normalizes top-k weights, and writes ids_u16 + w_bf16 straight to L1!

#include <cstdint>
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

}  // namespace

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t TOP_K = get_compile_time_arg_val(1);
    constexpr uint32_t N_GROUP = get_compile_time_arg_val(2);
    constexpr uint32_t TOPK_GROUP = get_compile_time_arg_val(3);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(4);
    constexpr auto scores_args = TensorAccessorArgs<5>();
    constexpr auto choice_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<choice_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t scores_addr = get_arg_val<uint32_t>(a++);
    const uint32_t choice_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row_start = get_arg_val<uint32_t>(a++);
    const uint32_t row_count = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t NT = E / 32u;
    constexpr uint32_t OUT_PAGE = 64;

    const auto scores_acc = TensorAccessor(scores_args, scores_addr, FP32_TILE);
    const auto choice_acc = TensorAccessor(choice_args, choice_addr, FP32_TILE);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, OUT_PAGE);
    const auto w_acc = TensorAccessor(w_args, w_addr, OUT_PAGE);

    // Scratch CB 0: 2 pages of 4096 B (8 KiB total!):
    //   [0..2047]     choice row FP32 [E <= 512]
    //   [2048..4095]  scores row FP32 [E <= 512]
    //   [4096..6143]  choice_ord int32  [E <= 512]
    //   [6144..6207]  out_ids u16 [32] (64 B)
    //   [6208..6271]  out_w bf16 [32] (64 B)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 2);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t choice_l1 = base;
    const uint32_t scores_l1 = base + 2048u;
    const uint32_t ord_l1 = base + 4096u;
    const uint32_t ids_l1 = base + 6144u;
    const uint32_t w_l1 = base + 6208u;

    const volatile tt_l1_ptr uint32_t* choice_u = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(choice_l1);
    const volatile tt_l1_ptr float* scores_f = reinterpret_cast<const volatile tt_l1_ptr float*>(scores_l1);
    int32_t* ord = reinterpret_cast<int32_t*>(ord_l1);
    constexpr int32_t MIN_ORD = -2147483647 - 1;
    const float scale = u32_to_f32(SCALE_BITS);

    for (uint32_t ri = 0; ri < row_count; ++ri) {
        const uint32_t r = row_start + ri;
        const uint32_t rt = r >> 5;
        const uint32_t rr = r & 31u;
        const uint32_t fo = (rr >> 4) * 2048u + (rr & 15u) * 64u;

        for (uint32_t t = 0; t < NT; ++t) {
            const uint64_t ca = choice_acc.get_noc_addr(rt * NT + t);
            const uint64_t sa = scores_acc.get_noc_addr(rt * NT + t);
            const uint32_t off = t * 128u;
            noc_async_read(ca + fo, choice_l1 + off, 64u);
            noc_async_read(ca + fo + 1024u, choice_l1 + off + 64u, 64u);
            noc_async_read(sa + fo, scores_l1 + off, 64u);
            noc_async_read(sa + fo + 1024u, scores_l1 + off + 64u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t e = 0; e < E; ++e) {
            ord[e] = f32_bits_to_ord(choice_u[e]);
        }

        if constexpr (N_GROUP > 1u && TOPK_GROUP < N_GROUP) {
            constexpr uint32_t G_SZ = E / N_GROUP;
            int32_t g_ord[N_GROUP];
            for (uint32_t g = 0; g < N_GROUP; ++g) {
                int32_t m1 = MIN_ORD, m2 = MIN_ORD;
                uint32_t i1 = 0, i2 = 0;
                const uint32_t g0 = g * G_SZ;
                for (uint32_t j = 0; j < G_SZ; ++j) {
                    int32_t v = ord[g0 + j];
                    if (v > m1) { m2 = m1; i2 = i1; m1 = v; i1 = g0 + j; }
                    else if (v > m2) { m2 = v; i2 = g0 + j; }
                }
                float gs = u32_to_f32(choice_u[i1]) + u32_to_f32(choice_u[i2]);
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
            for (uint32_t g = 0; g < N_GROUP; ++g) {
                if (!keep[g]) {
                    const uint32_t g0 = g * G_SZ;
                    for (uint32_t j = 0; j < G_SZ; ++j) ord[g0 + j] = MIN_ORD;
                }
            }
        }

        uint16_t top_ids[TOP_K];
        float top_w[TOP_K];
        float denom = 1e-20f;
        for (uint32_t k = 0; k < TOP_K; ++k) {
            int32_t best = MIN_ORD;
            uint32_t be = 0;
            for (uint32_t e = 0; e < E; ++e) {
                int32_t v = ord[e];
                if (v > best) { best = v; be = e; }
            }
            ord[be] = MIN_ORD;
            top_ids[k] = static_cast<uint16_t>(be);
            float sv = scores_f[be];
            top_w[k] = sv;
            denom += sv;
        }

        const float inv_d = scale / denom;
        volatile tt_l1_ptr uint16_t* o_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1);
        volatile tt_l1_ptr uint16_t* o_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_l1);
        for (uint32_t i = 0; i < 32u; ++i) {
            if (i < TOP_K) {
                o_ids[i] = top_ids[i];
                o_w[i] = f32_to_bf16_rne(top_w[i] * inv_d);
            } else {
                o_ids[i] = 0u;
                o_w[i] = 0u;
            }
        }
        strata::store_done(o_w + 30u);
        noc_async_write(ids_l1, ids_acc.get_noc_addr(r), OUT_PAGE);
        noc_async_write(w_l1, w_acc.get_noc_addr(r), OUT_PAGE);
        noc_async_write_barrier();
    }
}
