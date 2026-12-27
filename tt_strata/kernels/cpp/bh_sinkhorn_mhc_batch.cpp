// SPDX-License-Identifier: Apache-2.0
// bh_sinkhorn_mhc_batch.cpp: Multicore batched BRISC Sinkhorn-20 mHC kernel for GLM-5.3-Flash prefill.
//
// Reads proj_f32_tile [1, 1, t_pad, 32] FP32 TILE and params_f32_rm [1, 1, 1, 32] FP32 RM.
// Each core processes a contiguous range of 32-token tile rows rt in [rt0 .. rt0 + rt_cnt).
// Outputs mhc_out [24, 1, t_pad, 1] directly in BF16 TILE_LAYOUT:
//   ch 0..3         : pre[s]      (broadcast coeff for collapse)
//   ch 4..7         : post[r]     (broadcast coeff for branch inject)
//   ch 8 + r*4 + c  : comb[c][r]  (transposed Sinkhorn-20 mixing coeff for stream r <- stream c)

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

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2_HI = 0.693145751953125f;
    constexpr float LN2_LO = 1.428606765330187e-6f;
    float kf = x * LOG2E;
    int32_t k = static_cast<int32_t>(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = (x - static_cast<float>(k) * LN2_HI) - static_cast<float>(k) * LN2_LO;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    uint32_t pow2k = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(pow2k);
}

inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = fast_expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = fast_expf(x);
        return e / (1.0f + e);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t ITERS = get_compile_time_arg_val(0);
    constexpr auto proj_args = TensorAccessorArgs<1>();
    constexpr auto param_args = TensorAccessorArgs<proj_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<param_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t proj_addr = get_arg_val<uint32_t>(a++);
    const uint32_t param_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rt_total = get_arg_val<uint32_t>(a++);
    const uint32_t rt_start = get_arg_val<uint32_t>(a++);
    const uint32_t rt_cnt = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096u;
    constexpr uint32_t PARAM_PAGE = 128u;
    constexpr uint32_t BF16_TILE = 2048u;

    const auto proj_acc = TensorAccessor(proj_args, proj_addr, FP32_TILE);
    const auto param_acc = TensorAccessor(param_args, param_addr, PARAM_PAGE);
    const auto out_acc = TensorAccessor(out_args, out_addr, BF16_TILE);

    // Scratch CB 0: 16 pages of 4096 B (64 KiB):
    //   [0      .. 4096)   proj FP32 tile (4 KiB)
    //   [4096   .. 4224)   params FP32 row (128 B)
    //   [8192   .. 57344)  24 output BF16 tiles (48 KiB)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 16);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t proj_l1 = base;
    const uint32_t param_l1 = base + 4096u;
    const uint32_t out_l1 = base + 8192u;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    noc_async_read(param_acc.get_noc_addr(0), param_l1, PARAM_PAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr float* par = reinterpret_cast<const volatile tt_l1_ptr float*>(param_l1);
    float base_v[24];
    for (uint32_t i = 0; i < 24u; ++i) base_v[i] = par[i];
    const float pre_s = par[24];
    const float post_s = par[25];
    const float comb_s = par[26];
    const float hc_eps = par[27];

    for (uint32_t ri = 0; ri < rt_cnt; ++ri) {
        const uint32_t rt = rt_start + ri;
        noc_async_read(proj_acc.get_noc_addr(rt), proj_l1, FP32_TILE);
        for (uint32_t off = 0; off < 24u * BF16_TILE; off += MEM_ZEROS_SIZE) {
            const uint32_t n = (24u * BF16_TILE - off < MEM_ZEROS_SIZE) ? (24u * BF16_TILE - off) : MEM_ZEROS_SIZE;
            noc_async_read(z, out_l1 + off, n);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr float* pt = reinterpret_cast<const volatile tt_l1_ptr float*>(proj_l1);

        for (uint32_t row = 0; row < 32u; ++row) {
            const uint32_t f0 = (row >> 4) * 512u + (row & 15u) * 16u;
            const uint32_t f1 = f0 + 256u;
            float pv[24];
            for (uint32_t i = 0; i < 16u; ++i) pv[i] = pt[f0 + i];
            for (uint32_t i = 0; i < 8u; ++i) pv[16u + i] = pt[f1 + i];

            float pre[4], post[4], comb[4][4];
            for (uint32_t i = 0; i < 4u; ++i) {
                pre[i] = fast_sigmoid(pv[i] * pre_s + base_v[i]) + hc_eps;
                post[i] = 2.0f * fast_sigmoid(pv[4u + i] * post_s + base_v[4u + i]);
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                float rv[4];
                float mx = -1e30f;
                for (uint32_t c = 0; c < 4u; ++c) {
                    float v = pv[8u + r * 4u + c] * comb_s + base_v[8u + r * 4u + c];
                    rv[c] = v;
                    if (v > mx) mx = v;
                }
                float s = 0.0f;
                for (uint32_t c = 0; c < 4u; ++c) {
                    rv[c] = fast_expf(rv[c] - mx);
                    s += rv[c];
                }
                float inv_s = 1.0f / s;
                for (uint32_t c = 0; c < 4u; ++c) comb[r][c] = rv[c] * inv_s + hc_eps;
            }
            for (uint32_t c = 0; c < 4u; ++c) {
                float d = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
                float inv_d = 1.0f / d;
                for (uint32_t r = 0; r < 4u; ++r) comb[r][c] *= inv_d;
            }
            for (uint32_t it = 1u; it < ITERS; ++it) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    float d = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps;
                    float inv_d = 1.0f / d;
                    for (uint32_t c = 0; c < 4u; ++c) comb[r][c] *= inv_d;
                }
                for (uint32_t c = 0; c < 4u; ++c) {
                    float d = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
                    float inv_d = 1.0f / d;
                    for (uint32_t r = 0; r < 4u; ++r) comb[r][c] *= inv_d;
                }
            }

            // Col 0 of row inside a BF16 [32,32] tile: face 0 (rows 0..15) or face 2 (rows 16..31)
            const uint32_t c0_idx = (row >> 4) * 512u + (row & 15u) * 16u;
            for (uint32_t i = 0; i < 4u; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + i * BF16_TILE)[c0_idx] = f32_to_bf16_rne(pre[i]);
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + (4u + i) * BF16_TILE)[c0_idx] = f32_to_bf16_rne(post[i]);
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t ch = 8u + r * 4u + c;
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + ch * BF16_TILE)[c0_idx] = f32_to_bf16_rne(comb[c][r]);
                }
            }
        }
        strata::store_done(out_l1 + 23u * BF16_TILE + 1024u + 15u * 32u);
        for (uint32_t ch = 0; ch < 24u; ++ch) {
            noc_async_write_page(ch * rt_total + rt, out_acc, out_l1 + ch * BF16_TILE);
        }
        noc_async_write_barrier();
    }
}
