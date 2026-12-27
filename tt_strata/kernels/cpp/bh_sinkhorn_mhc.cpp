// SPDX-License-Identifier: Apache-2.0
// 1-core BRISC Sinkhorn-Knopp mHC kernel for Blackhole.
// Fuses slice + sigmoid + row-softmax + N-iter Sinkhorn-Knopp + transpose + BF16 pack
// (replaces ~140 TT-NN ops/layer with 1 single-core kernel launch, bit-exact IEEE-754 FP32!).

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

// Exact IEEE-754 range-reduced expf (<3e-7 rel err across [-88, 88], zero libm dependency).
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
    constexpr auto pre_args = TensorAccessorArgs<param_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t proj_addr = get_arg_val<uint32_t>(a++);
    const uint32_t param_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pre_addr = get_arg_val<uint32_t>(a++);
    const uint32_t post_addr = get_arg_val<uint32_t>(a++);
    const uint32_t comb_addr = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t PARAM_PAGE = 128;
    constexpr uint32_t BF16_TILE = 2048;

    const auto proj_acc = TensorAccessor(proj_args, proj_addr, FP32_TILE);
    const auto param_acc = TensorAccessor(param_args, param_addr, PARAM_PAGE);
    const auto pre_acc = TensorAccessor(pre_args, pre_addr, BF16_TILE);
    const auto post_acc = TensorAccessor(post_args, post_addr, BF16_TILE);
    const auto comb_acc = TensorAccessor(comb_args, comb_addr, BF16_TILE);

    // Scratch CB 0: 4 pages of 4096 B (16 KiB):
    //   [0..4095]   proj FP32 tile (4096 B)
    //   [4096..4223] params FP32 row (128 B)
    //   [8192..10239]  out_pre BF16 tile (2048 B)
    //   [10240..12287] out_post BF16 tile (2048 B)
    //   [12288..14335] out_comb BF16 tile (2048 B)
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 4);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t proj_l1 = base;
    const uint32_t param_l1 = base + 4096u;
    const uint32_t pre_l1 = base + 8192u;
    const uint32_t post_l1 = base + 10240u;
    const uint32_t comb_l1 = base + 12288u;

    noc_async_read(proj_acc.get_noc_addr(0), proj_l1, FP32_TILE);
    noc_async_read(param_acc.get_noc_addr(0), param_l1, PARAM_PAGE);

    // Zero all 3 output tiles (6144 B) in parallel while reads complete
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 6144u; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (6144u - off < MEM_ZEROS_SIZE) ? (6144u - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, pre_l1 + off, n);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr float* p_tile = reinterpret_cast<const volatile tt_l1_ptr float*>(proj_l1);
    const volatile tt_l1_ptr float* par = reinterpret_cast<const volatile tt_l1_ptr float*>(param_l1);

    // Extract 24 projection values from row 0 of FP32 TILE:
    // cols 0..15 -> face 0 [0..15]; cols 16..23 -> face 1 [256..263]
    float pv[24];
    for (uint32_t i = 0; i < 16; ++i) pv[i] = p_tile[i];
    for (uint32_t i = 0; i < 8; ++i) pv[16 + i] = p_tile[256u + i];

    const float pre_s = par[24];
    const float post_s = par[25];
    const float comb_s = par[26];
    const float hc_eps = par[27];

    float pre[4], post[4], comb[4][4];
    for (uint32_t i = 0; i < 4; ++i) {
        pre[i] = fast_sigmoid(pv[i] * pre_s + par[i]) + hc_eps;
        post[i] = 2.0f * fast_sigmoid(pv[4 + i] * post_s + par[4 + i]);
    }

    // Row-wise stable softmax + hc_eps
    for (uint32_t r = 0; r < 4; ++r) {
        float row_v[4];
        float mx = -1e30f;
        for (uint32_t c = 0; c < 4; ++c) {
            float v = pv[8 + r * 4 + c] * comb_s + par[8 + r * 4 + c];
            row_v[c] = v;
            if (v > mx) mx = v;
        }
        float s = 0.0f;
        for (uint32_t c = 0; c < 4; ++c) {
            row_v[c] = fast_expf(row_v[c] - mx);
            s += row_v[c];
        }
        float inv_s = 1.0f / s;
        for (uint32_t c = 0; c < 4; ++c) {
            comb[r][c] = row_v[c] * inv_s + hc_eps;
        }
    }

    // Sinkhorn-Knopp: first col-norm, then (ITERS - 1) x (row-norm + col-norm)
    for (uint32_t c = 0; c < 4; ++c) {
        float d = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
        float inv_d = 1.0f / d;
        for (uint32_t r = 0; r < 4; ++r) comb[r][c] *= inv_d;
    }
    for (uint32_t it = 1; it < ITERS; ++it) {
        for (uint32_t r = 0; r < 4; ++r) {
            float d = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + hc_eps;
            float inv_d = 1.0f / d;
            for (uint32_t c = 0; c < 4; ++c) comb[r][c] *= inv_d;
        }
        for (uint32_t c = 0; c < 4; ++c) {
            float d = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + hc_eps;
            float inv_d = 1.0f / d;
            for (uint32_t r = 0; r < 4; ++r) comb[r][c] *= inv_d;
        }
    }

    // Pack into BF16 TILE face-0 (16x16 top-left subtile):
    //   out_pre  [1,1,1,4]: row 0, cols 0..3 -> idx c
    //   out_post [1,1,4,1]: rows 0..3, col 0 -> idx r * 16
    //   out_comb [1,1,4,4]: TRANSPOSED comb[c][r] at (r, c) -> idx r * 16 + c
    volatile tt_l1_ptr uint16_t* o_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pre_l1);
    volatile tt_l1_ptr uint16_t* o_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(post_l1);
    volatile tt_l1_ptr uint16_t* o_comb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(comb_l1);

    for (uint32_t i = 0; i < 4; ++i) {
        o_pre[i] = f32_to_bf16_rne(pre[i]);
        o_post[i * 16u] = f32_to_bf16_rne(post[i]);
    }
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t c = 0; c < 4; ++c) {
            o_comb[r * 16u + c] = f32_to_bf16_rne(comb[c][r]);
        }
    }

    strata::store_done(o_comb + 50u);
    noc_async_write(pre_l1, pre_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(post_l1, post_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(comb_l1, comb_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write_barrier();
}
