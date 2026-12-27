// SPDX-License-Identifier: Apache-2.0
// bh_glm53_mhc_inject.cpp: 16-core fused 4-stream mHC residual inject for GLM-5.3-Flash decode (H=4096).
// Replaces 3 TT-NN ops (2 matmuls + add) with 1 trace-safe BRISC kernel.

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

inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t T_PER_CORE = 8u;
    constexpr uint32_t BF_TILE = 2048u;
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t b_addr = get_arg_val<uint32_t>(a++);
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cid = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto b_acc = TensorAccessor(b_args, b_addr, BF_TILE);
    const auto p_acc = TensorAccessor(p_args, p_addr, 128u);
    const auto o_acc = TensorAccessor(o_args, o_addr, BF_TILE);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Scratch CB 0: 13 pages of 4096 B (52 KiB):
    //   [0     .. 16384)  8 tiles hyper_in
    //   [16384 .. 32768)  8 tiles branch_in
    //   [32768 .. 49152)  8 tiles hyper_out
    //   [49152 .. 49280)  128 B mhc_pack (post[4], comb_t[4][4])
    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 13);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t h_l1 = base;
    const uint32_t b_l1 = base + 16384u;
    const uint32_t o_l1 = base + 32768u;
    const uint32_t p_l1 = base + 49152u;

    noc_async_read(p_acc.get_noc_addr(0), p_l1, 128u);
    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        const uint32_t gt = cid * T_PER_CORE + lt;
        noc_async_read_page(gt, h_acc, h_l1 + lt * BF_TILE);
        noc_async_read_page(gt, b_acc, b_l1 + lt * BF_TILE);
    }
    for (uint32_t off = 0; off < T_PER_CORE * BF_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (T_PER_CORE * BF_TILE - off < MEM_ZEROS_SIZE) ? (T_PER_CORE * BF_TILE - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, o_l1 + off, n);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr float* pk = reinterpret_cast<const volatile tt_l1_ptr float*>(p_l1);
    float post[4];
    float ct[4][4];
    for (uint32_t r = 0; r < 4u; ++r) {
        post[r] = pk[r];
        for (uint32_t c = 0; c < 4u; ++c) ct[r][c] = pk[4u + r * 4u + c];
    }

    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        const volatile tt_l1_ptr uint16_t* ht = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(h_l1 + lt * BF_TILE);
        const volatile tt_l1_ptr uint16_t* bt = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(b_l1 + lt * BF_TILE);
        volatile tt_l1_ptr uint16_t* ot = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(o_l1 + lt * BF_TILE);
#pragma GCC unroll 8
        for (uint32_t col = 0; col < 16u; ++col) {
            const float h00 = bf16_to_f32(ht[col]);
            const float h10 = bf16_to_f32(ht[16u + col]);
            const float h20 = bf16_to_f32(ht[32u + col]);
            const float h30 = bf16_to_f32(ht[48u + col]);
            const float br0 = bf16_to_f32(bt[col]);

            const float h01 = bf16_to_f32(ht[256u + col]);
            const float h11 = bf16_to_f32(ht[272u + col]);
            const float h21 = bf16_to_f32(ht[288u + col]);
            const float h31 = bf16_to_f32(ht[304u + col]);
            const float br1 = bf16_to_f32(bt[256u + col]);

            for (uint32_t r = 0; r < 4u; ++r) {
                const float y0 = post[r] * br0 + ct[r][0] * h00 + ct[r][1] * h10 + ct[r][2] * h20 + ct[r][3] * h30;
                const float y1 = post[r] * br1 + ct[r][0] * h01 + ct[r][1] * h11 + ct[r][2] * h21 + ct[r][3] * h31;
                ot[r * 16u + col] = f32_to_bf16_rne(y0);
                ot[256u + r * 16u + col] = f32_to_bf16_rne(y1);
            }
        }
    }
    // The inner stream loop ends at row 3 in the right face.
    strata::store_done(o_l1 + (T_PER_CORE - 1u) * BF_TILE + 512u + 3u * 32u + 28u);
    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        noc_async_write_page(cid * T_PER_CORE + lt, o_acc, o_l1 + lt * BF_TILE);
    }
    noc_async_write_barrier();
}
