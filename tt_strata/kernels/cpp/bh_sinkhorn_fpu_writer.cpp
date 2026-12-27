// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// 0-semaphore 1-core NCRISC Writer: reads SFPU sigmoid/exp tiles + runs ZERO-DIV LUT32 NR Q3.29 Sinkhorn!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "strata_store_done.h"

namespace {
inline uint32_t f32_to_u32(float x) { union { float f; uint32_t u; } v; v.f = x; return v.u; }
inline float u32_to_f32(uint32_t u) { union { float f; uint32_t u; } v; v.u = u; return v.f; }
inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline uint16_t q29_to_bf16_rne(uint32_t x) {
    if (x == 0u) return 0u;
    int lz = __builtin_clz(x);
    int exp_unb = (31 - lz) - 29;
    uint32_t norm = x << lz;
    uint32_t mant7 = (norm >> 24) & 0x7Fu;
    uint32_t rem = norm & 0xFFFFFFu;
    if (rem > 0x800000u || (rem == 0x800000u && (mant7 & 1u))) {
        mant7 += 1u;
        if (mant7 >= 128u) { mant7 = 0u; exp_unb += 1; }
    }
    return static_cast<uint16_t>((static_cast<uint32_t>(exp_unb + 127) << 7) | mant7);
}
inline uint32_t q29_div_recip(uint32_t d, int& sh_out) {
    static constexpr uint32_t kLut[32] = {
        0x7E07E07Eu, 0x7A44C6B0u, 0x76B981DBu, 0x73615A24u,
        0x70381C0Eu, 0x6D3A06D4u, 0x6A63BD82u, 0x67B23A54u,
        0x6522C3F3u, 0x62B2E43Eu, 0x60606060u, 0x5E293206u,
        0x5C0B8170u, 0x5A05A05Au, 0x58160581u, 0x563B48C2u,
        0x54741FACu, 0x52BF5A81u, 0x511BE196u, 0x4F88B2F4u,
        0x4E04E04Eu, 0x4C8F8D29u, 0x4B27ED36u, 0x49CD42E2u,
        0x487EDE05u, 0x473C1AB7u, 0x46046046u, 0x44D72045u,
        0x43B3D5B0u, 0x429A042Au, 0x4189374Cu, 0x40810204u,
    };
    int sh = __builtin_clz(d);
    uint32_t dn = d << sh;
    sh_out = 32 - sh;
    uint32_t x = kLut[(dn >> 26) & 31u];
    uint32_t prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    prod = static_cast<uint32_t>((static_cast<uint64_t>(dn) * x) >> 32);
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * (0x80000000u - prod)) >> 30);
    return (x + 1u) >> 1;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t ITERS = get_compile_time_arg_val(0);
    constexpr auto pre_args = TensorAccessorArgs<1>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t pre_addr = get_arg_val<uint32_t>(a++);
    const uint32_t post_addr = get_arg_val<uint32_t>(a++);
    const uint32_t comb_addr = get_arg_val<uint32_t>(a++);
    const float hc_eps = u32_to_f32(get_arg_val<uint32_t>(a++));

    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_sig = 21, cb_exp = 22, cb_out = 23;

    const auto pre_acc = TensorAccessor(pre_args, pre_addr, BF16_TILE);
    const auto post_acc = TensorAccessor(post_args, post_addr, BF16_TILE);
    const auto comb_acc = TensorAccessor(comb_args, comb_addr, BF16_TILE);

    // Zero 3 BF16 output tiles while TRISC runs!
    cb_reserve_back(cb_out, 3);
    const uint32_t out_base = get_write_ptr(cb_out);
    const uint32_t pre_l1 = out_base;
    const uint32_t post_l1 = out_base + BF16_TILE;
    const uint32_t comb_l1 = out_base + 2u * BF16_TILE;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < 3u * BF16_TILE; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (3u * BF16_TILE - off < MEM_ZEROS_SIZE) ? (3u * BF16_TILE - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, out_base + off, n);
    }

    cb_wait_front(cb_sig, 1);
    cb_wait_front(cb_exp, 1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t lsig = get_read_ptr(cb_sig);
    const uint32_t lexp = get_read_ptr(cb_exp);
    const float* sig0 = reinterpret_cast<const float*>(lsig);
    const float* exp0 = reinterpret_cast<const float*>(lexp);         // cols 8..15 -> Face 0 [8..15]
    const float* exp1 = reinterpret_cast<const float*>(lexp + 1024u); // cols 16..23 -> Face 1 [0..7]

    volatile tt_l1_ptr uint16_t* o_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pre_l1);
    volatile tt_l1_ptr uint16_t* o_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(post_l1);
    for (uint32_t i = 0; i < 4u; ++i) {
        o_pre[i] = f32_to_bf16_rne(sig0[i] + hc_eps);
        o_post[i * 16u] = f32_to_bf16_rne(2.0f * sig0[4u + i]);
    }

    // Convert 4x4 exp_comb -> Q3.29 row-normalized + eps_q!
    constexpr float Q29_SCALE = 536870912.0f;
    const uint32_t eps_q = static_cast<uint32_t>(hc_eps * Q29_SCALE + 0.5f);
    uint32_t cq[4][4];
    for (uint32_t r = 0; r < 4u; ++r) {
        const float* er = (r < 2u) ? (exp0 + 8u + r * 4u) : (exp1 + (r - 2u) * 4u);
        const float e0 = er[0], e1 = er[1], e2 = er[2], e3 = er[3];
        const float inv_s = Q29_SCALE / (e0 + e1 + e2 + e3);
        cq[r][0] = static_cast<uint32_t>(e0 * inv_s + 0.5f) + eps_q;
        cq[r][1] = static_cast<uint32_t>(e1 * inv_s + 0.5f) + eps_q;
        cq[r][2] = static_cast<uint32_t>(e2 * inv_s + 0.5f) + eps_q;
        cq[r][3] = static_cast<uint32_t>(e3 * inv_s + 0.5f) + eps_q;
    }
    cb_pop_front(cb_sig, 1);
    cb_pop_front(cb_exp, 1);

    // ZERO-DIV Q3.29 Sinkhorn-Knopp!
    for (uint32_t c = 0; c < 4u; ++c) {
        uint32_t d = cq[0][c] + cq[1][c] + cq[2][c] + cq[3][c] + eps_q;
        int sh;
        uint32_t inv_q = q29_div_recip(d, sh);
        for (uint32_t r = 0; r < 4u; ++r)
            cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
    }
    for (uint32_t it = 1; it < ITERS; ++it) {
        for (uint32_t r = 0; r < 4u; ++r) {
            uint32_t d = cq[r][0] + cq[r][1] + cq[r][2] + cq[r][3] + eps_q;
            int sh;
            uint32_t inv_q = q29_div_recip(d, sh);
            for (uint32_t c = 0; c < 4u; ++c)
                cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
        }
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t d = cq[0][c] + cq[1][c] + cq[2][c] + cq[3][c] + eps_q;
            int sh;
            uint32_t inv_q = q29_div_recip(d, sh);
            for (uint32_t r = 0; r < 4u; ++r)
                cq[r][c] = static_cast<uint32_t>((static_cast<uint64_t>(cq[r][c]) * inv_q) >> sh);
        }
    }

    volatile tt_l1_ptr uint16_t* o_comb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(comb_l1);
    for (uint32_t r = 0; r < 4u; ++r) {
        for (uint32_t c = 0; c < 4u; ++c) {
            o_comb[r * 16u + c] = q29_to_bf16_rne(cq[c][r]);
        }
    }

    strata::store_done(o_comb + 50u);
    noc_async_write(pre_l1, pre_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(post_l1, post_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write(comb_l1, comb_acc.get_noc_addr(0), BF16_TILE);
    noc_async_write_barrier();
}
