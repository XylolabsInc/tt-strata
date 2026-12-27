// SPDX-License-Identifier: Apache-2.0
// bh_glm53_mhc_collapse.cpp: 16-core fused RMSNorm + fn_t projection + Sinkhorn-20 + 4-stream collapse
// for GLM-5.3-Flash decode (H=4096, hc_mult=4). Replaces 15 TT-NN ops with 1 single trace-safe op!

#include <cstdint>

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;
constexpr uint32_t T_PER_CORE = 8;   // 128 width tiles / 16 cores = 8 tiles/core (256 cols)
constexpr uint32_t K_PER_CORE = 32;  // 4 streams * 8 tiles = 32 k-tiles/core
constexpr uint32_t NCORES = 16;

constexpr uint32_t cb_h = 0;      // 8 BF16 tiles of hyper_4xh (Reader -> Writer)
constexpr uint32_t cb_x = 1;      // 32 BF16 tiles of flattened rows (Reader -> Compute)
constexpr uint32_t cb_fn = 2;     // 32 BF16 tiles of fn_sh (Reader -> Compute)
constexpr uint32_t cb_proj = 3;   // 1 FP32 tile partial proj[0..23] (Compute -> Writer)
constexpr uint32_t cb_sq = 4;     // 1 page (64B) holding part_sq float (Reader -> Writer)
constexpr uint32_t cb_red = 5;    // 1 page (4096B): [0..2048) 16*128B gather, [2048..2176) params, [2176..2240) pre bcast, [2240..2368) pack/tx
constexpr uint32_t cb_out = 6;    // 8 BF16 tiles collapsed output staging (Writer)

#if !defined(MHC_COL_COMPUTE)
#include "api/dataflow/dataflow_api.h"
#include "strata_cb_order.h"
#include "strata_store_done.h"

namespace mhc_col {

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

inline float fast_rsqrtf(float x) {
    uint32_t i = f32_to_u32(x);
    i = 0x5f3759dfu - (i >> 1);
    float y = u32_to_f32(i);
    const float x2 = 0.5f * x;
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    return y;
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

inline void zero_l1(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace mhc_col
#endif

// ============================================================================
// 1. Reader (BRISC)
// ============================================================================
#if defined(MHC_COL_READER)

void kernel_main() {
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto fn_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t fn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cid = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);
    const auto fn_acc = TensorAccessor(fn_args, fn_addr, BF_TILE);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_h, T_PER_CORE);
    cb_reserve_back(cb_x, K_PER_CORE);
    const uint32_t h_l1 = get_write_ptr(cb_h);
    const uint32_t x_l1 = get_write_ptr(cb_x);

    mhc_col::zero_l1(z, x_l1, K_PER_CORE * BF_TILE);
    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        noc_async_read_page(cid * T_PER_CORE + lt, h_acc, h_l1 + lt * BF_TILE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Unpack rows 0..3 of the 8 hyper tiles into cb_x[s * 8 + lt] row 0 + accumulate exact FP32 sum_sq!
    float part_sq = 0.0f;
    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t f0_off = s * 16u;
        const uint32_t f1_off = 256u + s * 16u;
        for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
            const volatile tt_l1_ptr uint16_t* ht = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(h_l1 + lt * BF_TILE);
            volatile tt_l1_ptr uint16_t* xt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(x_l1 + (s * T_PER_CORE + lt) * BF_TILE);
#pragma GCC unroll 8
            for (uint32_t col = 0; col < 16u; ++col) {
                uint16_t v0 = ht[f0_off + col];
                uint16_t v1 = ht[f1_off + col];
                xt[col] = v0;
                xt[256u + col] = v1;
                float fv0 = mhc_col::bf16_to_f32(v0);
                float fv1 = mhc_col::bf16_to_f32(v1);
                part_sq += fv0 * fv0 + fv1 * fv1;
            }
        }
    }
#if STRATA_CB_MHC_COLLAPSE_X
    strata::store_done(x_l1 + (K_PER_CORE - 1u) * BF_TILE + 540u);
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_h, T_PER_CORE);
    cb_push_back(cb_x, K_PER_CORE);

    cb_reserve_back(cb_sq, 1);
    reinterpret_cast<volatile tt_l1_ptr float*>(get_write_ptr(cb_sq))[0] = part_sq;
#if STRATA_CB_MHC_COLLAPSE_SQ
    strata::store_done(get_write_ptr(cb_sq));
#else
    asm volatile("fence" ::: "memory");
#endif
    cb_push_back(cb_sq, 1);

    // Stream 32 tiles of fn_sh for this core into cb_fn
    cb_reserve_back(cb_fn, K_PER_CORE);
    const uint32_t fn_l1 = get_write_ptr(cb_fn);
    for (uint32_t k = 0; k < K_PER_CORE; ++k) {
        noc_async_read_page(cid * K_PER_CORE + k, fn_acc, fn_l1 + k * BF_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_fn, K_PER_CORE);
}

// ============================================================================
// 2. Compute (TRISC)
// ============================================================================
#elif defined(MHC_COL_COMPUTE)

#include "strata_compat.h"

void kernel_main() {
    sm_ops::mm_init(cb_x, cb_fn, cb_proj, 1, 1, K_PER_CORE);
    cb_wait_front(cb_x, K_PER_CORE);
    cb_wait_front(cb_fn, K_PER_CORE);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K_PER_CORE; ++k) {
        matmul_block(cb_x, cb_fn, k, k, 0, 0, 1, 1, K_PER_CORE);
    }
    tile_regs_commit();
    cb_reserve_back(cb_proj, 1);
    tile_regs_wait();
    pack_tile(0, cb_proj);
    tile_regs_release();
    cb_push_back(cb_proj, 1);
    cb_pop_front(cb_x, K_PER_CORE);
    cb_pop_front(cb_fn, K_PER_CORE);
}

// ============================================================================
// 3. Writer (NCRISC)
// ============================================================================
#elif defined(MHC_COL_WRITER)

void kernel_main() {
    constexpr uint32_t ITERS = get_compile_time_arg_val(0);
    constexpr uint32_t RMS_EPS_BITS = get_compile_time_arg_val(1);
    constexpr auto param_args = TensorAccessorArgs<2>();
    constexpr auto col_args = TensorAccessorArgs<param_args.next_compile_time_args_offset()>();
    constexpr auto pack_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t param_addr = get_arg_val<uint32_t>(a++);
    const uint32_t col_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pack_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t c0_x = get_arg_val<uint32_t>(a++);
    const uint32_t c0_y = get_arg_val<uint32_t>(a++);
    // Core 0 receives all 16 cores' packed (noc_x << 16 | noc_y) next!

    const auto param_acc = TensorAccessor(param_args, param_addr, 128u);
    const auto col_acc = TensorAccessor(col_args, col_addr, BF_TILE);
    const auto pack_acc = TensorAccessor(pack_args, pack_addr, 128u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t gather_sem_addr = get_semaphore(0);
    const uint32_t bcast_sem_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* gather_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem_addr);
    volatile tt_l1_ptr uint32_t* bcast_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bcast_sem_addr);

    cb_reserve_back(cb_red, 1);
    const uint32_t red_base = get_write_ptr(cb_red);  // identical L1 addr on all 16 cores!
    const uint32_t param_l1 = red_base + 2048u;
    const uint32_t pre_l1 = red_base + 2176u;
    const uint32_t tx_l1 = red_base + 2240u;

    if (cid == 0u) {
        noc_async_read(param_acc.get_noc_addr(0), param_l1, 128u);
    }

    // Prepare output staging buffer (zeroed) while compute finishes
    cb_reserve_back(cb_out, T_PER_CORE);
    const uint32_t out_l1 = get_write_ptr(cb_out);
    mhc_col::zero_l1(z, out_l1, T_PER_CORE * BF_TILE);

    cb_wait_front(cb_sq, 1);
    const float part_sq = reinterpret_cast<const volatile tt_l1_ptr float*>(get_read_ptr(cb_sq))[0];
    cb_pop_front(cb_sq, 1);

    cb_wait_front(cb_proj, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr float* pt = reinterpret_cast<const volatile tt_l1_ptr float*>(get_read_ptr(cb_proj));

    volatile tt_l1_ptr float* tx = reinterpret_cast<volatile tt_l1_ptr float*>(tx_l1);
    tx[0] = part_sq;
    for (uint32_t i = 0; i < 16u; ++i) tx[1u + i] = pt[i];
    for (uint32_t i = 0; i < 8u; ++i) tx[17u + i] = pt[256u + i];
    strata::store_done(tx + 24u);
    cb_pop_front(cb_proj, 1);

    // Send 128B partial (part_sq, proj[0..23]) to Core 0's red_base + cid * 128!
    const uint64_t dst_slot = get_noc_addr(c0_x, c0_y, red_base + cid * 128u);
    noc_async_write(tx_l1, dst_slot, 128u);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, gather_sem_addr), 1u);

    if (cid == 0u) {
        noc_async_read_barrier();
        noc_semaphore_wait(gather_sem, NCORES);
        noc_semaphore_set(gather_sem, 0u);
        invalidate_l1_cache();

        float sum_sq = 0.0f;
        float proj[24];
        for (uint32_t i = 0; i < 24u; ++i) proj[i] = 0.0f;
        for (uint32_t c = 0; c < NCORES; ++c) {
            const volatile tt_l1_ptr float* slot = reinterpret_cast<const volatile tt_l1_ptr float*>(red_base + c * 128u);
            sum_sq += slot[0];
            for (uint32_t i = 0; i < 24u; ++i) proj[i] += slot[1u + i];
        }

        const float rms_eps = mhc_col::u32_to_f32(RMS_EPS_BITS);
        const float inv_rms = mhc_col::fast_rsqrtf(sum_sq * (1.0f / 16384.0f) + rms_eps);
        float pv[24];
        for (uint32_t i = 0; i < 24u; ++i) pv[i] = proj[i] * inv_rms;

        const volatile tt_l1_ptr float* par = reinterpret_cast<const volatile tt_l1_ptr float*>(param_l1);
        const float pre_s = par[24];
        const float post_s = par[25];
        const float comb_s = par[26];
        const float hc_eps = par[27];

        float pre[4], post[4], comb[4][4];
        for (uint32_t i = 0; i < 4u; ++i) {
            pre[i] = mhc_col::fast_sigmoid(pv[i] * pre_s + par[i]) + hc_eps;
            post[i] = 2.0f * mhc_col::fast_sigmoid(pv[4u + i] * post_s + par[4u + i]);
        }
        for (uint32_t r = 0; r < 4u; ++r) {
            float rv[4];
            float mx = -1e30f;
            for (uint32_t c = 0; c < 4u; ++c) {
                float v = pv[8u + r * 4u + c] * comb_s + par[8u + r * 4u + c];
                rv[c] = v;
                if (v > mx) mx = v;
            }
            float s = 0.0f;
            for (uint32_t c = 0; c < 4u; ++c) {
                rv[c] = mhc_col::fast_expf(rv[c] - mx);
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

        // Write mhc_pack [post(4), comb_t(16)] to DRAM!
        volatile tt_l1_ptr float* pk = reinterpret_cast<volatile tt_l1_ptr float*>(tx_l1);
        for (uint32_t i = 0; i < 4u; ++i) pk[i] = post[i];
        for (uint32_t r = 0; r < 4u; ++r) {
            for (uint32_t c = 0; c < 4u; ++c) {
                pk[4u + r * 4u + c] = comb[c][r];
            }
        }
        volatile tt_l1_ptr float* pb = reinterpret_cast<volatile tt_l1_ptr float*>(pre_l1);
        for (uint32_t i = 0; i < 4u; ++i) pb[i] = pre[i];
        strata::store_done(pb + 3u);

        noc_async_write(tx_l1, pack_acc.get_noc_addr(0), 128u);
        for (uint32_t c = 1u; c < NCORES; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(a + c);
            const uint32_t cx = xy >> 16;
            const uint32_t cy = xy & 0xFFFFu;
            noc_async_write(pre_l1, get_noc_addr(cx, cy, pre_l1), 64u);
        }
        noc_async_write_barrier();
        for (uint32_t c = 1u; c < NCORES; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(a + c);
            const uint32_t cx = xy >> 16;
            const uint32_t cy = xy & 0xFFFFu;
            noc_semaphore_inc(get_noc_addr(cx, cy, bcast_sem_addr), 1u);
        }
    } else {
        noc_async_read_barrier();
        noc_semaphore_wait(bcast_sem, 1u);
        noc_semaphore_set(bcast_sem, 0u);
        invalidate_l1_cache();
    }

    const volatile tt_l1_ptr float* pb = reinterpret_cast<const volatile tt_l1_ptr float*>(pre_l1);
    const float p0 = pb[0], p1 = pb[1], p2 = pb[2], p3 = pb[3];

    // Collapse 8 local tiles right from L1 cb_h -> cb_out -> DRAM!
    cb_wait_front(cb_h, T_PER_CORE);
    const uint32_t h_l1 = get_read_ptr(cb_h);
    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        const volatile tt_l1_ptr uint16_t* ht = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(h_l1 + lt * BF_TILE);
        volatile tt_l1_ptr uint16_t* ot = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + lt * BF_TILE);
#pragma GCC unroll 8
        for (uint32_t col = 0; col < 16u; ++col) {
            float v0 = p0 * mhc_col::bf16_to_f32(ht[col])
                     + p1 * mhc_col::bf16_to_f32(ht[16u + col])
                     + p2 * mhc_col::bf16_to_f32(ht[32u + col])
                     + p3 * mhc_col::bf16_to_f32(ht[48u + col]);
            float v1 = p0 * mhc_col::bf16_to_f32(ht[256u + col])
                     + p1 * mhc_col::bf16_to_f32(ht[272u + col])
                     + p2 * mhc_col::bf16_to_f32(ht[288u + col])
                     + p3 * mhc_col::bf16_to_f32(ht[304u + col]);
            ot[col] = mhc_col::f32_to_bf16_rne(v0);
            ot[256u + col] = mhc_col::f32_to_bf16_rne(v1);
        }
    }
    strata::store_done(out_l1 + (T_PER_CORE - 1u) * BF_TILE + 540u);
    for (uint32_t lt = 0; lt < T_PER_CORE; ++lt) {
        noc_async_write_page(cid * T_PER_CORE + lt, col_acc, out_l1 + lt * BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_h, T_PER_CORE);
}

#endif
