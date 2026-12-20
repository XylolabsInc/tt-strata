// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Ultra-fast AVX-friendly MXFP4 unpack + FWHT-128 + H_rot-LDLQ G=128 quantizer (S15_5TRIT / S2K / S3K)
// using exact O(N log N) original-space FWHT H-weighted scale solver + bit-exact Blackhole bank packers.

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static const float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float ue8m0_to_f32(uint8_t s) {
    if (s == 0) return 5.8774717541114375e-39f;
    if (s == 255) return 0.0f;
    uint32_t bits = ((uint32_t)s) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline void unpack_mxfp4_block128(const uint8_t *w64, const uint8_t *sc4, float *dst128) {
    for (int g = 0; g < 4; ++g) {
        float sc = ue8m0_to_f32(sc4[g]);
        const uint8_t *wb = w64 + (g << 4);
        float *out = dst128 + (g << 5);
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = wb[i];
            out[(i << 1)]     = E2M1_LUT[byte & 0x0F] * sc;
            out[(i << 1) + 1] = E2M1_LUT[byte >> 4] * sc;
        }
    }
}

static inline void fwht128_inplace(float * restrict x) {
    for (int len = 1; len < 128; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

// Exact O(N log N) H-weighted scale solver using H_rot = H128 (diag(var) + mu mu^T) H128 + damp * I:
//   H128 * w_rot == w_raw (already known before FWHT!), u_v = H128 * v (1 FWHT call!).
//   w_rot^T H_rot v = sum_i var[i] * w_raw[i] * u_v[i] + (mu^T w_raw)*(mu^T u_v) + damp * (w_rot^T v)
//   v^T H_rot v     = sum_i var[i] * u_v[i]^2          + (mu^T u_v)^2           + damp * (v^T v)
static inline float solve_h_scale_fast(
    const float * restrict w_raw,
    const float * restrict w_rot,
    const float * restrict v,
    const float * restrict var_b,
    const float * restrict mu_b,
    float damp_b,
    float fallback
) {
    float uv[128];
    memcpy(uv, v, 128 * sizeof(float));
    fwht128_inplace(uv);

    float num_var = 0.0f, den_var = 0.0f;
    float dot_mw = 0.0f, dot_mv = 0.0f;
    float dot_wv = 0.0f, dot_vv = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float vi = var_b[i];
        float uvi = uv[i];
        float wri = w_raw[i];
        num_var += vi * wri * uvi;
        den_var += vi * uvi * uvi;
        dot_mw += mu_b[i] * wri;
        dot_mv += mu_b[i] * uvi;
        dot_wv += w_rot[i] * v[i];
        dot_vv += v[i] * v[i];
    }
    float num = num_var + dot_mw * dot_mv + damp_b * dot_wv;
    float den = den_var + dot_mv * dot_mv + damp_b * dot_vv;
    if (den > 1e-12f && num > 1e-12f) {
        float s = num / den;
        if (s > 1e-8f) return s;
    }
    return fallback;
}

static inline void rtn_hscale_s15_block128(
    const float * restrict w_raw,
    const float * restrict w_rot,
    const float * restrict var_b,
    const float * restrict mu_b,
    float damp_b,
    int8_t * restrict q_out,
    uint16_t * restrict sc_bf16_out
) {
    float mean_abs = 0.0f;
    for (int i = 0; i < 128; ++i) mean_abs += fabsf(w_rot[i]);
    float s = mean_abs * (1.45f / 128.0f);
    if (s < 1e-8f) s = 1e-8f;
    for (int it = 0; it < 4; ++it) {
        float thr = 0.5f * s;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float aw = fabsf(w_rot[i]);
            if (aw > thr) { num += aw; den += 1.0f; }
        }
        if (den > 0.5f) {
            float sn = num / den;
            s = (sn > 1e-8f) ? sn : 1e-8f;
        }
    }
    float thr = 0.5f * s;
    float v[128];
    for (int i = 0; i < 128; ++i) {
        float wi = w_rot[i];
        int8_t qi = (wi > thr) ? (int8_t)1 : ((wi < -thr) ? (int8_t)-1 : (int8_t)0);
        q_out[i] = qi;
        v[i] = (float)qi;
    }
    s = solve_h_scale_fast(w_raw, w_rot, v, var_b, mu_b, damp_b, s);
    *sc_bf16_out = f32_to_bf16_rne(s);
}

static inline void ldlq_s15_block128(
    const float * restrict w_raw,
    const float * restrict w_rot,
    const float * restrict U,
    const float * restrict var_b,
    const float * restrict mu_b,
    float damp_b,
    int8_t * restrict q_out,
    uint16_t * restrict sc_bf16_out
) {
    float mean_abs = 0.0f;
    for (int i = 0; i < 128; ++i) mean_abs += fabsf(w_rot[i]);
    float s = mean_abs * (1.45f / 128.0f);
    if (s < 1e-8f) s = 1e-8f;
    for (int it = 0; it < 4; ++it) {
        float thr = 0.5f * s;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float aw = fabsf(w_rot[i]);
            if (aw > thr) { num += aw; den += 1.0f; }
        }
        if (den > 0.5f) {
            float sn = num / den;
            s = (sn > 1e-8f) ? sn : 1e-8f;
        }
    }

    float work[128];
    float v[128];
    memcpy(work, w_rot, 128 * sizeof(float));
    float thr = 0.5f * s;
    for (int j = 0; j < 128; ++j) {
        float wj = work[j];
        int8_t qj = (wj > thr) ? (int8_t)1 : ((wj < -thr) ? (int8_t)-1 : (int8_t)0);
        q_out[j] = qj;
        v[j] = (float)qj;
        const float * restrict uj = U + j * 128;
        float err = (wj - v[j] * s) * uj[j]; // uj[j] stores 1.0f / U[j,j] pre-inverted!
        for (int k = j + 1; k < 128; ++k) {
            work[k] -= err * uj[k];
        }
    }
    s = solve_h_scale_fast(w_raw, w_rot, v, var_b, mu_b, damp_b, s);
    *sc_bf16_out = f32_to_bf16_rne(s);
}

static inline void ldlq_sk_block128(
    const float * restrict w_raw,
    const float * restrict w_rot,
    const float * restrict U,
    const float * restrict var_b,
    const float * restrict mu_b,
    float damp_b,
    int codec,
    int8_t * restrict q_out,
    uint16_t * restrict sc_bf16_out
) {
    const float levels = (codec == 2) ? 3.0f : 7.0f;
    const float half = 0.5f * levels;

    float amax = 1e-8f;
    for (int i = 0; i < 128; ++i) {
        float a = fabsf(w_rot[i]);
        if (a > amax) amax = a;
    }
    float eff = amax / half;
    for (int it = 0; it < 4; ++it) {
        float inv_e = 1.0f / eff;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float b = nearbyintf(w_rot[i] * inv_e + half);
            if (b < 0.0f) b = 0.0f;
            if (b > levels) b = levels;
            float vv = b - half;
            num += w_rot[i] * vv;
            den += vv * vv;
        }
        if (den > 1e-8f) {
            float en = num / den;
            if (en > 1e-8f) eff = en;
        }
    }

    float work[128];
    float v[128];
    memcpy(work, w_rot, 128 * sizeof(float));
    float inv_e = 1.0f / eff;
    for (int j = 0; j < 128; ++j) {
        float wj = work[j];
        float b = nearbyintf(wj * inv_e + half);
        if (b < 0.0f) b = 0.0f;
        if (b > levels) b = levels;
        q_out[j] = (int8_t)((int)b);
        v[j] = b - half;
        const float * restrict uj = U + j * 128;
        float err = (wj - v[j] * eff) * uj[j]; // pre-inverted diag!
        for (int k = j + 1; k < 128; ++k) {
            work[k] -= err * uj[k];
        }
    }
    eff = solve_h_scale_fast(w_raw, w_rot, v, var_b, mu_b, damp_b, eff);
    *sc_bf16_out = f32_to_bf16_rne(0.5f * eff);
}

void mxfp4_fwht128_quant_g128(
    const uint8_t *w_u8,
    const uint8_t *sc_u8,
    int rows,
    int cols,
    int codec,           // 4=S15_5TRIT, 2=S2K, 3=S3K
    int use_ldlq,        // 1=full H_rot-LDLQ, 0=fast RTN + exact H-weighted scale (S15 only)
    const float *U_all,  // [cols/128, 128, 128] (with diagonal pre-inverted 1/U[j,j]), NULL if use_ldlq==0
    const float *var_all,// [cols/128, 128]
    const float *mu_all, // [cols/128, 128]
    const float *damp_all,// [cols/128]
    int8_t *q_out,
    uint16_t *sc_bf16_out
) {
    const int n128 = cols >> 7;
    const int row_w = cols >> 1;
    const int row_s = cols >> 5;
    float w_raw[128];
    float w_rot[128];
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rw = w_u8 + (size_t)r * (size_t)row_w;
        const uint8_t *rs = sc_u8 + (size_t)r * (size_t)row_s;
        int8_t *rq = q_out + (size_t)r * (size_t)cols;
        uint16_t *rsc = sc_bf16_out + (size_t)r * (size_t)n128;
        for (int blk = 0; blk < n128; ++blk) {
            unpack_mxfp4_block128(rw + (blk << 6), rs + (blk << 2), w_raw);
            memcpy(w_rot, w_raw, 128 * sizeof(float));
            fwht128_inplace(w_rot);
            const float *vb = var_all + (size_t)blk * 128u;
            const float *mb = mu_all + (size_t)blk * 128u;
            const float db = damp_all[blk];
            if (codec == 4) {
                if (use_ldlq) {
                    const float *Ub = U_all + (size_t)blk * 16384u;
                    ldlq_s15_block128(w_raw, w_rot, Ub, vb, mb, db, rq + (blk << 7), rsc + blk);
                } else {
                    rtn_hscale_s15_block128(w_raw, w_rot, vb, mb, db, rq + (blk << 7), rsc + blk);
                }
            } else {
                const float *Ub = U_all + (size_t)blk * 16384u;
                ldlq_sk_block128(w_raw, w_rot, Ub, vb, mb, db, codec, rq + (blk << 7), rsc + blk);
            }
        }
    }
}

static inline void rtn_lloyd_s15_block128(const float * restrict w_rot, int8_t * restrict q_out, uint16_t * restrict sc_bf16_out) {
    float mean_abs = 0.0f;
    for (int i = 0; i < 128; ++i) mean_abs += fabsf(w_rot[i]);
    float s = mean_abs * (1.45f / 128.0f);
    if (s < 1e-8f) s = 1e-8f;
    for (int it = 0; it < 6; ++it) {
        float thr = 0.5f * s;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float aw = fabsf(w_rot[i]);
            if (aw > thr) { num += aw; den += 1.0f; }
        }
        if (den > 0.5f) {
            float sn = num / den;
            s = (sn > 1e-8f) ? sn : 1e-8f;
        }
    }
    float thr = 0.5f * s;
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float wi = w_rot[i];
        int8_t qi = (wi > thr) ? (int8_t)1 : ((wi < -thr) ? (int8_t)-1 : (int8_t)0);
        q_out[i] = qi;
        if (qi != 0) { num += wi * (float)qi; den += 1.0f; }
    }
    if (den > 0.5f && num > 1e-8f) s = num / den;
    *sc_bf16_out = f32_to_bf16_rne(s);
}

static inline void rtn_lloyd_sk_block128(const float * restrict w_rot, int codec, int8_t * restrict q_out, uint16_t * restrict sc_bf16_out) {
    const float levels = (codec == 2) ? 3.0f : 7.0f;
    const float half = 0.5f * levels;
    float amax = 1e-8f;
    for (int i = 0; i < 128; ++i) {
        float a = fabsf(w_rot[i]);
        if (a > amax) amax = a;
    }
    float eff = amax / half;
    for (int it = 0; it < 6; ++it) {
        float inv_e = 1.0f / eff;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float b = nearbyintf(w_rot[i] * inv_e + half);
            if (b < 0.0f) b = 0.0f;
            if (b > levels) b = levels;
            float vv = b - half;
            num += w_rot[i] * vv;
            den += vv * vv;
        }
        if (den > 1e-8f) {
            float en = num / den;
            if (en > 1e-8f) eff = en;
        }
    }
    float inv_e = 1.0f / eff;
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float b = nearbyintf(w_rot[i] * inv_e + half);
        if (b < 0.0f) b = 0.0f;
        if (b > levels) b = levels;
        q_out[i] = (int8_t)((int)b);
        float vv = b - half;
        num += w_rot[i] * vv;
        den += vv * vv;
    }
    if (den > 1e-8f && num > 1e-8f) eff = num / den;
    *sc_bf16_out = f32_to_bf16_rne(0.5f * eff);
}

// Fast FP8 E4M3FN block-[128,128] unpack + FWHT-128 + G=128 Lloyd-Max quantizer (S15_5TRIT / S2K / S3K).
void fp8_b128_fwht128_quant_g128(
    const uint8_t *w_u8,
    const float *sc_inv,
    const float *fp8_lut256,
    int rows,
    int cols,
    int codec,
    int8_t *q_out,
    uint16_t *sc_bf16_out
) {
    const int n128 = cols >> 7;
    float w_rot[128];
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rw = w_u8 + (size_t)r * (size_t)cols;
        const float *rs = sc_inv + (size_t)(r >> 7) * (size_t)n128;
        int8_t *rq = q_out + (size_t)r * (size_t)cols;
        uint16_t *rsc = sc_bf16_out + (size_t)r * (size_t)n128;
        for (int blk = 0; blk < n128; ++blk) {
            const float sc = rs[blk];
            const uint8_t *src = rw + (blk << 7);
            for (int i = 0; i < 128; ++i) w_rot[i] = fp8_lut256[src[i]] * sc;
            fwht128_inplace(w_rot);
            if (codec == 4) {
                rtn_lloyd_s15_block128(w_rot, rq + (blk << 7), rsc + blk);
            } else {
                rtn_lloyd_sk_block128(w_rot, codec, rq + (blk << 7), rsc + blk);
            }
        }
    }
}

// Bit-exact C replica of tensix_format.pack_s15_5trit_tiles(trits_kn):
// Packs all 1024 face-order trits contiguously (+1 trailing pad trit=1) into 205 bytes + 3 zero pad bytes.
void pack_s15_5trit_tiles_kn(
    const int8_t *trits_kn,
    int K,
    int N,
    uint8_t *out_tiles
) {
    const int kt = K >> 5;
    const int nt = N >> 5;
    for (int kti = 0; kti < kt; ++kti) {
        const int r0 = kti << 5;
        for (int nti = 0; nti < nt; ++nti) {
            const int c0 = nti << 5;
            uint8_t *dst = out_tiles + ((size_t)kti * (size_t)nt + (size_t)nti) * 208u;
            uint8_t tbuf[1025];
            int idx = 0;
            for (int f = 0; f < 4; ++f) {
                const int fr = (f >> 1) << 4;
                const int fc = (f & 1) << 4;
                for (int r = 0; r < 16; ++r) {
                    const int8_t *src = trits_kn + (size_t)(r0 + fr + r) * (size_t)N + (c0 + fc);
                    for (int c = 0; c < 16; ++c) {
                        tbuf[idx++] = (uint8_t)(src[c] + 1);
                    }
                }
            }
            tbuf[1024] = 1;
            for (int g = 0; g < 205; ++g) {
                const uint8_t *p = tbuf + g * 5;
                dst[g] = (uint8_t)(p[0] + 3u * p[1] + 9u * p[2] + 27u * p[3] + 81u * p[4]);
            }
            dst[205] = 0;
            dst[206] = 0;
            dst[207] = 0;
        }
    }
}

// Bit-exact C replica of tensix_format.pack_strata_bank_codes
void pack_strata_bank_codes_c(
    const int8_t *bits_kn,
    int K,
    int N_tot,
    int col0_tiles,
    int bnc,
    int codec,
    uint32_t *w_out,
    uint32_t *h_out
) {
    const int kt = K >> 5;
    const int n_full16 = kt >> 4;
    const int rem16 = kt & 15;
    const int n_full32 = kt >> 5;
    const int has_half16 = n_full16 & 1;

    for (int q = 0; q < n_full16; ++q) {
        for (int c = 0; c < bnc; ++c) {
            uint32_t *dst = w_out + ((size_t)q * (size_t)bnc + (size_t)c) * 1024u;
            memset(dst, 0, 1024u * sizeof(uint32_t));
            const int nc0 = (col0_tiles + c) << 5;
            for (int j = 0; j < 16; ++j) {
                const int r0 = (q * 16 + j) << 5;
                const uint32_t sh = (uint32_t)(2 * j);
                int idx = 0;
                for (int fr = 0; fr < 2; ++fr) {
                    for (int fc = 0; fc < 2; ++fc) {
                        const int rb = r0 + (fr << 4);
                        const int cb = nc0 + (fc << 4);
                        for (int r = 0; r < 16; ++r) {
                            const int8_t *src = bits_kn + (size_t)(rb + r) * (size_t)N_tot + cb;
                            for (int cc = 0; cc < 16; ++cc) {
                                dst[idx++] |= ((uint32_t)(src[cc] & 3)) << sh;
                            }
                        }
                    }
                }
            }
        }
    }

    if (rem16 > 0) {
        const int c_per_lo = 16 / rem16;
        const int n_lo_tail = (bnc + c_per_lo - 1) / c_per_lo;
        uint32_t *tail_base = w_out + (size_t)n_full16 * (size_t)bnc * 1024u;
        memset(tail_base, 0, (size_t)n_lo_tail * 1024u * sizeof(uint32_t));
        const int k_base = n_full16 * 16;
        for (int c = 0; c < bnc; ++c) {
            const int t = c / c_per_lo;
            const int k0 = (c % c_per_lo) * rem16;
            uint32_t *dst = tail_base + (size_t)t * 1024u;
            const int nc0 = (col0_tiles + c) << 5;
            for (int j = 0; j < rem16; ++j) {
                const int r0 = (k_base + j) << 5;
                const uint32_t sh = (uint32_t)(2 * (k0 + j));
                int idx = 0;
                for (int fr = 0; fr < 2; ++fr) {
                    for (int fc = 0; fc < 2; ++fc) {
                        const int rb = r0 + (fr << 4);
                        const int cb = nc0 + (fc << 4);
                        for (int r = 0; r < 16; ++r) {
                            const int8_t *src = bits_kn + (size_t)(rb + r) * (size_t)N_tot + cb;
                            for (int cc = 0; cc < 16; ++cc) {
                                dst[idx++] |= ((uint32_t)(src[cc] & 3)) << sh;
                            }
                        }
                    }
                }
            }
        }
    }

    if (codec != 3) return;

    size_t h_tile_off = 0;
    for (int q = 0; q < n_full32; ++q) {
        for (int c = 0; c < bnc; ++c) {
            uint32_t *dst = h_out + (h_tile_off + (size_t)q * (size_t)bnc + (size_t)c) * 1024u;
            memset(dst, 0, 1024u * sizeof(uint32_t));
            const int nc0 = (col0_tiles + c) << 5;
            for (int j = 0; j < 32; ++j) {
                const int r0 = (q * 32 + j) << 5;
                int idx = 0;
                for (int fr = 0; fr < 2; ++fr) {
                    for (int fc = 0; fc < 2; ++fc) {
                        const int rb = r0 + (fr << 4);
                        const int cb = nc0 + (fc << 4);
                        for (int r = 0; r < 16; ++r) {
                            const int8_t *src = bits_kn + (size_t)(rb + r) * (size_t)N_tot + cb;
                            for (int cc = 0; cc < 16; ++cc) {
                                dst[idx++] |= ((uint32_t)((src[cc] >> 2) & 1)) << (uint32_t)j;
                            }
                        }
                    }
                }
            }
        }
    }
    h_tile_off += (size_t)n_full32 * (size_t)bnc;

    if (has_half16) {
        const int n_half = (bnc + 1) / 2;
        uint32_t *half_base = h_out + h_tile_off * 1024u;
        memset(half_base, 0, (size_t)n_half * 1024u * sizeof(uint32_t));
        const int k_base = n_full32 * 32;
        for (int c = 0; c < bnc; ++c) {
            const int t = c >> 1;
            const int h0 = (c & 1) * 16;
            uint32_t *dst = half_base + (size_t)t * 1024u;
            const int nc0 = (col0_tiles + c) << 5;
            for (int j = 0; j < 16; ++j) {
                const int r0 = (k_base + j) << 5;
                const uint32_t sh = (uint32_t)(h0 + j);
                int idx = 0;
                for (int fr = 0; fr < 2; ++fr) {
                    for (int fc = 0; fc < 2; ++fc) {
                        const int rb = r0 + (fr << 4);
                        const int cb = nc0 + (fc << 4);
                        for (int r = 0; r < 16; ++r) {
                            const int8_t *src = bits_kn + (size_t)(rb + r) * (size_t)N_tot + cb;
                            for (int cc = 0; cc < 16; ++cc) {
                                dst[idx++] |= ((uint32_t)((src[cc] >> 2) & 1)) << sh;
                            }
                        }
                    }
                }
            }
        }
        h_tile_off += (size_t)n_half;
    }

    if (rem16 > 0) {
        const int c_per_hi = 32 / rem16;
        const int n_hi_tail = (bnc + c_per_hi - 1) / c_per_hi;
        uint32_t *tail_base = h_out + h_tile_off * 1024u;
        memset(tail_base, 0, (size_t)n_hi_tail * 1024u * sizeof(uint32_t));
        const int k_base = n_full16 * 16;
        for (int c = 0; c < bnc; ++c) {
            const int t = c / c_per_hi;
            const int h0 = (c % c_per_hi) * rem16;
            uint32_t *dst = tail_base + (size_t)t * 1024u;
            const int nc0 = (col0_tiles + c) << 5;
            for (int j = 0; j < rem16; ++j) {
                const int r0 = (k_base + j) << 5;
                const uint32_t sh = (uint32_t)(h0 + j);
                int idx = 0;
                for (int fr = 0; fr < 2; ++fr) {
                    for (int fc = 0; fc < 2; ++fc) {
                        const int rb = r0 + (fr << 4);
                        const int cb = nc0 + (fc << 4);
                        for (int r = 0; r < 16; ++r) {
                            const int8_t *src = bits_kn + (size_t)(rb + r) * (size_t)N_tot + cb;
                            for (int cc = 0; cc < 16; ++cc) {
                                dst[idx++] |= ((uint32_t)((src[cc] >> 2) & 1)) << sh;
                            }
                        }
                    }
                }
            }
        }
    }
}
