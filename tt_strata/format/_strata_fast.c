// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Cache-resident OCP MXFP4 unpack + FWHT-128 + 4-iteration Strata S2_K / S3_K quantizer.
// Matches tt_strata.format.tensix_format.{fwht128, quantize_to_strata_codes} numerically.

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static const float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static inline float ue8m0_to_f32(uint8_t s) {
    if (s == 0) return 5.8774717541114375e-39f; // 2^-127 exact OCP UE8M0
    if (s == 255) return 0.0f;
    uint32_t bits = ((uint32_t)s) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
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

void unpack_mxfp4_f32(
    const uint8_t *w_u8,  // [rows, cols / 2]
    const uint8_t *sc_u8, // [rows, cols / 32]
    int rows,
    int cols,
    float *out_f32        // [rows, cols]
) {
    const int n32 = cols >> 5;
    const int row_w = cols >> 1;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rw = w_u8 + (size_t)r * (size_t)row_w;
        const uint8_t *rs = sc_u8 + (size_t)r * (size_t)n32;
        float *ro = out_f32 + (size_t)r * (size_t)cols;
        for (int g = 0; g < n32; ++g) {
            float sc = ue8m0_to_f32(rs[g]);
            const uint8_t *wb = rw + (g << 4);
            float *dst = ro + (g << 5);
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = wb[i];
                dst[(i << 1)]     = E2M1_LUT[byte & 0x0F] * sc;
                dst[(i << 1) + 1] = E2M1_LUT[byte >> 4] * sc;
            }
        }
    }
}

static inline void fwht128_inplace(float *x) {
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
    for (int i = 0; i < 128; ++i) {
        x[i] *= inv_sqrt128;
    }
}

static inline float round_ties_even(float x) {
    return nearbyintf(x);
}

static inline void quant_group64(
    const float *w,
    int codec, // 2 = CODEC_S2K, 3 = CODEC_S3K
    int8_t *q_out,
    float *scale_out
) {
    const float levels = (codec == 2) ? 3.0f : 7.0f;
    const float half = 0.5f * levels;

    float amax = 1e-8f;
    for (int i = 0; i < 64; ++i) {
        float a = fabsf(w[i]);
        if (a > amax) amax = a;
    }
    float eff = amax / half;

    for (int it = 0; it < 4; ++it) {
        float inv_eff = 1.0f / eff;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float b = round_ties_even(w[i] * inv_eff + half);
            if (b < 0.0f) b = 0.0f;
            if (b > levels) b = levels;
            float v = b - half;
            num += w[i] * v;
            den += v * v;
        }
        if (den < 1e-8f) den = 1e-8f;
        eff = num / den;
        if (eff < 1e-8f) eff = 1e-8f;
    }

    float inv_eff = 1.0f / eff;
    for (int i = 0; i < 64; ++i) {
        float b = round_ties_even(w[i] * inv_eff + half);
        if (b < 0.0f) b = 0.0f;
        if (b > levels) b = levels;
        q_out[i] = (int8_t)((int)b);
    }
    *scale_out = 0.5f * eff;
}

void fwht128_quant_strata_f32(
    const float *in_mat, // [rows, cols], cols % 128 == 0
    int rows,
    int cols,
    int codec,           // 2 = S2_K, 3 = S3_K
    int8_t *q_out,       // [rows, cols]
    float *sc_out        // [rows, cols / 64]
) {
    const int n128 = cols >> 7;
    const int n64 = cols >> 6;
    float buf[128];
    for (int r = 0; r < rows; ++r) {
        const float *row_in = in_mat + (size_t)r * (size_t)cols;
        int8_t *row_q = q_out + (size_t)r * (size_t)cols;
        float *row_sc = sc_out + (size_t)r * (size_t)n64;
        for (int blk = 0; blk < n128; ++blk) {
            const float *src = row_in + (blk << 7);
            for (int i = 0; i < 128; ++i) buf[i] = src[i];
            fwht128_inplace(buf);
            quant_group64(buf, codec, row_q + (blk << 7), row_sc + (blk << 1));
            quant_group64(buf + 64, codec, row_q + (blk << 7) + 64, row_sc + (blk << 1) + 1);
        }
    }
}

void mxfp4_fwht128_quant_strata(
    const uint8_t *w_u8,  // [rows, cols / 2] contiguous
    const uint8_t *sc_u8, // [rows, cols / 32] contiguous
    int rows,
    int cols,             // cols % 128 == 0
    int codec,            // 2 = S2_K, 3 = S3_K
    int8_t *q_out,        // [rows, cols]
    float *sc_out         // [rows, cols / 64]
) {
    const int n128 = cols >> 7;
    const int n64 = cols >> 6;
    const int row_w = cols >> 1;
    const int row_s = cols >> 5;
    float buf[128];
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rw = w_u8 + (size_t)r * (size_t)row_w;
        const uint8_t *rs = sc_u8 + (size_t)r * (size_t)row_s;
        int8_t *row_q = q_out + (size_t)r * (size_t)cols;
        float *row_sc = sc_out + (size_t)r * (size_t)n64;
        for (int blk = 0; blk < n128; ++blk) {
            unpack_mxfp4_block128(rw + (blk << 6), rs + (blk << 2), buf);
            fwht128_inplace(buf);
            quant_group64(buf, codec, row_q + (blk << 7), row_sc + (blk << 1));
            quant_group64(buf + 64, codec, row_q + (blk << 7) + 64, row_sc + (blk << 1) + 1);
        }
    }
}
