// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Batched gate/up and down fragments, spliced by the versioned Python adapter.

// @trit {"kernel":"gu_mckp_batch","name":"reader_support","left":"#include \"strata_cb_order.h\"\n","right":"#if (STRATA_CB_","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"gu_mckp_batch","name":"reader_codecs","left":"                    }\n                }\n","right":"            } else if (codec == CODEC_S15_5TRIT) {\n                if (!lut_ready) {\n","size":0}
            } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
                strata_trit::read_columns<KT>(bank, wbase, bcols, col_off, cols, 0, KT, vc);
// @end-trit

// @trit {"kernel":"gu_mckp_batch","name":"compute_support","left":"#include \"strata_compat.h\"\n","right":"#include \"api/compute/eltwise_unary/eltwise_unary.h\"\n","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"gu_mckp_batch","name":"compute_codecs","left":"                    }\n                }\n","right":"            } else if (codec == CODEC_S15_5TRIT) {\n                for (uint32_t c = 0; c < cols; ++c) {\n","size":0}
            } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
                static_assert(KT % 20u != 12u, "five-trit GU compute only receives column parity");
                // The stock GU prologue's silu_tile_init sets the zero-increment address modifier 7.
                for (uint32_t c = 0; c < cols; ++c) {
                    uint32_t front_end = 0;
                    for (uint32_t q = 0; q < N_FULL16; ++q) {
                        strata_trit::prefill_block<KT, cb_wu_s15>(c, q, front_end);
                        smoe_mc::scale_and_mm_16<KT, NC_FIXED, GT, cb_wu_s15>(q, c, q > 0u);
                    }
                }
// @end-trit

// @trit {"kernel":"dn_mckp_batch","name":"reader_support","left":"#include \"strata_cb_order.h\"\n","right":"#if (STRATA_CB_","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"dn_mckp_batch","name":"reader_codecs","left":"                }\n            }\n","right":"        } else if (codec == CODEC_S15_5TRIT) {\n            if (!lut_ready) {\n","size":0}
        } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            strata_trit::read_columns<IT>(bank, wbase, bcols, coff, ncols, 0, IT, vc);
// @end-trit

// @trit {"kernel":"dn_mckp_batch","name":"compute_support","left":"#include \"strata_compat.h\"\n","right":"\n","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"dn_mckp_batch","name":"compute_sfpu_state","left":"    if (n_buckets == 0u || ncols == 0u) return;\n\n","right":"    for (uint32_t b = 0; b < n_buckets; ++b) {\n        cb_wait_front(cb_meta, 1);\n","size":0}
    static_assert(strata_trit::code_cb == cb_code && strata_trit::code_step == 3);
    static_assert(cb_wu_s15 == 13);
    // The raw SFPU instructions use modifier 7 for zero address increments.
    MATH((ckernel::addr_mod_t{}.set(ckernel::ADDR_MOD_7)));

// @end-trit

// @trit {"kernel":"dn_mckp_batch","name":"compute_codecs","left":"                }\n            }\n","right":"        } else if (codec == CODEC_S15_5TRIT) {\n            for (uint32_t c = 0; c < ncols; ++c) {\n","size":0}
        } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            for (uint32_t c = 0; c < ncols; ++c) {
                uint32_t front_end = 0;
                for (uint32_t q = 0; q < N_FULL16; ++q) {
                    strata_trit::prefill_block<IT, cb_wu_s15>(coff + c, q, front_end);
                    smdn_mc::scale_and_mm_16<IT, MAX_NC, GT, cb_wu_s15>(q, c, q > 0u);
                }
                if constexpr (REM16 == 8u) {
                    strata_trit::prefill_block<IT, cb_wu_s15>(coff + c, N_FULL16, front_end);
                    smdn_mc::scale_and_mm_8<IT, MAX_NC, GT, cb_wu_s15>(N_FULL16, c, N_FULL16 > 0u);
                }
            }
// @end-trit
