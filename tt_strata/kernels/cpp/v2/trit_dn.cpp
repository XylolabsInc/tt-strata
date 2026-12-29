// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Down projection fragments, spliced by the versioned Python adapter.

// @trit {"kernel":"dn","name":"reader_support","left":"#include \"strata_cb_order.h\"\n","right":"#if (STRATA_CB_","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"dn","name":"reader_codecs","left":"                const uint32_t lo_tail_base = wbase + N_FULL16 * bank_cols * U32_TILE;\n","right":"                if (codec == CODEC_S2K) {\n","size":0}
                if (codec == strata_trit::CODEC_S15_5TRIT_T) {
                    strata_trit::read_columns<IT>(bank, wbase, bank_cols, col_in_bank, ncols, 0, IT, vc);
                } else
// @end-trit

// @trit {"kernel":"dn","name":"writer_trit_io","left":"            noc_async_read_set_trid(0);\n","right":"        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {\n","size":0}
        } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            // The reader owns all code transfers. Retire the output below.
// @end-trit

// @trit {"kernel":"dn","name":"compute_support","left":"#include \"strata_compat.h\"\n","right":"#include \"api/compute/eltwise_unary/eltwise_unary.h\"\n","size":0}
// @trit-support
// @end-trit

// @trit {"kernel":"dn","name":"compute_codecs","left":"            has_bfp4 = true;\n","right":"        } else if (codec == CODEC_S15 || codec == CODEC_S15_5TRIT) {\n","size":0}
        } else if (codec == strata_trit::CODEC_S15_5TRIT_T) {
            cb_wait_front(cb_xs, IT);
            cb_reserve_back(cb_d, ncols);
            for (uint32_t c = 0; c < ncols; ++c) {
                strata_trit::decode_column<IT, IT, cb_xs, cb_d>(col_in_bank + c, 0, IT, c);
            }
            cb_push_back(cb_d, ncols);
            sm_ops::pop(cb_xs, IT);
            smdn_c::accum_ds(ncols, has_strata);
            has_strata = true;
// @end-trit
