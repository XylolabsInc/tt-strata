# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check same-tile handovers with every independently selectable read-back enabled."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import os
import re
import runpy
from unittest.mock import patch

from test_kernel_noc_store_order import COMMENTS, CPP, compact, kernel_paths

PACKER_FILES = {
    "bh_nemo_rows_compute.cpp",
    "bh_head_rms_compute.cpp",
    "bh_nemo_proj_compute.cpp",
    "bh_wide_read_norm_compute.cpp",
    "bh_gated_add_pack_compute.cpp",
    "bh_clamped_swiglu_compute.cpp",
    "bh_gdn_gates_sfpu_compute.cpp",
    "bh_gdp_conv_compute.cpp",
    "bh_gdp_l1_compute.cpp",
    "bh_nemo_qk_l2_compute.cpp",
    "nemo_qkvg_compute.cpp",
    "bh_gdp_step_compute.cpp",
    "bh_glimmer_norm_compute.cpp",
    "bh_glm53_stream_prepare_compute.cpp",
    "bh_kda_1pass_compute.cpp",
    "bh_kda_gnorm_compute.cpp",
    "bh_kda_step_compute.cpp",
    "bh_mhc_mix_compute.cpp",
    "bh_mhc_proj_partial_compute.cpp",
    "bh_rar_v2_compute.cpp",
    "bh_reduce_add_rmsnorm_compute.cpp",
    "bh_sinkhorn_fpu_compute.cpp",
    "bh_wide_compute.cpp",
    "fast_rmsnorm_compute.cpp",
    "trit_dn.cpp",
}
PACKER_ROLES = {
    "glimmer_norm.cpp": ("GLIMMER_COMPUTE",),
    "glimmer_reduce.cpp": ("GLIMMER_COMPUTE",),
    "glimmer_projection.cpp": ("GLIMMER_COMPUTE",),
    "bh_ds_fused_attn.cpp": ("STRATA_DS_ATTN_COMPUTE",),
    "bh_fabric_reduce4.cpp": ("STRATA_FAB_COMPUTE", "STRATA_FAB_AR_ROW_COMPUTE"),
    "strata_moe_dn_mckp_split_batch.cpp": ("STRATA_BMDNS_COMPUTE",),
    "bh_glm53_mhc_collapse.cpp": ("MHC_COL_COMPUTE",),
    "bh_group_router_logits.cpp": ("STRATA_GRL_COMPUTE",),
    "bh_router_partial.cpp": ("STRATA_RP_COMPUTE",),
    "bh_mla_prep_pack.cpp": ("STRATA_MLA_QROPE_COMPUTE", "STRATA_MLA_KV_COMPUTE"),
    "bh_moe_scatter_mm.cpp": ("STRATA_SCATTER_MM_COMPUTE",),
    "strata_fwht128.cpp": ("STRATA_FWHT_COMPUTE",),
    "strata_moe_dn.cpp": ("STRATA_DN_COMPUTE",),
    "strata_moe_dn_bfp4_batch.cpp": ("STRATA_BDN_COMPUTE",),
    "strata_moe_dn_mckp_batch.cpp": ("STRATA_BMDN_COMPUTE",),
    "strata_moe_gu.cpp": ("STRATA_GU_COMPUTE",),
    "strata_moe_gu_bfp4_batch.cpp": ("STRATA_BGU_COMPUTE",),
    "strata_moe_gu_mckp_batch.cpp": ("STRATA_BMGU_COMPUTE",),
}
ROLE = re.compile(r"(?m)^#(?:if|elif) defined\(([A-Z0-9_]+_(?:READER|WRITER|COMPUTE))\)\s*$")
CALL = re.compile(r"\b(strata::store_done|cb_push_back)\s*\(")
SWITCH = re.compile(
    r"(?m)^#if (STRATA_CB_[A-Z0-9_]+)\n"
    r"(?P<enabled>[^#]*?)"
    r"(?:^#else\n[^#]*?)?^#endif$"
)
OFF_ONLY = re.compile(r"(?m)^#if !STRATA_CB_[A-Z0-9_]+\n[^#]*?^#endif$")
DEFAULT = re.compile(r"(?m)^#ifndef (STRATA_CB_[A-Z0-9_]+)\n#define \1 ([01])\n#endif$")
POLICY = CPP / "strata_cb_order.h"

# Keep the ordered publication and any producer prerequisite together.
GUARDED_FRAGMENTS = {
    "glimmer_norm.cpp": (
        "noc_async_read_barrier(); cb_push_back(x, 16);",
        "noc_async_read_barrier(); cb_push_back(gamma_cb, 16);",
        "strata::store_done(dst + 511); cb_push_back(expanded, 1);",
    ),
    "glimmer_reduce.cpp": ("noc_async_read_barrier(); cb_push_back(gathered, 4 * stripe);",),
    # Both input buffers use the same read barrier in read_input<cb>.
    "glimmer_projection.cpp": (
        "noc_async_read_barrier(); cb_push_back(cb_scale, scales);",
        "noc_async_read_barrier(); cb_push_back(cb_level, slots * 32);",
        "noc_async_read_barrier(); cb_push_back(cb, panel);",
    ),
    "bh_head_rms_reader.cpp": (
        """
        strata::store_done(ones + 511);
        noc_async_read_barrier();
        cb_push_back(0, 1);
        if constexpr (gated) {
            cb_push_back(1, 1);
            cb_push_back(2, 1);
        }
        cb_push_back(3, 1);
        """,
    ),
    "bh_glm53_stream_prepare_data.cpp": (
        # Only NoC reads populate these split-worker buffers.
        "noc_async_read_barrier(); cb_push_back(cb_hyper, span);",
        "noc_async_read_barrier(); cb_push_back(cb_fn, 4 * span);",
    ),
    "bh_kda_step_reader.cpp": (
        """
        strata::store_done(l_cs + 8u * 256u + 128u + 23u * sizeof(uint32_t));
        cb_push_back(cb_c, 3);
        cb_push_back(cb_win, 9);
        cb_push_back(cb_tap, 9);
        cb_push_back(cb_f, 4);
        cb_push_back(cb_dt, 4);
        cb_push_back(cb_ea, 4);
        cb_push_back(cb_b, 1);
        """,
    ),
    "bh_mhc_proj_partial_reader.cpp": (
        """
        if constexpr (HC * K_PER > 0u) {
            constexpr uint32_t last_row = HC * K_PER - 1u;
            constexpr uint32_t right_face = last_row < 16u ? 1u : 3u;
            strata::store_done(lhp + right_face * 512u + (last_row & 15u) * 32u + 28u);
        }
        cb_push_back(cb_hpack, 1);
        """,
    ),
    "bh_mhc_rms_flat_reader.cpp": (
        """
        if constexpr (HC * KT_H > 0u) {
            constexpr uint32_t last = HC * KT_H - 1u;
            if (last >= t0 && last - t0 < n_own) {
                strata::store_done(lx + (last - t0) * fmhc::BF_TILE + 540u);
            } else {
                constexpr uint32_t right_face = (last & 31u) < 16u ? 1u : 3u;
                strata::store_done(lp + (last >> 5) * fmhc::BF_TILE + right_face * 512u + (last & 15u) * 32u + 28u);
            }
        }
        cb_push_back(cb_pack, NP);
        cb_push_back(cb_xown, n_own);
        """,
    ),
    "bh_mla_prep_pack.cpp": (
        """
        if constexpr (L_TILES > 0u) {
            constexpr uint32_t last_row = L_TILES - 1u;
            constexpr uint32_t right_face = last_row < 16u ? 1u : 3u;
            strata::store_done(lw + right_face * 512u + (last_row & 15u) * 32u + 28u);
        }
        cb_push_back(cb_pack, 1);
        cb_push_back(cb_w, 1);
        """,
    ),
    "bh_rar_v2_writer.cpp": (
        """
        if (n_own > 0u) {
            const uint32_t last = r0 + n_own - 1u;
            const uint32_t right_face = last < 16u ? 1u : 3u;
            strata::store_done(lw + right_face * 512u + (last & 15u) * 32u + 28u);
        }
        cb_push_back(cb_w, 1);
        """,
    ),
    "bh_fabric_rar_v2_writer.cpp": (
        """
        if (n_own > 0u) {
            const uint32_t last = r0 + n_own - 1u;
            const uint32_t right_face = last < 16u ? 1u : 3u;
            strata::store_done(lw + right_face * 512u + (last & 15u) * 32u + 28u);
        }
        cb_push_back(cb_w, 1);
        """,
    ),
    "strata_code_pipe.h": (
        ((), """
            if constexpr (STORE_DONE) {
                strata::store_done(prev_done_addr);
            }
            cb_push_back(CB, STEP);
        """, 2),
    ),
    "bh_reduce_add_rmsnorm_reader.cpp": (
        """
        if (n_own > 0u) {
            const uint32_t last_base = HAS_RES ? lxo : lyo + (N_CHIPS - 1u) * nd * brar::BF_TILE;
            strata::store_done(last_base + brar::right_row_last_word(n_own - 1u));
        }
        cb_push_back(cb_yown, N_CHIPS * nd);
        if constexpr (HAS_RES) cb_push_back(cb_xown, nd);
        """,
        """
        if (n_own > 0u) {
            strata::store_done(lw + brar::right_row_last_word(n_own - 1u));
        } else if constexpr (KT > 0u) {
            const uint32_t last_base = HAS_RES ? lxa : lya + (N_CHIPS - 1u) * NP * brar::BF_TILE;
            strata::store_done(last_base + brar::right_row_last_word(KT - 1u));
        }
        cb_push_back(cb_yall, N_CHIPS * NP);
        if constexpr (HAS_RES) {
            cb_push_back(cb_xall, NP);
            cb_push_back(cb_xown, nd);
        }
        cb_push_back(cb_yown, N_CHIPS * nd);
        cb_push_back(cb_w, nd);
        """,
    ),
    "bh_sinkhorn_fpu_reader.cpp": (
        "if constexpr (N_PART > 0u) strata::store_done(dp1 + N_PART * 16u - 1u); cb_push_back(cb_part, 1);",
        "if constexpr (N_PART > 0u) strata::store_done(do0 + N_PART - 1u); cb_push_back(cb_one, 1);",
    ),
    "fast_rmsnorm_reader.cpp": (
        "if constexpr (KT > 0u) strata::store_done(lp + frms::right_row_last_word(KT - 1u)); cb_push_back(cb_pack, NP);",
        "if (n_own > 0u) strata::store_done(lx + frms::right_row_last_word(n_own - 1u)); cb_push_back(cb_xown, nd);",
        "if (n_own > 0u) strata::store_done(lw + frms::right_row_last_word(n_own - 1u)); cb_push_back(cb_w, nd);",
        """
        if (n_own > 0u) {
            constexpr uint32_t tile_bytes = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
            strata::store_done(lres + frms::right_row_last_word(n_own - 1u, tile_bytes));
        }
        cb_push_back(cb_res, nd);
        """,
    ),
    "strata_fwht128.cpp": (
        "if (n_blk > 0u) strata::store_done(in_ptr + 3u * BF_TILE + sfwht::row_off(n_blk - 1u) + 540u); cb_push_back(cb_in, 4);",
        "if (n_blk > 0u) strata::store_done(sxd_ptr + 3u * BF_TILE + sfwht::row_off(n_blk - 1u) + 540u); cb_push_back(cb_sxd, 4);",
    ),
    "strata_moe_dn.cpp": (
        "strata::store_done(o + 540u); } cb_push_back(cb_one, 1);",
        "strata::store_done(md + (K > 0u ? K + 3u : 0u)); } cb_push_back(cb_meta, 1);",
        (
            (
                "if (cols > 0u && r_act > 0u) { strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u); }",
            ),
            "smdn::unpack_compact_scales(scale_stg_l1, s_dst, ncols, R_ACT); } cb_push_back(cb_s, ncols);",
            2,
        ),
        (
            (
                "if (pages > 0u) strata::store_done(base + (pages - 1u) * BFP2_TB + 60u);",
                "if (need_s15) { smdn::init_bfp2_exponents(cb_w2, W2_PAGES); }",
            ),
            """
            if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                        } else {
                            noc_async_read_set_trid(3);
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                noc_async_read<BFP2_DB>(
                                    get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                            }
                            noc_async_read_barrier_with_trid(3);
                        }
                        cb_push_back(cb_w2, ntiles);
            """,
            1,
        ),
        (
            (
                "if (pages > 0u) strata::store_done(base + (pages - 1u) * BFP2_TB + 60u);",
                "if (need_s15) { smdn::init_bfp2_exponents(cb_w2b, W2_PAGES); }",
            ),
            """
            if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                        } else {
                            noc_async_read_set_trid(3);
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                noc_async_read<BFP2_DB>(
                                    get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                            }
                            noc_async_read_barrier_with_trid(3);
                        }
                        cb_push_back(cb_w2b, ntiles);
            """,
            1,
        ),
    ),
    "strata_moe_dn_mckp_batch.cpp": (
        (
            (
                "strata::store_done(dst_cb + (cols - 1u) * BF_TILE + right + (row & 15u) * 32u + 28u);",
            ),
            """
            smdn_m::unpack_compact_scales(scale_stg_l1, dst_pass, ncols, R_ACT_LAST);
                        } else {
                            smdn_m::read_dram_chunked(bank, sbase + pass_off + coff * BF_TILE, dst_pass, ncols * BF_TILE, vc);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_s, NP * MAX_NC);
            """,
            1,
        ),
    ),
    "strata_moe_gu.cpp": (
        ((), "strata::store_done(o + 540u); } cb_push_back(cb_one, 1);", 2),
        "strata::store_done(md + (n_units > 0u ? 4u * n_units + 3u : 1u)); } cb_push_back(cb_meta, 1);",
        ((), """
        if constexpr (KT > 0u) {
            constexpr uint32_t row = ((KT - 1u) % KT_PER_PASS) / GT;
            strata::store_done(xs_ptr + (KT - 1u) * BF_TILE + smoe::row_off(row) + 540u);
        }
        cb_push_back(cb_xs, KT);
        """, 2),
        (
            (
                "if (cols > 0u && r_act > 0u) { strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u); }",
            ),
            "smoe::unpack_compact_scales(stage0_l1, dst, cols, r_act); } cb_push_back(cb_s, NC);",
            1,
        ),
        (
            (
                "if (pages > 0u) strata::store_done(base + (pages - 1u) * BFP2_TB + 60u);",
                "if (need_s15) { smoe::init_bfp2_exponents(cb_w2, W2_PAGES); }",
            ),
            """
            if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                        } else {
                            noc_async_read_set_trid(3);
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                noc_async_read<BFP2_DB>(
                                    get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                            }
                            noc_async_read_barrier_with_trid(3);
                        }
                        cb_push_back(cb_w2, CB_STEP);
            """,
            1,
        ),
        (
            (
                "if (pages > 0u) strata::store_done(base + (pages - 1u) * BFP2_TB + 60u);",
                "if (need_s15) { smoe::init_bfp2_exponents(cb_w2b, W2_PAGES); }",
            ),
            """
            if (ntiles > 0u) strata::store_done(dst + ntiles * BFP2_TB - 4u);
                        } else {
                            noc_async_read_set_trid(3);
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                noc_async_read<BFP2_DB>(
                                    get_noc_addr(stg + t * BFP2_DB), dst + t * BFP2_TB + 64u, BFP2_DB, noc_index, vc);
                            }
                            noc_async_read_barrier_with_trid(3);
                        }
                        cb_push_back(cb_w2b, CB_STEP);
            """,
            1,
        ),
    ),
    "strata_moe_gu_bfp4_batch.cpp": (
        """
        if (m > 0u && KT > 0u) {
            strata::store_done(x_ptr + (KT - 1u) * BF_TILE + smoe_b::row_off(m - 1u) + 540u);
        }
        cb_push_back(cb_x, KT);
        """,
    ),
    "strata_moe_gu_mckp_batch.cpp": (
        """
        if (m > 0u && KT > 0u) {
            strata::store_done(x_ptr + (KT - 1u) * BF_TILE + smoe_m::row_off(m - 1u) + 540u);
        }
        cb_push_back(cb_x, KT);
        """,
        (
            (
                "if (cols > 0u && r_act > 0u) { strata::store_done(dst_cb + (cols - 1u) * BF_TILE + row_off(r_act - 1u) + 540u); }",
            ),
            """
            smoe_m::unpack_compact_scales(scale_stg_l1, dst_pass, cols, R_ACT_LAST);
                        } else {
                            const uint32_t src = sbase + pass_off + col_off * BF_TILE;
                            smoe_m::read_dram_chunked(bank, src, dst_pass, cols * BF_TILE, vc);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_s, NP * NC);
            """,
            1,
        ),
    ),
}

NOC = "A completed NoC read supplied the payload."
PACKER = "The packer wrote the payload."
EXCEPTIONS = {
    "bh_ds_fused_attn.cpp": ((NOC, ("cb_push_back(cb_kv,2)", "cb_push_back(cb_scores_c,1)")),),
    "bh_nemo_rows_reader.cpp": ((NOC, ("cb_push_back(0,count)",)),),
    "bh_nemo_row_reader.cpp": ((NOC, ("cb_push_back(3,4)",)),),
    "bh_nemo_pick_reader.cpp": ((NOC, ("cb_push_back(0,1)", "cb_push_back(1,1)")),),
    "bh_nemo_router_down_writer.cpp": ((NOC, ("cb_push_back(0,16)",)),),
    "bh_nemo_proj_reader.cpp": ((NOC, ("cb_push_back(1,n*16)",)),),
    "bh_nemo_dsa_writer.cpp": ((NOC, ("cb_push_back(0,16)",)),),
    "bh_glimmer_norm_data.cpp": (
        (NOC, (
            "cb_push_back(cb_y01,2*np)",
            "cb_push_back(cb_res,np)",
            "cb_push_back(cb_y23,2*np)",
            "cb_push_back(cb_post,np)",
            "cb_push_back(cb_pre,1)",
            # The tile-owned program: one page per core, pushed after its NoC reads and the read barrier.
            "cb_push_back(cb_y01,2)",
            "cb_push_back(cb_res,1)",
            "cb_push_back(cb_one,1)",
            "cb_push_back(cb_y23,2)",
            "cb_push_back(cb_post,1)",
            "cb_push_back(cb_pre,1)",
        )),
    ),
    "bh_fabric_mhc_inject_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_a,NA)",
            "cb_push_back(cb_h,NH)",
        )),
    ),
    "bh_fabric_rar_v2_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_y0,NP)",
            "cb_push_back(cb_y1,NP)",
            "cb_push_back(cb_y2,NP)",
            "cb_push_back(cb_y3,NP)",
            "cb_push_back(cb_x,NP)",
        )),
    ),
    "bh_fabric_reduce4.cpp": (
        (NOC, (
            "cb_push_back(cb_in,4u*t_cnt)",
            "cb_push_back(cb_res,t_cnt)",
            "cb_push_back(cb_in,4u*t_cnt)",
        )),
    ),
    "bh_nemo_rms_reader.cpp": ((NOC, ("cb_push_back(0,6)", "cb_push_back(1,1)")),),
    "bh_dn_reduce_reader.cpp": ((NOC, ("cb_push_back(6,10)", "cb_push_back(7,10)")),),
    "bh_wide_read_norm_data.cpp": (
        ("The writing branch ends with its own read-back.", (
            "cb_push_back(cb_s_in,num_streams)",
        )),
        ("The partial rows came by NoC and wait_ready reads the semaphore back.", (
            "cb_push_back(cb_mail,np)",
        )),
    ),
    "bh_sinkhorn_fpu_reader_n32.cpp": (
        ("The writing branch ends with its own read-back.", (
            "cb_push_back(cb_one,1)",
        )),
    ),
    "bh_gated_add_pack_reader.cpp": (
        ("The writing branch ends with its own read-back.", (
            "cb_push_back(cb_yr,1)",
            "cb_push_back(cb_sh,1)",
        )),
    ),
    "bh_gdn_ring_writer.cpp": (
        (NOC, (
            "cb_push_back(cb_S0,kv)",
            "cb_push_back(cb_oasm,Vt)",
        )),
    ),
    "strata_moe_dn_mckp_split_batch.cpp": (
        (NOC, (
            "cb_push_back(cb_h,IT)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
        )),
        ("NoC reads supply the payload, or unpack_compact_scales reads its writes back.", (
            "cb_push_back(cb_s,NP*NC_CHUNK)",
        )),
    ),
    "bh_kda_1pass_reader.cpp": (
        ("These same-tile handovers belong to the separate one-pass update.", (
            "cb_push_back(cb_c,3)",
            "cb_push_back(cb_win,12)",
            "cb_push_back(cb_b,1)",
        )),
        (NOC, (
            "cb_push_back(cb_tap,12)",
            "cb_push_back(cb_f,4)",
            "cb_push_back(cb_dt,4)",
            "cb_push_back(cb_ea,4)",
            "cb_push_back(cb_g,4)",
            "cb_push_back(cb_ow,4)",
        )),
    ),
    "bh_kda_1pass_writer.cpp": (
        (NOC, ("cb_push_back(cb_s0,4)",)),
    ),
    "bh_clamped_swiglu_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_g,1)",
            "cb_push_back(cb_u,1)",
        )),
    ),
    "bh_gdn_gates_sfpu_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_a,1)",
            "cb_push_back(cb_b,1)",
            "cb_push_back(cb_dt,1)",
            "cb_push_back(cb_an,1)",
        )),
    ),
    "bh_gdp_conv_reader.cpp": ((NOC, (
        "cb_push_back(0,8)", "cb_push_back(1,8)", "cb_push_back(5,1)", "cb_push_back(6,4)",
    )),),
    "nemo_qkvg_reader.cpp": ((NOC, ("cb_push_back(1,48)",)),),
    "nemo_qkvg_writer.cpp": ((NOC, ("cb_push_back(0,16)",)),),
    "bh_gdp_l1_reader.cpp": ((NOC, ("cb_push_back(4,12)", "cb_push_back(6,3)", "cb_push_back(3,4)")),),
    "bh_gdp_l1_writer.cpp": ((NOC, ("cb_push_back(0,4)",)),),
    "bh_gdp_step_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_const,1u)",
            "cb_push_back(cb_qscale,1u)",
            "cb_push_back(cb_tap,4u)",
            "cb_push_back(cb_gate,2u)",
            "cb_push_back(cb_norm_w,2u)",
        )),
    ),
    "bh_gdp_step_writer.cpp": (
        (NOC, ("cb_push_back(cb_s0,8u)",)),
    ),
    "bh_glm53_mhc_collapse.cpp": (
        (NOC, (
            "cb_push_back(cb_fn,K_PER_CORE)",
        )),
    ),
    "bh_glm53_stream_prepare_data.cpp": (
        ("The wrapper around the projection reader and its macro. It reads back per CB; CB 1 is filled by NoC reads.", (
            "cb_push_back(cb,pages)",
            "cb_push_back(cb,pages)",
        )),
        ("The other workers write the mailbox over the NoC, and wait_ready sees all of them first.", (
            "cb_push_back(cb_mail,4)",
        )),
    ),
    "bh_router_partial.cpp": ((NOC, ("cb_push_back(0,depth)", "cb_push_back(1,depth)")),),
    "bh_group_router_logits.cpp": (
        (NOC, (
            "cb_push_back(cb_logits,4)",
            "cb_push_back(cb_logits,1)",
            "cb_push_back(cb_bias,1)",
        )),
    ),
    "bh_kda_step_writer.cpp": (
        (NOC, (
            "cb_push_back(cb_s0,4)",
        )),
    ),
    "bh_mhc_mix_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_a,NA)",
            "cb_push_back(cb_h,NH)",
            "cb_push_back(cb_h,1)",
        )),
    ),
    "bh_mla_prep_pack.cpp": (
        (NOC, (
            "cb_push_back(cb_x0,1)",
            "cb_push_back(cb_x1,1)",
            "cb_push_back(cb_cos,1)",
            "cb_push_back(cb_sin,1)",
            "cb_push_back(cb_x0,1)",
            "cb_push_back(cb_x1,1)",
            "cb_push_back(cb_cos,1)",
            "cb_push_back(cb_sin,1)",
        )),
    ),
    "bh_moe_scatter_mm.cpp": (
        (NOC, (
            "cb_push_back(cb_y,K_GRP)",
        )),
    ),
    "bh_rar_v2_reader.cpp": (
        (NOC, (
            "cb_push_back(cb_y0,NP)",
            "cb_push_back(cb_y1,NP)",
            "cb_push_back(cb_x,NP)",
        )),
    ),
    "bh_rar_v2_writer.cpp": (
        (NOC, (
            "cb_push_back(cb_y2,NP)",
            "cb_push_back(cb_y3,NP)",
        )),
    ),
    "bh_wide_io.cpp": (
        (NOC, (
            "cb_push_back(0,count)",
        )),
    ),
    "glimmer_weight_stream.h": (
        (NOC, (
            "cb_push_back(cb_wu,Slot)",
        )),
    ),
    "bh_fabric_glimmer_norm_data.cpp": (
        (NOC, (
            "cb_push_back(cb_y01,2)",
            "cb_push_back(cb_y23,2)",
            "cb_push_back(cb_res,1)",
            "cb_push_back(cb_one,1)",
            "cb_push_back(cb_post,1)",
            "cb_push_back(cb_pre,1)",
        )),
    ),
    "q8_embedding.cpp": (
        ("The producer consumes its own scratch credit and no other core observes it.", (
            "cb_push_back(0,1)",
        )),
    ),
    "strata_fwht128.cpp": (
        (NOC, (
            "cb_push_back(cb_h128,16)",
        )),
    ),
    "strata_gu_tail.h": (
        (NOC, (
            "cb_push_back(cb_code,3)",
        )),
    ),
    "strata_moe_dn.cpp": (
        (NOC, (
            "cb_push_back(cb_wu,16)",
            "cb_push_back(cb_x,1)",
            "cb_push_back(cb_x,IT)",
            "cb_push_back(cb_xs,IT)",
            "cb_push_back(cb_xs,IT)",
            "cb_push_back(cb_w4,ntiles)",
            "cb_push_back(cb_w4,ntiles)",
            "cb_push_back(cb_w4,ntiles)",
            "cb_push_back(cb_w4,ntiles)",
            "cb_push_back(cb_w4b,ntiles)",
            "cb_push_back(cb_w4b,ntiles)",
            "cb_push_back(cb_w4b,ntiles)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_part,n_recv)",
        )),
    ),
    "strata_moe_dn_bfp4_batch.cpp": (
        (NOC, (
            "cb_push_back(cb_h,IT)",
            "cb_push_back(wcb,CB_STEP)",
        )),
    ),
    "strata_moe_dn_mckp_batch.cpp": (
        (NOC, (
            "cb_push_back(cb_h,IT)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
        )),
    ),
    "strata_moe_gu.cpp": (
        (NOC, (
            "cb_push_back(cb_xs,KT_PER_PASS)",
            "cb_push_back(cb_s,NC)",
            "cb_push_back(cb_wu,16u*batch)",
            "cb_push_back(cb_wu,wu_step)",
            "cb_push_back(cb_wu,wu_step)",
            "cb_push_back(cb_wu,wu_step)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,6)",
            "cb_push_back(cb_code,6)",
            "cb_push_back(cb_code2,3)",
        )),
        ("The writing branch ends with its own read-back.", (
            "cb_push_back(cb_meta,1)",
            "cb_push_back(cb_s,NC)",
            "cb_push_back(cb_w2,CB_STEP)",
            "cb_push_back(cb_xs,KT)",
            "cb_push_back(cb_w2b,CB_STEP)",
        )),
        (NOC, (
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_x,KT)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_w4b,CB_STEP)",
            "cb_push_back(cb_w4b,CB_STEP)",
            "cb_push_back(cb_w4b,CB_STEP)",
        )),
        (NOC, (
            "cb_push_back(cb_x,KT)",
            "cb_push_back(cb_xs,KT)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_w4,CB_STEP)",
            "cb_push_back(cb_w4b,CB_STEP)",
            "cb_push_back(cb_w4b,CB_STEP)",
            "cb_push_back(cb_w4b,CB_STEP)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
        )),
    ),
    "strata_moe_gu_bfp4_batch.cpp": (
        (NOC, (
            "cb_push_back(wcb,CB_STEP)",
            "cb_push_back(wcb,CB_STEP)",
        )),
    ),
    "strata_moe_gu_mckp_batch.cpp": (
        (NOC, (
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
            "cb_push_back(cb_code,3)",
        )),
    ),
    "trit_gu.cpp": (
        (NOC, ("cb_push_back(code_cb,code_step)",)),
        (PACKER, (
            "cb_push_back(decode_weights,Capacity)",
            "cb_push_back(Output,16)",
            "cb_push_back(cb_d,NC_FIXED)",
        )),
    ),
}


def enabled_source(path, switches, failures):
    source = COMMENTS.sub(lambda match: "\n" * match[0].count("\n"), path.read_text())

    def enable(match):
        name = match[1]
        body = match["enabled"]
        switches[name] += 1
        if "strata::store_done(" not in compact(body):
            failures.append(f"{path.name} has no read-back under {name}")
        return body

    forced = OFF_ONLY.sub("", SWITCH.sub(enable, source))
    if re.search(r"^#if STRATA_CB_", forced, re.MULTILINE):
        failures.append(f"{path.name} has an unrecognized handover switch")
    return forced


def calls(source):
    for match in CALL.finditer(source):
        name = match[1]
        depth = 1
        end = match.end()
        while depth:
            depth += (source[end] == "(") - (source[end] == ")")
            end += 1
        yield name, match.start(), end, compact(source[match.start():end])


def sections(source):
    start, role = 0, None
    for match in ROLE.finditer(source):
        yield role, start, source[start:match.start()]
        start, role = match.end(), match[1]
    yield role, start, source[start:]


def checked_fragments(name, source, failures):
    result = set()
    for rule in GUARDED_FRAGMENTS.get(name, ()):
        required, fragment, count = ((), rule, 1) if isinstance(rule, str) else rule
        missing = [prerequisite for prerequisite in required if source.count(compact(prerequisite)) != 1]
        pattern = compact(fragment)
        matches = list(re.finditer(re.escape(pattern), source))
        if missing or len(matches) != count:
            failures.append(f"{name} needs the read-back sequence {pattern}")
            continue
        for match in matches:
            for name, start, _, _ in calls(pattern):
                if name == "cb_push_back":
                    result.add(match.start() + start)
    return result



def test_cb_publications_are_ordered_when_enabled():
    failures = []
    switches = Counter()
    defaults = Counter(name for name, _ in DEFAULT.findall(POLICY.read_text())) if POLICY.is_file() else Counter()
    for path in kernel_paths():
        if "release017" in path.relative_to(CPP).parts:
            # verify_off.py compares the released copies with the base.
            continue
        if "candidate" in path.relative_to(CPP).parts:
            # Candidate handovers belong to their feature branches.
            continue
        source = enabled_source(path, switches, failures)
        positions = [i for i, char in enumerate(source) if not char.isspace()]
        covered = {positions[i] for i in checked_fragments(path.name, compact(source), failures)}
        exceptions = Counter(call for _, group in EXCEPTIONS.get(path.name, ()) for call in group)
        for role, offset, body in sections(source):
            packer = path.name in PACKER_FILES or role in PACKER_ROLES.get(path.name, ())
            if packer and re.search(r"\b(?:get_write_ptr|tt_l1_ptr)\b", body):
                failures.append(f"{path.name} {role or ''} needs a packer exception review")
            release_end = None
            for name, start, end, call in calls(body):
                before = body[:start].rstrip()
                after = body[end:].lstrip()
                statement_end = len(body) - len(after) + 1 if after.startswith(";") else None
                if name == "strata::store_done":
                    release_end = statement_end if not before or before[-1] in ";{}" else None
                elif start + offset in covered or (release_end is not None and not body[release_end:start].strip()):
                    release_end = statement_end
                elif packer:
                    continue
                elif exceptions[call]:
                    exceptions[call] -= 1
                else:
                    line = source.count("\n", 0, offset + start) + 1
                    failures.append(f"{path.name}:{line} lacks a handover read-back for {call}")
        for call, count in exceptions.items():
            if count:
                failures.append(f"{path.name} has {count} unused exceptions for {call}")
    if switches != defaults or any(count != 1 for count in switches.values()):
        failures.append(f"each handover needs one policy definition and one site: {dict(switches - defaults)} {dict(defaults - switches)}")
    assert not failures, "\n".join(failures)


def test_cb_loader_switches():
    defaults = {name for name, _ in DEFAULT.findall(POLICY.read_text())}
    assert len(defaults) == 58
    kernels = [path for path in kernel_paths() if SWITCH.search(path.read_text())]
    individual = "STRATA_CB_WIDE_FACTORS"
    for env, enabled in (
        ({}, set()),
        ({"STRATA_CB_ALL": "0", individual: "1"}, {individual}),
        ({"STRATA_CB_ALL": "1", individual: "0"}, defaults),
    ):
        with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()) as log:
            load_cpp = runpy.run_path(str(CPP.parent / "_source.py"))["load_cpp"]
            sources = [load_cpp(path.relative_to(CPP).as_posix()) for path in kernels]
            assert load_cpp(kernels[0].relative_to(CPP).as_posix(), "TEST_ROLE").startswith("#define TEST_ROLE 1\n")
        overrides = set(re.findall(r"(?m)^#define (STRATA_CB_[A-Z0-9_]+) 1\n", "".join(sources)))
        assert overrides == enabled
        assert log.getvalue().splitlines() == [f"[tt-strata] CB read-backs enabled {len(enabled)}/58"]
