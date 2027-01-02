// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#ifndef STRATA_CB_ORDER_H
#define STRATA_CB_ORDER_H

// Each policy can be overridden separately when compiling the kernel.
#define STRATA_CB_VOLATILE_0
#define STRATA_CB_VOLATILE_1 volatile
#define STRATA_CB_VOLATILE_IMPL(enabled) STRATA_CB_VOLATILE_##enabled
#define STRATA_CB_VOLATILE(enabled) STRATA_CB_VOLATILE_IMPL(enabled)

// bh_glm53_mhc_collapse.cpp
#ifndef STRATA_CB_MHC_COLLAPSE_X
#define STRATA_CB_MHC_COLLAPSE_X 0
#endif
#ifndef STRATA_CB_MHC_COLLAPSE_SQ
#define STRATA_CB_MHC_COLLAPSE_SQ 0
#endif

// bh_kda_gnorm_reader.cpp
#ifndef STRATA_CB_KDA_GNORM_ONES
#define STRATA_CB_KDA_GNORM_ONES 0
#endif

// bh_kda_step_reader.cpp
#ifndef STRATA_CB_KDA_STEP_WINDOW
#define STRATA_CB_KDA_STEP_WINDOW 0
#endif

// bh_mhc_proj_partial_reader.cpp
#ifndef STRATA_CB_MHC_PARTIAL_ONES
#define STRATA_CB_MHC_PARTIAL_ONES 0
#endif
#ifndef STRATA_CB_MHC_PARTIAL_HPACK
#define STRATA_CB_MHC_PARTIAL_HPACK 0
#endif
#ifndef STRATA_CB_MHC_PARTIAL_H
#define STRATA_CB_MHC_PARTIAL_H 0
#endif

// bh_mhc_rms_flat_reader.cpp
#ifndef STRATA_CB_MHC_FLAT_ONES
#define STRATA_CB_MHC_FLAT_ONES 0
#endif
#ifndef STRATA_CB_MHC_FLAT_PACK
#define STRATA_CB_MHC_FLAT_PACK 0
#endif

// bh_mla_prep_pack.cpp
#ifndef STRATA_CB_MLA_KV_ONES
#define STRATA_CB_MLA_KV_ONES 0
#endif
#ifndef STRATA_CB_MLA_KV_PACK
#define STRATA_CB_MLA_KV_PACK 0
#endif

// bh_rar_v2_writer.cpp
#ifndef STRATA_CB_RAR_V2_ONES
#define STRATA_CB_RAR_V2_ONES 0
#endif
#ifndef STRATA_CB_RAR_V2_GAMMA
#define STRATA_CB_RAR_V2_GAMMA 0
#endif

// bh_fabric_rar_v2_writer.cpp
#ifndef STRATA_CB_FABRIC_RAR_V2_ONES
#define STRATA_CB_FABRIC_RAR_V2_ONES 0
#endif
#ifndef STRATA_CB_FABRIC_RAR_V2_GAMMA
#define STRATA_CB_FABRIC_RAR_V2_GAMMA 0
#endif

// bh_reduce_add_rmsnorm_reader.cpp
#ifndef STRATA_CB_RAR_OWN
#define STRATA_CB_RAR_OWN 0
#endif
#ifndef STRATA_CB_RAR_ONES
#define STRATA_CB_RAR_ONES 0
#endif
#ifndef STRATA_CB_RAR_NORM_INPUTS
#define STRATA_CB_RAR_NORM_INPUTS 0
#endif

// bh_sinkhorn_fpu_reader.cpp
#ifndef STRATA_CB_SINKHORN_PART
#define STRATA_CB_SINKHORN_PART 0
#endif
#ifndef STRATA_CB_SINKHORN_ONES
#define STRATA_CB_SINKHORN_ONES 0
#endif
#ifndef STRATA_CB_SINKHORN_BCAST
#define STRATA_CB_SINKHORN_BCAST 0
#endif
#ifndef STRATA_CB_SINKHORN_SCALE
#define STRATA_CB_SINKHORN_SCALE 0
#endif
#ifndef STRATA_CB_SINKHORN_BIAS
#define STRATA_CB_SINKHORN_BIAS 0
#endif

// bh_wide_io.cpp
#ifndef STRATA_CB_WIDE_FACTORS
#define STRATA_CB_WIDE_FACTORS 0
#endif

// fast_rmsnorm_reader.cpp
#ifndef STRATA_CB_RMS_ONES
#define STRATA_CB_RMS_ONES 0
#endif
#ifndef STRATA_CB_RMS_PACK
#define STRATA_CB_RMS_PACK 0
#endif
#ifndef STRATA_CB_RMS_OWN
#define STRATA_CB_RMS_OWN 0
#endif
#ifndef STRATA_CB_RMS_GAMMA
#define STRATA_CB_RMS_GAMMA 0
#endif
#ifndef STRATA_CB_RMS_RESIDUAL
#define STRATA_CB_RMS_RESIDUAL 0
#endif

// strata_fwht128.cpp
#ifndef STRATA_CB_FWHT_INPUT
#define STRATA_CB_FWHT_INPUT 0
#endif
#ifndef STRATA_CB_FWHT_SXD
#define STRATA_CB_FWHT_SXD 0
#endif

// strata_moe_dn.cpp
#ifndef STRATA_CB_DN_S15_EXP
#define STRATA_CB_DN_S15_EXP 0
#endif
#ifndef STRATA_CB_DN_COMPACT_SCALES
#define STRATA_CB_DN_COMPACT_SCALES 0
#endif
#ifndef STRATA_CB_DN_ONES
#define STRATA_CB_DN_ONES 0
#endif
#ifndef STRATA_CB_DN_META
#define STRATA_CB_DN_META 0
#endif
#ifndef STRATA_CB_DN_5TRIT_READER
#define STRATA_CB_DN_5TRIT_READER 0
#endif
#ifndef STRATA_CB_DN_5TRIT_WRITER
#define STRATA_CB_DN_5TRIT_WRITER 0
#endif

// strata_moe_gu.cpp
#ifndef STRATA_CB_GU_S15_EXP
#define STRATA_CB_GU_S15_EXP 0
#endif
#ifndef STRATA_CB_GU_COMPACT_SCALES
#define STRATA_CB_GU_COMPACT_SCALES 0
#endif
#ifndef STRATA_CB_GU_ONES
#define STRATA_CB_GU_ONES 0
#endif
#ifndef STRATA_CB_GU_META
#define STRATA_CB_GU_META 0
#endif
#ifndef STRATA_CB_GU_SHIFTED_INPUT
#define STRATA_CB_GU_SHIFTED_INPUT 0
#endif
#ifndef STRATA_CB_GU_5TRIT_READER
#define STRATA_CB_GU_5TRIT_READER 0
#endif
#ifndef STRATA_CB_GU_5TRIT_WRITER
#define STRATA_CB_GU_5TRIT_WRITER 0
#endif

// strata_moe_dn_bfp4_batch.cpp
#ifndef STRATA_CB_BDN_META
#define STRATA_CB_BDN_META 0
#endif

// strata_moe_gu_bfp4_batch.cpp
#ifndef STRATA_CB_BGU_BUCKETS
#define STRATA_CB_BGU_BUCKETS 0
#endif
#ifndef STRATA_CB_BGU_BUCKET_META
#define STRATA_CB_BGU_BUCKET_META 0
#endif
#ifndef STRATA_CB_BGU_INPUT
#define STRATA_CB_BGU_INPUT 0
#endif

// strata_moe_dn_mckp_batch.cpp
#ifndef STRATA_CB_BMDN_COMPACT_SCALES
#define STRATA_CB_BMDN_COMPACT_SCALES 0
#endif
#ifndef STRATA_CB_BMDN_BUCKETS
#define STRATA_CB_BMDN_BUCKETS 0
#endif
#ifndef STRATA_CB_BMDN_BUCKET_META
#define STRATA_CB_BMDN_BUCKET_META 0
#endif
#ifndef STRATA_CB_BMDN_5TRIT_FULL
#define STRATA_CB_BMDN_5TRIT_FULL 0
#endif
#ifndef STRATA_CB_BMDN_5TRIT_TAIL
#define STRATA_CB_BMDN_5TRIT_TAIL 0
#endif

// strata_moe_gu_mckp_batch.cpp
#ifndef STRATA_CB_BMGU_COMPACT_SCALES
#define STRATA_CB_BMGU_COMPACT_SCALES 0
#endif
#ifndef STRATA_CB_BMGU_BUCKETS
#define STRATA_CB_BMGU_BUCKETS 0
#endif
#ifndef STRATA_CB_BMGU_BUCKET_META
#define STRATA_CB_BMGU_BUCKET_META 0
#endif
#ifndef STRATA_CB_BMGU_INPUT
#define STRATA_CB_BMGU_INPUT 0
#endif
#ifndef STRATA_CB_BMGU_5TRIT
#define STRATA_CB_BMGU_5TRIT 0
#endif

#endif  // STRATA_CB_ORDER_H
