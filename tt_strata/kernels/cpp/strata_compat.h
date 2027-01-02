// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// tt-metal v0.83+ Blackhole compute helpers for Strata-NPU MoE kernels.
#pragma once

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"

namespace sm_ops {

ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t out, uint32_t ct, uint32_t rt, uint32_t kt, uint32_t tr = 0) {
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    matmul_block_init(in0, in1, tr, ct, rt, kt);
}

ALWI void mm_init_short(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt, uint32_t tr = 0) {
    matmul_block_init(in0, in1, tr, ct, rt, kt);
}

ALWI void mul_init(uint32_t a, uint32_t b) { ::mul_init(a, b); }

ALWI void copy_init(uint32_t cb) { ::copy_init(cb); }

template <int ITER>
ALWI void silu_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, ITER), idst, VectorMode::R));
}

ALWI void pop(uint32_t cb, uint32_t n) { cb_pop_front(cb, n); }

ALWI void srca_bfp2(uint32_t cb) {
    UNPACK((_llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(
        (uint32_t)DataFormat::Bfp2_b,
        (uint32_t)DataFormat::Bfp2_b,
        get_local_cb_interface(get_operand_id(cb)).fifo_page_size)));
}

ALWI void lofi_mm_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t kt) {
    matmul_block_init(in0, in1, 0, ct, 1, kt);
}

ALWI void lofi_mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct, uint32_t kt) {
    matmul_block(in0, in1, i0, i1, 0, 0, ct, 1, kt);
}

ALWI void lofi_mm_dst(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t kt) {
    matmul_block(in0, in1, i0, i1, dst, 0, ct, 1, kt);
}

}  // namespace sm_ops
