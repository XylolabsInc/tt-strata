// SPDX-License-Identifier: Apache-2.0
#include "dense_ops.h"

// One or two whole columns per worker. No parallel reduction over K.
void kernel_main() {
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr bool l1_acc = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t n = get_compile_time_arg_val(2);
    constexpr uint32_t x = 0, weight = 1, partial = 2, out = 16;
    static_assert(width > 0 && 16 % width == 0);
    tk::mm_init(x, weight, partial, n, 1, width);
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_wait_front(x, 16);
        cb_wait_front(weight, n*16);
        for (uint32_t j = 0; j < 16; j += width) {
            const bool first = k+j == 0, last = k+j+width == 176;
            tile_regs_acquire();
            // With packer accumulation, reload the subtotal only for the final
            // block. Otherwise start each block with the previous subtotal.
            if (!first && (!l1_acc || last)) {
                cb_wait_front(partial, n);
                reconfig_data_format_srca(weight, partial);
                copy_init(partial);
                for (uint32_t t = 0; t < n; ++t) copy_tile(partial, t, t);
                cb_pop_front(partial, n);
                reconfig_data_format_srca(partial, weight);
                tk::mm_init_short(x, weight, n, 1, width);
            }
            for (uint32_t i = j; i < j+width; ++i)
                matmul_block(x, weight, i, n*i, 0, 0, n, 1, width);
            tile_regs_commit();
            const uint32_t dst = last ? out : partial;
            cb_reserve_back(dst, n);
            tile_regs_wait();
            pack_reconfig_data_format(dst);
            if constexpr (l1_acc) pack_reconfig_l1_acc(!first && !last);
            for (uint32_t t = 0; t < n; ++t) pack_tile(t, dst);
            tile_regs_release();
            cb_push_back(dst, n);
            if constexpr (l1_acc) {
                // Wrap the partial buffer in place until the last reload.
                if (k+j+2*width < 176) {
                    cb_wait_front(partial, n);
                    cb_pop_front(partial, n);
                }
            }
        }
        cb_pop_front(x, 16);
        cb_pop_front(weight, n*16);
    }
}
