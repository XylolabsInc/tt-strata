// SPDX-License-Identifier: Apache-2.0
#include "dense_ops.h"

void kernel_main() {
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr bool l1_acc = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t in = 0, weights = 1, partial = 2, out = 16;
    static_assert(width > 0 && 16 % width == 0);
    tk::mm_init(in, weights, partial, 3, 1, width);
    for (uint32_t k = 0; k < 176; k += 16) {
        cb_wait_front(in, 16);
        cb_wait_front(weights, 48);
        for (uint32_t j = 0; j < 16; j += width) {
            const bool first = k+j == 0, last = k+j+width == 176;
            tile_regs_acquire();
            // Match the stock K boundary. With the L1 accumulator the final
            // block starts in Dst from the penultimate packed value.
            if (!first && (!l1_acc || last)) {
                cb_wait_front(partial, 3);
                reconfig_data_format_srca(weights, partial);
                copy_init(partial);
                copy_block(partial, 0, 0, 3);
                cb_pop_front(partial, 3);
                reconfig_data_format_srca(partial, weights);
                tk::mm_init_short(in, weights, 3, 1, width);
            }
            for (uint32_t i = j; i < j+width; ++i) {
                matmul_block(in, weights, i, 3*i, 0, 0, 3, 1, width);
            }
            tile_regs_commit();
            const uint32_t dst_cb = last ? out : partial;
            cb_reserve_back(dst_cb, 3);
            tile_regs_wait();
            pack_reconfig_data_format(dst_cb);
            if constexpr (l1_acc) pack_reconfig_l1_acc(!first && !last);
            pack_block(0, dst_cb, 3);
            tile_regs_release();
            cb_push_back(dst_cb, 3);
            if constexpr (l1_acc) {
                // A three-tile CB wraps back to the same L1 accumulator.
                if (k+j+2*width < 176) {
                    cb_wait_front(partial, 3);
                    cb_pop_front(partial, 3);
                }
            }
        }
        cb_pop_front(in, 16);
        cb_pop_front(weights, 48);
    }
}
