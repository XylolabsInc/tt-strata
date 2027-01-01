// SPDX-License-Identifier: Apache-2.0
// Single producer, four slots. The write pointer names the oldest unpublished
// slot. One read may still be outstanding when we reserve room for the next.
// Keep the other two slots available to compute, which pops in 16-page units.
template <uint32_t Slot>
struct GlimmerWeights {
    static_assert(Slot % 16u == 0u);
    uint32_t issued = 0;
    uint32_t base = 0;

    uint32_t begin() {
        cb_reserve_back(cb_wu, 2u * Slot);
        if (!issued) base = get_write_ptr(cb_wu);
        noc_async_read_set_trid(1u + (issued & 1u));
        return base + (issued & 3u) * Slot * BFP4_TB;
    }

    void publish_previous() {
        if (issued) {
            noc_async_read_barrier_with_trid(2u - (issued & 1u));
            cb_push_back(cb_wu, Slot);
        }
    }

    void end() {
        publish_previous();
        ++issued;
    }

    void finish() {
        publish_previous();
        noc_async_read_set_trid(0);
    }
};
