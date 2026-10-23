#include "api/dataflow/dataflow_api.h"

// Read source pages on NoC0 into the physical order the local NoC1 writer needs.
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t bank_chunks = get_compile_time_arg_val(2), blocks = get_compile_time_arg_val(3);
    constexpr uint32_t banks = get_compile_time_arg_val(4), transpose = get_compile_time_arg_val(5);
    constexpr uint32_t tiles = rows * cols, pages = (tiles + bank_chunks - 1) / bank_chunks;
    constexpr uint32_t frame = get_compile_time_arg_val(6);
    static_assert(frame > 0 && frame <= pages);
    constexpr uint32_t bytes = get_tile_size(0);
    constexpr auto src_args = TensorAccessorArgs<7>();
    static_assert(noc_index == 0 && banks == NUM_DRAM_BANKS);
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0));
    const uint32_t start = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    const uint32_t phase = start % banks;
    for (uint32_t item = start; item < end; ++item) {
        const uint32_t slot = item / blocks, block = item % blocks;
        const uint32_t bank_chunk = slot % bank_chunks, stream = slot / bank_chunks;
        const uint32_t first = bank_chunk * tiles / bank_chunks, last = (bank_chunk + 1) * tiles / bank_chunks;
        const uint32_t source_base = (stream * blocks + block) * tiles;
        for (uint32_t pos = first; pos < last; pos += frame) {
            const uint32_t count = last - pos < frame ? last - pos : frame;
            cb_reserve_back(0, frame);
            const uint32_t dst = get_write_ptr(0);
            uint32_t index = phase < count ? phase : phase % count;
            for (uint32_t request = 0; request < count; ++request) {
                uint32_t source, output;
                if constexpr (bank_chunks == 1 && tiles <= frame) {
                    // Walk native source tiles in bank order and transpose the destination L1 tile slots.
                    source = index;
                    output = transpose ? (index % cols) * rows + index / cols : index;
                } else {
                    const uint32_t local = pos + index;
                    source = transpose ? (local % rows) * cols + local / rows : local;
                    output = index;
                }
                noc_async_read(src.get_noc_addr(source_base + source), dst + output * bytes, bytes);
                if (++index == count) {
                    index = 0;
                }
            }
            noc_async_read_barrier();
            cb_push_back(0, frame);
        }
    }
}
