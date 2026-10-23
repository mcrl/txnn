#include "api/dataflow/dataflow_api.h"

// Write each completed frame of native tiles for a bank chunk on NoC1 and release its scratch only after payload departure.
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t bank_chunks = get_compile_time_arg_val(2), blocks = get_compile_time_arg_val(3);
    constexpr uint32_t banks = get_compile_time_arg_val(4);
    constexpr uint32_t tiles = rows * cols, pages = (tiles + bank_chunks - 1) / bank_chunks;
    constexpr uint32_t frame = get_compile_time_arg_val(6);
    static_assert(frame > 0 && frame <= pages);
    constexpr uint32_t bytes = get_tile_size(0);
    constexpr auto src_args = TensorAccessorArgs<7>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    static_assert(noc_index == 1 && banks == NUM_DRAM_BANKS);
    static_assert(dst_args.is_dram && !dst_args.is_sharded && !dst_args.page_size_is_crta);
    static_assert(dst_args.get_aligned_page_size() == bytes);
    static_assert(bytes % interleaved_addr_gen::get_allocator_alignment<true>() == 0);
    const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(1));
    const uint32_t start = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    for (uint32_t item = start; item < end; ++item) {
        const uint32_t slot = item / blocks, block = item % blocks;
        const uint32_t bank_chunk = slot % bank_chunks;
        const uint32_t arg = 2 + 2 * (slot - start / blocks);
        const uint32_t bank = get_arg_val<uint32_t>(arg), base = get_arg_val<uint32_t>(arg + 1);
        const uint32_t first = bank_chunk * tiles / bank_chunks, last = (bank_chunk + 1) * tiles / bank_chunks;
        for (uint32_t pos = first; pos < last; pos += frame) {
            const uint32_t count = last - pos < frame ? last - pos : frame;
            const uint32_t page = (base + block * pages + pos - first) * banks + bank;
            cb_wait_front(0, frame);
            noc_async_write(get_read_ptr(0), dst.get_noc_addr(page), count * bytes);
            noc_async_writes_flushed();
            cb_pop_front(0, frame);
        }
    }
    noc_async_write_barrier();
}
