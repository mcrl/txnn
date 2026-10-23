#include <algorithm>

#include "api/dataflow/dataflow_api.h"

#ifndef PREFILL_HEAD_RECORD
// Reorder whole native tiles from ordinary DRAM into the plan's bank chunks.
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t bank_chunks = get_compile_time_arg_val(2), blocks = get_compile_time_arg_val(3);
    constexpr uint32_t banks = get_compile_time_arg_val(4), transpose = get_compile_time_arg_val(5);
    constexpr uint32_t tiles = rows * cols, pages = (tiles + bank_chunks - 1) / bank_chunks;
    constexpr uint32_t batch = get_compile_time_arg_val(6);
    constexpr auto src_args = TensorAccessorArgs<7>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0));
    const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(1));
    const uint32_t start = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    constexpr uint32_t bytes = get_tile_size(0);
    static_assert(batch > 0 && batch <= pages);
    static_assert(dst_args.is_dram && !dst_args.is_sharded && !dst_args.page_size_is_crta);
    static_assert(dst_args.get_aligned_page_size() == bytes);
    static_assert(bytes % interleaved_addr_gen::get_allocator_alignment<true>() == 0);
    static_assert(banks == NUM_DRAM_BANKS);
    cb_reserve_back(0, batch);
    const uint32_t scratch = get_write_ptr(0);
    for (uint32_t item = start; item < end; ++item) {
        const uint32_t slot = item / blocks, block = item % blocks;
        const uint32_t bank_chunk = slot % bank_chunks, stream = slot / bank_chunks;
        const uint32_t arg = 2 + 2 * (slot - start / blocks);
        const uint32_t bank = get_arg_val<uint32_t>(arg), base = get_arg_val<uint32_t>(arg + 1);
        const uint32_t first = bank_chunk * tiles / bank_chunks, last = (bank_chunk + 1) * tiles / bank_chunks;
        for (uint32_t j = 0; j < last - first; j += batch) {
            const uint32_t remaining = last - first - j;
            const uint32_t count = batch == 1 ? 1 : std::min(remaining, batch);
            for (uint32_t t = 0; t < count; ++t) {
                const uint32_t local = first + j + t;
                const uint32_t tile = transpose ? (local % rows) * cols + local / rows : local;
                noc_async_read(src.get_noc_addr((stream * blocks + block) * tiles + tile), scratch + t * bytes, bytes);
            }
            noc_async_read_barrier();
            const uint32_t output_page = (base + block * pages + j) * banks + bank;
            noc_async_write(scratch, dst.get_noc_addr(output_page), count * bytes);
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
#else
// Pack complete Q, transposed-K and V tile grids consecutively on one DRAM bank per head.
void kernel_main() {
    constexpr uint32_t banks = get_compile_time_arg_val(0);
    constexpr uint32_t rows = get_compile_time_arg_val(1), cols = get_compile_time_arg_val(2);
    constexpr uint32_t batch = get_compile_time_arg_val(3), bytes = get_tile_size(0);
    constexpr uint32_t tiles = rows * cols, record_tiles = 3 * tiles;
    constexpr auto args = TensorAccessorArgs<4>();
    static_assert(args.is_dram && !args.is_sharded && !args.page_size_is_crta);
    static_assert(args.get_aligned_page_size() == bytes && banks == NUM_DRAM_BANKS);
    static_assert(batch > 0 && batch <= record_tiles && batch * bytes <= NOC_MAX_BURST_SIZE);
    const auto q = TensorAccessor(args, get_common_arg_val<uint32_t>(0));
    const auto k = TensorAccessor(args, get_common_arg_val<uint32_t>(1));
    const auto v = TensorAccessor(args, get_common_arg_val<uint32_t>(2));
    const uint32_t base = get_common_arg_val<uint32_t>(3);
    cb_reserve_back(0, batch);
    const uint32_t scratch = get_write_ptr(0);
    for (uint32_t head = get_arg_val<uint32_t>(0); head < get_arg_val<uint32_t>(1); ++head) {
        const uint32_t first_tile = head * tiles;
        const uint32_t record = base + (head / banks) * record_tiles * bytes;
        for (uint32_t start = 0; start < record_tiles; start += batch) {
            const uint32_t count = std::min(batch, record_tiles - start);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t slot = start + i;
                const uint32_t tile = slot % tiles;
                const uint64_t source = slot < tiles ? q.get_noc_addr(first_tile + tile)
                    : slot < 2 * tiles ? k.get_noc_addr(first_tile + (tile % rows) * cols + tile / rows)
                                       : v.get_noc_addr(first_tile + tile);
                noc_async_read(source, scratch + i * bytes, bytes);
            }
            noc_async_read_barrier();
            const auto destination = get_noc_addr_from_bank_id<true>(head % banks, record + start * bytes, noc_index);
            noc_async_write(scratch, destination, count * bytes);
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
#endif
