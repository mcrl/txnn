#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

// Invert the B packer's disjoint column/K-block ownership using unchanged tile bytes.
void kernel_main() {
    constexpr uint32_t matrix_k = get_compile_time_arg_val(0);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(1);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t block_n = get_compile_time_arg_val(3);
    constexpr uint32_t column_slots = get_compile_time_arg_val(4);
    constexpr uint32_t bank_page_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr auto output_args = TensorAccessorArgs<7>();
    constexpr uint32_t chunks = optimized_gemm_schedule::B_READ_CHUNKS_PER_CORE;
    constexpr uint32_t slots = optimized_gemm_schedule::B_READ_valid_slots_per_bank_count;
    constexpr uint32_t block_tiles = block_k * block_n;
    constexpr uint32_t slot_tiles = (block_tiles + chunks - 1) / chunks;
    constexpr uint32_t num_kblocks = matrix_k / block_k;
    static_assert(bank_page_bytes == column_slots * num_kblocks * slots * slot_tiles * tile_bytes,
                  "Packed B page size must match the requested dtype and schedule");

    const uint32_t input_address = get_arg_val<uint32_t>(0);
    const uint32_t output_address = get_arg_val<uint32_t>(1);
    const uint32_t column_start = get_arg_val<uint32_t>(2);
    const uint32_t column_count = get_arg_val<uint32_t>(3);
    const uint32_t x = get_arg_val<uint32_t>(4);  // Packed work column, independent of worker placement.
    const uint32_t y = get_arg_val<uint32_t>(5);  // Packed work row.
    constexpr uint32_t scratch_cb = noc_index == 0 ? tt::CBIndex::c_0 : tt::CBIndex::c_1;
    cb_reserve_back(scratch_cb, 1);
    const uint32_t scratch = get_write_ptr(scratch_cb);
    const InterleavedAddrGen<true> input = {.bank_base_address = input_address, .page_size = bank_page_bytes};
    const auto output = TensorAccessor(output_args, output_address);

    for (uint32_t local_column = 0; local_column < column_count; ++local_column) {
        const uint32_t column_block = column_start + local_column;
        for (uint32_t k_block = y; k_block < num_kblocks; k_block += optimized_gemm_schedule::GRID_H) {
            const uint32_t repetition = local_column * num_kblocks + k_block;
            for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                const uint32_t record = optimized_gemm_schedule::B_READ_col_packed_at(x, chunk);
                if (optimized_gemm_schedule::B_READ_col_noc(record) != noc_index) {
                    continue;
                }
                const uint32_t bank = optimized_gemm_schedule::B_READ_col_bank(record);
                const uint32_t slot = optimized_gemm_schedule::B_READ_col_slot_ordinal(record);
                const uint32_t chunk_start = balanced_chunk_start(block_tiles, chunks, chunk);
                const uint32_t chunk_tiles = balanced_chunk_size(block_tiles, chunks, chunk);
                const uint32_t slot_offset = (repetition * slots + slot) * slot_tiles;
                for (uint32_t tile = 0; tile < chunk_tiles; ++tile) {
                    const uint32_t block_tile = chunk_start + tile;
                    const uint32_t row = k_block * block_k + block_tile / block_n;
                    const uint32_t column = column_block * block_n + block_tile % block_n;
                    if (column >= matrix_n) {
                        continue;
                    }
                    noc_async_read(input.get_noc_addr(bank, (slot_offset + tile) * tile_bytes), scratch, tile_bytes);
                    noc_async_read_barrier();
                    noc_async_write(scratch, output.get_noc_addr(row * matrix_n + column), tile_bytes);
                    noc_async_writes_flushed();
                }
            }
        }
    }
    noc_async_write_barrier();
}
