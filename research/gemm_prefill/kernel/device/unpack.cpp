#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"

// Unpacks the selected C slots into a standard tiled tensor.
void kernel_main() {
    constexpr uint32_t matrix_m = get_compile_time_arg_val(0);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(1);
    constexpr uint32_t block_m = get_compile_time_arg_val(2);
    constexpr uint32_t block_n = get_compile_time_arg_val(3);
    constexpr uint32_t subblock_m = get_compile_time_arg_val(4);
    constexpr uint32_t subblock_n = get_compile_time_arg_val(5);
    static_assert(block_m % subblock_m == 0 && block_n % subblock_n == 0);
    constexpr uint32_t row_slots = get_compile_time_arg_val(6);
    constexpr uint32_t column_slots = get_compile_time_arg_val(7);
    constexpr auto output_args = TensorAccessorArgs<8>();

    const uint32_t input_address = get_arg_val<uint32_t>(0);
    const uint32_t output_address = get_arg_val<uint32_t>(1);
    const uint32_t row_start = get_arg_val<uint32_t>(2);
    const uint32_t row_count = get_arg_val<uint32_t>(3);
    const uint32_t column_start = get_arg_val<uint32_t>(4);
    const uint32_t column_count = get_arg_val<uint32_t>(5);
    const uint32_t x = get_arg_val<uint32_t>(6);  // Packed work column, independent of worker placement.
    const uint32_t y = get_arg_val<uint32_t>(7);  // Packed work row.

    constexpr uint32_t scratch_cb = noc_index == 0 ? tt::CBIndex::c_16 : tt::CBIndex::c_17;
    // Separate DRAM read responses from write ACKs; noc_index still selects chunk ownership.
    constexpr uint8_t read_noc = 0;
    constexpr uint8_t write_noc = 1;
    constexpr uint32_t subblock_count = optimized_gemm_layout::subblock_count(block_m, block_n, subblock_m, subblock_n);
    constexpr uint32_t subblock_columns = block_n / subblock_n;
    constexpr uint32_t subblock_tiles = subblock_m * subblock_n;
    constexpr uint32_t chunk_tiles_max = optimized_gemm_layout::packed_c_slot_tiles(
        block_m, block_n, subblock_m, subblock_n, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE);
    constexpr uint32_t scratch_tiles = chunk_tiles_max < 64 ? chunk_tiles_max : 64;
    cb_reserve_back(scratch_cb, scratch_tiles);
    const uint32_t tile_bytes = get_tile_size(scratch_cb);
    const uint32_t scratch_address = get_write_ptr(scratch_cb);
    const auto output = TensorAccessor(output_args, output_address);
    const uint32_t slot_bytes = chunk_tiles_max * tile_bytes;
    const uint32_t bank_page_bytes = row_slots * column_slots * optimized_gemm_schedule::C_WRITE_valid_slots_per_bank_count * slot_bytes;
    const InterleavedAddrGen<true> packed_input = {
        .bank_base_address = input_address,
        .page_size = bank_page_bytes,
    };

    for (uint32_t local_row = 0; local_row < row_count; ++local_row) {
        const uint32_t row_block = row_start + local_row;
        const uint32_t valid_rows = valid_block_extent(matrix_m, block_m, row_block);
        for (uint32_t local_column = 0; local_column < column_count; ++local_column) {
            const uint32_t column_block = column_start + local_column;
            const uint32_t valid_columns = valid_block_extent(matrix_n, block_n, column_block);
            const uint32_t repetition = local_row * column_slots + local_column;

            for (uint32_t chunk = 0; chunk < optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE; ++chunk) {
                const uint32_t record = optimized_gemm_schedule::C_WRITE_packed_at<OPTIMIZED_GEMM_C_WRITE_PREDEFINED>(chunk, y, x);
                if (optimized_gemm_schedule::C_WRITE_noc(record) != noc_index) {
                    continue;
                }
                const uint32_t bank = optimized_gemm_schedule::C_WRITE_bank(record);
                const uint32_t slot = optimized_gemm_schedule::C_WRITE_slot_ordinal(record);
                const uint32_t chunk_subblocks =
                    front_loaded_chunk_size(subblock_count, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE, chunk);
                const uint32_t chunk_start =
                    front_loaded_chunk_start(subblock_count, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE, chunk);
                const uint32_t slot_offset =
                    (repetition * optimized_gemm_schedule::C_WRITE_valid_slots_per_bank_count + slot) * slot_bytes;

                const uint32_t chunk_tile_start = chunk_start * subblock_tiles;
                const uint32_t chunk_tiles = chunk_subblocks * subblock_tiles;
                for (uint32_t batch_start = 0; batch_start < chunk_tiles; batch_start += scratch_tiles) {
                    const uint32_t remaining = chunk_tiles - batch_start;
                    const uint32_t batch_tiles = remaining < scratch_tiles ? remaining : scratch_tiles;
                    noc_async_read(
                        packed_input.get_noc_addr(bank, slot_offset + batch_start * tile_bytes, read_noc),
                        scratch_address,
                        batch_tiles * tile_bytes,
                        read_noc);
                    noc_async_read_barrier(read_noc);

                    for (uint32_t tile = 0; tile < batch_tiles; ++tile) {
                        const uint32_t packed_tile = chunk_tile_start + batch_start + tile;
                        const uint32_t subblock = packed_tile / subblock_tiles;
                        const uint32_t subblock_tile = packed_tile % subblock_tiles;
                        const uint32_t block_row =
                            (subblock / subblock_columns) * subblock_m + subblock_tile / subblock_n;
                        const uint32_t block_column =
                            (subblock % subblock_columns) * subblock_n + subblock_tile % subblock_n;
                        if (block_row >= valid_rows || block_column >= valid_columns) {
                            continue;
                        }
                        const uint32_t output_row = row_block * block_m + block_row;
                        const uint32_t output_column = column_block * block_n + block_column;
                        noc_async_write(
                            scratch_address + tile * tile_bytes,
                            output.get_noc_addr(output_row * matrix_n + output_column, 0, write_noc),
                            tile_bytes,
                            write_noc);
                    }
                    // A read on the other NoC must not overwrite L1 while writes still consume it.
                    noc_async_write_barrier(write_noc);
                }
            }
        }
    }
    noc_async_write_barrier(write_noc);
}
