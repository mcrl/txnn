#pragma once

constexpr auto nosched_a_args = TensorAccessorArgs<12>();
constexpr auto nosched_b_args = TensorAccessorArgs<nosched_a_args.next_compile_time_args_offset()>();
constexpr auto nosched_c_args = TensorAccessorArgs<nosched_b_args.next_compile_time_args_offset()>();

// Read row-major A tile IDs through the ordinary round-robin DRAM accessor.
template <bool prefetch = false>
FORCE_INLINE void read_interleaved_a(
    const uint32_t input_address, const uint32_t l1_address, const uint32_t x,
    const uint32_t local_row, const uint32_t k_block, const uint32_t tile_bytes, const uint32_t trid = 0) {
    if (noc_index != 1 || x != 0) {
        return;
    }
    constexpr uint32_t block_m = get_compile_time_arg_val(0);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t matrix_k = get_compile_time_arg_val(5) * block_k;
    constexpr uint32_t matrix_m = get_compile_time_arg_val(6);
    const uint32_t row_block = get_arg_val<uint32_t>(3) + local_row;
    const bool has_block = local_row < get_arg_val<uint32_t>(4);
    const auto input = TensorAccessor(nosched_a_args, input_address);
    for (uint32_t tile = 0; tile < block_m * block_k; ++tile) {
        const uint32_t row = row_block * block_m + tile / block_k;
        const uint32_t column = k_block * block_k + tile % block_k;
        // Unread M padding contributes only to output rows discarded by the writer.
        if (has_block && row < matrix_m) {
            read_dram_chunk<prefetch>(
                input.get_noc_addr(row * matrix_k + column), l1_address + tile * tile_bytes, tile_bytes, trid);
        }
    }
}

// Read row-major B tile IDs through the ordinary round-robin DRAM accessor.
template <bool prefetch = false>
FORCE_INLINE void read_interleaved_b(
    const uint32_t input_address, const uint32_t l1_address, const uint32_t y,
    const uint32_t local_column, const uint32_t k_block, const uint32_t tile_bytes, const uint32_t trid = 0) {
    if (noc_index != 0 || y != 0) {
        return;
    }
    constexpr uint32_t block_n = get_compile_time_arg_val(1);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(7);
    const uint32_t column_block = get_arg_val<uint32_t>(6) + local_column;
    const bool has_block = local_column < get_arg_val<uint32_t>(7);
    const auto input = TensorAccessor(nosched_b_args, input_address);
    for (uint32_t tile = 0; tile < block_k * block_n; ++tile) {
        const uint32_t row = k_block * block_k + tile / block_n;
        const uint32_t column = column_block * block_n + tile % block_n;
        // Unread N padding contributes only to output columns discarded by the writer.
        if (has_block && column < matrix_n) {
            read_dram_chunk<prefetch>(
                input.get_noc_addr(row * matrix_n + column), l1_address + tile * tile_bytes, tile_bytes, trid);
        }
    }
}

// Write ordinary C tiles with split-half NoCs and the existing output-CB handshakes.
FORCE_INLINE void write_interleaved_c(
    const uint32_t output_address, const uint32_t block_address,
    const uint32_t row_block, const uint32_t column_block,
    const uint32_t x, const uint32_t y, const uint32_t tile_bytes) {
    constexpr uint32_t block_m = get_compile_time_arg_val(0);
    constexpr uint32_t block_n = get_compile_time_arg_val(1);
    constexpr uint32_t subblock_m = get_compile_time_arg_val(3);
    constexpr uint32_t subblock_n = get_compile_time_arg_val(4);
    constexpr uint32_t matrix_m = get_compile_time_arg_val(6);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(7);
    constexpr uint32_t grid_w = get_compile_time_arg_val(10);
    constexpr uint32_t grid_h = get_compile_time_arg_val(11);
    constexpr uint32_t output_cb = tt::CBIndex::c_16;
    constexpr uint32_t chunks = grid_w == 12 ? 1 : 3;  // Preserve Blackhole/Wormhole output rendezvous counts.
    constexpr uint32_t subblock_columns = block_n / subblock_n;
    constexpr uint32_t subblock_tiles = subblock_m * subblock_n;
    constexpr uint32_t subblocks = (block_m / subblock_m) * subblock_columns;
    const uint32_t writer_noc = grid_w > 2 && grid_h > 1 && x > grid_w / 2 && y > 0;
    const auto output = TensorAccessor(nosched_c_args, output_address);
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t count = front_loaded_chunk_size(subblocks, chunks, chunk);
        if (count == 0) {
            continue;
        }
        const uint32_t start = front_loaded_chunk_start(subblocks, chunks, chunk);
        dmvk_barrier();
        for (uint32_t index = start; index < start + count; ++index) {
            if (noc_index == 1) {
                cb_wait_front(output_cb, subblock_tiles);
            }
            dmvk_barrier();
            if (noc_index == writer_noc) {
                const uint32_t row_start = row_block * block_m + (index / subblock_columns) * subblock_m;
                const uint32_t column_start = column_block * block_n + (index % subblock_columns) * subblock_n;
                for (uint32_t tile = 0; tile < subblock_tiles; ++tile) {
                    const uint32_t row = row_start + tile / subblock_n;
                    const uint32_t column = column_start + tile % subblock_n;
                    if (row < matrix_m && column < matrix_n) {
                        noc_async_write(
                            block_address + (index * subblock_tiles + tile) * tile_bytes,
                            output.get_noc_addr(row * matrix_n + column), tile_bytes);
                    }
                }
                noc_async_write_barrier();
            }
            dmvk_barrier();
            if (noc_index == 1) {
                cb_pop_front(output_cb, subblock_tiles);
            }
        }
    }
}
