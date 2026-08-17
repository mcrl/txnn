#pragma once

// Stream independent A/B CBs on opposite NoCs and let the A reader retire resident C.
FORCE_INLINE void run_resident_l1() {
    constexpr uint32_t block_n = get_compile_time_arg_val(1);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t num_kblocks = get_compile_time_arg_val(5);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(7);
    constexpr bool lookahead = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t input_cb_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t input_window = lookahead ? (input_cb_blocks == 4 ? 3 : 2) : 1;
    static_assert(get_compile_time_arg_val(0) == 1 && optimized_gemm_schedule::B_READ_CHUNKS_PER_CORE == 1);
    const uint32_t input_a = get_arg_val<uint32_t>(0);
    const uint32_t input_b = get_arg_val<uint32_t>(1);
    const uint32_t output_address = get_arg_val<uint32_t>(2);
    const uint32_t column_start = get_arg_val<uint32_t>(6);
    const uint32_t column_count = get_arg_val<uint32_t>(7);
    const uint32_t column_slots = get_arg_val<uint32_t>(8);
    const uint32_t x = get_arg_val<uint32_t>(9);
    const uint32_t record = optimized_gemm_schedule::B_READ_col_packed_at(x, 0);
    const bool reads_b = optimized_gemm_schedule::B_READ_col_noc(record) == noc_index;
    const uint32_t input_cb = reads_b ? tt::CBIndex::c_1 : tt::CBIndex::c_0;
    const uint32_t tiles = reads_b ? block_k * block_n : block_k;
    const uint32_t tile_bytes = get_tile_size(input_cb);
    const uint32_t block_bytes = tiles * tile_bytes;
    const uint32_t input_base = get_write_ptr(input_cb);
    constexpr uint32_t output_cb = tt::CBIndex::c_16;
    const uint32_t output_tile_bytes = get_tile_size(output_cb);
    const auto output = TensorAccessor(output_args, output_address);

    for (uint32_t column = 0; column < column_slots; ++column) {
        const uint32_t column_epoch = column * num_kblocks;
        for (uint32_t k = 0; k < num_kblocks; ++k) {
            const uint32_t remaining = num_kblocks - k;
            const uint32_t reserve_blocks = remaining < input_window ? remaining : input_window;
            cb_reserve_back(input_cb, reserve_blocks * tiles);
            // Fill the first window, then issue only its new tail; a one-block window has no lookahead.
            const uint32_t read_begin = k == 0 ? 0 : k + input_window - 1;
            const uint32_t read_end = k + reserve_blocks;
            for (uint32_t read_k = read_begin; read_k < read_end; ++read_k) {
                const uint32_t epoch = column_epoch + read_k;
                const uint32_t destination = input_base + (epoch % input_cb_blocks) * block_bytes;
                const uint32_t trid = lookahead ? epoch % input_window + 1 : 0;
                if constexpr (lookahead) {
                    noc_async_read_set_trid(trid);
                }
                if (reads_b) {
                    const uint32_t bank_page_bytes = column_slots * num_kblocks *
                        optimized_gemm_schedule::B_READ_valid_slots_per_bank_count * block_bytes;
                    read_scheduled_input<InputOperand::B, lookahead ? ReadMode::Tagged : ReadMode::Direct>(
                        input_b, destination, x, 0, column, read_k, num_kblocks, tiles,
                        block_bytes, bank_page_bytes, tile_bytes, trid);
                } else {
                    const auto input = TensorAccessor(activation_args, input_a);
                    for (uint32_t tile = 0; tile < block_k; ++tile) {
                        read_dram_chunk<lookahead>(
                            input.get_noc_addr(read_k * block_k + tile, 0, noc_index),
                            destination + tile * tile_bytes, tile_bytes, trid);
                    }
                }
            }
            if constexpr (lookahead) {
                noc_async_read_barrier_with_trid((column_epoch + k) % input_window + 1);
            } else {
                noc_async_read_barrier();
            }
            cb_push_back(input_cb, tiles);
        }
        if constexpr (lookahead) {
            noc_async_read_barrier();
            noc_async_read_set_trid(0);
        }
        if (!reads_b && column < column_count) {
            cb_wait_front(output_cb, block_n);
            const uint32_t source = get_read_ptr(output_cb);
            const uint32_t column_block = column_start + column;
            const uint32_t valid = valid_block_extent(matrix_n, block_n, column_block);
            for (uint32_t tile = 0; tile < valid; ++tile) {
                noc_async_write(source + tile * output_tile_bytes,
                    output.get_noc_addr(column_block * block_n + tile, 0, noc_index), output_tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(output_cb, block_n);
        }
    }
}
