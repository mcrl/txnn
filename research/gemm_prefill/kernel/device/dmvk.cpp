#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#ifndef OPTIMIZED_GEMM_NOSCHED
#include "research/gemm_prefill/kernel/device/scheduled_reads.hpp"
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"
#endif

#ifdef OPTIMIZED_GEMM_EXPLICIT_WORKERS
constexpr bool explicit_workers = true;
static_assert(optimized_gemm_schedule::GRID_H == 1);
#else
constexpr bool explicit_workers = false;
#endif

#ifdef OPTIMIZED_GEMM_L1_AC
constexpr auto output_args = TensorAccessorArgs<activation_args.next_compile_time_args_offset()>();
static_assert(optimized_gemm_schedule::GRID_H == 1 && get_compile_time_arg_val(0) == 1);
#endif

#ifdef OPTIMIZED_GEMM_NOSCHED
#include "research/gemm_prefill/kernel/device/nosched.hpp"
#else
#ifdef OPTIMIZED_GEMM_L1_AC
// Writes the BM1 compute stream in logical N order directly to the caller's L1 shards.
FORCE_INLINE void write_l1_c(
    const uint32_t output_address,
    const uint32_t block_address,
    const uint32_t column_block,
    const uint32_t matrix_n,
    const uint32_t block_n,
    const uint32_t tile_bytes) {
    constexpr uint32_t output_cb = tt::CBIndex::c_16;
    const auto output = TensorAccessor(output_args, output_address);
    const uint32_t valid_columns = valid_block_extent(matrix_n, block_n, column_block);
    if (noc_index == 1) {
        cb_wait_front(output_cb, block_n);
    }
    dmvk_barrier();
    for (uint32_t tile = noc_index; tile < valid_columns; tile += 2) {
        noc_async_write(
            block_address + tile * tile_bytes,
            output.get_noc_addr(column_block * block_n + tile, 0, noc_index), tile_bytes);
    }
    noc_async_write_barrier();
    dmvk_barrier();
    if (noc_index == 1) {
        cb_pop_front(output_cb, block_n);
    }
}
#endif

// Writes one C block using the selected schedule.
FORCE_INLINE void write_scheduled_c(
    const uint32_t output_address,
    const uint32_t block_address,
    const uint32_t row_block,
    const uint32_t column_block,
    const uint32_t local_row,
    const uint32_t local_column,
    const uint32_t row_slots,
    const uint32_t column_slots,
    const uint32_t matrix_m,
    const uint32_t matrix_n,
    const uint32_t block_m,
    const uint32_t block_n,
    const uint32_t subblock_m,
    const uint32_t subblock_n,
    const uint32_t x,
    const uint32_t y,
    const uint32_t tile_bytes) {
    constexpr uint32_t output_cb = tt::CBIndex::c_16;
    const uint32_t subblock_columns = block_n / subblock_n;
    const uint32_t subblock_tiles = subblock_m * subblock_n;
    const uint32_t subblock_count = optimized_gemm_layout::subblock_count(block_m, block_n, subblock_m, subblock_n);
    const uint32_t slot_bytes =  // Padded byte capacity of one scheduled C slot.
        optimized_gemm_layout::packed_c_slot_tiles(
            block_m, block_n, subblock_m, subblock_n, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE) * tile_bytes;
    const uint32_t bank_page_bytes = row_slots * column_slots * optimized_gemm_schedule::C_WRITE_valid_slots_per_bank_count * slot_bytes;
    const uint32_t repetition = local_row * column_slots + local_column;  // Per-core output slot, including padding.
    const uint32_t valid_rows = valid_block_extent(matrix_m, block_m, row_block);
    const uint32_t valid_columns = valid_block_extent(matrix_n, block_n, column_block);
    const InterleavedAddrGen<true> output = {
        .bank_base_address = output_address,
        .page_size = bank_page_bytes,
    };

    for (uint32_t chunk = 0; chunk < optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE; ++chunk) {
        const uint32_t record = optimized_gemm_schedule::C_WRITE_packed_at<OPTIMIZED_GEMM_C_WRITE_PREDEFINED>(chunk, y, x);
        const uint32_t scheduled_noc = optimized_gemm_schedule::C_WRITE_noc(record);
        const uint32_t chunk_subblocks =
            front_loaded_chunk_size(subblock_count, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE, chunk);
        if (chunk_subblocks == 0) {
            continue;
        }
        const uint32_t chunk_start =  // First block-local subblock assigned to this chunk.
            front_loaded_chunk_start(subblock_count, optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE, chunk);
        const uint32_t slot_offset =  // Byte offset of this chunk's slot within its DRAM bank page.
            (repetition * optimized_gemm_schedule::C_WRITE_valid_slots_per_bank_count +
             optimized_gemm_schedule::C_WRITE_slot_ordinal(record)) *
            slot_bytes;

        dmvk_barrier();
        for (uint32_t chunk_subblock = 0; chunk_subblock < chunk_subblocks; ++chunk_subblock) {
            const uint32_t subblock = chunk_start + chunk_subblock;
            const uint32_t block_row = (subblock / subblock_columns) * subblock_m;
            const uint32_t block_column = (subblock % subblock_columns) * subblock_n;
            if (noc_index == 1) {
                cb_wait_front(output_cb, subblock_tiles);
            }
            dmvk_barrier();

            if (scheduled_noc == noc_index) {
                const uint32_t source_tile = subblock * subblock_tiles;        // L1 block tile offset.
                const uint32_t packed_tile = chunk_subblock * subblock_tiles;  // DRAM slot tile offset.
                const uint32_t source_address = block_address + source_tile * tile_bytes;
                const uint32_t packed_subblock_offset = slot_offset + packed_tile * tile_bytes;

                for (uint32_t tile = 0; tile < subblock_tiles; ++tile) {
                    const uint32_t tile_row = tile / subblock_n;
                    const uint32_t tile_column = tile % subblock_n;
                    if (block_row + tile_row < valid_rows && block_column + tile_column < valid_columns) {
                        noc_async_write(
                            source_address + tile * tile_bytes,
                            output.get_noc_addr(
                                optimized_gemm_schedule::C_WRITE_bank(record),
                                packed_subblock_offset + tile * tile_bytes,
                                scheduled_noc),
                            tile_bytes,
                            scheduled_noc);
                    }
                }
                noc_async_write_barrier(scheduled_noc);
            }
            dmvk_barrier();

            if (noc_index == 1) {
                cb_pop_front(output_cb, subblock_tiles);
            }
        }
    }
}

#endif

#if defined(ARCH_WORMHOLE) && defined(OPTIMIZED_GEMM_L1_AC)
#include "research/gemm_prefill/kernel/device/resident_l1.hpp"
#endif

// Run shared GEMM data movement with either scheduled packed or ordinary interleaved DRAM I/O.
void kernel_main() {
#if defined(ARCH_WORMHOLE) && defined(OPTIMIZED_GEMM_L1_AC)
    if constexpr (explicit_workers && optimized_gemm_schedule::B_READ_CHUNKS_PER_CORE == 1) {
        run_resident_l1();
        return;
    }
#endif
    const uint32_t input_address_a = get_arg_val<uint32_t>(0);
    const uint32_t input_address_b = get_arg_val<uint32_t>(1);
    const uint32_t output_address = get_arg_val<uint32_t>(2);
    const uint32_t row_start = get_arg_val<uint32_t>(3);
    const uint32_t row_count = get_arg_val<uint32_t>(4);  // Valid output-block rows owned by this core.
    const uint32_t row_slots = get_arg_val<uint32_t>(5);  // Uniform row iterations, including padding.
    const uint32_t column_start = get_arg_val<uint32_t>(6);
    const uint32_t column_count = get_arg_val<uint32_t>(7);  // Valid output-block columns owned by this core.
    const uint32_t column_slots = get_arg_val<uint32_t>(8);  // Uniform column iterations, including padding.

    constexpr uint32_t block_m = get_compile_time_arg_val(0);
    constexpr uint32_t block_n = get_compile_time_arg_val(1);
    constexpr uint32_t block_k = get_compile_time_arg_val(2);
    constexpr uint32_t subblock_m = get_compile_time_arg_val(3);
    constexpr uint32_t subblock_n = get_compile_time_arg_val(4);  // Shared compute and writer tile width.
    static_assert(block_m % subblock_m == 0 && block_n % subblock_n == 0);
    constexpr uint32_t num_kblocks = get_compile_time_arg_val(5);
    constexpr uint32_t matrix_m = get_compile_time_arg_val(6);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(7);
    constexpr bool enable_input_read_lookahead = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t input_cb_blocks = get_compile_time_arg_val(9);
    static_assert(input_cb_blocks >= 2 && input_cb_blocks <= 4);
    constexpr uint32_t input_window = enable_input_read_lookahead ? (input_cb_blocks == 4 ? 3 : 2) : 1;
    constexpr uint32_t input_cb_a = tt::CBIndex::c_0;
    constexpr uint32_t input_cb_b = tt::CBIndex::c_1;
    constexpr uint32_t input_tiles_a = block_m * block_k;
    constexpr uint32_t input_tiles_b = block_k * block_n;
    constexpr uint32_t owned_cb = noc_index == 1 ? input_cb_a : input_cb_b;
    constexpr uint32_t owned_tiles = noc_index == 1 ? input_tiles_a : input_tiles_b;

    const uint32_t x = get_arg_val<uint32_t>(9);  // Packed work column, independent of worker placement.
    const uint32_t y = get_arg_val<uint32_t>(10);  // Packed work row.
    const uint32_t tile_bytes_a = get_tile_size(input_cb_a);
    const uint32_t tile_bytes_b = get_tile_size(input_cb_b);
    const uint32_t tile_bytes_c = get_tile_size(tt::CBIndex::c_16);
#ifndef OPTIMIZED_GEMM_NOSCHED
    const uint32_t a_slot_bytes =  // Padded DRAM slot stride for one scheduled A chunk.
        balanced_chunk_size(input_tiles_a, optimized_gemm_schedule::A_READ_CHUNKS_PER_CORE, 0) * tile_bytes_a;
    const uint32_t b_slot_bytes =  // Padded DRAM slot stride for one scheduled B chunk.
        balanced_chunk_size(input_tiles_b, optimized_gemm_schedule::B_READ_CHUNKS_PER_CORE, 0) * tile_bytes_b;
    const uint32_t a_bank_page_bytes =  // Full packed A byte allocation per DRAM bank.
        row_slots * num_kblocks * optimized_gemm_schedule::A_READ_valid_slots_per_bank_count * a_slot_bytes;
    const uint32_t b_bank_page_bytes =  // Full packed B byte allocation per DRAM bank.
        column_slots * num_kblocks * optimized_gemm_schedule::B_READ_valid_slots_per_bank_count * b_slot_bytes;
#endif
    const uint32_t a_block_bytes = input_tiles_a * tile_bytes_a;
    const uint32_t b_block_bytes = input_tiles_b * tile_bytes_b;
    const uint32_t input_base_a = get_write_ptr(input_cb_a);
    const uint32_t input_base_b = get_write_ptr(input_cb_b);
    const uint32_t owned_base = noc_index == 1 ? input_base_a : input_base_b;
    const uint32_t owned_bytes = noc_index == 1 ? a_block_bytes : b_block_bytes;
    const uint32_t output_base = get_read_ptr(tt::CBIndex::c_16);
    dmvk_barrier();

    for (uint32_t local_row = 0; local_row < row_slots; ++local_row) {
        const uint32_t row_block = row_start + local_row;
        for (uint32_t local_column = 0; local_column < column_slots; ++local_column) {
            const uint32_t column_block = column_start + local_column;
            const bool slot_has_work = local_row < row_count && local_column < column_count;
            const uint32_t output_block_slot = local_row * column_slots + local_column;  // Flattened per-core output slot.

            for (uint32_t k_block = 0; k_block < num_kblocks; ++k_block) {
                const uint32_t remaining_blocks = num_kblocks - k_block;
                const uint32_t reserve_blocks = remaining_blocks < input_window ? remaining_blocks : input_window;
                cb_reserve_back(owned_cb, reserve_blocks * owned_tiles);
                if constexpr (enable_input_read_lookahead) {
                    // The next prefetch reuses the previous multicast source on either local NoC.
                    noc_async_write_barrier();
                }
                dmvk_barrier();
                const uint32_t input_epoch = output_block_slot * num_kblocks + k_block;  // K-block index across output slots.
                // Issue the first window together, then only its newest block.
                const uint32_t read_begin = k_block == 0 ? 0 : k_block + input_window - 1;
                for (uint32_t read_k = read_begin; read_k < k_block + reserve_blocks; ++read_k) {
                    const uint32_t read_epoch = output_block_slot * num_kblocks + read_k;
                    const uint32_t read_slot = read_epoch % input_cb_blocks;
                    const uint32_t dst_a = input_base_a + read_slot * a_block_bytes;
                    const uint32_t dst_b = input_base_b + read_slot * b_block_bytes;
                    const uint32_t trid = enable_input_read_lookahead ? read_epoch % input_window + 1 : 0;
                    if constexpr (enable_input_read_lookahead) {
                        noc_async_read_set_trid(trid);
                    }
#ifdef OPTIMIZED_GEMM_NOSCHED
                    read_interleaved_a<enable_input_read_lookahead>(
                        input_address_a, dst_a, x, local_row, read_k, tile_bytes_a, trid);
                    read_interleaved_b<enable_input_read_lookahead>(
                        input_address_b, dst_b, y, local_column, read_k, tile_bytes_b, trid);
#else
                    constexpr auto mode = enable_input_read_lookahead ? ReadMode::Tagged : ReadMode::Direct;
                    read_scheduled_input<InputOperand::A, mode>(
                        input_address_a, dst_a, x, y, local_row, read_k, num_kblocks,
                        input_tiles_a, a_slot_bytes, a_bank_page_bytes, tile_bytes_a, trid);
                    read_scheduled_input<InputOperand::B, mode>(
                        input_address_b, dst_b, x, y, local_column, read_k, num_kblocks,
                        input_tiles_b, b_slot_bytes, b_bank_page_bytes, tile_bytes_b, trid);
#endif
                }
                if constexpr (enable_input_read_lookahead) {
                    noc_async_read_barrier_with_trid(input_epoch % input_window + 1);
                } else {
                    noc_async_read_barrier();
                }
                dmvk_barrier();

                if constexpr (explicit_workers) {
                    // Both local reads are complete; each RISC publishes its own CB once without remote delivery.
                    cb_push_back(owned_cb, owned_tiles);
                } else {
#ifdef OPTIMIZED_GEMM_NOSCHED
                    constexpr uint32_t root = 0;
                    constexpr uint32_t group_size =
                        noc_index == 1 ? get_compile_time_arg_val(10) : get_compile_time_arg_val(11);
#else
                    const uint32_t root = noc_index == 1 ? optimized_gemm_schedule::A_SCHEDULED_MASTER_COL[y]
                                                         : optimized_gemm_schedule::B_SCHEDULED_MASTER_ROW[x];
                    constexpr uint32_t group_size = noc_index == 1 ? optimized_gemm_schedule::GRID_W
                                                                   : optimized_gemm_schedule::GRID_H;
#endif
                    const uint32_t address = owned_base + (input_epoch % input_cb_blocks) * owned_bytes;
                    multicast_input_block(address, owned_bytes, owned_tiles, root, group_size);
                }
            }
            if constexpr (enable_input_read_lookahead) {
                // Every input tag is complete; verify ordinary read accounting and restore the default tag.
                noc_async_read_barrier();
                noc_async_read_set_trid(0);
            }

            if (slot_has_work) {
#ifdef OPTIMIZED_GEMM_L1_AC
                write_l1_c(output_address, output_base, column_block, matrix_n, block_n, tile_bytes_c);
#elif defined(OPTIMIZED_GEMM_NOSCHED)
                write_interleaved_c(output_address, output_base, row_block, column_block, x, y, tile_bytes_c);
#else
                write_scheduled_c(
                    output_address, output_base, row_block, column_block, local_row, local_column,
                    row_slots, column_slots, matrix_m, matrix_n, block_m, block_n,
                    subblock_m, subblock_n, x, y, tile_bytes_c);
#endif
            }
        }
    }
    noc_async_write_barrier();
    if constexpr (enable_input_read_lookahead) {
        noc_async_atomic_barrier();
    }
}
