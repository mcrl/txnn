#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

// Fills local L1 from the firmware zero region; the caller completes these reads.
FORCE_INLINE void zero_l1_async(const uint32_t l1_address, const uint32_t byte_count) {
    const uint64_t zeros_address = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < byte_count; offset += MEM_ZEROS_SIZE) {
        const uint32_t remaining = byte_count - offset;
        const uint32_t bytes = remaining < MEM_ZEROS_SIZE ? remaining : MEM_ZEROS_SIZE;
        noc_async_read<MEM_ZEROS_SIZE>(zeros_address, l1_address + offset, bytes);
    }
}

// Pack scheduled A/B slots through one bank-oriented reader/writer pipeline.
void kernel_main() {
    constexpr bool is_a = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t matrix_m = get_compile_time_arg_val(1);
    constexpr uint32_t matrix_k = get_compile_time_arg_val(2);
    constexpr uint32_t matrix_n = get_compile_time_arg_val(3);
    constexpr uint32_t block_m = get_compile_time_arg_val(4);
    constexpr uint32_t block_n = get_compile_time_arg_val(5);
    constexpr uint32_t block_k = get_compile_time_arg_val(6);
    constexpr uint32_t row_slots = get_compile_time_arg_val(7);
    constexpr uint32_t column_slots = get_compile_time_arg_val(8);
    constexpr auto input_args = TensorAccessorArgs<9>();

    const uint32_t input_address = get_arg_val<uint32_t>(0);
    const uint32_t output_address = get_arg_val<uint32_t>(1);
    const uint32_t worker = get_arg_val<uint32_t>(2);
    const uint32_t worker_count = get_arg_val<uint32_t>(3);
    const uint32_t lane_count = get_arg_val<uint32_t>(4);
    constexpr uint32_t scratch_tiles = 64;
    constexpr uint32_t tile_bytes = get_tile_size(tt::CBIndex::c_0);
    constexpr uint32_t owners = is_a ? optimized_gemm_schedule::GRID_H : optimized_gemm_schedule::GRID_W;
    constexpr uint32_t owner_slots = is_a ? row_slots : column_slots;
    constexpr uint32_t total_blocks = is_a ? (matrix_m + block_m - 1) / block_m : (matrix_n + block_n - 1) / block_n;
    constexpr uint32_t tiles_per_block = is_a ? block_m * block_k : block_k * block_n;
    constexpr uint32_t read_chunks =
        is_a ? optimized_gemm_schedule::A_READ_CHUNKS_PER_CORE : optimized_gemm_schedule::B_READ_CHUNKS_PER_CORE;
    constexpr uint32_t slots_per_bank =
        is_a ? optimized_gemm_schedule::A_READ_valid_slots_per_bank_count : optimized_gemm_schedule::B_READ_valid_slots_per_bank_count;
    constexpr uint32_t slot_tiles = (tiles_per_block + read_chunks - 1) / read_chunks;
    constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;
    constexpr uint32_t num_kblocks = matrix_k / block_k;
    const auto input = TensorAccessor(input_args, input_address);
    const InterleavedAddrGen<true> packed_output = {
        .bank_base_address = output_address,
        .page_size = owner_slots * num_kblocks * slots_per_bank * slot_bytes,
    };

    uint32_t batch_index = 0;
    for (uint32_t task = worker; task < optimized_gemm_schedule::DRAM_BANK_COUNT * lane_count;
         task += worker_count) {
        const uint32_t bank = task / lane_count;
        const uint32_t lane = task % lane_count;
        constexpr uint32_t transfers = owners * read_chunks;
        uint32_t transfer_by_slot[slots_per_bank];
        for (uint32_t slot = 0; slot < slots_per_bank; ++slot) {
            transfer_by_slot[slot] = transfers;
        }
        for (uint32_t transfer = 0; transfer < transfers; ++transfer) {
            const auto slot = optimized_gemm_schedule::input_read_slot<is_a>(
                transfer / read_chunks, transfer % read_chunks);
            if (slot.bank == bank && slot.ordinal < slots_per_bank && transfer_by_slot[slot.ordinal] == transfers) {
                transfer_by_slot[slot.ordinal] = transfer;
            }
        }
        for (uint32_t slot = 0; slot < slots_per_bank; ++slot) {
            ASSERT(transfer_by_slot[slot] < transfers);
        }

        constexpr uint32_t repetition_tiles = slots_per_bank * slot_tiles;
        // Interleave owner slots to spread partial-column gathers across source banks.
        for (uint32_t work = lane; work < owner_slots * num_kblocks; work += lane_count) {
            const uint32_t local_slot = work % owner_slots;
            const uint32_t k_block = work / owner_slots;
            const uint32_t repetition = local_slot * num_kblocks + k_block;
            for (uint32_t batch_start = 0; batch_start < repetition_tiles; batch_start += scratch_tiles) {
                const uint32_t remaining = repetition_tiles - batch_start;
                const uint32_t batch_tiles = remaining < scratch_tiles ? remaining : scratch_tiles;
                const uint32_t scratch_cb = (batch_index++ & 1U) == 0 ? tt::CBIndex::c_0 : tt::CBIndex::c_1;
                if constexpr (noc_index == 0) {
                    cb_reserve_back(scratch_cb, scratch_tiles);
                    const uint32_t scratch_address = get_write_ptr(scratch_cb);
                    uint32_t filled = 0;
                    while (filled < batch_tiles) {
                        const uint32_t slot = (batch_start + filled) / slot_tiles;
                        const uint32_t slot_tile_start = (batch_start + filled) % slot_tiles;
                        const uint32_t slot_remaining = slot_tiles - slot_tile_start;
                        const uint32_t batch_remaining = batch_tiles - filled;
                        const uint32_t fragment_tiles = slot_remaining < batch_remaining ? slot_remaining : batch_remaining;
                        const uint32_t transfer = transfer_by_slot[slot];
                        const uint32_t owner = transfer / read_chunks, chunk = transfer % read_chunks;
                        const uint32_t block_index = balanced_chunk_start(total_blocks, owners, owner) + local_slot;
                        const bool has_block = local_slot < balanced_chunk_size(total_blocks, owners, owner);
                        const uint32_t chunk_tiles = balanced_chunk_size(tiles_per_block, read_chunks, chunk);
                        const uint32_t chunk_start = balanced_chunk_start(tiles_per_block, read_chunks, chunk);
                        for (uint32_t tile = 0; tile < fragment_tiles; ++tile) {
                            const uint32_t slot_tile = slot_tile_start + tile;
                            const uint32_t block_tile = chunk_start + slot_tile;
                            bool copy_input = has_block && slot_tile < chunk_tiles;
                            uint32_t input_tile = 0;
                            if constexpr (is_a) {
                                const uint32_t global_m = block_index * block_m + block_tile / block_k;
                                const uint32_t global_k = k_block * block_k + block_tile % block_k;
                                copy_input = copy_input && global_m < matrix_m;
                                input_tile = global_m * matrix_k + global_k;
                            } else {
                                const uint32_t global_k = k_block * block_k + block_tile / block_n;
                                const uint32_t global_n = block_index * block_n + block_tile % block_n;
                                copy_input = copy_input && global_n < matrix_n;
                                input_tile = global_k * matrix_n + global_n;
                            }
                            const uint32_t tile_address = scratch_address + (filled + tile) * tile_bytes;
                            if (copy_input) {
                                noc_async_read<tile_bytes>(input.get_noc_addr(input_tile), tile_address, tile_bytes);
                            } else {
                                zero_l1_async(tile_address, tile_bytes);
                            }
                        }
                        filled += fragment_tiles;
                    }
                    noc_async_read_barrier();
                    cb_push_back(scratch_cb, scratch_tiles);
                } else {
                    cb_wait_front(scratch_cb, scratch_tiles);
                    noc_async_write(
                        get_read_ptr(scratch_cb),
                        packed_output.get_noc_addr(bank, (repetition * repetition_tiles + batch_start) * tile_bytes),
                        batch_tiles * tile_bytes);
                    noc_async_writes_flushed();
                    cb_pop_front(scratch_cb, scratch_tiles);
                }
            }
        }
    }
    if constexpr (noc_index == 1) {
        noc_async_write_barrier();
    }
}
