#include "research/gemm_prefill/kernel/device/silu_mul_map.hpp"

#if OPTIMIZED_GEMM_BRIDGE_SINGLE_CHUNK

// Reads paired packed-C tiles in downstream packed-A order, zeroing every unused destination slot.
void kernel_main() {
    const uint32_t gate_address = get_arg_val<uint32_t>(0);
    const uint32_t up_address = get_arg_val<uint32_t>(1);
    const uint32_t row_start = get_arg_val<uint32_t>(2);
    const uint32_t row_count = get_arg_val<uint32_t>(3);
    const uint32_t x = get_absolute_logical_x();
    constexpr uint32_t gate_cb = tt::CBIndex::c_0;
    constexpr uint32_t up_cb = tt::CBIndex::c_1;
    const InterleavedAddrGen<true> gate = {.bank_base_address = gate_address, .page_size = source_page_bytes};
    const InterleavedAddrGen<true> up = {.bank_base_address = up_address, .page_size = source_page_bytes};

    for (uint32_t local_row = 0; local_row < dest_rows; ++local_row) {
        for (uint32_t k_block = x; k_block < dest_kblocks; k_block += schedule::GRID_W) {
            for (uint32_t chunk = 0; chunk < dest_chunks; ++chunk) {
                const uint32_t chunk_start = balanced_chunk_start(dest_block_tiles, dest_chunks, chunk);
                const uint32_t chunk_tiles = balanced_chunk_size(dest_block_tiles, dest_chunks, chunk);
                for (uint32_t start = 0; start < dest_slot_tiles; start += batch_tiles) {
                    cb_reserve_back(gate_cb, batch_tiles);
                    cb_reserve_back(up_cb, batch_tiles);
                    const uint32_t gate_l1 = get_write_ptr(gate_cb);
                    const uint32_t up_l1 = get_write_ptr(up_cb);
                    for (uint32_t tile = 0; tile < batch_tiles;) {
                        const uint32_t slot_tile = start + tile;
                        const uint32_t block_tile = chunk_start + slot_tile;
                        const uint32_t m = (row_start + local_row) * dest_bm + block_tile / dest_bk;
                        const uint32_t k = k_block * dest_bk + block_tile % dest_bk;
                        if (local_row >= row_count || slot_tile >= chunk_tiles || m >= bridge_m) {
                            zero_l1_range(gate_l1 + tile * bridge_tile_bytes, bridge_tile_bytes);
                            zero_l1_range(up_l1 + tile * bridge_tile_bytes, bridge_tile_bytes);
                            ++tile;
                            continue;
                        }
                        const auto [bank, offset] = bridge_source_offset(m, k);
                        // A source subblock row is contiguous in one bank; keep the destination row and CB batch intact.
                        uint32_t run = batch_tiles - tile;
                        const uint32_t valid_remaining = chunk_tiles - slot_tile;
                        const uint32_t row_remaining = dest_bk - block_tile % dest_bk;
                        const uint32_t source_remaining = source_sn - k % source_sn;
                        run = run < valid_remaining ? run : valid_remaining;
                        run = run < row_remaining ? run : row_remaining;
                        run = run < source_remaining ? run : source_remaining;
                        noc_async_read(gate.get_noc_addr(bank, offset), gate_l1 + tile * bridge_tile_bytes, run * bridge_tile_bytes);
                        noc_async_read(up.get_noc_addr(bank, offset), up_l1 + tile * bridge_tile_bytes, run * bridge_tile_bytes);
                        tile += run;
                    }
                    noc_async_read_barrier();
                    cb_push_back(gate_cb, batch_tiles);
                    cb_push_back(up_cb, batch_tiles);
                }
            }
        }
    }
}

#else

// Stream selected packed gate/up tiles in the consumer's packed-A task order.
void kernel_main() {
    const InterleavedAddrGen<true> gate = {.bank_base_address = get_arg_val<uint32_t>(0), .page_size = source_page_bytes};
    const InterleavedAddrGen<true> up = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = source_page_bytes};
    const uint32_t worker = get_arg_val<uint32_t>(2);
    const uint32_t task_count = get_arg_val<uint32_t>(3);
    for (uint32_t index = 0; index < task_count; ++index) {
        const auto slot = bridge_slot(worker + bridge_workers * index);
        for (uint32_t tile = 0; tile < dest_slot_tiles; ++tile) {
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            const uint32_t gate_l1 = get_write_ptr(0);
            const uint32_t up_l1 = get_write_ptr(1);
            uint32_t m, n;
            if (bridge_coordinate(slot, tile, m, n)) {
                const auto [bank, offset] = bridge_source_offset(m, n);
                noc_async_read(gate.get_noc_addr(bank, offset), gate_l1, bridge_tile_bytes);
                noc_async_read(up.get_noc_addr(bank, offset), up_l1, bridge_tile_bytes);
                noc_async_read_barrier();
            } else {
                zero_l1_range(gate_l1, bridge_tile_bytes);
                zero_l1_range(up_l1, bridge_tile_bytes);
            }
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        }
    }
}

#endif
