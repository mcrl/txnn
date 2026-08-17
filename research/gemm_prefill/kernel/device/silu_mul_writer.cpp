#include "research/gemm_prefill/kernel/device/silu_mul_map.hpp"

#if OPTIMIZED_GEMM_BRIDGE_SINGLE_CHUNK

// Writes whole computed tile batches directly into every downstream packed-A bank slot.
void kernel_main() {
    constexpr uint32_t output_cb = tt::CBIndex::c_2;
    const uint32_t output_address = get_arg_val<uint32_t>(0);
    const uint32_t x = get_absolute_logical_x();
    const uint32_t y = get_absolute_logical_y();
    const InterleavedAddrGen<true> output = {.bank_base_address = output_address, .page_size = dest_page_bytes};

    for (uint32_t local_row = 0; local_row < dest_rows; ++local_row) {
        for (uint32_t k_block = x; k_block < dest_kblocks; k_block += schedule::GRID_W) {
            const uint32_t repetition = local_row * dest_kblocks + k_block;
            for (uint32_t chunk = 0; chunk < dest_chunks; ++chunk) {
                const auto slot = schedule::input_read_slot<true>(y, chunk);
                const uint32_t offset = (repetition * dest_slots + slot.ordinal) * dest_slot_tiles;
                for (uint32_t start = 0; start < dest_slot_tiles; start += batch_tiles) {
                    cb_wait_front(output_cb, batch_tiles);
                    noc_async_write(
                        get_read_ptr(output_cb), output.get_noc_addr(slot.bank, (offset + start) * bridge_tile_bytes),
                        batch_tiles * bridge_tile_bytes);
                    noc_async_write_barrier();
                    cb_pop_front(output_cb, batch_tiles);
                }
            }
        }
    }
}

#else

// Write the product directly into unchanged packed-A slots and explicitly clear padding.
void kernel_main() {
    const uint32_t output = get_arg_val<uint32_t>(0);
    const uint32_t worker = get_arg_val<uint32_t>(1);
    const uint32_t task_count = get_arg_val<uint32_t>(2);
    cb_reserve_back(4, 1);
    const uint32_t zero = get_write_ptr(4);
    zero_l1_range(zero, bridge_tile_bytes);
    const InterleavedAddrGen<true> destination = {.bank_base_address = output, .page_size = dest_page_bytes};
    for (uint32_t index = 0; index < task_count; ++index) {
        const auto slot = bridge_slot(worker + bridge_workers * index);
        for (uint32_t tile = 0; tile < dest_slot_tiles; ++tile) {
            cb_wait_front(2, 1);
            uint32_t m, n;
            const uint32_t source = bridge_coordinate(slot, tile, m, n) ? get_read_ptr(2) : zero;
            const uint32_t offset = (slot.local_slot * dest_slot_tiles + tile) * bridge_tile_bytes;
            noc_async_write(source, destination.get_noc_addr(slot.bank, offset), bridge_tile_bytes);
            noc_async_write_barrier();
            cb_pop_front(2, 1);
        }
    }
}

#endif
