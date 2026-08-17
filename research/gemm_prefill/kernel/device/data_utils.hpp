#pragma once

#include "api/dataflow/dataflow_api.h"

// Clears an aligned L1 range to zero.
FORCE_INLINE void zero_l1_range(const uint32_t l1_address, const uint32_t byte_count) {
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_address);
    for (uint32_t word = 0; word < byte_count / sizeof(uint32_t); ++word) {
        words[word] = 0;
    }
}

// Returns one front-balanced chunk size.
FORCE_INLINE uint32_t
balanced_chunk_size(const uint32_t total_items, const uint32_t chunk_count, const uint32_t chunk_index) {
    const uint32_t base = total_items / chunk_count;
    const uint32_t remainder = total_items % chunk_count;
    return base + (chunk_index < remainder ? 1 : 0);
}

// Returns one front-balanced chunk start.
FORCE_INLINE uint32_t
balanced_chunk_start(const uint32_t total_items, const uint32_t chunk_count, const uint32_t chunk_index) {
    const uint32_t base = total_items / chunk_count;
    const uint32_t remainder = total_items % chunk_count;
    return chunk_index * base + (chunk_index < remainder ? chunk_index : remainder);
}

// Returns one first-chunk-loaded partition size.
FORCE_INLINE uint32_t
front_loaded_chunk_size(const uint32_t total_items, const uint32_t chunk_count, const uint32_t chunk_index) {
    const uint32_t base = total_items / chunk_count;
    return chunk_index == 0 ? total_items - base * (chunk_count - 1) : base;
}

// Returns one first-chunk-loaded partition start.
FORCE_INLINE uint32_t
front_loaded_chunk_start(const uint32_t total_items, const uint32_t chunk_count, const uint32_t chunk_index) {
    if (chunk_index == 0) {
        return 0;
    }
    return front_loaded_chunk_size(total_items, chunk_count, 0) + (chunk_index - 1) * (total_items / chunk_count);
}

// Returns the real tile extent in one possibly partial block.
FORCE_INLINE uint32_t
valid_block_extent(const uint32_t total_tiles, const uint32_t block_tiles, const uint32_t block_index) {
    const uint32_t start = block_index * block_tiles;
    if (start >= total_tiles) {
        return 0;
    }
    const uint32_t remaining = total_tiles - start;
    return remaining < block_tiles ? remaining : block_tiles;
}

// Joins the two data-movement RISC processors on one Tensix core.
FORCE_INLINE void dmvk_barrier() {
    constexpr uint32_t a_to_b_cb = tt::CBIndex::c_25;  // Barrier token from the NoC1 RISC to the NoC0 RISC.
    constexpr uint32_t b_to_a_cb = tt::CBIndex::c_26;  // Barrier token from the NoC0 RISC to the NoC1 RISC.
    constexpr uint32_t outgoing_cb = noc_index == 1 ? a_to_b_cb : b_to_a_cb;
    constexpr uint32_t incoming_cb = noc_index == 1 ? b_to_a_cb : a_to_b_cb;
    cb_reserve_back(outgoing_cb, 1);
    cb_push_back(outgoing_cb, 1);
    cb_wait_front(incoming_cb, 1);
    cb_pop_front(incoming_cb, 1);
}

// Read one DRAM chunk on this RISC's NoC, optionally using an input-epoch transaction ID.
template <bool prefetch>
FORCE_INLINE void read_dram_chunk(
    const uint64_t source, const uint32_t destination, const uint32_t bytes, const uint32_t trid) {
    if constexpr (prefetch) {
        uint32_t offset = 0;  // Bytes already issued within this chunk.
        noc_async_read_one_packet_set_state(source, NOC_MAX_BURST_SIZE);
        for (; offset + NOC_MAX_BURST_SIZE <= bytes; offset += NOC_MAX_BURST_SIZE) {
            noc_async_read_one_packet_with_state_with_trid(
                static_cast<uint32_t>(source), offset, destination + offset, trid);
        }
        if (offset < bytes) {
            noc_async_read_one_packet_set_state(source, bytes - offset);
            noc_async_read_one_packet_with_state_with_trid(
                static_cast<uint32_t>(source), offset, destination + offset, trid);
        }
        return;
    }
    noc_async_read(source, destination, bytes);
}

// Publish the sender's CB before multicast and each peer's CB after it observes the ready signal.
FORCE_INLINE void multicast_input_block(
    const uint32_t l1_address, const uint32_t byte_count, const uint32_t tiles,
    const uint32_t root, const uint32_t group_size) {
    constexpr bool row = noc_index == 1;
    constexpr uint32_t input_cb = row ? tt::CBIndex::c_0 : tt::CBIndex::c_1;
    const uint32_t x = get_absolute_logical_x();
    const uint32_t y = get_absolute_logical_y();
    const uint32_t sender_semaphore_address = get_semaphore(row ? 0 : 2);
    const uint32_t receiver_semaphore_address = get_semaphore(row ? 1 : 3);
    volatile tt_l1_ptr uint32_t* sender_semaphore =  // Counts peers with reserved receive space.
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_semaphore_address);
    volatile tt_l1_ptr uint32_t* receiver_semaphore =  // Signals payload readiness to each peer.
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_semaphore_address);
    const auto sender = get_virtual_coord_from_worker_logical_coord(row ? root : x, row ? y : root);
    if ((row ? x : y) == root) {
        cb_push_back(input_cb, tiles);
        const auto first = get_virtual_coord_from_worker_logical_coord(row ? 0 : x, row ? y : 0);
        const auto last = get_virtual_coord_from_worker_logical_coord(row ? group_size - 1 : x, row ? y : group_size - 1);
        const auto start = noc_index == 0 ? first : last;
        const auto end = noc_index == 0 ? last : first;
        noc_semaphore_wait(sender_semaphore, group_size - 1);
        noc_semaphore_set(sender_semaphore, 0);
        const uint64_t data_address =
            get_noc_multicast_addr(start.x, start.y, end.x, end.y, l1_address);
        noc_async_write_multicast(l1_address, data_address, byte_count, group_size - 1, true);
#ifdef ARCH_BLACKHOLE
        // Order payload and semaphore commands issued through separate Blackhole FIFOs.
        noc_async_writes_flushed();
#endif
        *receiver_semaphore = VALID;
        const uint64_t signal_address = get_noc_multicast_addr(
            start.x, start.y, end.x, end.y, receiver_semaphore_address);
        noc_semaphore_set_multicast(receiver_semaphore_address, signal_address, group_size - 1);
        noc_async_writes_flushed();
    } else {
        noc_semaphore_set(receiver_semaphore, INVALID);
        noc_semaphore_inc(get_noc_addr(sender.x, sender.y, sender_semaphore_address), 1);
        noc_semaphore_wait(receiver_semaphore, VALID);
        cb_push_back(input_cb, tiles);
    }
}
