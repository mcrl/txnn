#pragma once

#include "api/dataflow/dataflow_api.h"
#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/packed_c_layout.hpp"

namespace optimized_data_layout {
namespace schedule {
#include OPTIMIZED_DATA_LAYOUT_LOCAL_HEADER
}

// Reuse the same namespace when multiple ranks select the same device header.
#if OPTIMIZED_DATA_LAYOUT_FORWARD_SCHEDULE == OPTIMIZED_DATA_LAYOUT_LOCAL_SCHEDULE
namespace forward_schedule = schedule;
#else
namespace forward_schedule {
#include OPTIMIZED_DATA_LAYOUT_FORWARD_HEADER
}
#endif
#if OPTIMIZED_DATA_LAYOUT_BACKWARD_SCHEDULE == OPTIMIZED_DATA_LAYOUT_LOCAL_SCHEDULE
namespace backward_schedule = schedule;
#elif OPTIMIZED_DATA_LAYOUT_BACKWARD_SCHEDULE == OPTIMIZED_DATA_LAYOUT_FORWARD_SCHEDULE
namespace backward_schedule = forward_schedule;
#else
namespace backward_schedule {
#include OPTIMIZED_DATA_LAYOUT_BACKWARD_HEADER
}
#endif

constexpr bool predefined = OPTIMIZED_DATA_LAYOUT_C_WRITE_PREDEFINED;
constexpr uint32_t grid_h = schedule::GRID_H, grid_w = schedule::GRID_W;
constexpr uint32_t chunks = schedule::A_READ_CHUNKS_PER_CORE;
constexpr uint32_t a_slots = schedule::A_READ_valid_slots_per_bank_count;
constexpr uint32_t c_chunks = schedule::C_WRITE_CHUNKS_PER_CORE;
constexpr uint32_t c_slots = schedule::C_WRITE_valid_slots_per_bank_count;
constexpr uint32_t geometry[10] = OPTIMIZED_DATA_LAYOUT_GEOMETRY;
constexpr uint32_t m = geometry[0], k = geometry[1], n = geometry[2];
constexpr uint32_t bm = geometry[3], bn = geometry[4], bk = geometry[5];
constexpr uint32_t sm = geometry[6], sn = geometry[7], rows = geometry[8], columns = geometry[9];
constexpr uint32_t a_slot_tiles = (bm * bk + chunks - 1) / chunks;
constexpr uint32_t c_slot_tiles = optimized_gemm_layout::packed_c_slot_tiles(bm, bn, sm, sn, c_chunks);
struct Tile { uint32_t bank; uint32_t offset; };

// Map one logical A tile to the original packed bank and in-bank tile offset.
template <typename Records>
FORCE_INLINE Tile a_tile(uint32_t tile, const Records& records) {
    const uint32_t row = tile / k, col = tile % k;
    uint32_t y, local_row;
    optimized_gemm_layout::packed_c_owner(row / bm, (m + bm - 1) / bm, grid_h, y, local_row);
    const uint32_t in_block = (row % bm) * bk + col % bk;
    uint32_t chunk, local_tile;
    optimized_gemm_layout::packed_c_owner(in_block, bm * bk, chunks, chunk, local_tile);
    const uint32_t record = records[y][chunk];
    return {schedule::A_READ_row_bank(record),
        ((local_row * (k / bk) + col / bk) * a_slots + schedule::A_READ_row_slot_ordinal(record)) * a_slot_tiles +
        local_tile};
}

// Map one logical C tile to the selected GEMM writer's packed slot.
FORCE_INLINE Tile c_tile(uint32_t tile) {
    const uint32_t row = tile / n, col = tile % n;
    const auto position = optimized_gemm_layout::packed_c_position(
        row, col, m, n, bm, bn, sm, sn, columns, grid_h, grid_w, c_chunks, c_slots);
    const uint32_t record = schedule::C_WRITE_packed_at<predefined>(position.chunk, position.y, position.x);
    return {schedule::C_WRITE_bank(record),
        position.tile_offset + schedule::C_WRITE_slot_ordinal(record) * position.slot_tiles};
}

// Read or write the local packed bank without changing its physical page geometry.
template <bool IsA>
struct Accessor {
    uint32_t address;
    uint32_t tile_bytes;
    // Resolve a logical tile using the current physical rank's schedule.
    FORCE_INLINE uint64_t get_noc_addr(uint32_t tile) const {
        const auto mapped = IsA ? a_tile(tile, schedule::A_READ_row_packed) : c_tile(tile);
        const uint32_t page_tiles = IsA ? rows * (k / bk) * a_slots * a_slot_tiles : rows * columns * c_slots * c_slot_tiles;
        const InterleavedAddrGen<true> packed = {.bank_base_address = address, .page_size = page_tiles * tile_bytes};
        return packed.get_noc_addr(mapped.bank, mapped.offset * tile_bytes);
    }
};

// Resolve a Fabric destination through the receiving rank's map and NOC0 bank coordinates.
FORCE_INLINE uint64_t remote_a_address(uint32_t address, uint32_t tile, uint32_t tile_bytes, bool backward) {
    constexpr uint32_t forward_banks[schedule::DRAM_BANK_COUNT][3] = OPTIMIZED_DATA_LAYOUT_FORWARD_BANKS;
    constexpr uint32_t backward_banks[schedule::DRAM_BANK_COUNT][3] = OPTIMIZED_DATA_LAYOUT_BACKWARD_BANKS;
    const auto mapped = backward ? a_tile(tile, backward_schedule::A_READ_row_packed)
                                 : a_tile(tile, forward_schedule::A_READ_row_packed);
    const auto* bank = backward ? backward_banks[mapped.bank] : forward_banks[mapped.bank];
    return get_noc_addr(bank[0], bank[1], address + bank[2] + mapped.offset * tile_bytes, 0);
}

// Zero only unused A slots and edge tiles once per rank before this reader completes.
FORCE_INLINE void zero_a_padding(uint32_t address, uint32_t scratch, uint32_t tile_bytes) {
    zero_l1_range(scratch, tile_bytes);
    const InterleavedAddrGen<true> packed = {.bank_base_address = address,
        .page_size = rows * (k / bk) * a_slots * a_slot_tiles * tile_bytes};
    const uint32_t blocks = (m + bm - 1) / bm;
    for (uint32_t y = 0; y < grid_h; ++y) {
        const uint32_t start = balanced_chunk_start(blocks, grid_h, y);
        const uint32_t count = balanced_chunk_size(blocks, grid_h, y);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t kb = 0; kb < k / bk; ++kb) {
                for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                    const uint32_t record = schedule::A_READ_row_packed_at(y, chunk);
                    const uint32_t begin = balanced_chunk_start(bm * bk, chunks, chunk);
                    const uint32_t valid = balanced_chunk_size(bm * bk, chunks, chunk);
                    const uint32_t first = row < count && (start + row + 1) * bm <= m ? valid : 0;
                    for (uint32_t tile = first; tile < a_slot_tiles; ++tile) {
                        if (row < count && tile < valid && (start + row) * bm + (begin + tile) / bk < m) continue;
                        const uint32_t offset = ((row * (k / bk) + kb) * a_slots +
                            schedule::A_READ_row_slot_ordinal(record)) * a_slot_tiles + tile;
                        noc_async_write(
                            scratch, packed.get_noc_addr(schedule::A_READ_row_bank(record), offset * tile_bytes), tile_bytes);
                    }
                }
            }
        }
    }
    noc_async_write_barrier();
}
}  // namespace optimized_data_layout
