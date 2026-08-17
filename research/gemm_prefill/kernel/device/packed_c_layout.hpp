#pragma once

#include <cstdint>
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"

namespace optimized_gemm_layout {

struct PackedCPosition {
    uint32_t y;
    uint32_t x;
    uint32_t chunk;
    uint32_t slot_tiles;
    uint32_t tile_offset;
};

// Invert a balanced contiguous block partition into its owner and local index.
FORCE_INLINE void packed_c_owner(
    uint32_t block, uint32_t blocks, uint32_t partitions, uint32_t& owner, uint32_t& local) {
    const uint32_t base = blocks / partitions;
    const uint32_t extra = blocks % partitions;
    const uint32_t large = (base + 1) * extra;
    if (block < large) {
        owner = block / (base + 1);
        local = block % (base + 1);
    } else {
        owner = extra + (block - large) / base;
        local = (block - large) % base;
    }
}

// Map a logical C tile to its schedule coordinates and in-bank offset excluding the schedule slot.
FORCE_INLINE PackedCPosition packed_c_position(
    uint32_t row, uint32_t column, uint32_t m, uint32_t n, uint32_t bm, uint32_t bn,
    uint32_t sm, uint32_t sn, uint32_t columns, uint32_t grid_h, uint32_t grid_w,
    uint32_t chunks, uint32_t c_slots) {
    uint32_t y, x, local_row, local_column;
    packed_c_owner(row / bm, (m + bm - 1) / bm, grid_h, y, local_row);
    packed_c_owner(column / bn, (n + bn - 1) / bn, grid_w, x, local_column);
    const uint32_t br = row % bm;
    const uint32_t bc = column % bn;
    const uint32_t subcount = subblock_count(bm, bn, sm, sn);
    const uint32_t subbase = subcount / chunks;
    const uint32_t first = subcount - (chunks - 1) * subbase;
    const uint32_t sub = (br / sm) * (bn / sn) + bc / sn;
    // When subbase is zero every valid subblock belongs to the first chunk.
    const uint32_t chunk = sub < first ? 0 : 1 + (sub - first) / subbase;
    const uint32_t start = chunk == 0 ? 0 : first + (chunk - 1) * subbase;
    const uint32_t subblock_tiles = sm * sn;
    const uint32_t slot_tiles = first * subblock_tiles;
    const uint32_t within = (sub - start) * subblock_tiles + (br % sm) * sn + bc % sn;
    return {y, x, chunk, slot_tiles, (local_row * columns + local_column) * c_slots * slot_tiles + within};
}

}  // namespace optimized_gemm_layout
