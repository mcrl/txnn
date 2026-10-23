#pragma once

#include <utility>

#include "api/dataflow/dataflow_api.h"

// Return the first DRAM page and the number of contiguous tiles in this bank and operand.
template <bool TransposeK, typename Layout>
inline std::pair<uint32_t, uint32_t> prefill_kv_page_run(uint32_t tile_id, Layout layout) {
    const uint32_t rows = layout[0], cols = layout[1], blocks = layout[2], chunks = layout[3];
    const uint32_t tiles = rows * cols, within = tile_id % tiles, block_id = tile_id / tiles;
    const uint32_t pos = TransposeK ? (within % cols) * rows + within / cols : within;
    // Chunk j owns [floor(j*tiles/chunks), floor((j+1)*tiles/chunks)).
    const uint32_t chunk = ((pos + 1) * chunks - 1) / tiles;
    const uint32_t first = chunk * tiles / chunks;
    // K advances along sequence within a transposed block column; V advances in storage order.
    const uint32_t bank_run = (chunk + 1) * tiles / chunks - pos;
    const uint32_t column_run = rows - within / cols;
    const uint32_t index = (block_id / blocks) * chunks + chunk;
    // Each word holds four byte origins, two halfwords or one full-width page ID, lowest lane first.
    const uint32_t packing = layout[4], per_word = 1U << packing, bits = 32U >> packing;
    const uint32_t word = layout[5 + (index >> packing)];
    const uint32_t origin = (word >> ((index & (per_word - 1)) * bits)) & (UINT32_MAX >> (32 - bits));
    const uint32_t pages = (tiles + chunks - 1) / chunks;
    return {origin + ((block_id % blocks) * pages + pos - first) * NUM_DRAM_BANKS,
            TransposeK && column_run < bank_run ? column_run : bank_run};
}

template <bool TransposeK, typename Layout>
inline uint32_t prefill_kv_page(uint32_t tile_id, Layout layout) {
    return prefill_kv_page_run<TransposeK>(tile_id, layout).first;
}
