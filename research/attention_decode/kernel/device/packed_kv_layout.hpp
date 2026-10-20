#pragma once

#include <cstdint>

namespace packed_kv_layout {

constexpr uint32_t header_words = 7;
constexpr uint32_t reduction_rounds = 8;
constexpr uint32_t child_offset = 10;
constexpr uint32_t task_words = child_offset + reduction_rounds;

// Return the left-face row index for a logical row in a 32x32 tiled tensor.
constexpr uint32_t tile_face_row(uint32_t row) { return row < 16 ? row : row + 16; }

// Returns one immutable output task from the core-local metadata tensor.
inline const volatile uint32_t* task(const volatile uint32_t* metadata, uint32_t index) {
    return metadata + header_words + index * task_words;
}

// Returns task index, global chunk, and local output ordinal in chronological processing order.
inline const volatile uint32_t* item(const volatile uint32_t* metadata, uint32_t index) {
    return metadata + metadata[2] + 3 * index;
}

// Resolves one progress-ordered work item through the proportional route period.
inline void resolve_work_item(
    uint32_t local_work_item, const volatile uint32_t* metadata, uint32_t& bank, uint32_t& bank_slot,
    uint32_t& work_item, uint32_t& reader_noc) {
    const uint32_t period = metadata[5];
    const uint32_t words = metadata[6];
    const uint32_t cycle = local_work_item / period;
    const uint32_t index = local_work_item % period;
    const volatile uint32_t* lookup = metadata + metadata[4] + index * words;
    const uint32_t encoded = lookup[0];
    const uint32_t route_index = words == 1 ? encoded >> 27 : encoded;
    const uint32_t rank = words == 1 ? encoded & ((1U << 27) - 1) : lookup[1];
    const volatile uint32_t* route = metadata + metadata[3] + 5 * route_index;
    bank = route[0];
    bank_slot = route[1];
    work_item = route[2] + cycle * route[4] + rank;
    reader_noc = route[3];
}

}  // namespace packed_kv_layout
