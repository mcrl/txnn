#pragma once

#include <cstdint>

// Locate the fixed ten-word descriptors of consecutive output pieces.
inline const volatile tt_l1_ptr uint32_t* gemm_tasks(const volatile tt_l1_ptr uint32_t* metadata) {
    return metadata + 6 + 5 * metadata[2];
}

// Resolve a periodic proportional route and its bank-local item address.
inline void gemm_work_item(const volatile tt_l1_ptr uint32_t* metadata, uint32_t item,
                           uint32_t& bank, uint32_t& offset, uint32_t& reader_noc, uint32_t& vc) {
    const uint32_t period = metadata[0];
    const uint32_t words = metadata[1];
    const volatile tt_l1_ptr uint32_t* table = gemm_tasks(metadata) + 10 * metadata[5];
    const uint32_t encoded = table[(item % period) * words];
    const uint32_t route_index = words == 1 ? encoded >> 27 : encoded;
    const uint32_t rank = words == 1 ? encoded & ((1u << 27) - 1) : table[(item % period) * words + 1];
    const volatile tt_l1_ptr uint32_t* route = metadata + 6 + 5 * route_index;
    bank = route[0];
    offset = route[1] + (item / period) * route[4] + rank;
    reader_noc = route[2];
    vc = route[3];
}
