#pragma once

#include <cstdint>

#ifndef OPTIMIZED_GEMM_SCHEDULE_HEADER
#error "OPTIMIZED_GEMM_SCHEDULE_HEADER must be defined"
#endif

#ifndef OPTIMIZED_GEMM_C_WRITE_PREDEFINED
#define OPTIMIZED_GEMM_C_WRITE_PREDEFINED 1
#endif

namespace optimized_gemm_schedule {
#include OPTIMIZED_GEMM_SCHEDULE_HEADER

struct InputReadSlot {
    uint32_t bank;
    uint32_t noc;
    uint32_t ordinal;
};

// Decode the packed read slot for an A row or a B column.
template <bool is_a>
FORCE_INLINE InputReadSlot input_read_slot(uint32_t owner, uint32_t chunk) {
    if constexpr (is_a) {
        const auto record = A_READ_row_packed_at(owner, chunk);
        return {A_READ_row_bank(record), A_READ_row_noc(record), A_READ_row_slot_ordinal(record)};
    } else {
        const auto record = B_READ_col_packed_at(owner, chunk);
        return {B_READ_col_bank(record), B_READ_col_noc(record), B_READ_col_slot_ordinal(record)};
    }
}
}  // namespace optimized_gemm_schedule
