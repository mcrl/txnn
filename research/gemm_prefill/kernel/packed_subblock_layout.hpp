#pragma once

#include <cstdint>

namespace optimized_gemm_layout {

// Count fixed subblocks that divide both output-block dimensions.
constexpr uint32_t subblock_count(uint32_t bm, uint32_t bn, uint32_t sm, uint32_t sn) {
    return (bm / sm) * (bn / sn);
}

// Size one C slot by the first front-loaded chunk; packed N subblocks divide BN.
constexpr uint32_t packed_c_slot_tiles(uint32_t bm, uint32_t bn, uint32_t sm, uint32_t sn, uint32_t chunks) {
    const uint32_t count = subblock_count(bm, bn, sm, sn);
    const uint32_t first = count - (chunks - 1) * (count / chunks);
    return first * sm * sn;
}

}  // namespace optimized_gemm_layout
