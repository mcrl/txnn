#pragma once

#include <cstdint>

// Keep K0/V0 at the CB fronts if complete and needed by the next local query in the same K/V stream.
template <uint32_t q_tiles, uint32_t k_tiles, uint32_t subgroups_per_kv, bool streaming = true>
constexpr bool retain_first_kv_after(uint32_t q_chunk, uint32_t flat_q, uint32_t q_chunks, bool has_next_local) {
    static_assert(q_tiles > 0 && k_tiles > 0 && subgroups_per_kv > 0);
    // Streaming must fill K0/V0 exactly. Standard reads the full block even for a shorter query.
    const bool retainable = streaming ? k_tiles % q_tiles == 0 && q_chunk + 1 == k_tiles / q_tiles
                                      : q_chunk + 1 <= k_tiles / q_tiles;
#ifdef PREFILL_QUERY_ORDER
    // The permutation changes the logical query at the last slot, but preserves the slot's K/V stream.
    const uint32_t stream_slots = q_chunks * subgroups_per_kv;
    return has_next_local && retainable && flat_q % stream_slots + 1 < stream_slots;
#else
    // The last query in head-local zigzag order has logical index floor(q_chunks / 2).
    return has_next_local && retainable &&
           (q_chunk != q_chunks / 2 || (flat_q / q_chunks) % subgroups_per_kv + 1 < subgroups_per_kv);
#endif
}
