#pragma once

#include <algorithm>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"

namespace prefill_output {

struct OutputFence {
    static_assert(NUM_DRAM_BANKS < 32);
    uint32_t seen = 0;
    uint32_t pages[NUM_DRAM_BANKS];
    uint32_t words[NUM_DRAM_BANKS];

    // Remember one owned output word per touched bank before returning its tile to compute.
    void note(uint32_t first_page, uint32_t tiles, uint32_t src, uint32_t tile_bytes) {
        if (seen == (1u << NUM_DRAM_BANKS) - 1) {
            return;
        }
        invalidate_l1_cache();
        for (uint32_t i = 0; i < std::min(tiles, uint32_t(NUM_DRAM_BANKS)); ++i) {
            const uint32_t page = first_page + i;
            const uint32_t bank = page % NUM_DRAM_BANKS;
            if ((seen & (1u << bank)) == 0) {
                pages[bank] = page;
                words[bank] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + i * tile_bytes);
                seen |= 1u << bank;
            }
        }
    }

    // Rewrite each saved word on the payload's NoC and unicast VC so its ACK fences that bank.
    template <typename Accessor>
    void finish(Noc noc, const Accessor& output, uint32_t stage) const {
        for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {
            if (seen & (1u << bank)) {
                const uint32_t src = stage + bank * NOC_L1_WRITE_ALIGNMENT_BYTES;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) = words[bank];
                noc.async_write(CoreLocalMem<uint32_t>(src), output, sizeof(uint32_t), {}, {.page_id = pages[bank]});
            }
        }
        noc.async_write_barrier();
    }
};

}  // namespace prefill_output
