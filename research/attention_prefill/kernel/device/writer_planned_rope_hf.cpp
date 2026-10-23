// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "research/attention_prefill/kernel/device/producer_kv_layout.hpp"

void kernel_main() {
    Noc noc;

    uint32_t num_tiles = get_arg_val<uint32_t>(1);
    uint32_t start_id = get_arg_val<uint32_t>(2);

    constexpr uint32_t output_cb_id = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();

    const uint32_t output_tile_bytes = get_tile_size(output_cb_id);
#if PREFILL_WRITE_HEADS
    const auto heads = TensorAccessor(dst_args, get_arg_val<uint32_t>(0), output_tile_bytes);
#endif
    constexpr auto packed_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const auto packed = TensorAccessor(packed_args, get_common_arg_val<uint32_t>(0), output_tile_bytes);
    const auto* layout = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_addr(1));

    CircularBuffer cb_output(output_cb_id);

    uint32_t output_curr_id = start_id;

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_output.wait_front(1);
        uint32_t l1_read_addr = cb_output.get_read_ptr();
#if PREFILL_WRITE_HEADS
        noc.async_write(CoreLocalMem<uint32_t>(l1_read_addr), heads, output_tile_bytes, {}, {.page_id = output_curr_id});
#endif
        noc.async_write(CoreLocalMem<uint32_t>(l1_read_addr), packed, output_tile_bytes, {},
                        {.page_id = prefill_kv_page<PREFILL_PACKED_TRANSPOSE>(output_curr_id, layout)});
        noc.async_write_barrier();
        cb_output.pop_front(1);
        output_curr_id++;
    }
}
