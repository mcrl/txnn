// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "research/attention_prefill/kernel/device/producer_kv_layout.hpp"

// The interleaved split reader sends each sequence row in Q, K, V head order through CB 1.
void kernel_main() {
    constexpr uint32_t sequence_rows = get_compile_time_arg_val(0);
    constexpr uint32_t head_cols = get_compile_time_arg_val(1);
    constexpr uint32_t head_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t q_heads = get_compile_time_arg_val(3);
    constexpr uint32_t kv_heads = get_compile_time_arg_val(4);
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    static_assert(v_args.next_compile_time_args_offset() == PREFILL_V_ACCESSOR_OFFSET);
    constexpr auto packed_args = TensorAccessorArgs<PREFILL_V_ACCESSOR_OFFSET>();

    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(0));
    const auto k = TensorAccessor(k_args, get_arg_val<uint32_t>(1));
    const auto v = TensorAccessor(v_args, get_arg_val<uint32_t>(2));
    const auto packed_v = TensorAccessor(packed_args, get_common_arg_val<uint32_t>(0));
    const auto* layout = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_addr(1));
    const uint32_t blocks = get_arg_val<uint32_t>(3);
    uint32_t row = get_arg_val<uint32_t>(4);
    uint32_t q_first = get_arg_val<uint32_t>(5);
    uint32_t k_first = get_arg_val<uint32_t>(6);
    uint32_t v_first = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb = 1;
    const uint32_t bytes = get_tile_size(cb);
    const auto write_heads = [&](const auto& output, uint32_t first, uint32_t heads, bool write_packed_v) {
        for (uint32_t head = 0; head < heads; ++head, first += head_tiles) {
            for (uint32_t col = 0; col < head_cols; ++col) {
                cb_wait_front(cb, 1);
                const uint32_t tile = first + col, src = get_read_ptr(cb);
                if (!PREFILL_PACKED_V_ONLY || !write_packed_v) {
                    noc_async_write(src, output.get_noc_addr(tile), bytes);
                }
                if (write_packed_v) {
                    noc_async_write(src, packed_v.get_noc_addr(prefill_kv_page<false>(tile, layout)), bytes);
                }
                noc_async_write_barrier();
                cb_pop_front(cb, 1);
            }
        }
    };
    for (uint32_t block = 0; block < blocks; ++block) {
        write_heads(q, q_first, q_heads, false);
        write_heads(k, k_first, kv_heads, false);
        write_heads(v, v_first, kv_heads, true);
        q_first += head_cols;
        k_first += head_cols;
        v_first += head_cols;
        if (++row == sequence_rows) {
            q_first += (q_heads - 1) * head_tiles;
            k_first += (kv_heads - 1) * head_tiles;
            v_first += (kv_heads - 1) * head_tiles;
            row = 0;
        }
    }
}
