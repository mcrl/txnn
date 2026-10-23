#include <algorithm>

#include "research/attention_prefill/kernel/device/producer_kv_layout.hpp"

// Each destination tile belongs to one worker, including when page-table entries alias.
void kernel_main() {
    constexpr uint32_t batch = get_compile_time_arg_val(0), heads = get_compile_time_arg_val(1);
    constexpr uint32_t source_rows = get_compile_time_arg_val(2), cols = get_compile_time_arg_val(3);
    constexpr uint32_t block_rows = get_compile_time_arg_val(4), copy_rows = get_compile_time_arg_val(5);
    constexpr uint32_t cache_blocks = get_compile_time_arg_val(6), table_rows = get_compile_time_arg_val(7);
    constexpr uint32_t table_bytes = get_compile_time_arg_val(8), slots = get_compile_time_arg_val(9);
    constexpr uint32_t workers = get_compile_time_arg_val(10);
    constexpr uint32_t k_words = get_compile_time_arg_val(11);
    const auto* k_layout = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_addr(5 + slots));
    const auto* v_layout = k_layout + k_words;
    constexpr auto k_args = TensorAccessorArgs<12>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto dk_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto dv_args = TensorAccessorArgs<dk_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(0));
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(1));
    const auto cache_k = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(2));
    const auto cache_v = TensorAccessor(dv_args, get_common_arg_val<uint32_t>(3));
    const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(4));
    const uint32_t worker = get_arg_val<uint32_t>(0);
    constexpr uint32_t bytes = get_tile_size(0);
    cb_reserve_back(0, 2 + (table_bytes + bytes - 1) / bytes);
    const uint32_t scratch = get_write_ptr(0), mapping = scratch + 2 * bytes;
    for (uint32_t i = 0; i < slots; ++i) {
        const uint32_t slot = get_common_arg_val<uint32_t>(5 + i);
        const uint32_t src_batch = batch == 1 ? 0 : slot;
        if constexpr (table_rows > 0) {
            noc_async_read(table.get_noc_addr(table_rows == 1 ? 0 : slot), mapping, table_bytes);
            noc_async_read_barrier();
        }
        for (uint32_t row = 0; row < copy_rows; row += block_rows) {
            uint32_t block = slot;
            if constexpr (table_rows > 0) {
                block = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mapping)[row / block_rows];
                if (block >= cache_blocks) {  // Includes the paged fill skip sentinel, -1.
                    continue;
                }
            }
            const uint32_t tiles = std::min(block_rows, copy_rows - row) * cols;
            for (uint32_t head = 0; head < heads; ++head) {
                const uint32_t src = ((src_batch * heads + head) * source_rows + row) * cols;
                const uint32_t dst = (block * heads + head) * block_rows * cols;
                for (uint32_t j = (worker + workers - dst % workers) % workers; j < tiles; j += workers) {
                    noc_async_read(k.get_noc_addr(prefill_kv_page<true>(src + j, k_layout)), scratch, bytes);
                    noc_async_read(v.get_noc_addr(prefill_kv_page<false>(src + j, v_layout)), scratch + bytes, bytes);
                    noc_async_read_barrier();
                    noc_async_write(scratch, cache_k.get_noc_addr(dst + j), bytes);
                    noc_async_write(scratch + bytes, cache_v.get_noc_addr(dst + j), bytes);
                    noc_async_write_barrier();
                }
            }
        }
    }
}
