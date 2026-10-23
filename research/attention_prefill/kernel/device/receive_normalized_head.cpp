#include "api/dataflow/dataflow_api.h"

// Each logical [batch, head, sequence] row uses that sequence position in the shared rotary tables.
void kernel_main() {
    constexpr uint32_t input = 4, cos_cb = 5, sin_cb = 6, transform_cb = 7, width = 4;
    constexpr uint32_t sequence_tiles = get_compile_time_arg_val(0);
    constexpr auto cos_args = TensorAccessorArgs<1>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto transform_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    const auto cos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(0));
    const auto sin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(1));
    const auto transform = TensorAccessor(transform_args, get_common_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2), y = get_arg_val<uint32_t>(3);
    const uint32_t sem = get_semaphore(0);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    cb_reserve_back(transform_cb, 1);
    noc_async_read_page(0, transform, get_write_ptr(transform_cb));
    noc_async_read_barrier();
    cb_push_back(transform_cb, 1);
    for (uint32_t row = first; row < first + count; ++row) {
        cb_reserve_back(input, width);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        cb_reserve_back(cos_cb, width);
        cb_reserve_back(sin_cb, width);
        const uint32_t start = row % sequence_tiles * width;
        for (uint32_t col = 0; col < width; ++col) {
            noc_async_read_page(start + col, cos, get_write_ptr(cos_cb) + col * get_tile_size(cos_cb));
            noc_async_read_page(start + col, sin, get_write_ptr(sin_cb) + col * get_tile_size(sin_cb));
        }
        noc_async_read_barrier();
        cb_push_back(cos_cb, width);
        cb_push_back(sin_cb, width);
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
        cb_push_back(input, width);
    }
    noc_async_atomic_barrier();
}
