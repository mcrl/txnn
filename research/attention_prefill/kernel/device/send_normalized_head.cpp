#include "api/dataflow/dataflow_api.h"

// Forward one complete BF16 normalized head row into its paired RoPE worker's reserved L1 slot.
void kernel_main() {
    constexpr uint32_t norm_output = 16, rope_input = 4, width = 4;
    const uint32_t rows = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    const uint32_t sem = get_semaphore(0);
    auto* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    for (uint32_t row = 0; row < rows; ++row) {
        cb_wait_front(norm_output, width);
        noc_semaphore_wait(credit, 1);
        noc_semaphore_set(credit, 0);
        noc_async_write(get_read_ptr(norm_output), get_noc_addr(x, y, get_write_ptr(rope_input)),
                        width * get_tile_size(norm_output));
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        cb_pop_front(norm_output, width);
    }
    noc_async_atomic_barrier();
}
