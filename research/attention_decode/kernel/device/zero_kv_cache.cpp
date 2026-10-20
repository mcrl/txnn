#include "api/dataflow/dataflow_api.h"

// Zero disjoint interleaved pages with one immutable scratch page per DRAM bank.
void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t banks = get_compile_time_arg_val(2);
    constexpr uint32_t grid_width = get_compile_time_arg_val(3);
    constexpr auto output_args = TensorAccessorArgs<4>();
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(0));
    const uint32_t bank = get_absolute_logical_y() * grid_width + get_absolute_logical_x();
    constexpr uint32_t scratch_cb = tt::CBIndex::c_0;
    cb_reserve_back(scratch_cb, 1);
    const uint32_t scratch = get_write_ptr(scratch_cb);
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t word = 0; word < page_bytes / sizeof(uint32_t); ++word) {
        words[word] = 0;
    }
    for (uint32_t page = bank; page < pages; page += banks) {
        noc_async_write(scratch, output.get_noc_addr(page), page_bytes);
    }
    noc_async_write_barrier();
}
