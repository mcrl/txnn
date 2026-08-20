#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_item_metadata.hpp"

// Gather the activation columns of every fixed work item in output-processing order.
void kernel_main() {
    constexpr uint32_t block_k = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
    constexpr auto source_args = TensorAccessorArgs<2>();
    const auto source = TensorAccessor(source_args, get_common_arg_val<uint32_t>(0));
    const auto* metadata = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(1));
    const auto* tasks = gemm_tasks(metadata);
    Noc noc;
    DataflowBuffer activation(0);
    const uint32_t tile_bytes = get_tile_size(0);
    for (uint32_t task = 0; task < metadata[5]; ++task) {
        const uint32_t first = tasks[10 * task];
        const uint32_t blocks = tasks[10 * task + 1];
        for (uint32_t block = 0; block < blocks; ++block) {
            activation.reserve_back(block_k);
            for (uint32_t k = 0; k < block_k && first + block * block_k + k < k_tiles; ++k) {
                noc.async_read(source, activation, tile_bytes,
                    {.page_id = first + block * block_k + k}, {.offset_bytes = k * tile_bytes});
            }
            noc.async_read_barrier();
            activation.push_back(block_k);
        }
    }
}
