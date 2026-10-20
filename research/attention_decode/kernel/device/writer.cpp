#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"
#include "research/attention_decode/kernel/device/write_head_output.hpp"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"

// Produces progress-ordered masks and reduces each output through its isolated binomial mailbox.
void kernel_main() {
    constexpr uint32_t head_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t sequence_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t value_dim_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t query_heads = get_compile_time_arg_val(4);
    constexpr uint32_t kv_heads = get_compile_time_arg_val(5);
    constexpr uint32_t tree_rounds = get_compile_time_arg_val(6);
    constexpr bool use_current_position = get_compile_time_arg_val(7) == 1;
    constexpr auto output_args = TensorAccessorArgs<8>();
    constexpr uint32_t cb_mask = tt::CBIndex::c_3;
    constexpr uint32_t cb_identity = tt::CBIndex::c_5;
    constexpr uint32_t cb_child_max = tt::CBIndex::c_6;
    constexpr uint32_t cb_child_sum = tt::CBIndex::c_7;
    constexpr uint32_t cb_position = tt::CBIndex::c_8;
    constexpr uint32_t cb_child_output = tt::CBIndex::c_16;
    constexpr uint32_t cb_send_max = tt::CBIndex::c_17;
    constexpr uint32_t cb_send_sum = tt::CBIndex::c_18;
    constexpr uint32_t cb_intermediate = tt::CBIndex::c_19;
    constexpr uint32_t cb_output = tt::CBIndex::c_20;
    constexpr uint32_t cb_send_output = tt::CBIndex::c_21;
    constexpr uint32_t output_tiles = head_tiles * value_dim_tiles;
    constexpr uint32_t chunk_tokens = chunk_tiles * tt::constants::TILE_HEIGHT;
    constexpr uint32_t global_output_tiles = ((query_heads + 31) / 32) * value_dim_tiles;
    const uint32_t output_address = get_common_arg_val<uint32_t>(0);
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(1));
    const volatile uint32_t* positions = nullptr;
    if constexpr (use_current_position) {
        CircularBuffer(cb_position).wait_front(1);
        positions = reinterpret_cast<const volatile uint32_t*>(CircularBuffer(cb_position).get_read_ptr());
    }
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity, ckernel::PoolType::MAX, ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    if constexpr (use_current_position) {
        for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
            const auto* item = packed_kv_layout::item(metadata, ordinal);
            const auto* task = packed_kv_layout::task(metadata, item[0]);
            const uint32_t position = positions[task[0]];
            if (position != UINT32_MAX && item[1] == position / chunk_tokens) {
                generate_mask<cb_mask, head_tiles>(item[1] + 1, chunk_tiles, position);
            }
        }
    }
    Noc noc;
    noc.async_write_barrier();
    for (uint32_t index = 0; index < metadata[0]; ++index) {
        const auto* task = packed_kv_layout::task(metadata, index);
        const uint32_t batch = task[0];
        const uint32_t position = use_current_position ? positions[batch] : sequence_tiles * 32 - 1;
        if constexpr (use_current_position) {
            if (position == UINT32_MAX || task[3] > position / chunk_tokens) {
                continue;
            }
        }
        const uint32_t active_chunks = position / chunk_tokens + 1;
        const bool is_root = task[3] == 0;
        if constexpr (tree_rounds > 0) {
            if (task[4] != UINT32_MAX) {
                constexpr uint32_t tile_bytes = get_tile_size(cb_intermediate);
                constexpr uint32_t stats_bytes = head_tiles * tile_bytes;
                constexpr uint32_t output_bytes = output_tiles * tile_bytes;
                constexpr uint32_t round_bytes = 2 * stats_bytes + output_bytes;
                constexpr uint32_t mailbox_bytes = tree_rounds * round_bytes;
                CircularBuffer intermediate(cb_intermediate);
                volatile tt_l1_ptr uint32_t* semaphore =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(task[4]));
                for (uint32_t round = 0; round < task[9]; ++round) {
                    if (task[packed_kv_layout::child_offset + round] >= active_chunks) {
                        continue;
                    }
                    while (true) {
                        invalidate_l1_cache();
                        if ((*semaphore & (1U << round)) != 0) {
                            break;
                        }
                    }
                    CircularBuffer child_sum(cb_child_sum);
                    CircularBuffer child_max(cb_child_max);
                    CircularBuffer child_output(cb_child_output);
                    child_sum.reserve_back(head_tiles);
                    child_max.reserve_back(head_tiles);
                    child_output.reserve_back(output_tiles);
                    uint32_t source = intermediate.get_read_ptr() + task[4] * mailbox_bytes + round * round_bytes;
                    const uint8_t noc_id = noc.get_noc_id();
                    UnicastEndpoint endpoint;
                    noc.async_read(endpoint, CoreLocalMem<uint32_t>(child_sum.get_write_ptr()), stats_bytes,
                        {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = source}, {});
                    source += stats_bytes;
                    noc.async_read(endpoint, CoreLocalMem<uint32_t>(child_max.get_write_ptr()), stats_bytes,
                        {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = source}, {});
                    source += stats_bytes;
                    noc.async_read(endpoint, CoreLocalMem<uint32_t>(child_output.get_write_ptr()), output_bytes,
                        {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = source}, {});
                    noc.async_read_barrier();
                    child_sum.push_back(head_tiles);
                    child_max.push_back(head_tiles);
                    child_output.push_back(output_tiles);
                }
                if (!is_root) {
                    CircularBuffer send_sum(cb_send_sum);
                    CircularBuffer send_max(cb_send_max);
                    CircularBuffer send_output(cb_send_output);
                    send_sum.wait_front(head_tiles);
                    send_max.wait_front(head_tiles);
                    send_output.wait_front(output_tiles);
                    uint32_t destination = intermediate.get_write_ptr() + task[5] * mailbox_bytes + task[8] * round_bytes;
                    UnicastEndpoint endpoint;
                    noc.async_write(CoreLocalMem<uint32_t>(send_sum.get_read_ptr()), endpoint, stats_bytes, {},
                        {.noc_x = task[6], .noc_y = task[7], .addr = destination});
                    destination += stats_bytes;
                    noc.async_write(CoreLocalMem<uint32_t>(send_max.get_read_ptr()), endpoint, stats_bytes, {},
                        {.noc_x = task[6], .noc_y = task[7], .addr = destination});
                    destination += stats_bytes;
                    noc.async_write(CoreLocalMem<uint32_t>(send_output.get_read_ptr()), endpoint, output_bytes, {},
                        {.noc_x = task[6], .noc_y = task[7], .addr = destination});
                    noc.async_write_barrier();
                    Semaphore<>(task[5]).up(noc, task[6], task[7], 1U << task[8]);
                    send_sum.pop_front(head_tiles);
                    send_max.pop_front(head_tiles);
                    send_output.pop_front(output_tiles);
                    noc.async_atomic_barrier();
                    continue;
                }
            }
        }
        CircularBuffer output(cb_output);
        output.wait_front(output_tiles);
        const auto writer = TensorAccessor(output_args, output_address);
        if constexpr (output_args.is_sharded) {
            write_concatenated_heads<query_heads / kv_heads, value_dim_tiles>(noc, output, writer, batch, task[1]);
        } else {
            write_head_output<query_heads, kv_heads, value_dim_tiles>(
                noc, output, writer, batch * global_output_tiles, task[1]);
        }
        noc.async_write_barrier();
        output.pop_front(output_tiles);
    }
    if constexpr (use_current_position) {
        CircularBuffer(cb_position).pop_front(1);
    }
}
