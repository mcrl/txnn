#include "research/attention_decode/kernel/optimized_attention_decode_device_operation.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt;
using namespace tt::tt_metal;
using namespace optimized_attention_config;

// Builds one uniform launch with resident per-output states and isolated reduction mailboxes.
ProgramDescriptor OptimizedAttentionDecodeDeviceOperation::create_descriptor(
    const operation_attributes_t& attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    ProgramDescriptor descriptor;
    const auto& program_config = attributes.program_config;
    const auto& workers = select_workers(program_config, tensor_args.query, mesh_dispatch_coordinate);
    const uint32_t batch = tensor_args.query.logical_shape()[1];
    uint32_t tree_rounds = 0, storage_tasks = 0, mailbox_slots = 0;
    for (const auto& worker : workers) {
        storage_tasks = std::max<uint32_t>(storage_tasks, worker.tasks.size());
        for (const auto& task : worker.tasks) {
            tree_rounds = std::max(tree_rounds, std::bit_width(task.group_size - 1));
            if (task.group_size > 1) {
                mailbox_slots = std::max(mailbox_slots, task.mailbox_slot + 1);
            }
        }
    }
    const bool has_reduction = tree_rounds > 0;
    const auto cores = plan_core_set(workers);
    const tt::tt_metal::Tile half_tile({16, 32});
    const tt::tt_metal::Tile full_tile({32, 32});
    constexpr DataFormat bf16 = DataFormat::Float16_b;
    const uint32_t query_heads = tensor_args.query.logical_shape()[2];
    const uint32_t head_dim = tensor_args.query.logical_shape()[3];
    const uint32_t global_head_tiles = (query_heads - 1) / 32 + 1;
    const uint32_t heads_per_kv = query_heads / attributes.kv_heads;
    const uint32_t group_head_tiles = (heads_per_kv - 1) / 32 + 1;
    const uint32_t dim_tiles = head_dim / 32;
    const uint32_t chunk_tokens = program_config.kv_chunk_size;
    const uint32_t chunk_tiles = chunk_tokens / 32;
    const uint32_t sequence_tiles = static_cast<uint32_t>(program_config.capacity() / 32);
    TT_FATAL(uint64_t(global_head_tiles) * dim_tiles <= UINT16_MAX &&
                 uint64_t(chunk_tiles) * dim_tiles <= UINT16_MAX &&
                 uint64_t(group_head_tiles) * chunk_tiles <= UINT16_MAX,
             "optimized attention tile counts exceed the circular-buffer ABI");
    const DataFormat query_format = datatype_to_dataformat_converter(tensor_args.query.dtype());
    const DataFormat kv_format = datatype_to_dataformat_converter(packed_kv_dtype(tensor_args.packed_kv));
    const DataFormat output_format = datatype_to_dataformat_converter(tensor_return_value.dtype());
    const bool use_half_tile = heads_per_kv <= 16 && query_format == bf16;
    const auto& query_work_tile = use_half_tile ? half_tile : full_tile;
    const uint32_t q_tiles = group_head_tiles * dim_tiles;
    const uint32_t global_q_tiles = global_head_tiles * dim_tiles;
    const uint32_t plane_tiles = chunk_tiles * dim_tiles;
    TT_FATAL(uint64_t(storage_tasks) * q_tiles <= UINT16_MAX,
             "resident attention queries and states exceed the circular-buffer page ABI");
    const bool use_current_position = tensor_args.current_position.has_value();
    const uint32_t position_page_bytes = use_current_position
                                             ? tensor_args.current_position->buffer()->aligned_page_size()
                                             : 0;
    const uint32_t dst_size = attributes.fp32_dest_acc_en ? 4 : 8;
    // Use the largest tile divisor that fits the destination registers.
    uint32_t qk_subblock_width = std::min(chunk_tiles, dst_size);
    while (chunk_tiles % qk_subblock_width != 0) {
        --qk_subblock_width;
    }
    uint32_t out_subblock_width = std::min(dim_tiles, dst_size);
    while (dim_tiles % out_subblock_width != 0) {
        --out_subblock_width;
    }
    const uint32_t scale_packed = std::bit_cast<uint32_t>(1.0f / std::sqrt(static_cast<float>(head_dim)));

    auto* query_buffer = tensor_args.query.buffer();
    auto* packed_kv_buffer = tensor_args.packed_kv.buffer();
    auto* position_buffer = use_current_position ? tensor_args.current_position->buffer() : nullptr;
    auto* output_buffer = tensor_return_value.buffer();
    const uint32_t query_read_alignment =
        query_buffer->is_dram() ? hal::get_dram_alignment() : hal::get_l1_alignment();
    const bool direct_query_read = query_format == bf16 && (heads_per_kv * 32) % query_read_alignment == 0;
    const bool shared_head_tiles = attributes.kv_heads > 1 && heads_per_kv % 32 != 0;

    const char* compact_dispatch = std::getenv("TT_RESEARCH_DECODE_COMPACT_DISPATCH");
    auto* device = tensor_args.query.device();
    const bool broadcast_config = compact_dispatch && std::string(compact_dispatch) == "1" &&
                                  device->get_active_sub_device_manager_id() == device->get_default_sub_device_manager_id();
    const auto config_cores = broadcast_config ? CoreRangeSet(cores.bounding_box()) : cores;

    // Each tensor tile occupies one CB page in its declared format.
    auto tile_cb = [&](CBIndex index, DataFormat format, const tt::tt_metal::Tile& tile, uint32_t pages) {
        append_attention_cb(descriptor, config_cores, index, format, tile.get_tile_size(format), pages, tile);
    };
    tile_cb(CBIndex::c_0, query_format, query_work_tile, storage_tasks * q_tiles);
    if (has_reduction) {
        tile_cb(CBIndex::c_19, bf16, query_work_tile, mailbox_slots * tree_rounds * (q_tiles + 2 * group_head_tiles));
        for (const auto index : {CBIndex::c_6, CBIndex::c_7, CBIndex::c_22, CBIndex::c_17, CBIndex::c_18}) {
            tile_cb(index, bf16, query_work_tile, group_head_tiles);
        }
        for (const auto index : {CBIndex::c_16, CBIndex::c_21}) {
            tile_cb(index, bf16, query_work_tile, q_tiles);
        }
        if (attributes.fp32_dest_acc_en) {
            tile_cb(CBIndex::c_23, bf16, query_work_tile, q_tiles);
        }
    }
    if (shared_head_tiles && !direct_query_read) {
        tile_cb(CBIndex::c_4, query_format, full_tile, global_q_tiles);
    }
    tile_cb(CBIndex::c_1, kv_format, full_tile, plane_tiles);
    tile_cb(CBIndex::c_2, kv_format, full_tile, plane_tiles);
    if (use_current_position) {
        tile_cb(CBIndex::c_3, bf16, query_work_tile, group_head_tiles * chunk_tiles);
        for (const auto index : {CBIndex::c_15, CBIndex::c_8}) {
            append_attention_cb(descriptor, config_cores, index, DataFormat::Int32, position_page_bytes);
        }
    }
    tile_cb(CBIndex::c_5, bf16, query_work_tile, 1);
    tile_cb(CBIndex::c_31, bf16, query_work_tile, group_head_tiles);
    tile_cb(CBIndex::c_24, bf16, query_work_tile, group_head_tiles * chunk_tiles);
    tile_cb(CBIndex::c_25, bf16, query_work_tile, q_tiles);
    tile_cb(CBIndex::c_26, bf16, query_work_tile, storage_tasks * q_tiles);
    for (const auto index : {CBIndex::c_27, CBIndex::c_28, CBIndex::c_29, CBIndex::c_30}) {
        tile_cb(index, bf16, query_work_tile, storage_tasks * group_head_tiles);
    }
    tile_cb(CBIndex::c_20, output_format, full_tile, q_tiles);
    if (output_format != bf16 && shared_head_tiles) {
        // Align partial BFP row writes without touching adjacent heads' bytes.
        append_attention_cb(descriptor, config_cores, CBIndex::c_9, DataFormat::UInt8, 64);
    }
    // Parent slots use the same IDs and L1 offsets on every participating core.
    for (uint32_t slot = 0; slot < mailbox_slots; ++slot) {
        descriptor.semaphores.push_back(SemaphoreDescriptor{
            .id = slot, .core_type = tt::CoreType::WORKER, .core_ranges = config_cores, .initial_value = 0});
    }

    std::vector<uint32_t> reader_compile_args{
        program_config.work_units_per_batch,
        attributes.kv_heads,
        heads_per_kv,
        dim_tiles,
        position_page_bytes,
        batch,
        chunk_tokens};
    TensorAccessorArgs(*query_buffer).append_to(reader_compile_args);
    TensorAccessorArgs(position_buffer).append_to(reader_compile_args);

    auto* metadata_buffer = tensor_args.metadata.buffer();
    append_noc_kernels(descriptor, workers, "research/attention_decode/kernel/device/reader.cpp", reader_compile_args,
                       {query_buffer, packed_kv_buffer, position_buffer, metadata_buffer},
                       DataMovementProcessor::RISCV_1, NOC_MODE::DM_DYNAMIC_NOC);

    std::vector<uint32_t> writer_compile_args{
        group_head_tiles, sequence_tiles, dim_tiles, chunk_tiles,
        query_heads, attributes.kv_heads, tree_rounds, static_cast<uint32_t>(use_current_position)};
    TensorAccessorArgs(*output_buffer).append_to(writer_compile_args);

    append_noc_kernels(descriptor, workers, "research/attention_decode/kernel/device/writer.cpp", writer_compile_args,
                       {output_buffer, metadata_buffer}, DataMovementProcessor::RISCV_0, NOC_MODE::DM_DYNAMIC_NOC);

    auto& compute = descriptor.kernels.emplace_back();
    compute.emplace_common_runtime_args({metadata_buffer});
    compute.kernel_source = "research/attention_decode/kernel/device/compute.cpp";
    compute.core_ranges = cores;
    compute.compile_time_args = {
        /* 0: St */ sequence_tiles,
        /* 1: DHt */ dim_tiles,
        /* 2: Sq_chunk_t */ group_head_tiles,
        /* 3: Sk_chunk_t */ chunk_tiles,
        /* 4: qk_subblock_w */ qk_subblock_width,
        /* 5: out_subblock_w */ out_subblock_width,
        /* 6: is_causal */ static_cast<uint32_t>(use_current_position),
        /* 7: use_half_tile */ use_half_tile,
        /* 8: scale_fp32 */ scale_packed,
        /* 9: num_tree_reduction_rounds */ tree_rounds,
        /* 10: storage_tasks */ storage_tasks,
    };
    // SFPU batches require a power-of-two divisor of the head dimension.
    const uint32_t dht_granularity = std::gcd(dim_tiles, dst_size);
    const uint32_t softmax_granularity = std::gcd(chunk_tiles, dst_size);
    compute.defines = {
        {"DHT_GRANULARITY", std::to_string(dht_granularity)},
        {"EXP_APPROX_MODE", std::to_string(attributes.exp_approx_mode)},
        {"STATS_GRANULARITY", std::to_string(softmax_granularity)},
        {"SUB_EXP_GRANULARITY", std::to_string(softmax_granularity)},
    };
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = attributes.math_fidelity,
        .fp32_dest_acc_en = attributes.fp32_dest_acc_en,
        .dst_full_sync_en = false,
        .math_approx_mode = true,
    };
    return descriptor;
}

}  // namespace ttnn::experimental::prim
