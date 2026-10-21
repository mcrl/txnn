#include "research/attention_decode/kernel/optimized_attention_kv_cache_reorder_device_operation.hpp"

#include <algorithm>
#include <limits>
#include <tt-metalium/constants.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

using namespace optimized_attention_config;

// Checks matching tiled K/V prefixes and the scheduler-selected destination capacity.
void OptimizedAttentionKvCacheReorderDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    validate_input(key, "optimized attention key");
    validate_input(value, "optimized attention value");
    TT_FATAL(key.dtype() == value.dtype(), "optimized attention K and V dtypes must match");
    kv_tile_bytes(key.dtype());
    TT_FATAL(key.device() == value.device(), "optimized attention K and V must be on the same device");
    const auto& shape = attributes.source_shape;
    TT_FATAL(shape.size() == 4 && shape[0] > 0, "optimized attention K/V shape must be [B, Hkv, S, D]");
    TT_FATAL(shape[1] > 0, "optimized attention requires positive Hkv");
    TT_FATAL(
        shape[3] > 0 && shape[3] % tt::constants::TILE_WIDTH == 0,
        "optimized attention requires D to be a positive multiple of 32");
    if (attributes.key_layout.empty()) {
        TT_FATAL(value.logical_shape() == shape && key.padded_shape() == shape && value.padded_shape() == shape,
                 "Tiled optimized attention K/V must have equal shapes without padding");
    } else {
        TT_FATAL(uint64_t(shape[0]) * shape[1] <= UINT32_MAX, "Packed prefill stream count exceeds 32 bits");
    }
    const auto& config = attributes.program_config;
    uint32_t batch = tensor_args.additional_slot_kv.empty() ? shape[0] : 1 + tensor_args.additional_slot_kv.size();
    if (attributes.batch_idx.has_value()) {
        TT_FATAL(batch == 1, "batch-selective optimized attention reorder requires B=1 inputs");
        uint64_t plan_batch = 0;
        for (const auto& worker : config.workers) {
            for (const auto& task : worker.tasks) {
                plan_batch = std::max(plan_batch, static_cast<uint64_t>(task.batch) + 1);
            }
        }
        TT_FATAL(
            plan_batch <= std::numeric_limits<uint32_t>::max() && attributes.batch_idx.value() < plan_batch,
            "optimized attention reorder batch_idx must select a batch in the supplied plan");
        batch = static_cast<uint32_t>(plan_batch);
    }
    validate_plan(config, key, batch, shape[1]);
    TT_FATAL(
        shape[2] > 0 && shape[2] % tt::constants::TILE_HEIGHT == 0 &&
            (!attributes.key_layout.empty() || shape[2] <= config.capacity()),
        "optimized attention K/V must be tile-aligned and ordinary prefixes must fit the planned capacity");
    if (tensor_args.output_tensor.has_value()) {
        const auto& output = *tensor_args.output_tensor;
        const auto cache_dtype = validate_packed_kv(output, config, shape[3] / tt::constants::TILE_WIDTH);
        TT_FATAL(output.device() == key.device(), "packed KV and input tensors must be on the same device");
        TT_FATAL(cache_dtype == key.dtype(), "packed KV and input tensor dtypes must match");
    }
}

// Creates packed cache pages containing eight standard BF16 or BFP8 tiles.
OptimizedAttentionKvCacheReorderDeviceOperation::spec_return_value_t
OptimizedAttentionKvCacheReorderDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& shape = attributes.source_shape;
    TT_FATAL(shape.size() == 4, "optimized attention key shape must be [B, Hkv, S, D]");
    const uint64_t pages = packed_kv_pages(attributes.program_config, shape[3] / tt::constants::TILE_WIDTH);
    return tt::tt_metal::TensorSpec(
        Shape({static_cast<uint32_t>(pages), kv_page_bytes(tensor_args.key.dtype())}),
        tt::tt_metal::TensorLayout(
            DataType::UINT8,
            tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

// Reuses the supplied packed cache or allocates one on the input device.
OptimizedAttentionKvCacheReorderDeviceOperation::tensor_return_value_t
OptimizedAttentionKvCacheReorderDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return *tensor_args.output_tensor;
    }
    return create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.key.device());
}

}  // namespace ttnn::experimental::prim
