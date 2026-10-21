#include "research/attention_decode/kernel/optimized_attention_kv_cache.hpp"

#include "research/attention_decode/kernel/optimized_attention_kv_cache_reorder_device_operation.hpp"
#include "research/attention_decode/kernel/optimized_attention_kv_cache_update_device_operation.hpp"
#include "research/attention_decode/kernel/optimized_attention_metadata.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental {

// Fills tiled K/V prefixes for all batches or one selected packed-cache batch.
Tensor optimized_attention_reorder_kv_cache(
    const Tensor& key,
    const Tensor& value,
    const OptimizedAttentionProgramConfig& program_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<uint32_t>& batch_idx,
    const std::optional<Shape>& source_shape,
    const prefill_kv::DeviceLayouts& key_layout,
    const prefill_kv::DeviceLayouts& value_layout,
    const std::vector<std::array<Tensor, 2>>& additional_slot_kv) {
    TT_FATAL(source_shape.has_value() == !key_layout.empty() && key_layout.empty() == value_layout.empty(),
             "Packed prefill sources require source_shape and both per-device layouts");
    if (!additional_slot_kv.empty()) {
        TT_FATAL(source_shape && source_shape->size() == 4 && (*source_shape)[0] == 1 && !batch_idx,
                 "Separate slot sources require packed B=1 inputs in destination batch order");
        for (const auto& [k, v] : additional_slot_kv) {
            TT_FATAL(k.is_allocated() && v.is_allocated() && k.device() == key.device() && v.device() == key.device() &&
                     k.tensor_spec() == key.tensor_spec() && v.tensor_spec() == value.tensor_spec(),
                     "All slot sources must share the first slot's K/V storage geometry, format and device");
        }
    }
    const auto metadata = prepare_attention_metadata(program_config, key);
    return device_operation::launch<prim::OptimizedAttentionKvCacheReorderDeviceOperation>(
        {program_config, batch_idx, source_shape.value_or(key.logical_shape()), key_layout, value_layout},
        {key, value, output_tensor, metadata, additional_slot_kv});
}

// Writes one BF16/BFP8 K/V token per batch into an existing optimized decode cache.
Tensor optimized_attention_update_kv_cache(
    const Tensor& packed_kv,
    const Tensor& key,
    const Tensor& value,
    const Tensor& current_position,
    const OptimizedAttentionProgramConfig& program_config) {
    const auto metadata = prepare_attention_metadata(program_config, key);
    return device_operation::launch<prim::OptimizedAttentionKvCacheUpdateDeviceOperation>(
        {program_config}, {packed_kv, key, value, current_position, metadata});
}

}  // namespace ttnn::experimental
