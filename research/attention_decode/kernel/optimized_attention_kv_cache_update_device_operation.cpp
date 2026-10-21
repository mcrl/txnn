#include "research/attention_decode/kernel/optimized_attention_kv_cache_update_device_operation.hpp"

#include <tt-metalium/constants.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

using namespace optimized_attention_config;

// Checks the packed cache, matching one-token K/V inputs, and positions.
void OptimizedAttentionKvCacheUpdateDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    validate_decode_input(key, "optimized attention update key");
    validate_decode_input(value, "optimized attention update value");
    TT_FATAL(key.dtype() == value.dtype(), "optimized attention update K and V dtypes must match");
    TT_FATAL(key.device() == value.device(), "optimized attention update K and V must be on the same device");
    const auto& shape = key.logical_shape();
    TT_FATAL(shape == value.logical_shape(), "optimized attention update K and V shapes must match");
    TT_FATAL(key.padded_shape() == value.padded_shape(), "optimized attention update K and V padding must match");
    const auto& config = attributes.program_config;
    validate_plan(config, key, shape[1], shape[2]);
    validate_position(tensor_args.current_position, key, "optimized attention update position");

    const auto& packed = tensor_args.packed_kv;
    const auto cache_dtype = validate_packed_kv(packed, config, shape[3] / tt::constants::TILE_WIDTH);
    TT_FATAL(
        cache_dtype == key.dtype() || (key.dtype() == DataType::BFLOAT16 && cache_dtype == DataType::BFLOAT8_B),
        "packed KV updates require matching dtypes or BF16 inputs with a BFP8 cache");
    TT_FATAL(packed.device() == key.device(), "packed KV and update tensors must be on the same device");
}

// Returns the unchanged packed cache specification.
OptimizedAttentionKvCacheUpdateDeviceOperation::spec_return_value_t
OptimizedAttentionKvCacheUpdateDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.packed_kv.tensor_spec();
}

// Returns the packed cache for in-place modification.
OptimizedAttentionKvCacheUpdateDeviceOperation::tensor_return_value_t
OptimizedAttentionKvCacheUpdateDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.packed_kv;
}

}  // namespace ttnn::experimental::prim
