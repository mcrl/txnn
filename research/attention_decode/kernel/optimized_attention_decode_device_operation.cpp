#include "research/attention_decode/kernel/optimized_attention_decode_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include <tt-metalium/work_split.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

using namespace optimized_attention_config;

// Validates the supported decode shapes and raw packed layout.
void OptimizedAttentionDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& query = tensor_args.query;
    const auto& packed_kv = tensor_args.packed_kv;
    const auto& program_config = attributes.program_config;
    validate_decode_input(query, "optimized_attention_decode query");
    TT_FATAL(
        attributes.output_dtype == DataType::BFLOAT16 || attributes.output_dtype == DataType::BFLOAT8_B ||
            attributes.output_dtype == DataType::BFLOAT4_B,
        "optimized_attention_decode output dtype must be BF16, BFP8, or BFP4");
    const auto& query_shape = query.logical_shape();
    const uint32_t batch = query_shape[1];
    const uint32_t query_heads = query_shape[2];
    const uint32_t head_dim = query_shape[3];
    TT_FATAL(
        attributes.kv_heads > 0 && query_heads % attributes.kv_heads == 0,
        "optimized_attention_decode requires positive Hkv dividing Hq");
    TT_FATAL(
        query.device()->arch() != tt::ARCH::WORMHOLE_B0 || attributes.output_dtype == DataType::BFLOAT16 ||
            attributes.kv_heads == 1 || (query_heads / attributes.kv_heads) % 2 == 0,
        "Wormhole partial BFP output requires even Hq/Hkv for complete two-byte exponent writes");
    // The online-softmax reduction holds one tile of query heads per output.
    const auto max_group_size = query_heads / attributes.kv_heads > tt::constants::TILE_HEIGHT
                                    ? 1u : optimized_attention_max_workers;
    validate_plan(program_config, query, batch, attributes.kv_heads, max_group_size);
    validate_packed_kv(packed_kv, program_config, head_dim / tt::constants::TILE_WIDTH);
    TT_FATAL(query.device() == packed_kv.device(), "optimized_attention_decode inputs must be on the same device");
    if (tensor_args.current_position.has_value()) {
        validate_position(tensor_args.current_position.value(), query, "optimized_attention_decode position");
    }
    TT_FATAL(
        attributes.math_fidelity == tt::tt_metal::MathFidelity::LoFi ||
            attributes.math_fidelity == tt::tt_metal::MathFidelity::HiFi2 ||
            attributes.math_fidelity == tt::tt_metal::MathFidelity::HiFi3 ||
            attributes.math_fidelity == tt::tt_metal::MathFidelity::HiFi4,
        "optimized_attention_decode requires LoFi, HiFi2, HiFi3, or HiFi4");
}

OptimizedAttentionDecodeDeviceOperation::spec_return_value_t
OptimizedAttentionDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& shape = tensor_args.query.logical_shape();
    if (!attributes.concat_heads) {
        return {shape, tt::tt_metal::TensorLayout(attributes.output_dtype, Layout::TILE, DRAM_MEMORY_CONFIG)};
    }
    TT_FATAL(shape.rank() == 4 && shape[0] == 1 && (shape[1] == 1 || shape[1] == 32) &&
                 attributes.output_dtype == DataType::BFLOAT16,
             "Concatenated decode output requires BF16 and a [1,B,Hq,D] query with B1 or B32");
    const uint32_t heads = shape[2], head_dim = shape[3];
    const uint64_t width = uint64_t(heads) * head_dim;
    TT_FATAL(width > 0 && width <= UINT32_MAX, "Invalid concatenated decode width {}", width);
    const auto grid = tensor_args.query.device()->compute_with_storage_grid_size();
    const auto cores = tt::tt_metal::num_cores_to_corerangeset(heads, grid, true);
    const tt::tt_metal::ShardSpec shard{cores, {32, head_dim}};
    const MemoryConfig memory{TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, shard};
    return {Shape({1, 1, 32, static_cast<uint32_t>(width)}),
            tt::tt_metal::TensorLayout(attributes.output_dtype, Layout::TILE, memory)};
}

// Allocates the output tensor on the query device.
OptimizedAttentionDecodeDeviceOperation::tensor_return_value_t
OptimizedAttentionDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.query.device());
}

}  // namespace ttnn::experimental::prim
