#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct OptimizedAttentionKvCacheUpdateDeviceOperation {
    struct operation_attributes_t {
        OptimizedAttentionProgramConfig program_config;

        // Compares all attributes that specialize the cached device program.
        bool operator==(const operation_attributes_t&) const = default;
    };

    struct tensor_args_t {
        const Tensor& packed_kv;
        const Tensor& key;
        const Tensor& value;
        const Tensor& current_position;
        const Tensor& metadata;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the grouped-bank in-place cache update program descriptor.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);

    // Validates the packed cache, one-token K/V, and position tensors.
    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Returns the unchanged packed cache specification.
    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Returns the packed cache for in-place modification.
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

}  // namespace ttnn::experimental::prim
