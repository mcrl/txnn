#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct OptimizedAttentionDecodeDeviceOperation {
    struct operation_attributes_t {
        uint32_t kv_heads;
        tt::tt_metal::MathFidelity math_fidelity;
        bool fp32_dest_acc_en;
        OptimizedAttentionProgramConfig program_config;
        tt::tt_metal::DataType output_dtype;
        bool exp_approx_mode;
        bool concat_heads;

        // Compares all attributes that specialize the cached device program.
        bool operator==(const operation_attributes_t&) const = default;
    };

    struct tensor_args_t {
        const Tensor& query;
        const Tensor& packed_kv;
        const std::optional<Tensor>& current_position;
        const Tensor& metadata;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the grouped-bank optimized attention decode program descriptor.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);

    // Validates the supported decode shapes and raw packed layout.
    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Creates the standard TILE output specification.
    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Allocates the output tensor on the query device.
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

}  // namespace ttnn::experimental::prim
