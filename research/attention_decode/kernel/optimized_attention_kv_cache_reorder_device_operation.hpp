#pragma once

#include <array>
#include <optional>

#include <tt-metalium/program_descriptors.hpp>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "research/attention_prefill/kernel/producer_kv_layout.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct OptimizedAttentionKvCacheReorderDeviceOperation {
    struct operation_attributes_t {
        OptimizedAttentionProgramConfig program_config;
        std::optional<uint32_t> batch_idx = std::nullopt;
        Shape source_shape;
        prefill_kv::DeviceLayouts key_layout, value_layout;

        // Compares all attributes that specialize the cached device program.
        bool operator==(const operation_attributes_t&) const = default;
    };

    struct tensor_args_t {
        const Tensor& key;
        const Tensor& value;
        std::optional<Tensor> output_tensor;
        const Tensor& metadata;
        const std::vector<std::array<Tensor, 2>>& additional_slot_kv;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the grouped-bank device-side KV reorder program descriptor.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);

    // Validates the standard tiled K/V input contract.
    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Creates packed cache pages containing eight standard BF16 or BFP8 tiles.
    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // Reuses the supplied packed cache or allocates one on the input device.
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

}  // namespace ttnn::experimental::prim
