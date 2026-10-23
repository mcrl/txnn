#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation.hpp"
#include "research/attention_prefill/kernel/optimized_attention_prefill.hpp"

namespace ttnn::experimental::prim {

struct OptimizedAttentionPrefillDeviceOperation {
    struct operation_attributes_t {
        ttnn::prim::SDPAParams sdpa;
        DataType output_dtype;
        std::optional<detail::OptimizedGemmConfig> packed_output;
        std::vector<uint32_t> placement_plan;
        PrefillDevicePlacementPlans device_placement_plans;
        bool head_record = false;
        uint64_t worker_l1_bytes;
    };
    struct tensor_args_t {
        Tensor q;
        Tensor k;
        Tensor v;

        // Supplies logical K/V shapes to the shared SDPA compute and writer factory.
        ttnn::prim::SDPAInputs sdpa_inputs(const operation_attributes_t& attributes) const;
    };
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

}  // namespace ttnn::experimental::prim
