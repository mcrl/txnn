#include "research/attention_prefill/kernel/optimized_attention_prefill.hpp"

#include <optional>
#include <utility>

#include <tt-metalium/allocator.hpp>

#include "research/attention_prefill/kernel/optimized_attention_prefill_device_operation.hpp"
#include "research/attention_prefill/kernel/optimized_attention_prefill_placement.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"

namespace ttnn::experimental {

static Tensor launch_attention(
    const prim::OptimizedAttentionPrefillDeviceOperation::tensor_args_t& inputs,
    std::optional<uint32_t> q_chunk_size, std::optional<uint32_t> k_chunk_size,
    std::optional<float> scale, const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    DataType output_dtype, bool exp_approx_mode, std::vector<uint32_t> placement_plan, bool head_record,
    PrefillDevicePlacementPlans device_placement_plans,
    std::optional<detail::OptimizedGemmConfig> packed_output = std::nullopt) {
    const auto& [query, key, value] = inputs;
    const auto* device = query.device();
    TT_FATAL(device != nullptr && query.logical_shape().rank() == 4, "optimized prefill requires rank-4 Q on device");
    if (head_record) {
        // A cached descriptor must receive the same combined allocation on both packed-input bindings.
        TT_FATAL(key.device() == device && value.device() == device &&
                 &key.mesh_buffer() == &value.mesh_buffer() && key.tensor_spec() == value.tensor_spec(),
                 "head-record attention requires the same packed Q/K/V tensor for key and value");
    }
    const auto plan = prim::prefill_placement::read_header(placement_plan);
    operations::transformer::SDPAProgramConfig program_config{
        .compute_with_storage_grid_size = device->compute_with_storage_grid_size(),
        .sub_core_grids = std::nullopt,
        .q_chunk_size = q_chunk_size.value_or(plan.q_chunk),
        .k_chunk_size = k_chunk_size.value_or(plan.k_chunk),
        .exp_approx_mode = exp_approx_mode,
    };
    ttnn::prim::SDPAParams sdpa{
        .scale = scale,
        .output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
        .program_config = program_config,
        .is_causal = true,
        .compute_kernel_config = init_device_compute_kernel_config(
            device->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2),
    };
    // Static CB sizes depend on live mesh allocations, including on a program-cache hit.
    const auto l1_base = device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const auto l1_limit = device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core());
    TT_FATAL(l1_base <= l1_limit, "Invalid worker L1 allocation bounds");
    return device_operation::launch<prim::OptimizedAttentionPrefillDeviceOperation>(
        {.sdpa = std::move(sdpa), .output_dtype = output_dtype, .packed_output = std::move(packed_output),
         .placement_plan = std::move(placement_plan), .device_placement_plans = std::move(device_placement_plans),
         .head_record = head_record, .worker_l1_bytes = l1_limit - l1_base}, inputs);
}

Tensor optimized_attention_prefill(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<uint32_t> q_chunk_size, const std::optional<uint32_t> k_chunk_size,
    const std::optional<float> scale,
    const std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<tt::tt_metal::DataType> output_dtype, const bool exp_approx_mode,
    std::vector<uint32_t> placement_plan, const bool head_record, PrefillDevicePlacementPlans device_placement_plans) {
    return launch_attention({query, key, value}, q_chunk_size, k_chunk_size, scale, compute_kernel_config,
                            output_dtype.value_or(query.dtype()), exp_approx_mode, std::move(placement_plan), head_record,
                            std::move(device_placement_plans));
}

OptimizedGemmPackedTensor optimized_attention_prefill_packed(
    const Tensor& query, const Tensor& key, const Tensor& value, const OptimizedGemmPackedTensor& target_b,
    const std::optional<uint32_t> q_chunk_size, const std::optional<uint32_t> k_chunk_size, const std::optional<float> scale,
    const std::optional<DeviceComputeKernelConfig> compute_kernel_config, const bool exp_approx_mode,
    std::vector<uint32_t> placement_plan, const bool head_record, PrefillDevicePlacementPlans device_placement_plans) {
    TT_FATAL(target_b.role() == detail::OptimizedGemmPackedRole::B, "packed attention requires a target B operand");
    TT_FATAL(target_b.tensor().device() == query.device(), "packed attention target must share Q's device");
    const auto& config = target_b.config();
    auto output = launch_attention({query, key, value}, q_chunk_size, k_chunk_size, scale, compute_kernel_config,
                                   config.dtype_a, exp_approx_mode, std::move(placement_plan), head_record,
                                   std::move(device_placement_plans), config);
    return OptimizedGemmPackedTensor(std::move(output), config, detail::OptimizedGemmPackedRole::A);
}

}  // namespace ttnn::experimental
