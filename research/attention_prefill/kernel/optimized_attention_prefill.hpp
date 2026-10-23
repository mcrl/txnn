#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "research/gemm_prefill/kernel/optimized_gemm.hpp"

namespace ttnn::experimental {

using PrefillDevicePlacementPlans = std::map<int, std::vector<uint32_t>>;

// Writes the packed destination and returns the ordinary rotated heads in the destination dtype.
Tensor optimized_rotary_embedding_prefill(
    const Tensor& heads, const Tensor& cos, const Tensor& sin, const Tensor& packed,
    const std::map<uint32_t, std::vector<uint32_t>>& device_layouts,
    const std::optional<Tensor>& transformation_mat = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt, bool transpose_tiles = true);

// Writes only the packed destination and returns a head-shaped view for the Attention descriptor.
Tensor optimized_rotary_embedding_prefill_packed(
    const Tensor& heads, const Tensor& cos, const Tensor& sin, const Tensor& packed,
    const std::map<uint32_t, std::vector<uint32_t>>& device_layouts,
    const std::optional<Tensor>& transformation_mat = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt, bool transpose_tiles = true);

// Runs causal prefill with bank-packed K/V and its placement.
Tensor optimized_attention_prefill(
    const Tensor& query, const Tensor& key, const Tensor& value,
    std::optional<uint32_t> q_chunk_size, std::optional<uint32_t> k_chunk_size,
    std::optional<float> scale, std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<tt::tt_metal::DataType> output_dtype, bool exp_approx_mode,
    std::vector<uint32_t> placement_plan, bool head_record = false, PrefillDevicePlacementPlans device_placement_plans = {});

// Writes causal attention output directly into the target GEMM's packed-A layout.
OptimizedGemmPackedTensor optimized_attention_prefill_packed(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const OptimizedGemmPackedTensor& target_b,
    std::optional<uint32_t> q_chunk_size, std::optional<uint32_t> k_chunk_size,
    std::optional<float> scale, std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    bool exp_approx_mode, std::vector<uint32_t> placement_plan, bool head_record = false,
    PrefillDevicePlacementPlans device_placement_plans = {});

// Split interleaved QKV into tiled heads and also write V to its packed destination.
std::tuple<Tensor, Tensor, Tensor> optimized_split_qkv(
    const Tensor& input, const Tensor& packed_v, uint32_t num_heads, uint32_t num_kv_heads,
    const std::map<uint32_t, std::vector<uint32_t>>& device_packing, bool packed_v_only = false);

// Reads one packed QKV head range directly into RMSNorm, or copies unnormalized V heads.
Tensor optimized_qkv_head(
    const OptimizedGemmPackedTensor& packed_c,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t column_offset,
    const std::optional<Tensor>& weight = std::nullopt,
    float epsilon = 1e-5f,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& packed_v = std::nullopt,
    const std::map<uint32_t, std::vector<uint32_t>>& device_packing = {}, bool packed_v_only = false,
    uint32_t batch_size = 1, const std::vector<Tensor>& rotary_tables = {},
    const std::optional<Tensor>& rotary_destination = std::nullopt, bool transpose_rotary = false);

}  // namespace ttnn::experimental
