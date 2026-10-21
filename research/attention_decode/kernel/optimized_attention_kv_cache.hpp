#pragma once

#include <array>
#include <optional>
#include <vector>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "research/attention_prefill/kernel/producer_kv_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

// Fills the decode cache from ordinary tiles or the producer's per-chip prefill layouts.
Tensor optimized_attention_reorder_kv_cache(
    const Tensor& key,
    const Tensor& value,
    const OptimizedAttentionProgramConfig& program_config,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<uint32_t>& batch_idx = std::nullopt,
    const std::optional<Shape>& source_shape = std::nullopt,
    const prefill_kv::DeviceLayouts& key_layout = {},
    const prefill_kv::DeviceLayouts& value_layout = {},
    const std::vector<std::array<Tensor, 2>>& additional_slot_kv = {});

// Writes one K/V token per batch, converting BF16 inputs when the cache uses BFP8.
Tensor optimized_attention_update_kv_cache(
    const Tensor& packed_kv,
    const Tensor& key,
    const Tensor& value,
    const Tensor& current_position,
    const OptimizedAttentionProgramConfig& program_config);

}  // namespace ttnn::experimental
