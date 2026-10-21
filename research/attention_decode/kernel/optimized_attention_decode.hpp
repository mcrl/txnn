#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/base_types.hpp>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

// Runs optimized decode attention over a plan-selected segment-packed KV tensor.
Tensor optimized_attention_decode(
    const Tensor& query,
    const Tensor& packed_kv,
    uint32_t sequence_length,
    const OptimizedAttentionProgramConfig& program_config,
    uint32_t kv_heads = 1,
    const std::optional<Tensor>& current_position = std::nullopt,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity = std::nullopt,
    bool fp32_dest_acc_en = false,
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt,
    bool exp_approx_mode = true,
    bool concat_heads = false);

}  // namespace ttnn::experimental
