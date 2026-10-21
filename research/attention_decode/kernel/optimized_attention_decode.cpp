#include "research/attention_decode/kernel/optimized_attention_decode.hpp"

#include "research/attention_decode/kernel/optimized_attention_decode_device_operation.hpp"
#include "research/attention_decode/kernel/optimized_attention_metadata.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental {

// Runs optimized decode attention over a plan-selected segment-packed KV tensor.
Tensor optimized_attention_decode(
    const Tensor& query,
    const Tensor& packed_kv,
    const uint32_t sequence_length,
    const OptimizedAttentionProgramConfig& program_config,
    const uint32_t kv_heads,
    const std::optional<Tensor>& current_position,
    const std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const bool fp32_dest_acc_en,
    const std::optional<tt::tt_metal::DataType> output_dtype,
    const bool exp_approx_mode,
    const bool concat_heads) {
    TT_FATAL(sequence_length == program_config.capacity(),
             "optimized_attention_decode sequence_length must match the program config's KV capacity");
    const auto metadata = prepare_attention_metadata(program_config, query);
    return device_operation::launch<prim::OptimizedAttentionDecodeDeviceOperation>(
        {kv_heads,
         math_fidelity.value_or(tt::tt_metal::MathFidelity::HiFi2),
         fp32_dest_acc_en,
         program_config,
         output_dtype.value_or(query.dtype()),
         exp_approx_mode,
         concat_heads},
        {query, packed_kv, current_position, metadata});
}

}  // namespace ttnn::experimental
