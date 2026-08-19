#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/base_types.hpp>

#include "research/gemm_prefill/scheduler/schedule_registry.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

namespace detail {

enum class OptimizedGemmPackedRole : uint8_t { A, B, C };

struct OptimizedGemmConfig {
    uint32_t matrix_m;
    uint32_t matrix_k;
    uint32_t matrix_n;
    uint32_t input_rank_a;
    uint32_t output_rank;
    uint32_t block_m;
    uint32_t block_n;
    uint32_t block_k;
    uint32_t subblock_m;
    uint32_t subblock_n;
    uint32_t row_slots;
    uint32_t column_slots;
    OptimizedGemmScheduleId schedule_id;
    tt::tt_metal::DataType dtype_a;
    tt::tt_metal::DataType dtype_b;
    tt::tt_metal::DataType dtype_c;
    bool fp32_dest_acc_en;
    bool predefined = true;

    // Compares every value that defines the packed layout and device program.
    bool operator==(const OptimizedGemmConfig&) const = default;
};

// Resolves the registered schedule for the actual physical rank.
const OptimizedGemmSchedule& optimized_gemm_schedule_for_device(
    const OptimizedGemmConfig& config, const tt::tt_metal::IDevice* device);

// Describes one raw page per DRAM bank for a typed packed operand.
tt::tt_metal::TensorSpec optimized_gemm_packed_spec(
    const OptimizedGemmConfig& config, OptimizedGemmPackedRole role);

}  // namespace detail

class OptimizedGemmPackedTensor {
public:
    // Creates an opaque packed value for the optimized GEMM API.
    OptimizedGemmPackedTensor(
        ttnn::Tensor tensor, detail::OptimizedGemmConfig config, detail::OptimizedGemmPackedRole role);

    // Returns the private backing tensor to the operation implementation.
    const ttnn::Tensor& tensor() const;

    // Returns the immutable layout descriptor shared by pack, GEMM, and unpack.
    const detail::OptimizedGemmConfig& config() const;

    // Returns whether this packed value contains A, B, or C data.
    detail::OptimizedGemmPackedRole role() const;

private:
    ttnn::Tensor tensor_;
    detail::OptimizedGemmConfig config_;
    detail::OptimizedGemmPackedRole role_;
};

// Packs two standard TILE tensors into the selected topology-specific schedule layout.
std::tuple<OptimizedGemmPackedTensor, OptimizedGemmPackedTensor> optimized_gemm_pack_input(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt,
    const std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>& program_config =
        std::nullopt,
    bool fp32_dest_acc_en = false);

// Packs only B after validating the standard operands and their shared execution layout.
OptimizedGemmPackedTensor optimized_gemm_pack_b(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt,
    const std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>& program_config =
        std::nullopt,
    bool fp32_dest_acc_en = false);

// Packs a new A tensor using the immutable layout of an already packed B tensor.
OptimizedGemmPackedTensor optimized_gemm_pack_a(
    const ttnn::Tensor& input_tensor_a, const OptimizedGemmPackedTensor& packed_b);

// Multiplies two tensors already packed for the same topology-specific schedule.
OptimizedGemmPackedTensor optimized_gemm(
    const OptimizedGemmPackedTensor& input_tensor_a,
    const OptimizedGemmPackedTensor& input_tensor_b,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity = std::nullopt,
    uint32_t input_cb_blocks = 2,
    bool enable_input_read_lookahead = false,
    bool predefined = true);

// Multiplies resident L1 activation shards and packed B into ordinary L1 output shards.
ttnn::Tensor optimized_gemm(
    const ttnn::Tensor& input_tensor_a,
    const OptimizedGemmPackedTensor& input_tensor_b,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity = std::nullopt,
    uint32_t input_cb_blocks = 2,
    bool enable_input_read_lookahead = false);

// Packs B from activation metadata without allocating an ordinary A tensor.
OptimizedGemmPackedTensor optimized_gemm_prepare_b(
    const std::vector<uint32_t>& input_shape,
    tt::tt_metal::DataType input_dtype,
    const ttnn::Tensor& input_tensor_b,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig& program_config,
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt,
    bool fp32_dest_acc_en = false);

// Allocates scheduled B from logical shapes and a device weight supplying its dtype and mesh.
OptimizedGemmPackedTensor optimized_gemm_allocate_b(
    const std::vector<uint32_t>& input_shape, tt::tt_metal::DataType input_dtype,
    const std::vector<uint32_t>& weight_shape, const ttnn::Tensor& device_weight,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig& program_config,
    std::optional<tt::tt_metal::DataType> output_dtype = std::nullopt, bool fp32_dest_acc_en = false);

// Allocates the packed-A destination for a neighboring producer.
OptimizedGemmPackedTensor optimized_gemm_allocate_a(const OptimizedGemmPackedTensor& packed_b);

// Creates a logical TILE alias for operations that explicitly remap packed tile addresses.
ttnn::Tensor optimized_gemm_logical_view(const OptimizedGemmPackedTensor& packed);

// Applies SiLU and multiplication while routing packed C directly into a consumer's packed A.
OptimizedGemmPackedTensor optimized_gemm_silu_mul_pack_a(
    const OptimizedGemmPackedTensor& gate_c,
    const OptimizedGemmPackedTensor& up_c,
    const OptimizedGemmPackedTensor& target_b);

// Restores a packed optimized GEMM output to a standard TILE tensor.
ttnn::Tensor optimized_gemm_unpack_output(const OptimizedGemmPackedTensor& output_tensor);

}  // namespace ttnn::experimental
