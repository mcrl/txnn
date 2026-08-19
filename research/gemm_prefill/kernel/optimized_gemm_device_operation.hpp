#pragma once

#include <tt-metalium/base_types.hpp>

#include <tt-metalium/program_descriptors.hpp>

#include "research/gemm_prefill/kernel/optimized_gemm.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct OptimizedGemmPackDeviceOperation {
    struct operation_attributes_t {
        detail::OptimizedGemmConfig config;
        bool pack_a;
    };

    struct tensor_args_t {
        const Tensor& input_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates one scheduled A or B pack descriptor for a physical mesh coordinate.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Satisfy the TTNN hook; the public API already resolves and checks these inputs.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    // Creates one raw one-page-per-bank packed output specification.
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    // Allocates one raw packed tensor on the input device.
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

struct OptimizedGemmDeviceOperation {
    struct operation_attributes_t {
        detail::OptimizedGemmConfig config;
        tt::tt_metal::MathFidelity math_fidelity;
        uint32_t input_cb_blocks;
        bool enable_input_read_lookahead;
        std::optional<tt::tt_metal::MemoryConfig> output_memory_config = std::nullopt;
    };

    struct tensor_args_t {
        const Tensor& input_tensor_a;
        const Tensor& input_tensor_b;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the packed-DRAM or resident-L1 GEMM descriptor for one physical schedule.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Satisfy the TTNN hook; the public API already resolves and checks these inputs.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    // Creates packed DRAM C or ordinary L1 C with the activation's logical shape.
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    // Allocates the selected packed-DRAM or resident-L1 C tensor on the input device.
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

struct OptimizedGemmUnpackDeviceOperation {
    struct operation_attributes_t {
        detail::OptimizedGemmConfig config;
    };

    struct tensor_args_t {
        const Tensor& input_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the packed-C unpack descriptor for a physical mesh coordinate's schedule.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Satisfy the TTNN hook; the public API already resolves and checks these inputs.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    // Creates the standard TILE output specification with the inputs' singleton leading axes.
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    // Allocates the standard TILE output tensor on the input device.
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

struct OptimizedGemmSiluMulPackDeviceOperation {
    struct operation_attributes_t {
        detail::OptimizedGemmConfig source;
        detail::OptimizedGemmConfig target;
    };
    struct tensor_args_t {
        const Tensor& gate;
        const Tensor& up;
    };
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Creates the packed-C to packed-A SiLU/multiply program for one physical rank.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&,
        const std::optional<ttnn::MeshCoordinate>&);

    // Uses the shape, role, dtype and device validation already performed by the public API.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    // Describes the packed-A output matching the downstream GEMM.
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    // Allocates the packed-A output on the producer's mesh device.
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim
