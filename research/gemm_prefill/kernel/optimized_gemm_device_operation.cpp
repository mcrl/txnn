#include "research/gemm_prefill/kernel/optimized_gemm_device_operation.hpp"
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"

#include <initializer_list>
#include <limits>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::detail {

namespace {

// Multiplies packed-page factors without overflowing the device's uint32 byte offsets.
uint32_t checked_page_bytes(const std::initializer_list<uint32_t> factors) {
    uint64_t bytes = 1;
    for (const auto factor : factors) {
        bytes *= factor;
        TT_FATAL(
            bytes <= std::numeric_limits<uint32_t>::max(),
            "optimized_gemm packed bank page exceeds the uint32 byte ABI");
    }
    return static_cast<uint32_t>(bytes);
}

// Returns the whole one-bank page size for one packed operand role.
uint32_t packed_page_bytes(const detail::OptimizedGemmConfig& config, const detail::OptimizedGemmPackedRole role) {
    const auto& schedule = detail::get_optimized_gemm_schedule(config.schedule_id);
    const auto dtype = role == detail::OptimizedGemmPackedRole::A
                           ? config.dtype_a
                           : (role == detail::OptimizedGemmPackedRole::B ? config.dtype_b : config.dtype_c);
    const uint32_t bytes = tt::tile_size(datatype_to_dataformat_converter(dtype));
    const uint32_t num_kblocks = config.matrix_k / config.block_k;
    if (role == detail::OptimizedGemmPackedRole::A) {
        return checked_page_bytes({
            config.row_slots,
            num_kblocks,
            schedule.a_read_slots_per_bank,
            tt::div_up(config.block_m * config.block_k, schedule.a_read_chunks),
            bytes,
        });
    }
    if (role == detail::OptimizedGemmPackedRole::B) {
        return checked_page_bytes({
            config.column_slots,
            num_kblocks,
            schedule.b_read_slots_per_bank,
            tt::div_up(config.block_k * config.block_n, schedule.b_read_chunks),
            bytes,
        });
    }
    return checked_page_bytes({
        config.row_slots,
        config.column_slots,
        schedule.c_write_slots_per_bank,
        optimized_gemm_layout::packed_c_slot_tiles(
            config.block_m, config.block_n, config.subblock_m, config.subblock_n, schedule.c_write_chunks),
        bytes,
    });
}

}  // namespace

// Creates the raw UINT8 tensor specification that maps one page to each DRAM bank.
tt::tt_metal::TensorSpec optimized_gemm_packed_spec(
    const detail::OptimizedGemmConfig& config, const detail::OptimizedGemmPackedRole role) {
    const auto& schedule = detail::get_optimized_gemm_schedule(config.schedule_id);
    return tt::tt_metal::TensorSpec(
        tt::tt_metal::Shape({schedule.dram_banks, packed_page_bytes(config, role)}),
        tt::tt_metal::TensorLayout(
            DataType::UINT8,
            tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

}  // namespace ttnn::experimental::detail

namespace ttnn::experimental::prim {

// Creates one raw one-page-per-bank packed output specification.
OptimizedGemmPackDeviceOperation::spec_return_value_t OptimizedGemmPackDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t&) {
    return detail::optimized_gemm_packed_spec(
        attributes.config, attributes.pack_a ? detail::OptimizedGemmPackedRole::A : detail::OptimizedGemmPackedRole::B);
}

// Allocates one raw packed tensor on the input device.
OptimizedGemmPackDeviceOperation::tensor_return_value_t OptimizedGemmPackDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.input_tensor.device());
}

// Creates packed DRAM C or ordinary L1 shards while preserving the activation's logical M.
OptimizedGemmDeviceOperation::spec_return_value_t OptimizedGemmDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    if (attributes.output_memory_config.has_value()) {
        auto shape = tensors.input_tensor_a.logical_shape();
        shape[-1] = attributes.config.matrix_n * tt::constants::TILE_WIDTH;
        return tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(
                       attributes.config.dtype_c, tt::tt_metal::PageConfig(Layout::TILE),
                       attributes.output_memory_config.value()));
    }
    return detail::optimized_gemm_packed_spec(attributes.config, detail::OptimizedGemmPackedRole::C);
}

// Allocates the selected packed-DRAM or resident-L1 C tensor on the input device.
OptimizedGemmDeviceOperation::tensor_return_value_t OptimizedGemmDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.input_tensor_a.device());
}

// Creates the standard TILE output specification with the inputs' singleton leading axes.
OptimizedGemmUnpackDeviceOperation::spec_return_value_t OptimizedGemmUnpackDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t&) {
    return tt::tt_metal::TensorSpec(
        tt::tt_metal::Shape(
            {attributes.config.matrix_m * tt::constants::TILE_HEIGHT,
             attributes.config.matrix_n * tt::constants::TILE_WIDTH}).to_rank(attributes.config.output_rank),
        tt::tt_metal::TensorLayout(
            attributes.config.dtype_c,
            tt::tt_metal::PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

// Allocates the standard TILE output tensor on the input device.
OptimizedGemmUnpackDeviceOperation::tensor_return_value_t OptimizedGemmUnpackDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.input_tensor.device());
}

// Describes the packed-A output matching the downstream GEMM.
OptimizedGemmSiluMulPackDeviceOperation::spec_return_value_t OptimizedGemmSiluMulPackDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t&) {
    return detail::optimized_gemm_packed_spec(attributes.target, detail::OptimizedGemmPackedRole::A);
}

// Allocates the packed-A output on the producer's mesh device.
OptimizedGemmSiluMulPackDeviceOperation::tensor_return_value_t OptimizedGemmSiluMulPackDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    return create_device_tensor(compute_output_specs(attributes, tensors), tensors.gate.device());
}

}  // namespace ttnn::experimental::prim
