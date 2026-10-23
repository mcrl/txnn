#include "research/attention_prefill/kernel/optimized_attention_prefill.hpp"
#include "research/attention_prefill/kernel/producer_kv_layout.hpp"

#include <tt-metalium/tensor_accessor_args.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/eltwise/unary/device/unary_device_operation.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_hf/device/rotary_embedding_hf_device_operation.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_hf/rotary_embedding_hf.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama/device/rotary_embedding_llama_device_operation.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

struct OptimizedRotaryEmbeddingPrefillDeviceOperation {
    struct operation_attributes_t {
        prefill_kv::DeviceLayouts layouts;
        DeviceComputeKernelConfig compute_config;
        bool transpose_tiles;
        bool packed_only;
    };
    struct tensor_args_t {
        Tensor input;
        Tensor packed;
        std::optional<Tensor> cos;
        std::optional<Tensor> sin;
        std::optional<Tensor> transformation_mat;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        TT_FATAL(args.input.logical_shape().rank() == 4 && args.input.layout() == Layout::TILE &&
                     !args.input.is_sharded() && args.input.dtype() == DataType::BFLOAT16,
                 "planned prefill RoPE requires interleaved tiled BF16 [B,H,S,D] heads");
        TT_FATAL(args.input.device() == args.packed.device(), "packed RoPE destination must share the input mesh");
    }

    static TensorSpec compute_output_specs(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return TensorSpec(args.input.logical_shape(),
                          TensorLayout(args.packed.dtype(), PageConfig(Layout::TILE),
                                       attrs.packed_only ? args.packed.memory_config() : args.input.memory_config()));
    }

    static Tensor create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (attrs.packed_only) {
            // The native descriptor partitions logical heads while the writer addresses the packed backing.
            return tt::tt_metal::view(args.packed, args.input.logical_shape(), args.input.padded_shape());
        }
        return create_device_tensor(compute_output_specs(attrs, args), args.input.device());
    }

    static ProgramDescriptor create_descriptor(
        const operation_attributes_t& attrs, const tensor_args_t& args, Tensor& output,
        const std::optional<MeshCoordinate>& coordinate) {
        ProgramDescriptor desc;
        if (args.transformation_mat) {
            const RotaryEmbeddingLlamaParams params{false, output.memory_config(), attrs.compute_config};
            const RotaryEmbeddingLlamaInputs inputs{args.input, *args.cos, *args.sin, *args.transformation_mat};
            RotaryEmbeddingLlamaDeviceOperation::validate_on_program_cache_miss(params, inputs);
            if (inputs.cos_cache.is_sharded() || inputs.trans_mat.is_sharded()) {
                desc = RotaryEmbeddingLlamaMultiCorePrefillSharded::create_descriptor(params, inputs, output);
            } else {
                desc = RotaryEmbeddingLlamaMultiCore::create_descriptor(params, inputs, output);
            }
        } else if (args.cos) {
            const RotaryEmbeddingHfParams params{false, output.memory_config(), attrs.compute_config};
            const RotaryEmbeddingHfInputs inputs{args.input, *args.cos, *args.sin};
            RotaryEmbeddingHfDeviceOperation::validate_on_program_cache_miss(params, inputs);
            desc = RotaryEmbeddingHfMultiCore::create_descriptor(params, inputs, output);
        } else {
            // The native typecast uses the same typecast LLK and precise BFP8 packer after BF16 RoPE.
            using namespace ttnn::operations::unary;
            const auto* mesh = args.input.device();
            const UnaryDeviceOperation::operation_attributes_t params{
                .op_chain = {{UnaryOpType::TYPECAST, static_cast<float>(args.input.dtype()),
                              static_cast<float>(output.dtype())}},
                .output_dtype = output.dtype(),
                .memory_config = output.memory_config(),
                .bfp8_pack_precise = true,
                .worker_grid = mesh->worker_cores(HalProgrammableCoreType::TENSIX, mesh->get_sub_device_ids().front()),
                .sub_core_grids = std::nullopt,
            };
            desc = UnaryDeviceOperation::ProgramFactory::create_descriptor(params, {args.input, std::nullopt}, output);
        }
        auto& writer = desc.kernels[1];
        if (args.transformation_mat) {
            TT_FATAL(writer.kernel_source.ends_with("/writer_rotary_embedding_llama_interleaved_start_id.cpp"),
                     "unexpected Llama prefill RoPE writer ABI");
            writer.kernel_source = "research/attention_prefill/kernel/device/writer_planned_rope_llama.cpp";
        } else {
            // HF RoPE and typecast both pass [destination, page count, start page].
            if (args.cos) {
                TT_FATAL(writer.kernel_source.ends_with("/writer_rotary_embedding_hf_interleaved.cpp"),
                         "unexpected HF prefill RoPE writer ABI");
            } else {
                TT_FATAL(writer.kernel_source.ends_with("/writer_unary.cpp"), "unexpected unary typecast writer ABI");
                writer.compile_time_args = {tt::CBIndex::c_2};
                TensorAccessorArgs(output.buffer()).append_to(writer.compile_time_args);
                writer.common_runtime_args.clear();
            }
            writer.kernel_source = "research/attention_prefill/kernel/device/writer_planned_rope_hf.cpp";
        }
        prefill_kv::bind_rotary_output(
            writer, args.packed, output, attrs.layouts, coordinate.value(), attrs.transpose_tiles, attrs.packed_only);
        return desc;
    }
};

}  // namespace ttnn::experimental::prim

namespace ttnn::experimental {

static Tensor rotary_embedding_prefill_impl(
    const Tensor& heads, const Tensor& cos, const Tensor& sin, const Tensor& packed,
    const std::map<uint32_t, std::vector<uint32_t>>& device_layouts, const std::optional<Tensor>& transformation_mat,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config, bool transpose_tiles, bool packed_only) {
    using Op = prim::OptimizedRotaryEmbeddingPrefillDeviceOperation;
    const auto check_input = [&](const Tensor& input) {
        prefill_kv::check_packed_target(input, packed);
        TT_FATAL(prefill_kv::has_standard_tiles(input), "planned prefill RoPE requires standard 32x32 tiles for all inputs");
    };
    check_input(heads);
    check_input(cos);
    check_input(sin);
    if (transformation_mat) {
        check_input(*transformation_mat);
    }
    const auto& shape = heads.logical_shape();
    const auto& padded = heads.padded_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] && shape[1] && shape[2] && shape[3] && shape[3] % 32 == 0 &&
                 padded[0] == shape[0] && padded[1] == shape[1] && padded[3] == shape[3] &&
                 padded[2] == ((uint64_t(shape[2]) + 31) / 32) * 32 &&
                 heads.dtype() == DataType::BFLOAT16 && !heads.is_sharded(),
             "planned prefill RoPE requires interleaved BF16 [B,H,S,D] heads with tile-aligned D and minimal sequence padding");
    TT_FATAL(packed.dtype() == DataType::BFLOAT16 || packed.dtype() == DataType::BFLOAT8_B,
             "planned prefill RoPE supports BF16 and BFP8 destinations");
    const auto config = init_device_compute_kernel_config(
        heads.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4, true, false, false);
    Op::tensor_args_t tensors{heads, packed, cos, sin, transformation_mat};
    if (packed.dtype() == DataType::BFLOAT8_B) {
        auto rotated = transformation_mat
            ? rotary_embedding_llama(heads, cos, sin, *transformation_mat, false, std::nullopt, config)
            : rotary_embedding_hf(heads, cos, sin, false, std::nullopt, config);
        tensors = {std::move(rotated), packed, std::nullopt, std::nullopt, std::nullopt};
    }
    return device_operation::launch<Op>({device_layouts, config, transpose_tiles, packed_only}, tensors);
}

Tensor optimized_rotary_embedding_prefill(
    const Tensor& heads, const Tensor& cos, const Tensor& sin, const Tensor& packed,
    const std::map<uint32_t, std::vector<uint32_t>>& device_layouts, const std::optional<Tensor>& transformation_mat,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config, bool transpose_tiles) {
    return rotary_embedding_prefill_impl(
        heads, cos, sin, packed, device_layouts, transformation_mat, compute_kernel_config, transpose_tiles, false);
}

Tensor optimized_rotary_embedding_prefill_packed(
    const Tensor& heads, const Tensor& cos, const Tensor& sin, const Tensor& packed,
    const std::map<uint32_t, std::vector<uint32_t>>& device_layouts, const std::optional<Tensor>& transformation_mat,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config, bool transpose_tiles) {
    return rotary_embedding_prefill_impl(
        heads, cos, sin, packed, device_layouts, transformation_mat, compute_kernel_config, transpose_tiles, true);
}

}  // namespace ttnn::experimental
