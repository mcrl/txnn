#include "research/attention_prefill/kernel/optimized_attention_prefill.hpp"

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "research/attention_prefill/kernel/producer_kv_layout.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama/device/rotary_embedding_llama_device_operation.hpp"
#include "ttnn/operations/normalization/layernorm/device/layernorm_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

// Both split writers already hold the unmodified V tile in L1.
static void set_v_layout(
    KernelDescriptor& writer, const Tensor& target, const prefill_kv::DeviceLayouts& layouts,
    const MeshCoordinate& coord, uint32_t streams, uint32_t sequence_tiles, uint32_t head_tiles, DataType dtype,
    bool packed_v_only) {
    TT_FATAL(writer.common_runtime_args.empty(), "packed V writer requires unused common runtime arguments");
    writer.defines.emplace_back("PREFILL_V_ACCESSOR_OFFSET", std::to_string(writer.compile_time_args.size()));
    writer.defines.emplace_back("PREFILL_PACKED_V_ONLY", packed_v_only ? "1" : "0");
    prefill_kv::bind_packed_output(writer, target,
        prefill_kv::producer_layout(layouts, target, coord, streams, sequence_tiles, head_tiles, dtype));
}

using NativeQkvSplit = ttnn::operations::experimental::transformer::NlpCreateHeadsDeviceOperation;

struct OptimizedSplitQkvDeviceOperation {
    struct operation_attributes_t {
        NativeQkvSplit::operation_attributes_t split;
        prefill_kv::DeviceLayouts layouts;
        bool packed_v_only;
    };
    struct tensor_args_t {
        Tensor input;
        Tensor packed_v;
        NativeQkvSplit::tensor_args_t native_inputs() const {
            static const std::optional<Tensor> separate_kv;
            return {input, separate_kv, {}};
        }
    };
    using spec_return_value_t = NativeQkvSplit::spec_return_value_t;
    using tensor_return_value_t = NativeQkvSplit::tensor_return_value_t;

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& tensors) {
        NativeQkvSplit::validate_on_program_cache_miss(attrs.split, tensors.native_inputs());
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t& attrs, const tensor_args_t& tensors) {
        auto specs = NativeQkvSplit::compute_output_specs(attrs.split, tensors.native_inputs());
        if (attrs.packed_v_only) {
            std::get<2>(specs) = tensors.packed_v.tensor_spec();
        }
        return specs;
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& tensors) {
        auto [q, k, v] = compute_output_specs(attrs, tensors);
        auto* device = tensors.input.device();
        return {create_device_tensor(q, device), create_device_tensor(k, device),
                attrs.packed_v_only ? tensors.packed_v : create_device_tensor(v, device)};
    }

    static ProgramDescriptor create_descriptor(
        const operation_attributes_t& attrs, const tensor_args_t& tensors, tensor_return_value_t& output,
        const std::optional<MeshCoordinate>& coord) {
        auto descriptor = NativeQkvSplit::Interleaved::create_descriptor(attrs.split, tensors.native_inputs(), output);
        auto& writer = descriptor.kernels.back();
        TT_FATAL(writer.kernel_source.ends_with("writer_tm_tile_layout_nlp_create_qkv_heads.cpp"),
                 "packed V requires the interleaved QKV split writer");
        writer.kernel_source = "research/attention_prefill/kernel/device/write_split_qkv.cpp";
        const auto& shape = tensors.input.padded_shape();
        set_v_layout(writer, tensors.packed_v, attrs.layouts, coord.value(),
                     shape[0] * attrs.split.num_kv_heads, shape[2] / 32, attrs.split.head_dim / 32,
                     tensors.input.dtype(), attrs.packed_v_only);
        return descriptor;
    }
};

struct OptimizedQkvHeadDeviceOperation {
    struct operation_attributes_t {
        detail::OptimizedGemmConfig config;
        uint32_t heads;
        uint32_t batch;
        uint32_t head_dim;
        uint32_t column_offset;
        ttnn::prim::LayerNormParams norm;
        prefill_kv::DeviceLayouts layouts;
        bool packed_v_only;
        bool transpose_rotary;
    };
    struct tensor_args_t {
        Tensor input;
        std::optional<Tensor> weight;
        std::vector<Tensor> rotary_tables;
        std::optional<Tensor> packed_output;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // Checks packed head bounds and the row-major BF16 gamma contract used by Qwen RMSNorm.
    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& tensors) {
        TT_FATAL(attrs.heads > 0 && attrs.head_dim > 0 && attrs.head_dim % 32 == 0,
                 "packed QKV heads require positive tile-aligned head width");
        TT_FATAL(attrs.column_offset % 32 == 0 &&
                     uint64_t(attrs.column_offset) + uint64_t(attrs.heads) * attrs.head_dim <=
                         uint64_t(attrs.config.matrix_n) * 32,
                 "packed QKV head range exceeds the source projection");
        TT_FATAL(attrs.config.dtype_c == DataType::BFLOAT16 || attrs.config.dtype_c == DataType::BFLOAT8_B,
                 "packed QKV head reader supports BF16/BFP8");
        if (tensors.weight) {
            TT_FATAL(tensors.weight->device() == tensors.input.device() &&
                         tensors.weight->layout() == Layout::ROW_MAJOR &&
                         tensors.weight->dtype() == DataType::BFLOAT16 &&
                         tensors.weight->logical_volume() == attrs.head_dim,
                     "packed QK RMSNorm requires device-local row-major BF16 gamma of head width");
        }
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t& attrs, const tensor_args_t& inputs) {
        if (attrs.packed_v_only) {
            return inputs.packed_output->tensor_spec();
        }
        return TensorSpec(
            Shape({attrs.batch, attrs.heads, (attrs.config.matrix_m / attrs.batch) * 32, attrs.head_dim}),
            TensorLayout(attrs.config.dtype_c, PageConfig(Layout::TILE),
                         tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& inputs) {
        if (inputs.packed_output && !inputs.rotary_tables.empty()) {
            const auto shape = compute_output_specs(attrs, inputs).logical_shape();
            return tt::tt_metal::view(*inputs.packed_output, shape, shape);
        }
        return attrs.packed_v_only ? *inputs.packed_output
                                   : create_device_tensor(compute_output_specs(attrs, inputs), inputs.input.device());
    }

    // Reuses the official RMSNorm arithmetic and changes only its packed input accessor.
    static ProgramDescriptor create_descriptor(
        const operation_attributes_t& attrs, const tensor_args_t& tensors, tensor_return_value_t& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
        const auto& config = attrs.config;
        const auto& coord = mesh_coordinate.value();
        auto* device = tensors.input.device()->get_device(coord);
        const auto grid = device->compute_with_storage_grid_size();
        const auto& tables = tensors.rotary_tables;
        const auto& schedule = detail::optimized_gemm_schedule_for_device(config, device);
        ProgramDescriptor descriptor;
        if (tensors.weight) {
            const ttnn::prim::LayerNormInputs logical_inputs{.input = output, .weight = tensors.weight};
            ttnn::prim::LayerNormDeviceOperation::validate_on_program_cache_miss(attrs.norm, logical_inputs);
            std::optional<CoreRangeSet> norm_cores;
            if (!tables.empty()) {
                norm_cores = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y / 2 - 1}));
            }
            descriptor = ttnn::prim::LayerNormMultiCoreProgramFactory::create_descriptor(
                attrs.norm, logical_inputs, output, norm_cores);
            TT_FATAL(descriptor.kernels.size() == 3 &&
                         descriptor.kernels[0].kernel_source.ends_with("reader_unary_interleaved_ln_rm_gb.cpp"),
                     "packed QK RMSNorm requires the upstream tiled-input row-major-gamma reader ABI");
        } else if (!tables.empty()) {
            const RotaryEmbeddingLlamaParams params{false, output.memory_config(), attrs.norm.compute_kernel_config};
            const RotaryEmbeddingLlamaInputs inputs{output, tables[0], tables[1], tables[2]};
            RotaryEmbeddingLlamaDeviceOperation::validate_on_program_cache_miss(params, inputs);
            descriptor = RotaryEmbeddingLlamaMultiCore::create_descriptor(params, inputs, output);
            TT_FATAL(descriptor.kernels[0].kernel_source.ends_with("/reader_rotary_embedding_llama_interleaved_start_id.cpp"),
                     "packed head RoPE requires the interleaved input reader");
        } else {
            const CoreRangeSet cores{CoreRange({0, 0}, {grid.x - 1, grid.y - 1})};
            const auto format = datatype_to_dataformat_converter(config.dtype_c);
            const uint32_t tile_bytes = tt::tile_size(format);
            descriptor.cbs.push_back(CBDescriptor{
                .total_size = 16 * tile_bytes, .core_ranges = cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = 0, .data_format = format, .page_size = tile_bytes}}},
            });
            KernelDescriptor reader;
            reader.kernel_source = "research/attention_prefill/kernel/device/copy_packed_head.cpp";
            reader.core_ranges = cores;
            TensorAccessorArgs(output.buffer()).append_to(reader.compile_time_args);
            reader.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default,
                .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
            const uint32_t tiles = attrs.heads * config.matrix_m * (attrs.head_dim / 32);
            const uint32_t cores_count = grid.x * grid.y;
            for (uint32_t i = 0; i < cores_count; ++i) {
                reader.emplace_runtime_args(
                    CoreCoord(i % grid.x, i / grid.x),
                    {tensors.input.buffer(), output.buffer(), tiles * i / cores_count, tiles * (i + 1) / cores_count});
            }
            descriptor.kernels.push_back(std::move(reader));
        }
        auto& reader = descriptor.kernels[0];
        if (tensors.weight || !tables.empty()) {
            for (auto& [core, args] : reader.runtime_args) {
                args[0] = tensors.input.buffer()->address();
            }
            for (auto& binding : reader.buffer_bindings) {
                if (binding.arg_idx == 0) {
                    binding.buffer = tensors.input.buffer();
                }
            }
        }
        reader.defines.emplace_back("PACKED_ARGS_OFFSET", std::to_string(reader.compile_time_args.size()));
        reader.defines.emplace_back("OPTIMIZED_GEMM_SCHEDULE_HEADER", "\"" + std::string(schedule.kernel_header) + "\"");
        reader.defines.emplace_back("OPTIMIZED_GEMM_C_WRITE_PREDEFINED", config.predefined ? "1" : "0");
        reader.compile_time_args.insert(reader.compile_time_args.end(), {
            config.matrix_m, config.matrix_n, config.block_m, config.block_n, config.subblock_m, config.subblock_n,
            config.row_slots, config.column_slots, attrs.head_dim / 32, attrs.column_offset / 32,
            config.matrix_m / attrs.batch, attrs.heads});
        if (!tables.empty() && tensors.weight) {
            append_rope(descriptor, attrs, tables, output, device);
        }
        if (tensors.packed_output && tables.empty()) {
            set_v_layout(descriptor.kernels.front(), *tensors.packed_output, attrs.layouts, coord,
                         attrs.batch * attrs.heads, config.matrix_m / attrs.batch, attrs.head_dim / 32,
                         config.dtype_c, attrs.packed_v_only);
        } else if (tensors.packed_output) {
            auto& writer = tensors.weight ? descriptor.kernels.back() : descriptor.kernels[1];
            writer.kernel_source = tensors.weight ? "research/attention_prefill/kernel/device/writer_planned_rope_hf.cpp"
                                                  : "research/attention_prefill/kernel/device/writer_planned_rope_llama.cpp";
            prefill_kv::bind_rotary_output(
                writer, *tensors.packed_output, output, attrs.layouts, coord, attrs.transpose_rotary, true);
        }
        return descriptor;
    }

    // Keep RMSNorm's FP32 Dst and RoPE's BF16 Dst in their original compute kernels.
    // Paired workers exchange each normalized tile row through a single credited L1 slot.
    static void append_rope(ProgramDescriptor& desc, const operation_attributes_t& attrs, const std::vector<Tensor>& tables,
                            Tensor& output, IDevice* device) {
        const auto grid = device->compute_with_storage_grid_size();
        const uint32_t sequence_tiles = attrs.config.matrix_m / attrs.batch;
        constexpr uint32_t width = 4, bytes = 2048;
        auto& norm_writer = desc.kernels[1];
        const auto work = std::move(norm_writer.runtime_args);
        norm_writer = KernelDescriptor{};
        norm_writer.kernel_source = "research/attention_prefill/kernel/device/send_normalized_head.cpp";
        norm_writer.core_ranges = desc.kernels[0].core_ranges;
        norm_writer.config = WriterConfigDescriptor{};

        KernelDescriptor reader, compute, writer;
        reader.kernel_source = "research/attention_prefill/kernel/device/receive_normalized_head.cpp";
        reader.config = ReaderConfigDescriptor{};
        reader.compile_time_args = {sequence_tiles};
        KernelDescriptor::RTArgList addresses;
        for (const auto& table : tables) {
            TensorAccessorArgs(table.buffer()).append_to(reader.compile_time_args);
            addresses.push_back(table.buffer());
        }
        reader.emplace_common_runtime_args(addresses);
        compute.kernel_source = "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_llama/"
                                "device/kernels/compute/rotary_embedding_llama.cpp";
        compute.compile_time_args = {4, 5, 6, 7, 8, 9, 10, 11, width, 1, attrs.config.matrix_m * attrs.heads};
        compute.defines = {{"RELOAD_IMPL", "1"}};
        compute.config = ComputeConfigDescriptor{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = false};
        writer.config = WriterConfigDescriptor{};
        writer.compile_time_args = {11};
        TensorAccessorArgs(output.buffer()).append_to(writer.compile_time_args);
        writer.kernel_source = "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/"
                               "device/kernels/dataflow/writer_rotary_embedding_hf_interleaved.cpp";
        std::vector<CoreCoord> rope_workers;
        for (const auto& [src, args] : work) {
            const CoreCoord dst{src.x, src.y + grid.y / 2};
            const auto src_xy = device->worker_core_from_logical_core(src);
            const auto dst_xy = device->worker_core_from_logical_core(dst);
            const uint32_t rows = args[2], first_tile = args[3];
            norm_writer.emplace_runtime_args(src, {rows, uint32_t(dst_xy.x), uint32_t(dst_xy.y)});
            reader.emplace_runtime_args(dst, {first_tile / width, rows, uint32_t(src_xy.x), uint32_t(src_xy.y)});
            compute.emplace_runtime_args(dst, {0, 1, 0, rows});
            writer.emplace_runtime_args(dst, {output.buffer(), rows * width, first_tile});
            rope_workers.push_back(dst);
        }
        CoreRangeSet rope_cores(rope_workers);
        const auto pairs = norm_writer.core_ranges.merge(rope_cores);
        reader.core_ranges = compute.core_ranges = writer.core_ranges = rope_cores;
        desc.semaphores.push_back({.id = 0, .core_ranges = pairs, .initial_value = 0});
        for (uint8_t cb = 4; cb <= 11; ++cb) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = (cb == 7 ? 1 : width) * bytes, .core_ranges = cb == 4 ? pairs : rope_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = cb, .data_format = tt::DataFormat::Float16_b, .page_size = bytes}}}});
        }
        desc.kernels.push_back(std::move(reader));
        desc.kernels.push_back(std::move(compute));
        desc.kernels.push_back(std::move(writer));
    }
};

}  // namespace ttnn::experimental::prim

namespace ttnn::experimental {

std::tuple<Tensor, Tensor, Tensor> optimized_split_qkv(
    const Tensor& input, const Tensor& packed_v, uint32_t num_heads, uint32_t num_kv_heads,
    const prefill_kv::DeviceLayouts& device_packing, bool packed_v_only) {
    prefill_kv::check_packed_target(input, packed_v);
    const auto& shape = input.logical_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] && shape[1] == 1 && shape[2] && !input.is_sharded() &&
             prefill_kv::has_standard_tiles(input) && shape == input.padded_shape() && num_heads && num_kv_heads,
             "packed V split requires a tiled interleaved QKV projection with shape [B, 1, S, width]");
    const uint64_t heads = uint64_t{num_heads} + 2ull * num_kv_heads;
    TT_FATAL(shape[3] && shape[3] % heads == 0 && (shape[3] / heads) % 32 == 0,
             "QKV width must contain whole 32-column head tiles");
    using Op = prim::OptimizedSplitQkvDeviceOperation;
    return device_operation::launch<Op>(
        {.split = {.num_q_heads = num_heads, .num_kv_heads = num_kv_heads,
                   .head_dim = static_cast<uint32_t>(shape[3] / heads), .transpose_k_heads = false,
                   .output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG},
         .layouts = device_packing, .packed_v_only = packed_v_only}, {.input = input, .packed_v = packed_v});
}

// Reads packed QKV directly into the official RMSNorm computation or an ordinary V head tensor.
Tensor optimized_qkv_head(
    const OptimizedGemmPackedTensor& packed_c, uint32_t num_heads, uint32_t head_dim, uint32_t column_offset,
    const std::optional<Tensor>& weight, float epsilon,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config, const std::optional<Tensor>& packed_v,
    const prefill_kv::DeviceLayouts& device_packing, bool packed_v_only, uint32_t batch_size,
    const std::vector<Tensor>& rotary_tables, const std::optional<Tensor>& rotary_destination, bool transpose_rotary) {
    TT_FATAL(packed_c.role() == detail::OptimizedGemmPackedRole::C, "packed QKV requires a C operand");
    TT_FATAL(batch_size && packed_c.config().matrix_m % batch_size == 0,
             "each packed QKV batch entry must contain a whole number of token tiles");
    TT_FATAL(is_device_tensor(packed_c.tensor()) && packed_c.tensor().is_allocated(),
             "packed QKV source must remain allocated on device");
    const auto& destination = packed_v ? packed_v : rotary_destination;
    TT_FATAL(destination.has_value() == !device_packing.empty(), "a packed head destination requires its producer layout");
    TT_FATAL(!packed_v || (!weight && rotary_tables.empty()), "a packed V copy requires unnormalized, unrotated heads");
    TT_FATAL(!packed_v_only || packed_v, "packed_v_only requires a packed V destination");
    TT_FATAL(!rotary_destination || !rotary_tables.empty(), "a rotary destination requires rotary tables");
    TT_FATAL(!transpose_rotary || rotary_destination, "transpose_rotary requires a packed rotary destination");
    if (destination) {
        prefill_kv::check_packed_target(packed_c.tensor(), *destination);
        if (weight) {
            prefill_kv::check_packed_target(*weight, *destination);
        }
    }
    const auto compute_config = init_device_compute_kernel_config(
        packed_c.tensor().device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2);
    if (!rotary_tables.empty()) {
        const bool fp32 = compute_config.fp32_dest_acc_en;
        TT_FATAL(rotary_tables.size() == 3 &&
                     (weight ? (fp32 && head_dim == 128) : (!fp32 && (head_dim == 64 || head_dim == 128))) &&
                     packed_c.config().dtype_c == DataType::BFLOAT16,
                 "fused BF16 head RoPE requires D64/D128 without RMSNorm or D128 with FP32-Dst RMSNorm");
        const uint32_t seq = (packed_c.config().matrix_m / batch_size) * 32;
        TT_FATAL(!rotary_destination || rotary_destination->dtype() == DataType::BFLOAT16,
                 "fused BF16 head RoPE requires a BF16 destination");
        for (size_t i = 0; i < rotary_tables.size(); ++i) {
            const auto& table = rotary_tables[i];
            const auto& shape = table.logical_shape();
            TT_FATAL(is_device_tensor(table) && table.is_allocated() && table.device() == packed_c.tensor().device() &&
                         table.dtype() == DataType::BFLOAT16 && table.memory_config() == DRAM_MEMORY_CONFIG &&
                         prefill_kv::has_standard_tiles(table) && shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 &&
                         (i < 2 ? shape[2] >= seq && shape[3] == head_dim && table.padded_shape()[3] == head_dim
                                : shape[2] == 32 && shape[3] == 32),
                     "fused head RoPE requires broadcast BF16 rotary tables on the QKV device");
            if (rotary_destination) {
                prefill_kv::check_packed_target(table, *rotary_destination);
            }
        }
    }
    const ttnn::prim::LayerNormParams norm{
        .norm_type = ttnn::prim::LayerNormType::RMSNORM,
        .eps = epsilon,
        .output_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
        .program_config = ttnn::prim::LayerNormDefaultProgramConfig{},
        .compute_kernel_config = compute_config,
        .dtype = packed_c.config().dtype_c,
    };
    using Op = prim::OptimizedQkvHeadDeviceOperation;
    return device_operation::launch<Op>(
        Op::operation_attributes_t{
            .config = packed_c.config(), .heads = num_heads, .batch = batch_size, .head_dim = head_dim,
            .column_offset = column_offset, .norm = norm, .layouts = device_packing, .packed_v_only = packed_v_only,
            .transpose_rotary = transpose_rotary}, {packed_c.tensor(), weight, rotary_tables, destination});
}

}  // namespace ttnn::experimental
