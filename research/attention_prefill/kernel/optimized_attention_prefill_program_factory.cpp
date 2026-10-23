#include "research/attention_prefill/kernel/optimized_attention_prefill_device_operation.hpp"
#include "research/attention_prefill/kernel/optimized_attention_prefill_placement.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>

#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t ready_semaphore_id = 0;
constexpr uint32_t receiver_semaphore_id = 1;
constexpr uint32_t valid_semaphore_id = 2;

using prefill_placement::Group;

void validate_base_descriptor(const ProgramDescriptor& descriptor, const bool fp32_dest_acc_en) {
    TT_FATAL(descriptor.kernels.size() == 3, "unexpected Tenstorrent SDPA kernel count");
    TT_FATAL(
        descriptor.kernels[0].kernel_source.ends_with("dataflow/reader_interleaved.cpp"),
        "unexpected Tenstorrent SDPA reader source");
    TT_FATAL(
        descriptor.kernels[1].kernel_source.ends_with("dataflow/writer_interleaved.cpp"),
        "unexpected Tenstorrent SDPA writer source");
    TT_FATAL(
        descriptor.kernels[2].kernel_source.ends_with("compute/sdpa.cpp"),
        "unexpected Tenstorrent SDPA compute source");
    TT_FATAL(descriptor.kernels[0].compile_time_args.size() >= 34, "unexpected Tenstorrent SDPA reader ABI");
    TT_FATAL(descriptor.kernels[1].compile_time_args.size() >= 26, "unexpected Tenstorrent SDPA writer ABI");
    TT_FATAL(descriptor.kernels[2].compile_time_args.size() > 44, "unexpected Tenstorrent SDPA compute ABI");
    TT_FATAL(descriptor.semaphores.empty(), "causal Tenstorrent SDPA unexpectedly created semaphores");
    const auto& reader_args = descriptor.kernels[0].compile_time_args;
    const auto& writer_args = descriptor.kernels[1].compile_time_args;
    const auto& compute_args = descriptor.kernels[2].compile_time_args;
    // Upstream SDPA selects standard compute for FP32 Dst and streaming compute otherwise.
    const uint32_t use_streaming_compute = !fp32_dest_acc_en;
    TT_FATAL(
        reader_args[28] == use_streaming_compute &&
            reader_args[29] == 0 && reader_args[30] == 0 && reader_args[31] == 0 &&  // Unused semaphore IDs.
            reader_args[32] == 0 && reader_args[33] == 1,  // Multicast off; zigzag balancing on.
        "unexpected Tenstorrent SDPA reader prefix ABI");
    TT_FATAL(
        writer_args[20] == 1 &&  // Lightweight causal mask.
            writer_args[21] == use_streaming_compute && writer_args[24] == 1 &&  // Streaming mode and zigzag.
            compute_args[30] == use_streaming_compute && compute_args[33] == 1,
        "unexpected Tenstorrent SDPA compute/writer mode ABI");
}

// Resolve a compute CB argument against the contiguous tile descriptors supplied by SDPA.
CBDescriptor& tile_buffer(ProgramDescriptor& descriptor, uint32_t index) {
    TT_FATAL(index < descriptor.cbs.size(), "Invalid SDPA circular buffer index");
    auto& cb = descriptor.cbs[index];
    TT_FATAL(cb.format_descriptors.size() == 1 && cb.format_descriptors.front().buffer_index == index,
             "Unexpected SDPA tile buffer descriptor");
    return cb;
}

void configure_compute(ProgramDescriptor& descriptor, const ttnn::prim::SDPAParams& sdpa, bool wormhole) {
    auto& compute = descriptor.kernels[2];
    auto& args = compute.compile_time_args;
    const auto& math = sdpa.compute_kernel_config;
    const uint32_t q_rows = args[6], k_rows = args[8], head_cols = args[5];
    if (math.fp32_dest_acc_en) {
        compute.kernel_source = "research/attention_prefill/kernel/device/prefill_standard.cpp";
        if (math.math_approx_mode && !sdpa.program_config->exp_approx_mode.value_or(true) &&
            (math.math_fidelity == MathFidelity::LoFi || math.math_fidelity == MathFidelity::HiFi2)) {
            compute.defines.emplace_back("PREFILL_STANDARD_FAST_MATH", "1");
        }
        // With a single K block each group of query rows can finish PV before computing the next.
        const uint32_t score_rows = args[9] == 1 ? args[12] : q_rows;
        compute.defines.emplace_back("PREFILL_QK_GROUP_ROWS", std::to_string(score_rows));
        auto& score = tile_buffer(descriptor, args[44]);
        score.total_size = score_rows * k_rows * score.format_descriptors.front().page_size;
        return;
    }

    compute.kernel_source = "research/attention_prefill/kernel/device/prefill_streaming.cpp";
    if (wormhole) {
        TT_FATAL(k_rows < 128, "Wormhole streaming prefill row-max requires fewer than 128 K tiles per chunk");
        // QK and PV can require different Wormhole LoFi source-register replay instructions.
        compute.defines.emplace_back("RELOAD_LOFI_MATMUL_REPLAY", "1");
        // Eight output columns fit in one half of the streaming destination register file.
        if (head_cols % 8 == 0 && k_rows % 8 == 0) {
            args[11] = args[17] = 8;
            args[12] = args[18] = 1;
            args[13] = args[19] = q_rows;
            args[14] = k_rows / 8;
            args[20] = head_cols / 8;
            descriptor.kernels[1].compile_time_args[22] = 1;
        }
    }
    const uint32_t dst_tiles = math.dst_full_sync_en ? 16 : 8;
    const uint32_t output_tiles = ttnn::prim::detail::streaming_cb_out_tiles(args[18], args[17], dst_tiles, q_rows, head_cols);
    auto& output = tile_buffer(descriptor, args[43]);
    output.total_size = output_tiles * output.format_descriptors.front().page_size;
}

// Prefer double buffering when the worker L1 budget permits it.
void fit_input_buffers(ProgramDescriptor& descriptor, uint64_t worker_l1_bytes, bool wormhole) {
    const auto& compute_args = descriptor.kernels[2].compile_time_args;
    uint64_t cb_bytes = 0;
    for (const auto& cb : descriptor.cbs) {
        cb_bytes += cb.total_size;
    }
    for (const uint32_t arg : {35u, 36u}) {
        auto& cb = tile_buffer(descriptor, compute_args[arg]);
        const uint64_t block_bytes = uint64_t(compute_args[8]) * compute_args[5] * cb.format_descriptors.front().page_size;
        TT_FATAL(cb.total_size == 2 * block_bytes, "Unexpected base SDPA K/V circular buffer size");
        if (compute_args[9] == 1 || cb_bytes > worker_l1_bytes) {
            cb.total_size = block_bytes;
            cb_bytes -= block_bytes;
        }
    }
    if (wormhole && compute_args[30] && cb_bytes > worker_l1_bytes) {
        // The reader finishes issuing this query's K/V before reserving Q for its successor.
        auto& q = tile_buffer(descriptor, compute_args[34]);
        const uint64_t block_bytes =
            uint64_t(compute_args[6]) * compute_args[4] * q.format_descriptors.front().page_size;
        TT_FATAL(q.total_size == block_bytes || q.total_size == 2 * block_bytes,
                 "Unexpected base SDPA Q circular buffer size");
        cb_bytes -= q.total_size - block_bytes;
        q.total_size = block_bytes;
    }
    TT_FATAL(cb_bytes <= worker_l1_bytes, "Prefill Attention circular buffers exceed allocatable worker L1");
}

// Bind reader, writer and compute arguments on participating workers in row-major order.
void set_group_runtime_args(
    ProgramDescriptor& descriptor, const OptimizedAttentionPrefillDeviceOperation::tensor_args_t& tensors,
    Tensor& output, const std::vector<Group>& groups, CoreCoord grid) {
    auto& reader = descriptor.kernels[0];
    auto& writer = descriptor.kernels[1];
    auto& compute = descriptor.kernels[2];
    reader.runtime_args.clear();
    reader.buffer_bindings.clear();
    writer.runtime_args.clear();
    writer.buffer_bindings.clear();
    compute.runtime_args.clear();

    const uint32_t sequence_tiles = reader.compile_time_args[6];
    std::vector<std::pair<const Group*, uint32_t>> assignments(grid.x * grid.y);
    for (const auto& group : groups) {
        for (uint32_t lane = 0; lane < group.lanes.size(); ++lane) {
            const auto core = group.lanes[lane];
            auto& assignment = assignments[core.y * grid.x + core.x];
            TT_FATAL(assignment.first == nullptr, "GQA core groups overlap");
            assignment = {&group, lane};
        }
    }

    auto* q_buffer = tensors.q.buffer();
    auto* k_buffer = tensors.k.buffer();
    auto* v_buffer = tensors.v.buffer();
    auto* output_buffer = output.buffer();

    for (uint32_t i = 0; i < assignments.size(); ++i) {
        const CoreCoord core{i % grid.x, i / grid.x};
        const auto [group, lane] = assignments[i];
        if (!group) {
            continue;
        }
        const uint32_t core_id = compute.runtime_args.size();
        reader.emplace_runtime_args(
            core,
            {q_buffer,
             k_buffer,
             v_buffer,
             static_cast<uint32_t>(group->sender.x),  // Remote endpoints use virtual NoC0 coordinates.
             static_cast<uint32_t>(group->sender.y),
             group->multicast_encoding,
             group->q_start,
             group->q_count,
             lane});
        if (lane == 0) {
            auto& args = reader.runtime_args.back().second;
            args.insert(args.end(), group->read_routes.begin(), group->read_routes.end());
        }

        writer.emplace_runtime_args(
            core,
            {output_buffer,
             core_id,
             1u,  // num_phases
             0u,  // use_chunk_start_idx_tensor
             0u,  // phase-one Q chunk offset
             lane * sequence_tiles,  // phase-one write offset in tile rows
             0u,  // phase-two Q chunk offset
             0u,  // phase-two write offset
             group->q_start,
             group->q_count,
             static_cast<Buffer*>(nullptr),  // cumulative window sequence lengths
             0u});  // cumulative window sequence-length count
        // Compute prefix: core, phases, chunk-start flag, phase-one offset, phase-two offset.
        compute.emplace_runtime_args(core, {core_id, 1u, 0u, 0u, 0u, group->q_start, group->q_count});
    }
}

}  // namespace

ProgramDescriptor OptimizedAttentionPrefillDeviceOperation::create_descriptor(
    const operation_attributes_t& attributes, const tensor_args_t& tensors, tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto* device = tensors.q.device()->get_device(mesh_dispatch_coordinate.value());
    const auto grid = device->compute_with_storage_grid_size();
    const auto& words = attributes.device_placement_plans.empty()
        ? attributes.placement_plan : attributes.device_placement_plans.at(device->id());
    const auto plan = prefill_placement::read_header(words);
    auto sdpa = attributes.sdpa;
    sdpa.program_config->q_chunk_size = plan.q_chunk;
    sdpa.program_config->k_chunk_size = plan.k_chunk;
    const auto inputs = tensors.sdpa_inputs(attributes);
    // Q supplies the logical output shape without allocating an intermediate SDPA tensor.
    Tensor output_template = attributes.packed_output ? tensors.q : output;
    ProgramDescriptor descriptor = ttnn::prim::SDPAOperation::SDPAProgramFactory::create_descriptor(
        sdpa, inputs, output_template);
    validate_base_descriptor(descriptor, sdpa.compute_kernel_config.fp32_dest_acc_en);
    auto& reader = descriptor.kernels[0];
    auto& reader_args = reader.compile_time_args;
    auto& writer = descriptor.kernels[1];
    auto& writer_args = writer.compile_time_args;
    auto& compute_args = descriptor.kernels[2].compile_time_args;
    // Both chunks divide the tiled extent. Use exact counts even when logical S exceeds float precision in TTNN.
    const uint32_t sequence_tiles = tensors.q.padded_shape()[2] / tt::constants::TILE_HEIGHT;
    reader_args[4] = reader_args[5] = reader_args[6] = reader_args[7] = sequence_tiles;
    writer_args[3] = compute_args[3] = compute_args[31] = sequence_tiles;
    reader_args[11] = writer_args[9] = compute_args[7] = sequence_tiles / reader_args[10];
    reader_args[13] = writer_args[11] = compute_args[9] = sequence_tiles / reader_args[12];

    configure_compute(descriptor, sdpa, device->arch() == tt::ARCH::WORMHOLE_B0);
    reader.kernel_source = "research/attention_prefill/kernel/device/reader_gqa_multicast.cpp";
    const auto groups = prefill_placement::read_groups(plan, words, device, tensors, attributes.head_record);
    prefill_placement::configure(descriptor, plan, groups);
    const uint32_t multicast_width = plan.width;
    reader.defines.emplace_back("GQA_HEAD_GROUP_WIDTH", std::to_string(multicast_width));
    if (attributes.head_record) {
        reader.defines.emplace_back("PREFILL_HEAD_RECORD", "1");
    }
    const uint32_t subgroups_per_kv = plan.query_heads / plan.kv_heads / multicast_width;
    descriptor.kernels[2].defines.emplace_back("PREFILL_REUSE_FIRST_KV", std::to_string(subgroups_per_kv));
    // View the output as [B, head_groups, lanes * sequence_tiles, D_tiles].
    writer_args[1] = tensors.q.logical_shape()[1] / multicast_width;
    writer_args[4] = multicast_width * sequence_tiles;
    const auto& all_cores = reader.core_ranges;
    if (multicast_width > 1) {
        reader_args[29] = ready_semaphore_id;
        reader_args[30] = receiver_semaphore_id;
        reader_args[31] = valid_semaphore_id;
        reader_args[32] = 1;
        for (const auto id : {ready_semaphore_id, receiver_semaphore_id, valid_semaphore_id}) {
            descriptor.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores,
                .initial_value = id == valid_semaphore_id ? VALID : 0,
            });
        }
    }

    set_group_runtime_args(descriptor, tensors, output, groups, grid);
    if (attributes.packed_output) {
        const auto& config = *attributes.packed_output;
        const auto& schedule = detail::optimized_gemm_schedule_for_device(config, device);
        writer.defines.emplace_back("PACKED_ARGS_OFFSET", std::to_string(writer_args.size()));
        writer.defines.emplace_back("OPTIMIZED_GEMM_SCHEDULE_HEADER", "\"" + std::string(schedule.kernel_header) + "\"");
        uint32_t scratch_cb = 0;
        for (const auto& cb : descriptor.cbs) {
            for (const auto& format : cb.format_descriptors) {
                scratch_cb = std::max(scratch_cb, uint32_t(format.buffer_index) + 1);
            }
        }
        TT_FATAL(scratch_cb < 32, "packed SDPA requires one available scratch CB");
        const auto format = datatype_to_dataformat_converter(attributes.output_dtype);
        const uint32_t tile_bytes = tt::tile_size(format);
        descriptor.cbs.push_back(CBDescriptor{
            .total_size = tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(scratch_cb), .data_format = format, .page_size = tile_bytes}}},
        });
        writer_args.insert(writer_args.end(), {
            config.matrix_m, config.matrix_k, config.block_m, config.block_k, config.row_slots,
            uint32_t(tensors.q.logical_shape()[3] / 32), scratch_cb});
    } else if (device->arch() == tt::ARCH::BLACKHOLE && output.memory_config().buffer_type() == BufferType::DRAM &&
               output.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED) {
        writer.defines.emplace_back("PREFILL_POSTED_DRAM_OUTPUT", "1");
    }
    fit_input_buffers(descriptor, attributes.worker_l1_bytes, device->arch() == tt::ARCH::WORMHOLE_B0);
    return descriptor;
}

}  // namespace ttnn::experimental::prim
