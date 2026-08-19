#include "research/gemm_prefill/kernel/optimized_gemm_device_operation.hpp"
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

namespace {

// Partitions blocks into balanced contiguous ranges.
std::pair<uint32_t, uint32_t> partition_blocks(
    const uint32_t total_blocks, const uint32_t partitions, const uint32_t index) {
    const uint32_t base = total_blocks / partitions;
    const uint32_t remainder = total_blocks % partitions;
    return {index * base + std::min(index, remainder), base + (index < remainder ? 1U : 0U)};
}

// Appends one circular buffer descriptor and returns its byte size.
uint32_t append_cb(
    ProgramDescriptor& descriptor,
    const CoreRangeSet& cores,
    const tt::CBIndex index,
    const tt::DataFormat format,
    const uint32_t page_size,
    const uint32_t pages) {
    descriptor.cbs.push_back(CBDescriptor{
        .total_size = page_size * pages,
        .core_ranges = cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = format,
            .page_size = page_size,
        }}},
    });
    return page_size * pages;
}

// Verifies that the descriptor circular buffers fit in allocatable worker L1.
void validate_cb_capacity(const IDevice* device, const uint64_t cb_bytes) {
    const uint64_t l1_limit = device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core());
    const uint64_t l1_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
    TT_FATAL(l1_limit >= l1_base, "optimized_gemm has no allocatable L1 space");
    const uint64_t available_l1 = l1_limit - l1_base;
    TT_FATAL(
        cb_bytes <= available_l1,
        "optimized_gemm circular buffers require {} bytes but only {} are available",
        cb_bytes,
        available_l1);
}

// Install the same transfer code and runtime arguments on the two data-movement RISCs.
void append_dataflow_pair(ProgramDescriptor& descriptor, KernelDescriptor kernel, NOC_MODE mode) {
    kernel.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .noc_mode = mode};
    auto peer = kernel;
    peer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .noc_mode = mode};
    descriptor.kernels.push_back(std::move(kernel));
    descriptor.kernels.push_back(std::move(peer));
}

// Selects the imported schedule header used by one data-movement kernel.
void bind_schedule_header(
    KernelDescriptor& kernel, const detail::OptimizedGemmSchedule& schedule, const bool predefined = true) {
    kernel.defines.emplace_back(
        "OPTIMIZED_GEMM_SCHEDULE_HEADER", "\"" + std::string(schedule.kernel_header) + "\"");
    kernel.defines.emplace_back("OPTIMIZED_GEMM_C_WRITE_PREDEFINED", predefined ? "1" : "0");
}

}  // namespace

// Creates one scheduled A or B pack descriptor for a physical mesh coordinate.
ProgramDescriptor OptimizedGemmPackDeviceOperation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& config = operation_attributes.config;
    auto* device = tensor_args.input_tensor.device()->get_device(mesh_dispatch_coordinate.value());
    const auto& schedule = detail::optimized_gemm_schedule_for_device(config, device);
    std::vector<CoreCoord> workers;
    std::set<CoreRange> ranges;
    uint32_t bank_lanes = 1;
    if (schedule.worker_cores.empty()) {
        bank_lanes = schedule.arch == tt::ARCH::BLACKHOLE ? (operation_attributes.pack_a ? 4U : 5U) : 2U;
        const auto adjacent = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::RISCV_1_default);
        TT_FATAL(adjacent.size() == schedule.dram_banks, "Pack workers must cover every DRAM bank");
        workers.resize(schedule.dram_banks * bank_lanes);
        TT_FATAL(workers.size() <= schedule.grid_width * schedule.grid_height, "Pack workers must fit the grid");
        // Place the first lane of every bank before assigning additional lanes.
        for (uint32_t lane = 0; lane < bank_lanes; ++lane) {
            for (uint32_t bank = 0; bank < schedule.dram_banks; ++bank) {
                const auto first = adjacent[bank];
                CoreCoord core(first.x + lane, first.y);
                if (core.x >= schedule.grid_width || core.y >= schedule.grid_height ||
                    ranges.contains(CoreRange(core, core))) {
                    uint32_t nearest = UINT32_MAX;
                    for (uint32_t y = 0; y < schedule.grid_height; ++y) {
                        for (uint32_t x = 0; x < schedule.grid_width; ++x) {
                            const CoreCoord candidate(x, y);
                            const uint32_t distance = std::max<uint32_t>(x, first.x) - std::min<uint32_t>(x, first.x) +
                                                      std::max<uint32_t>(y, first.y) - std::min<uint32_t>(y, first.y);
                            if (distance < nearest && !ranges.contains(CoreRange(candidate, candidate))) {
                                core = candidate;
                                nearest = distance;
                            }
                        }
                    }
                }
                TT_FATAL(core.x < schedule.grid_width && core.y < schedule.grid_height,
                         "Pack workers must fit the registered grid");
                TT_FATAL(ranges.emplace(core, core).second, "Pack workers must be distinct");
                workers[bank * bank_lanes + lane] = core;
            }
        }
    } else {
        for (uint32_t x = 0; x < schedule.grid_width; ++x) {
            const auto core = detail::optimized_gemm_worker_core(schedule, x, 0);
            TT_FATAL(ranges.emplace(core, core).second, "Pack workers must be distinct");
            workers.push_back(core);
        }
    }
    const CoreRangeSet all_cores(ranges);
    const auto data_format =
        datatype_to_dataformat_converter(operation_attributes.pack_a ? config.dtype_a : config.dtype_b);
    const uint32_t tile_size = tt::tile_size(data_format);
    auto* input_buffer = tensor_args.input_tensor.buffer();
    auto* output_buffer = tensor_return_value.buffer();

    ProgramDescriptor descriptor;
    constexpr uint32_t scratch_tiles = 64;
    const uint32_t cb_bytes =
        append_cb(descriptor, all_cores, tt::CBIndex::c_0, data_format, tile_size, scratch_tiles) +
        append_cb(descriptor, all_cores, tt::CBIndex::c_1, data_format, tile_size, scratch_tiles);
    validate_cb_capacity(device, cb_bytes);

    std::vector<uint32_t> compile_args{
        operation_attributes.pack_a ? 1U : 0U,
        config.matrix_m,
        config.matrix_k,
        config.matrix_n,
        config.block_m,
        config.block_n,
        config.block_k,
        config.row_slots,
        config.column_slots,
    };
    TensorAccessorArgs(*input_buffer).append_to(compile_args);

    KernelDescriptor pack;
    pack.kernel_source = "research/gemm_prefill/kernel/device/pack.cpp";
    pack.core_ranges = all_cores;
    pack.compile_time_args = std::move(compile_args);
    bind_schedule_header(pack, schedule);

    for (uint32_t worker = 0; worker < workers.size(); ++worker) {
        pack.emplace_runtime_args(
            workers[worker], {input_buffer, output_buffer, worker, static_cast<uint32_t>(workers.size()), bank_lanes});
    }

    append_dataflow_pair(descriptor, std::move(pack), NOC_MODE::DM_DEDICATED_NOC);
    return descriptor;
}

// Creates the packed-DRAM or resident-L1 GEMM descriptor for one physical schedule.
ProgramDescriptor OptimizedGemmDeviceOperation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& config = operation_attributes.config;
    auto* device = tensor_args.input_tensor_a.device()->get_device(mesh_dispatch_coordinate.value());
    const auto& schedule = detail::optimized_gemm_schedule_for_device(config, device);
    const uint32_t num_kblocks = config.matrix_k / config.block_k;
    const uint32_t row_blocks = tt::div_up(config.matrix_m, config.block_m);
    const uint32_t column_blocks = tt::div_up(config.matrix_n, config.block_n);
    const auto all_cores = detail::optimized_gemm_worker_cores(schedule);
    const auto format_a = datatype_to_dataformat_converter(config.dtype_a);
    const auto format_b = datatype_to_dataformat_converter(config.dtype_b);
    const auto format_c = datatype_to_dataformat_converter(config.dtype_c);
    const auto partial_format = config.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t input_cb_blocks = operation_attributes.input_cb_blocks;  // Whole K blocks stored in each input CB.

    auto* input_buffer_a = tensor_args.input_tensor_a.buffer();
    auto* input_buffer_b = tensor_args.input_tensor_b.buffer();
    auto* output_buffer = tensor_return_value.buffer();

    ProgramDescriptor descriptor;
    for (uint32_t semaphore_id = 0; semaphore_id < 4; ++semaphore_id) {
        descriptor.semaphores.push_back(SemaphoreDescriptor{
            .id = semaphore_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = all_cores,
            .initial_value = 0,
        });
    }

    const uint64_t cb_bytes =
        uint64_t(input_cb_blocks) * config.block_m * config.block_k * tt::tile_size(format_a) +
        uint64_t(input_cb_blocks) * config.block_k * config.block_n * tt::tile_size(format_b) +
        uint64_t(config.block_m) * config.block_n *
            (tt::tile_size(format_c) + tt::tile_size(partial_format)) + 8;
    validate_cb_capacity(device, cb_bytes);
    append_cb(
        descriptor, all_cores, tt::CBIndex::c_0, format_a, tt::tile_size(format_a),
        input_cb_blocks * config.block_m * config.block_k);
    append_cb(
        descriptor, all_cores, tt::CBIndex::c_1, format_b, tt::tile_size(format_b),
        input_cb_blocks * config.block_k * config.block_n);
    append_cb(
        descriptor, all_cores, tt::CBIndex::c_16, format_c, tt::tile_size(format_c), config.block_m * config.block_n);
    append_cb(
        descriptor, all_cores, tt::CBIndex::c_24, partial_format, tt::tile_size(partial_format),
        config.block_m * config.block_n);
    append_cb(descriptor, all_cores, tt::CBIndex::c_25, tt::DataFormat::UInt32, 4, 1);
    append_cb(descriptor, all_cores, tt::CBIndex::c_26, tt::DataFormat::UInt32, 4, 1);

    KernelDescriptor dataflow;
    dataflow.kernel_source = "research/gemm_prefill/kernel/device/dmvk.cpp";
    dataflow.core_ranges = all_cores;
    dataflow.compile_time_args = {
        config.block_m,
        config.block_n,
        config.block_k,
        config.subblock_m,
        config.subblock_n,
        num_kblocks,
        config.matrix_m,
        config.matrix_n,
        operation_attributes.enable_input_read_lookahead,
        input_cb_blocks,
    };
    bind_schedule_header(dataflow, schedule, config.predefined);
    if (!schedule.worker_cores.empty()) {
        dataflow.defines.emplace_back("OPTIMIZED_GEMM_EXPLICIT_WORKERS", "1");
    }
    if (operation_attributes.output_memory_config.has_value()) {
        TensorAccessorArgs(*input_buffer_a).append_to(dataflow.compile_time_args);
        TensorAccessorArgs(*output_buffer).append_to(dataflow.compile_time_args);
        dataflow.defines.emplace_back("OPTIMIZED_GEMM_L1_AC", "1");
    }

    KernelDescriptor compute;
    compute.kernel_source = "research/gemm_prefill/kernel/device/compute.cpp";
    compute.core_ranges = all_cores;
    compute.compile_time_args = {
        config.block_m,
        config.block_n,
        config.block_k,
        config.subblock_m,
        config.subblock_n,
        num_kblocks,
    };
    std::vector<UnpackToDestMode> unpack_to_dest_mode;
    if (config.fp32_dest_acc_en) {
        // Reload Float32 partials directly into Dst without SrcA mantissa truncation.
        unpack_to_dest_mode.resize(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        unpack_to_dest_mode[tt::CBIndex::c_24] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = operation_attributes.math_fidelity,
        .fp32_dest_acc_en = config.fp32_dest_acc_en,
        .dst_full_sync_en = false,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .bfp8_pack_precise = false,
        .math_approx_mode = true,
    };

    for (uint32_t y = 0; y < schedule.grid_height; ++y) {
        const auto [row_start, row_count] = partition_blocks(row_blocks, schedule.grid_height, y);
        for (uint32_t x = 0; x < schedule.grid_width; ++x) {
            const auto [column_start, column_count] = partition_blocks(column_blocks, schedule.grid_width, x);
            const auto core = detail::optimized_gemm_worker_core(schedule, x, y);
            dataflow.emplace_runtime_args(core, {
                input_buffer_a,
                input_buffer_b,
                output_buffer,
                row_start,
                row_count,
                config.row_slots,
                column_start,
                column_count,
                config.column_slots,
                x,
                y,
            });
            compute.emplace_runtime_args(core, {row_count, column_count, config.row_slots, config.column_slots});
        }
    }

    append_dataflow_pair(descriptor, std::move(dataflow), NOC_MODE::DM_DEDICATED_NOC);
    descriptor.kernels.push_back(std::move(compute));
    return descriptor;
}

// Creates the packed-C unpack descriptor for a physical mesh coordinate's schedule.
ProgramDescriptor OptimizedGemmUnpackDeviceOperation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& config = operation_attributes.config;
    auto* device = tensor_args.input_tensor.device()->get_device(mesh_dispatch_coordinate.value());
    const auto& schedule = detail::optimized_gemm_schedule_for_device(config, device);
    const uint32_t row_blocks = tt::div_up(config.matrix_m, config.block_m);
    const uint32_t column_blocks = tt::div_up(config.matrix_n, config.block_n);
    const auto all_cores = detail::optimized_gemm_worker_cores(schedule);
    const auto data_format = datatype_to_dataformat_converter(config.dtype_c);
    const uint32_t tile_size = tt::tile_size(data_format);

    auto* input_buffer = tensor_args.input_tensor.buffer();
    auto* output_buffer = tensor_return_value.buffer();

    ProgramDescriptor descriptor;
    const uint32_t chunk_tiles_max = optimized_gemm_layout::packed_c_slot_tiles(
        config.block_m, config.block_n, config.subblock_m, config.subblock_n, schedule.c_write_chunks);
    const uint32_t scratch_tiles = std::min(chunk_tiles_max, 64U);
    const uint32_t cb_bytes =
        append_cb(descriptor, all_cores, tt::CBIndex::c_16, data_format, tile_size, scratch_tiles) +
        append_cb(descriptor, all_cores, tt::CBIndex::c_17, data_format, tile_size, scratch_tiles);
    validate_cb_capacity(device, cb_bytes);

    std::vector<uint32_t> compile_args{
        config.matrix_m,
        config.matrix_n,
        config.block_m,
        config.block_n,
        config.subblock_m,
        config.subblock_n,
        config.row_slots,
        config.column_slots,
    };
    TensorAccessorArgs(*output_buffer).append_to(compile_args);

    KernelDescriptor unpack;
    unpack.kernel_source = "research/gemm_prefill/kernel/device/unpack.cpp";
    unpack.core_ranges = all_cores;
    unpack.compile_time_args = std::move(compile_args);
    bind_schedule_header(unpack, schedule, config.predefined);

    for (uint32_t y = 0; y < schedule.grid_height; ++y) {
        const auto [row_start, row_count] = partition_blocks(row_blocks, schedule.grid_height, y);
        for (uint32_t x = 0; x < schedule.grid_width; ++x) {
            const auto [column_start, column_count] = partition_blocks(column_blocks, schedule.grid_width, x);
            unpack.emplace_runtime_args(
                detail::optimized_gemm_worker_core(schedule, x, y),
                {input_buffer, output_buffer, row_start, row_count, column_start, column_count, x, y});
        }
    }

    // Both chunk owners share read NoC0 and write NoC1 with separate command buffers.
    append_dataflow_pair(descriptor, std::move(unpack), NOC_MODE::DM_DYNAMIC_NOC);
    return descriptor;
}

// Creates the packed-C to packed-A SiLU/multiply program for one physical rank.
ProgramDescriptor OptimizedGemmSiluMulPackDeviceOperation::create_descriptor(
    const operation_attributes_t& attributes, const tensor_args_t& tensors, tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& coordinate) {
    const auto& source = attributes.source;
    const auto& target = attributes.target;
    auto* device = tensors.gate.device()->get_device(coordinate.value());
    const auto& schedule = detail::optimized_gemm_schedule_for_device(source, device);
    TT_FATAL(schedule.id == detail::optimized_gemm_schedule_for_device(target, device).id,
             "Packed bridge source and target must select the same physical schedule");
    const bool single_chunk = schedule.c_write_chunks == 1;
    const CoreRangeSet cores(
        CoreRange(CoreCoord(0, 0), CoreCoord(schedule.grid_width - 1, schedule.grid_height - 1)));
    const auto format = datatype_to_dataformat_converter(source.dtype_c);
    const uint32_t tile_bytes = tt::tile_size(format);
    const uint32_t kblocks = target.matrix_k / target.block_k;
    const uint32_t slot_tiles = tt::div_up(target.block_m * target.block_k, schedule.a_read_chunks);
    // Each single-chunk transfer fills a batch exactly, including the last batch in a slot.
    const uint32_t batch_tiles = single_chunk ? std::gcd(8U, slot_tiles) : 1;
    KernelDescriptor reader, compute;
    reader.kernel_source = "research/gemm_prefill/kernel/device/silu_mul_reader.cpp";
    reader.core_ranges = cores;
    reader.compile_time_args = {
        source.matrix_m, source.matrix_n, source.block_m, source.block_n,
        source.subblock_m, source.subblock_n, source.row_slots, source.column_slots,
        target.block_m, target.block_k, target.row_slots, batch_tiles, tile_bytes};
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = single_chunk ? NOC::NOC_0 : NOC::NOC_1,
        .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
    reader.defines.emplace_back("OPTIMIZED_GEMM_BRIDGE_SINGLE_CHUNK", single_chunk ? "1" : "0");
    bind_schedule_header(reader, schedule, source.predefined);
    auto writer = reader;
    writer.kernel_source = "research/gemm_prefill/kernel/device/silu_mul_writer.cpp";
    writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = single_chunk ? NOC::NOC_1 : NOC::NOC_0,
        .noc_mode = NOC_MODE::DM_DEDICATED_NOC};
    ComputeConfigDescriptor compute_config;
    compute_config.math_fidelity = MathFidelity::HiFi4;
    compute_config.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
    if (source.dtype_c == DataType::BFLOAT16) {
        for (const uint32_t index : {0U, 1U, 3U, 4U, 5U, 6U}) {
            compute_config.unpack_to_dest_mode[index] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute.kernel_source = "research/gemm_prefill/kernel/device/silu_mul_compute.cpp";
    compute.core_ranges = cores;
    compute.compile_time_args = {1};
    compute.defines = {{"BRIDGE_FPU", source.dtype_c == DataType::BFLOAT8_B ? "1" : "0"}};
    compute.config = compute_config;
    if (single_chunk) {
        const uint32_t row_blocks = tt::div_up(target.matrix_m, target.block_m);
        for (uint32_t y = 0; y < schedule.grid_height; ++y) {
            const auto [row_start, row_count] = partition_blocks(row_blocks, schedule.grid_height, y);
            for (uint32_t x = 0; x < schedule.grid_width; ++x) {
                const CoreCoord core(x, y);
                reader.emplace_runtime_args(core, {tensors.gate.buffer(), tensors.up.buffer(), row_start, row_count});
                writer.emplace_runtime_args(core, {output.buffer()});
                const uint32_t owned_kblocks = kblocks / schedule.grid_width + (x < kblocks % schedule.grid_width);
                compute.emplace_runtime_args(core, {target.row_slots * owned_kblocks * schedule.a_read_chunks * slot_tiles});
            }
        }
    } else {
        const uint32_t tasks = schedule.dram_banks * target.row_slots * kblocks * schedule.a_read_slots_per_bank;
        const uint32_t workers = schedule.grid_width * schedule.grid_height;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const CoreCoord core(worker % schedule.grid_width, worker / schedule.grid_width);
            const uint32_t count = tasks / workers + (worker < tasks % workers);
            reader.emplace_runtime_args(core, {tensors.gate.buffer(), tensors.up.buffer(), worker, count});
            writer.emplace_runtime_args(core, {output.buffer(), worker, count});
            compute.emplace_runtime_args(core, {count * slot_tiles});
        }
    }
    ProgramDescriptor descriptor;
    uint32_t cb_bytes = 0;
    for (const uint32_t index : {0U, 1U, 2U, 3U}) {
        cb_bytes += append_cb(
            descriptor, cores, static_cast<tt::CBIndex>(index), format, tile_bytes, index < 3 ? 2 * batch_tiles : 1);
    }
    if (!single_chunk) {
        cb_bytes += append_cb(descriptor, cores, tt::CBIndex::c_4, format, tile_bytes, 1);
    }
    validate_cb_capacity(device, cb_bytes);
    descriptor.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    return descriptor;
}

}  // namespace ttnn::experimental::prim
