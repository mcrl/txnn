#include "research/gemm_prefill/kernel/optimized_gemm.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <variant>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/math.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "research/gemm_prefill/kernel/optimized_gemm_device_operation.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/storage.hpp"
#include <tt-metalium/experimental/tensor/tensor_apis.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include "ttnn/types.hpp"

namespace ttnn::experimental {

namespace {

// Validates execution controls shared by packed-DRAM and resident-L1 GEMM.
void validate_execution(
    const detail::OptimizedGemmConfig& config,
    const std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const uint32_t input_cb_blocks,
    const bool enable_input_read_lookahead,
    const bool resident_l1 = false) {
    TT_FATAL(math_fidelity != tt::tt_metal::MathFidelity::Invalid, "optimized_gemm requires a valid math fidelity");
    TT_FATAL(input_cb_blocks >= 2 && input_cb_blocks <= 4, "optimized_gemm input_cb_blocks must be 2..4");
    const bool all_bf16 = config.dtype_a == DataType::BFLOAT16 && config.dtype_b == DataType::BFLOAT16 &&
        config.dtype_c == DataType::BFLOAT16;
    if (enable_input_read_lookahead) {
        const auto& schedule = detail::get_optimized_gemm_schedule(config.schedule_id);
        const bool all_bfp8 = config.dtype_a == DataType::BFLOAT8_B && config.dtype_b == DataType::BFLOAT8_B &&
            config.dtype_c == DataType::BFLOAT8_B;
        const bool bfp8_resident = resident_l1 && schedule.arch == tt::ARCH::WORMHOLE_B0 &&
            schedule.grid_width == 12 && schedule.grid_height == 1 && !schedule.worker_cores.empty() &&
            all_bfp8;
        TT_FATAL(
            (all_bf16 || bfp8_resident) && !config.fp32_dest_acc_en,
            "optimized_gemm explicit prefetch requires BF16 A/B/C or resident-L1 BFP8 A/B/C on Wormhole "
            "12 distributed workers, and fp32_dest_acc_en=False");
    }
}

// Validates whole-tile resident shards with a common L1 base and exact width coverage.
void validate_l1_shards(
    const tt::tt_metal::MemoryConfig& memory, const uint32_t width, const tt::tt_metal::CoreCoord grid) {
    TT_FATAL(
        memory.buffer_type() == BufferType::L1 && memory.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
            memory.shard_spec().has_value(),
        "optimized_gemm resident A/C require L1 WIDTH_SHARDED memory");
    TT_FATAL(
        !tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(memory),
        "optimized_gemm resident A/C require common-base L1 allocation");
    const auto& shard = memory.shard_spec().value();
    TT_FATAL(
        shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR && shard.shape[0] == 32 &&
            shard.shape[1] > 0 && shard.shape[1] % 32 == 0 &&
            uint64_t(shard.grid.num_cores()) * shard.shape[1] == width,
        "optimized_gemm resident A/C require row-major 32-row whole-tile shards covering the exact width");
    const auto bounds = shard.grid.bounding_box();
    TT_FATAL(
        bounds.end_coord.x < grid.x && bounds.end_coord.y < grid.y,
        "optimized_gemm resident shard cores exceed the worker grid");
}

void validate_matrix_shape(const tt::tt_metal::Shape& shape) {
    TT_FATAL(shape.rank() >= 2 && shape.rank() <= 4, "optimized_gemm matrix shapes require rank 2..4");
    for (size_t dim = 0; dim + 2 < shape.rank(); ++dim) {
        TT_FATAL(shape[dim] == 1, "optimized_gemm leading dimensions must be singleton; batching is unsupported");
    }
    TT_FATAL(shape[-2] > 0 && shape[-1] > 0, "optimized_gemm matrix dimensions must be positive");
}

// Resident L1 activations may have logical M below 32. Packed DRAM inputs require whole tiles.
void validate_matrix(const tt::tt_metal::Shape& shape, DataType dtype) {
    validate_matrix_shape(shape);
    TT_FATAL(shape[-2] % 32 == 0 && shape[-1] % 32 == 0, "optimized_gemm matrix dimensions must be tile-aligned");
    TT_FATAL(dtype == DataType::BFLOAT16 || dtype == DataType::BFLOAT8_B || dtype == DataType::BFLOAT4_B,
             "optimized_gemm supports BFLOAT16/BFLOAT8_B/BFLOAT4_B operands");
}

// Validates the standard tensor contract shared by initial packing and cached-weight packing.
void validate_input(const Tensor& input) {
    TT_FATAL(is_device_tensor(input), "optimized_gemm inputs must be device tensors");
    TT_FATAL(input.is_allocated(), "optimized_gemm inputs must be allocated");
    TT_FATAL(input.layout() == Layout::TILE, "optimized_gemm inputs must use TILE layout");
    const auto& tile = input.tensor_spec().page_config().get_tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH,
        "optimized_gemm inputs must use 32x32 tiles");
    TT_FATAL(
        !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "optimized_gemm inputs must not use transposed tiles");
    TT_FATAL(
        input.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            input.memory_config().buffer_type() == BufferType::DRAM,
        "optimized_gemm inputs must use interleaved DRAM");
    const auto& shape = input.logical_shape();
    validate_matrix(shape, input.dtype());
    TT_FATAL(input.padded_shape() == shape, "optimized_gemm inputs must not have extra tensor padding");
}

// Validate both logical matrices before selecting a schedule on the weight's device.
void validate_preparation(
    const tt::tt_metal::Shape& shape_a,
    const DataType dtype_a,
    const tt::tt_metal::Shape& shape_b,
    const Tensor& weight,
    const DataType output_dtype) {
    validate_matrix(shape_a, dtype_a);
    validate_matrix(shape_b, weight.dtype());
    TT_FATAL(
        output_dtype == DataType::BFLOAT16 || output_dtype == DataType::BFLOAT8_B || output_dtype == DataType::BFLOAT4_B,
        "optimized_gemm supports independent BFLOAT16/BFLOAT8_B/BFLOAT4_B dtypes");
    TT_FATAL(
        shape_a[-1] == shape_b[-2],
        "optimized_gemm inner dimensions must match, got {} and {}",
        shape_a[-1],
        shape_b[-2]);
    auto* device = weight.device();
    const auto physical_devices = device->get_devices();
    TT_FATAL(
        !physical_devices.empty() && physical_devices.size() == device->num_devices(),
        "optimized_gemm requires a fully local MeshDevice; got {} mesh devices and {} "
        "local physical devices",
        device->num_devices(),
        physical_devices.size());
    const auto context_id = tt::tt_metal::extract_context_id(device);
    const auto& cluster = tt::tt_metal::MetalContext::instance(context_id).get_cluster();
    const tt::ARCH arch = cluster.arch();
    const auto available_grid = physical_devices.front()->compute_with_storage_grid_size();
    const tt::tt_metal::CoreCoord blackhole_grid{12, 10};
    if (arch == tt::ARCH::BLACKHOLE) {
        TT_FATAL(
            available_grid.x >= blackhole_grid.x && available_grid.y >= blackhole_grid.y,
            "optimized_gemm Blackhole schedule requires a 12x10 worker grid within the available {}x{} grid",
            available_grid.x,
            available_grid.y);
    }
}

// Use uniform workers for Wormhole M32 and TTNN's 2D block selection for other shapes.
ttnn::operations::matmul::MatmulProgramConfig select_auto_config(
    const Tensor& input_tensor_a, const Tensor& input_tensor_b,
    const DataType output_dtype, const bool fp32_dest_acc_en) {
    const auto& cluster = tt::tt_metal::MetalContext::instance(
        tt::tt_metal::extract_context_id(input_tensor_b.device())).get_cluster();
    if (cluster.arch() == tt::ARCH::WORMHOLE_B0 && input_tensor_a.logical_shape()[-2] == 32) {
        const uint32_t k_tiles = input_tensor_a.logical_shape()[-1] / 32;
        return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig{
            .compute_with_storage_grid_size = {12, 1},
            .in0_block_w = k_tiles % 2 == 0 ? 2U : 1U,
            .out_subblock_h = 1,
            .out_subblock_w = 1,
            .out_block_h = 1,
            .out_block_w = 1,
            .per_core_M = 1,
            .per_core_N = tt::div_up(input_tensor_b.logical_shape()[-1] / 32, 12U),
            .transpose_mcast = false,
            .fuse_batch = false,
            .allowed_worker_cores = detail::optimized_gemm_worker_cores(
                detail::wormhole_b0_12x1_distributed_uniform_workers),
        };
    }
    const ttnn::DeviceComputeKernelConfig compute_config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = true,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .packer_l1_acc = true,
        .dst_full_sync_en = false,
    };
    auto matmul_attributes = ttnn::prim::create_matmul_attributes(
        input_tensor_a,
        input_tensor_b,
        ttnn::prim::MatmulParams{.output_dtype = output_dtype, .compute_kernel_config = compute_config},
        {std::nullopt});
    TT_FATAL(
        cluster.arch() == tt::ARCH::WORMHOLE_B0 || cluster.arch() == tt::ARCH::BLACKHOLE,
        "optimized_gemm automatic configuration requires Wormhole B0 or Blackhole");
    const tt::tt_metal::CoreCoord grid = cluster.arch() == tt::ARCH::BLACKHOLE
                                           ? tt::tt_metal::CoreCoord{12, 10}
                                           : tt::tt_metal::CoreCoord{8, 8};
    return ttnn::operations::matmul::create_simple_matmul_program_config(
        input_tensor_a, input_tensor_b, false, false, 0,
        matmul_attributes.compute_kernel_config, grid,
        matmul_attributes.output_mem_config, output_dtype, /*force_2d_variant=*/true);
}

// Resolves validated metadata and a selected program configuration into the packed schedule layout.
detail::OptimizedGemmConfig resolve_layout(
    const tt::tt_metal::Shape& shape_a,
    const DataType dtype_a,
    const tt::tt_metal::Shape& shape_b,
    const Tensor& input_tensor_b,
    const DataType output_dtype,
    ttnn::operations::matmul::MatmulProgramConfig program_config,
    const bool fp32_dest_acc_en,
    const bool is_explicit) {
    const auto dtype_b = input_tensor_b.dtype();
    auto* device = input_tensor_b.device();
    const auto physical_devices = device->get_devices();
    const auto& cluster = tt::tt_metal::MetalContext::instance(tt::tt_metal::extract_context_id(device)).get_cluster();
    const auto arch = cluster.arch();
    const auto available_grid = physical_devices.front()->compute_with_storage_grid_size();
    const uint32_t matrix_m = shape_a[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t matrix_k = shape_a[-1] / tt::constants::TILE_WIDTH;
    const uint32_t matrix_n = shape_b[-1] / tt::constants::TILE_WIDTH;
    const auto* block =
        std::get_if<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>(&program_config);
    TT_FATAL(block != nullptr, "optimized_gemm requires TTNN's 2D multicast matmul program config");
    TT_FATAL(
        !block->transpose_mcast && !block->fuse_batch && !block->fused_activation.has_value(),
        "optimized_gemm requires a non-transposed, non-batched 2D multicast config without fused activation");
    const auto active_grid = block->compute_with_storage_grid_size;
    TT_FATAL(active_grid.x > 0 && active_grid.y > 0, "optimized_gemm work grid must be nonempty");
    TT_FATAL(
        active_grid.y != 1 || (matrix_m == 1 && (is_explicit || arch == tt::ARCH::WORMHOLE_B0)),
        "optimized_gemm one-row schedules require M=32 and an explicit config on Blackhole");
    for (const auto value : {block->in0_block_w,
                             block->out_block_h,
                             block->out_block_w,
                             block->out_subblock_h,
                             block->out_subblock_w,
                             block->per_core_M,
                             block->per_core_N}) {
        TT_FATAL(
            value > 0 && value <= std::numeric_limits<uint32_t>::max(),
            "optimized_gemm block dimensions must be positive uint32 values");
    }
    const uint32_t dst_tiles = fp32_dest_acc_en ? 4 : 8;
    TT_FATAL(
        block->out_subblock_h <= dst_tiles && block->out_subblock_w <= dst_tiles / block->out_subblock_h,
        "optimized_gemm subblocks must fit {} destination tiles",
        dst_tiles);
    ttnn::operations::matmul::normalize_program_config(program_config, available_grid);
    if (arch == tt::ARCH::WORMHOLE_B0 && matrix_m == 1) {
        TT_FATAL(
            active_grid == tt::tt_metal::CoreCoord(12, 1),
            "optimized_gemm Wormhole M32 requires the registered 12-core uniform placement");
    }
    const auto worker_bounds = block->allowed_worker_cores.value().bounding_box();
    TT_FATAL(
        worker_bounds.end_coord.x < available_grid.x && worker_bounds.end_coord.y < available_grid.y,
        "optimized_gemm registered worker bounds ({}, {}) exceed the available {}x{} worker grid",
        worker_bounds.end_coord.x, worker_bounds.end_coord.y, available_grid.x, available_grid.y);
    const detail::OptimizedGemmSchedule* schedule = nullptr;
    for (const auto* physical_device : physical_devices) {
        TT_FATAL(
            physical_device->arch() == arch && physical_device->compute_with_storage_grid_size() == available_grid,
            "optimized_gemm requires homogeneous physical device architecture and worker grids");
        const auto harvest_mask = cluster.get_harvesting_mask(physical_device->id());
        const auto* candidate = detail::find_optimized_gemm_schedule(
            arch, active_grid.x, active_grid.y, harvest_mask, block->allowed_worker_cores.value());
        TT_FATAL(
            candidate != nullptr,
            "optimized_gemm has no imported schedule for arch {}, active grid {}x{}, raw Tensix harvest mask 0x{:x} on "
            "physical device {}",
            arch,
            active_grid.x,
            active_grid.y,
            harvest_mask,
            physical_device->id());
        TT_FATAL(
            schedule == nullptr ||
                (schedule->dram_banks == candidate->dram_banks &&
                 schedule->a_read_chunks == candidate->a_read_chunks &&
                 schedule->a_read_slots_per_bank == candidate->a_read_slots_per_bank &&
                 schedule->b_read_chunks == candidate->b_read_chunks &&
                 schedule->b_read_slots_per_bank == candidate->b_read_slots_per_bank &&
                 schedule->c_write_chunks == candidate->c_write_chunks &&
                 schedule->c_write_slots_per_bank == candidate->c_write_slots_per_bank),
            "optimized_gemm requires matching packed schedule geometry on every physical device");
        TT_FATAL(
            physical_device->num_dram_channels() == candidate->dram_banks,
            "optimized_gemm schedule requires {} DRAM banks but physical device {} exposes {}",
            candidate->dram_banks,
            physical_device->id(),
            physical_device->num_dram_channels());
        schedule = candidate;
    }
    const uint32_t row_slots = tt::div_up(tt::div_up(matrix_m, block->out_block_h), schedule->grid_height);
    const uint32_t column_slots = tt::div_up(tt::div_up(matrix_n, block->out_block_w), schedule->grid_width);
    TT_FATAL(
        matrix_k % block->in0_block_w == 0 && block->out_block_h % block->out_subblock_h == 0 &&
            block->out_block_w % block->out_subblock_w == 0 && block->per_core_M % block->out_block_h == 0 &&
            block->per_core_N % block->out_block_w == 0 && row_slots == block->per_core_M / block->out_block_h &&
            column_slots == block->per_core_N / block->out_block_w,
        "optimized_gemm requires TTNN's block config to match the selected schedule geometry");
    const uint64_t cb_limit = std::numeric_limits<uint32_t>::max();
    const uint64_t a_cb_factor = 2 * tt::tile_size(datatype_to_dataformat_converter(dtype_a));
    const uint64_t b_cb_factor = 2 * tt::tile_size(datatype_to_dataformat_converter(dtype_b));
    const auto partial_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint64_t output_cb_factor =
        tt::tile_size(datatype_to_dataformat_converter(output_dtype)) + tt::tile_size(partial_format);
    TT_FATAL(
        block->out_block_h <= cb_limit / block->in0_block_w / a_cb_factor &&
            block->out_block_w <= cb_limit / block->in0_block_w / b_cb_factor &&
            block->out_block_h <= cb_limit / block->out_block_w / output_cb_factor,
        "optimized_gemm block products exceed the circular-buffer byte ABI");
    const uint64_t cb_bytes = block->out_block_h * block->in0_block_w * a_cb_factor +
                             block->in0_block_w * block->out_block_w * b_cb_factor +
                             block->out_block_h * block->out_block_w * output_cb_factor + 8;
    TT_FATAL(cb_bytes <= cb_limit, "optimized_gemm circular-buffer total exceeds the byte ABI");
    return detail::OptimizedGemmConfig{
        .matrix_m = matrix_m,
        .matrix_k = matrix_k,
        .matrix_n = matrix_n,
        .input_rank_a = static_cast<uint32_t>(shape_a.rank()),
        .output_rank = static_cast<uint32_t>(std::max(shape_a.rank(), shape_b.rank())),
        .block_m = static_cast<uint32_t>(block->out_block_h),
        .block_n = static_cast<uint32_t>(block->out_block_w),
        .block_k = static_cast<uint32_t>(block->in0_block_w),
        .subblock_m = static_cast<uint32_t>(block->out_subblock_h),
        .subblock_n = static_cast<uint32_t>(block->out_subblock_w),
        .row_slots = row_slots,
        .column_slots = column_slots,
        .schedule_id = schedule->id,
        .dtype_a = dtype_a,
        .dtype_b = dtype_b,
        .dtype_c = output_dtype,
        .fp32_dest_acc_en = fp32_dest_acc_en,
    };
}

// Validates ordinary inputs and selects explicit or automatic blocks before resolving their layout.
detail::OptimizedGemmConfig resolve_config(
    const Tensor& a, const Tensor& b, DataType output_dtype,
    const std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>& program_config,
    bool fp32_dest_acc_en) {
    validate_input(a);
    validate_input(b);
    TT_FATAL(a.device() == b.device(), "optimized_gemm inputs must be on the same device");
    validate_preparation(a.logical_shape(), a.dtype(), b.logical_shape(), b, output_dtype);
    ttnn::operations::matmul::MatmulProgramConfig selected_config =
        program_config.has_value() ? *program_config : select_auto_config(a, b, output_dtype, fp32_dest_acc_en);
    return resolve_layout(
        a.logical_shape(), a.dtype(), b.logical_shape(), b, output_dtype, std::move(selected_config),
        fp32_dest_acc_en, program_config.has_value());
}

}  // namespace

// Resolves the registered schedule for the actual physical rank.
const detail::OptimizedGemmSchedule& detail::optimized_gemm_schedule_for_device(
    const OptimizedGemmConfig& config, const tt::tt_metal::IDevice* device) {
    const auto& geometry = get_optimized_gemm_schedule(config.schedule_id);
    const auto& cluster = tt::tt_metal::MetalContext::instance(tt::tt_metal::extract_context_id(device)).get_cluster();
    const auto* schedule = find_optimized_gemm_schedule(
        device->arch(), geometry.grid_width, geometry.grid_height, cluster.get_harvesting_mask(device->id()),
        optimized_gemm_worker_cores(geometry));
    TT_FATAL(schedule != nullptr, "optimized_gemm has no registered schedule for physical device {}", device->id());
    TT_FATAL(
        config.predefined || schedule->has_generated_c_write,
        "optimized_gemm has no generated C-write mapping for physical device {}", device->id());
    return *schedule;
}

// Creates an opaque packed value for the optimized GEMM API.
OptimizedGemmPackedTensor::OptimizedGemmPackedTensor(
    ttnn::Tensor tensor, detail::OptimizedGemmConfig config, const detail::OptimizedGemmPackedRole role) :
    tensor_(std::move(tensor)), config_(config), role_(role) {}

// Returns the private backing tensor to the operation implementation.
const ttnn::Tensor& OptimizedGemmPackedTensor::tensor() const { return tensor_; }

// Returns the immutable layout descriptor shared by pack, GEMM, and unpack.
const detail::OptimizedGemmConfig& OptimizedGemmPackedTensor::config() const { return config_; }

// Returns whether this packed value contains A, B, or C data.
detail::OptimizedGemmPackedRole OptimizedGemmPackedTensor::role() const { return role_; }

// Packs two standard TILE tensors into the selected topology-specific schedule layout.
std::tuple<OptimizedGemmPackedTensor, OptimizedGemmPackedTensor> optimized_gemm_pack_input(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    const std::optional<tt::tt_metal::DataType> output_dtype,
    const std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>& program_config,
    const bool fp32_dest_acc_en) {
    const auto config = resolve_config(
        input_tensor_a, input_tensor_b, output_dtype.value_or(input_tensor_a.dtype()), program_config, fp32_dest_acc_en);
    return {
        OptimizedGemmPackedTensor(
            device_operation::launch<prim::OptimizedGemmPackDeviceOperation>({config, true}, {input_tensor_a}),
            config,
            detail::OptimizedGemmPackedRole::A),
        OptimizedGemmPackedTensor(
            device_operation::launch<prim::OptimizedGemmPackDeviceOperation>({config, false}, {input_tensor_b}),
            config,
            detail::OptimizedGemmPackedRole::B),
    };
}

// Packs B without allocating an activation copy.
OptimizedGemmPackedTensor optimized_gemm_pack_b(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    const std::optional<tt::tt_metal::DataType> output_dtype,
    const std::optional<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>& program_config,
    const bool fp32_dest_acc_en) {
    const auto config = resolve_config(
        input_tensor_a, input_tensor_b, output_dtype.value_or(input_tensor_a.dtype()), program_config, fp32_dest_acc_en);
    return OptimizedGemmPackedTensor(
        device_operation::launch<prim::OptimizedGemmPackDeviceOperation>({config, false}, {input_tensor_b}),
        config,
        detail::OptimizedGemmPackedRole::B);
}

// Packs a new A tensor using the immutable layout of an already packed B tensor.
OptimizedGemmPackedTensor optimized_gemm_pack_a(
    const ttnn::Tensor& input_tensor_a, const OptimizedGemmPackedTensor& packed_b) {
    TT_FATAL(packed_b.role() == detail::OptimizedGemmPackedRole::B, "optimized_gemm_pack_a expects a packed B operand");
    validate_input(input_tensor_a);
    TT_FATAL(
        input_tensor_a.device() == packed_b.tensor().device(),
        "optimized_gemm_pack_a input and packed B must be on the same device");
    const auto& config = packed_b.config();
    const auto& shape = input_tensor_a.logical_shape();
    TT_FATAL(
        shape.rank() == config.input_rank_a && shape[-2] / tt::constants::TILE_HEIGHT == config.matrix_m &&
            shape[-1] / tt::constants::TILE_WIDTH == config.matrix_k && input_tensor_a.dtype() == config.dtype_a,
        "optimized_gemm_pack_a requires the original A shape, rank, and dtype");
    return OptimizedGemmPackedTensor(
        device_operation::launch<prim::OptimizedGemmPackDeviceOperation>({config, true}, {input_tensor_a}),
        config,
        detail::OptimizedGemmPackedRole::A);
}

// Multiplies two tensors already packed for one selected topology-specific schedule.
OptimizedGemmPackedTensor optimized_gemm(
    const OptimizedGemmPackedTensor& input_tensor_a,
    const OptimizedGemmPackedTensor& input_tensor_b,
    const std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const uint32_t input_cb_blocks,
    const bool enable_input_read_lookahead,
    const bool predefined) {
    TT_FATAL(
        input_tensor_a.role() == detail::OptimizedGemmPackedRole::A &&
            input_tensor_b.role() == detail::OptimizedGemmPackedRole::B,
        "optimized_gemm expects packed A and B operands");
    TT_FATAL(input_tensor_a.config() == input_tensor_b.config(), "optimized_gemm packed layouts must match");
    TT_FATAL(
        input_tensor_a.tensor().device() == input_tensor_b.tensor().device(),
        "optimized_gemm packed inputs must be on the same device");
    auto config = input_tensor_a.config();
    config.predefined = predefined;
    TT_FATAL(
        predefined || detail::get_optimized_gemm_schedule(config.schedule_id).has_generated_c_write,
        "optimized_gemm generated C writes require a registered full-grid schedule");
    validate_execution(config, math_fidelity, input_cb_blocks, enable_input_read_lookahead);
    return OptimizedGemmPackedTensor(
        device_operation::launch<prim::OptimizedGemmDeviceOperation>(
            {config, math_fidelity.value_or(tt::tt_metal::MathFidelity::HiFi4), input_cb_blocks,
             enable_input_read_lookahead},
            {input_tensor_a.tensor(), input_tensor_b.tensor()}),
        config,
        detail::OptimizedGemmPackedRole::C);
}

// Multiplies producer-owned L1 activation shards directly into ordinary L1 output shards.
Tensor optimized_gemm(
    const Tensor& input_tensor_a,
    const OptimizedGemmPackedTensor& input_tensor_b,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const uint32_t input_cb_blocks,
    const bool enable_input_read_lookahead) {
    TT_FATAL(
        is_device_tensor(input_tensor_a) && input_tensor_a.is_allocated() &&
            input_tensor_b.role() == detail::OptimizedGemmPackedRole::B && input_tensor_b.tensor().is_allocated(),
        "optimized_gemm resident path requires allocated device A and packed B");
    TT_FATAL(input_tensor_a.device() == input_tensor_b.tensor().device(), "optimized_gemm A/B devices must match");
    const auto& config = input_tensor_b.config();
    const auto& schedule = detail::get_optimized_gemm_schedule(config.schedule_id);
    TT_FATAL(
        config.matrix_m == 1 && config.block_m == 1 && config.row_slots == 1 && schedule.grid_height == 1,
        "optimized_gemm resident A/C require a one-row M32 packed-B schedule with block_m=1");
    const auto& shape = input_tensor_a.logical_shape();
    validate_matrix_shape(shape);
    TT_FATAL(
        shape[-2] <= 32 && shape[-1] == config.matrix_k * 32 &&
            input_tensor_a.dtype() == config.dtype_a && input_tensor_a.layout() == Layout::TILE,
        "optimized_gemm resident A requires M=1..32, matching K/dtype, and TILE layout");
    const auto& tile = input_tensor_a.tensor_spec().page_config().get_tile();
    TT_FATAL(
        tile.get_height() == 32 && tile.get_width() == 32 &&
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "optimized_gemm resident A requires ordinary 32x32 tiles");
    const auto& padded = input_tensor_a.padded_shape();
    TT_FATAL(
        padded[-2] == 32 && padded[-1] == shape[-1] && padded.volume() == uint64_t(32) * shape[-1],
        "optimized_gemm resident A padding must contain exactly one 32-row tile");
    for (const auto* device : input_tensor_a.device()->get_devices()) {
        detail::optimized_gemm_schedule_for_device(config, device);
        const auto grid = device->compute_with_storage_grid_size();
        validate_l1_shards(input_tensor_a.memory_config(), shape[-1], grid);
        validate_l1_shards(output_memory_config, config.matrix_n * 32, grid);
    }
    validate_execution(config, math_fidelity, input_cb_blocks, enable_input_read_lookahead, true);
    return device_operation::launch<prim::OptimizedGemmDeviceOperation>(
        {config, math_fidelity.value_or(tt::tt_metal::MathFidelity::HiFi4), input_cb_blocks,
         enable_input_read_lookahead, output_memory_config},
        {input_tensor_a, input_tensor_b.tensor()});
}

// Packs B from activation metadata without allocating an ordinary A tensor.
OptimizedGemmPackedTensor optimized_gemm_prepare_b(
    const std::vector<uint32_t>& input_shape, DataType input_dtype, const Tensor& input_tensor_b,
    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig& program_config,
    std::optional<DataType> output_dtype, bool fp32_dest_acc_en) {
    const tt::tt_metal::Shape shape_a(input_shape);
    const auto dtype_c = output_dtype.value_or(input_dtype);
    validate_input(input_tensor_b);
    validate_preparation(shape_a, input_dtype, input_tensor_b.logical_shape(), input_tensor_b, dtype_c);
    const auto config = resolve_layout(
        shape_a, input_dtype, input_tensor_b.logical_shape(), input_tensor_b, dtype_c,
        program_config, fp32_dest_acc_en, true);
    return OptimizedGemmPackedTensor(
        device_operation::launch<prim::OptimizedGemmPackDeviceOperation>({config, false}, {input_tensor_b}),
        config, detail::OptimizedGemmPackedRole::B);
}

// Allocate B for a packed producer using the same layout resolution as ordinary weight preparation.
OptimizedGemmPackedTensor optimized_gemm_allocate_b(
    const std::vector<uint32_t>& input_shape, DataType input_dtype, const std::vector<uint32_t>& weight_shape,
    const Tensor& device_weight, const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig& program_config,
    std::optional<DataType> output_dtype, bool fp32_dest_acc_en) {
    TT_FATAL(is_device_tensor(device_weight) && device_weight.is_allocated(), "Expected an allocated device weight");
    const tt::tt_metal::Shape shape_a(input_shape), shape_b(weight_shape);
    const auto dtype_c = output_dtype.value_or(input_dtype);
    validate_preparation(shape_a, input_dtype, shape_b, device_weight, dtype_c);
    const auto config = resolve_layout(shape_a, input_dtype, shape_b, device_weight, dtype_c, program_config,
                                       fp32_dest_acc_en, true);
    constexpr auto role = detail::OptimizedGemmPackedRole::B;
    return {create_device_tensor(detail::optimized_gemm_packed_spec(config, role), device_weight.device()), config, role};
}

// Allocates the packed-A destination for a neighboring producer.
OptimizedGemmPackedTensor optimized_gemm_allocate_a(const OptimizedGemmPackedTensor& packed_b) {
    TT_FATAL(packed_b.role() == detail::OptimizedGemmPackedRole::B && packed_b.tensor().is_allocated(),
             "Expected allocated packed B");
    return OptimizedGemmPackedTensor(
        create_device_tensor(detail::optimized_gemm_packed_spec(packed_b.config(), detail::OptimizedGemmPackedRole::A),
                             packed_b.tensor().device()),
        packed_b.config(), detail::OptimizedGemmPackedRole::A);
}

// Creates a logical TILE alias for operations that explicitly remap packed tile addresses.
Tensor optimized_gemm_logical_view(const OptimizedGemmPackedTensor& packed) {
    using Role = detail::OptimizedGemmPackedRole;
    TT_FATAL(packed.role() == Role::A || packed.role() == Role::C, "Logical packed view requires A or C");
    TT_FATAL(packed.tensor().is_allocated(), "Logical packed view requires allocated storage");
    const auto& config = packed.config();
    const bool is_a = packed.role() == Role::A;
    const tt::tt_metal::TensorSpec spec(
        tt::tt_metal::Shape({config.matrix_m * 32, (is_a ? config.matrix_k : config.matrix_n) * 32})
            .to_rank(is_a ? config.input_rank_a : config.output_rank),
        tt::tt_metal::TensorLayout(is_a ? config.dtype_a : config.dtype_c, tt::tt_metal::PageConfig(Layout::TILE),
                                  MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    const auto& raw = packed.tensor();
    const auto& buffer = raw.device_storage().get_mesh_buffer();
    auto alias_buffer = tt::tt_metal::distributed::MeshBuffer::create(
        buffer.global_config(), buffer.device_local_config(), buffer.device(), buffer.address());
    auto alias_tensor = tt::tt_metal::mesh_tensor_from_buffer_with_topology(
        std::move(*alias_buffer), spec, raw.tensor_topology());
    return Tensor(ttnn::DeviceStorage(raw.device_storage(), std::move(alias_tensor)));
}

// Applies SiLU and multiplication while routing packed C directly into a consumer's packed A.
OptimizedGemmPackedTensor optimized_gemm_silu_mul_pack_a(
    const OptimizedGemmPackedTensor& gate_c, const OptimizedGemmPackedTensor& up_c,
    const OptimizedGemmPackedTensor& target_b) {
    using Role = detail::OptimizedGemmPackedRole;
    TT_FATAL(gate_c.role() == Role::C && up_c.role() == Role::C && target_b.role() == Role::B,
             "SiLU packed bridge expects C, C, B operands");
    const auto& source = gate_c.config();
    const auto& target = target_b.config();
    TT_FATAL(source == up_c.config(), "Gate and up packed C must have identical descriptors");
    TT_FATAL(gate_c.tensor().is_allocated() && up_c.tensor().is_allocated() && target_b.tensor().is_allocated(),
             "Packed SiLU bridge operands must remain allocated");
    TT_FATAL(gate_c.tensor().device() == up_c.tensor().device() && gate_c.tensor().device() == target_b.tensor().device(),
             "Packed SiLU bridge operands must share a mesh device");
    TT_FATAL(source.matrix_m == target.matrix_m && source.matrix_n == target.matrix_k && source.dtype_c == target.dtype_a,
             "Packed SiLU bridge output must match the target A shape and dtype");
    TT_FATAL(source.dtype_c == DataType::BFLOAT16 || source.dtype_c == DataType::BFLOAT8_B,
             "Packed SiLU bridge supports BF16 and BFP8");
    const auto& source_schedule = detail::get_optimized_gemm_schedule(source.schedule_id);
    const auto& target_schedule = detail::get_optimized_gemm_schedule(target.schedule_id);
    TT_FATAL(source_schedule.arch == target_schedule.arch &&
             source_schedule.grid_height > 1 && target_schedule.grid_height > 1 &&
             (source_schedule.arch == tt::ARCH::WORMHOLE_B0 ||
              source.schedule_id == detail::OptimizedGemmScheduleId::Blackhole_12x10_0x0),
             "Packed SiLU bridge requires matching registered Wormhole 8x8 or Blackhole 12x10 schedules");
    return OptimizedGemmPackedTensor(
        device_operation::launch<prim::OptimizedGemmSiluMulPackDeviceOperation>(
            {source, target}, {gate_c.tensor(), up_c.tensor()}), target, Role::A);
}

// Restores a packed optimized GEMM output to a standard TILE tensor.
ttnn::Tensor optimized_gemm_unpack_output(const OptimizedGemmPackedTensor& output_tensor) {
    TT_FATAL(
        output_tensor.role() == detail::OptimizedGemmPackedRole::C,
        "optimized_gemm_unpack_output expects a packed C operand");
    return device_operation::launch<prim::OptimizedGemmUnpackDeviceOperation>(
        {output_tensor.config()}, {output_tensor.tensor()});
}

}  // namespace ttnn::experimental
