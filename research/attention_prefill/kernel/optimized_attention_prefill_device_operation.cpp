#include "research/attention_prefill/kernel/optimized_attention_prefill_device_operation.hpp"

#include "research/attention_prefill/kernel/optimized_attention_prefill_placement.hpp"

#include <limits>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim {

// Reinterpret packed KV storage for upstream shape inference without moving any data.
ttnn::prim::SDPAInputs OptimizedAttentionPrefillDeviceOperation::tensor_args_t::sdpa_inputs(
    const operation_attributes_t& attributes) const {
    const auto plan = prefill_placement::read_header(attributes.placement_plan);
    const auto& qs = q.logical_shape();
    const auto& config = attributes.sdpa.program_config.value();
    TT_FATAL(plan.batch == qs[0] && plan.query_heads == qs[1] &&
             plan.sequence == qs[2] && plan.head_dim == qs[3] && plan.q_chunk == config.q_chunk_size &&
             plan.k_chunk == config.k_chunk_size, "prefill plan shape or chunks differ from the invocation");
    const ttnn::Shape logical({qs[0], plan.kv_heads, qs[2], qs[3]});
    const ttnn::Shape padded({qs[0], plan.kv_heads, q.padded_shape()[2], qs[3]});
    for (const auto* packed : {&k, &v}) {
        const auto& shape = packed->logical_shape();
        TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] % 32 == 0 && shape[3] == 32 &&
                 packed->layout() == Layout::TILE && !packed->is_sharded() &&
                 packed->device() == q.device() && packed->logical_volume() >= padded.volume(),
                 "planned K/V must contain interleaved packed pages on Q's device");
    }
    if (attributes.head_record) {
        const uint32_t sequence_tiles = q.padded_shape()[2] / tt::constants::TILE_HEIGHT;
        const uint32_t head_cols = qs[3] / tt::constants::TILE_WIDTH;
        TT_FATAL(q.device()->arch() == tt::ARCH::BLACKHOLE && plan.query_heads == plan.kv_heads &&
                 plan.banks != 0 && plan.q_chunk == q.padded_shape()[2] &&
                 plan.k_chunk == plan.q_chunk && qs[3] == q.padded_shape()[3] &&
                 head_cols * tt::constants::TILE_WIDTH == qs[3] && head_cols != 0 &&
                 k.dtype() == q.dtype(),
                 "head records require same-dtype tiled Blackhole MHA with a single whole-head Q/K block");
        const uint64_t heads = uint64_t(qs[0]) * qs[1];
        const uint64_t pages = ((heads + plan.banks - 1) / plan.banks) * plan.banks * 3 * sequence_tiles * head_cols;
        const auto& record_shape = k.logical_shape();
        TT_FATAL(record_shape[2] == pages * tt::constants::TILE_HEIGHT && k.padded_shape() == record_shape &&
                 k.buffer()->num_pages() >= pages &&
                 k.buffer()->page_size() == q.buffer()->page_size() &&
                 k.buffer()->aligned_page_size() == k.buffer()->page_size() &&
                 k.buffer()->address() + (pages / plan.banks) * k.buffer()->page_size() <= (uint64_t{1} << 32) &&
                 k.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                 "head-record backing must contain the complete bank-interleaved Q/K/V record allocation");
    }
    return {.q = q, .k = k.reshape(logical, padded), .v = v.reshape(logical, padded)};
}

void OptimizedAttentionPrefillDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    for (const auto* input : {&tensors.q, &tensors.k, &tensors.v}) {
        TT_FATAL(
            input->logical_shape().rank() == 4 && input->logical_volume() > 0,
            "optimized prefill requires nonempty rank-4 Q/K/V");
    }
    const auto logical_inputs = tensors.sdpa_inputs(attributes);
    ttnn::prim::SDPAOperation::validate_on_program_cache_miss(attributes.sdpa, logical_inputs);
    const auto& q_shape = tensors.q.logical_shape();
    const auto sequence_extent = tt::round_up(q_shape[2], tt::constants::TILE_HEIGHT);
    const auto& config = attributes.sdpa.program_config.value();
    const auto device_grid = tensors.q.device()->compute_with_storage_grid_size();

    const auto arch = tensors.q.device()->arch();
    TT_FATAL(
        arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0,
        "optimized prefill requires Blackhole or Wormhole B0");
    TT_FATAL(
        device_grid == (arch == tt::ARCH::BLACKHOLE ? CoreCoord({13, 10}) : CoreCoord({8, 8})),
        "optimized prefill requires a Blackhole 13x10 or Wormhole B0 8x8 worker grid");
    TT_FATAL(
        attributes.output_dtype == DataType::BFLOAT16 || attributes.output_dtype == DataType::BFLOAT8_B ||
            attributes.output_dtype == DataType::BFLOAT4_B,
        "optimized prefill output dtype must be BF16, BFP8, or BFP4");
    TT_FATAL(tensors.k.dtype() == tensors.v.dtype(), "optimized prefill requires matching K/V dtypes");
    for (const auto* input : {&logical_inputs.q, &logical_inputs.k, &logical_inputs.v.value()}) {
        const auto& tile = input->tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
                !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
            "optimized prefill requires standard 32x32 tiles");
        TT_FATAL(
            input->buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "optimized prefill Q/K/V must use DRAM buffers");
        TT_FATAL(
            input->padded_shape()[2] == sequence_extent,
            "optimized prefill requires minimum sequence tile padding");
    }
    TT_FATAL(
        tensors.q.physical_volume() / tt::constants::TILE_HW <= std::numeric_limits<uint32_t>::max(),
        "optimized prefill requires Q tile indices to fit in 32 bits");
    TT_FATAL(config.q_chunk_size > 0 && config.k_chunk_size > 0, "Attention chunks must be positive");
    TT_FATAL(sequence_extent % config.q_chunk_size == 0, "tiled sequence length must be divisible by q_chunk_size");
    TT_FATAL(sequence_extent % config.k_chunk_size == 0, "tiled sequence length must be divisible by k_chunk_size");
    if (!attributes.device_placement_plans.empty()) {
        const auto ids = tensors.q.device()->get_device_ids();
        TT_FATAL(attributes.device_placement_plans.size() == ids.size(),
                 "prefill requires a placement for every physical chip in the mesh");
        bool has_representative = false;
        for (int id : ids) {
            const auto it = attributes.device_placement_plans.find(id);
            TT_FATAL(it != attributes.device_placement_plans.end(), "missing prefill placement for physical chip {}", id);
            const auto local = prefill_placement::read_header(it->second);
            TT_FATAL(local.batch == q_shape[0] && local.query_heads == q_shape[1] && local.sequence == q_shape[2] &&
                     local.head_dim == q_shape[3] && local.kv_heads == logical_inputs.k.logical_shape()[1],
                     "prefill placement for chip {} differs from the input shape", id);
            TT_FATAL(local.q_chunk && local.k_chunk && local.q_chunk % 32 == 0 && local.k_chunk % 32 == 0 &&
                     sequence_extent % local.q_chunk == 0 && sequence_extent % local.k_chunk == 0,
                     "prefill placement chunks for chip {} must divide the tiled sequence in whole tiles", id);
            TT_FATAL(!attributes.head_record || (local.q_chunk == sequence_extent && local.k_chunk == sequence_extent),
                     "head-record prefill requires one whole-head Q/K block on chip {}", id);
            has_representative = has_representative || it->second == attributes.placement_plan;
        }
        TT_FATAL(has_representative, "placement_plan must be one of the per-device prefill placements");
    }
    if (attributes.packed_output) {
        const auto& packed = *attributes.packed_output;
        TT_FATAL(q_shape[2] == sequence_extent, "packed prefill requires a tile-aligned sequence per batch item");
        TT_FATAL(attributes.output_dtype == tensors.q.dtype(), "packed SDPA output must preserve Q dtype");
        TT_FATAL(packed.dtype_a == attributes.output_dtype, "packed SDPA dtype differs from target GEMM A");
        TT_FATAL(uint64_t{packed.matrix_m} * 32 == uint64_t{q_shape[0]} * q_shape[2] &&
                 uint64_t{packed.matrix_k} * 32 == uint64_t{q_shape[1]} * q_shape[3],
                 "packed SDPA requires target GEMM A shape [B*S, Hq*D]");
    }
}

OptimizedAttentionPrefillDeviceOperation::spec_return_value_t
OptimizedAttentionPrefillDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    if (attributes.packed_output) {
        return detail::optimized_gemm_packed_spec(*attributes.packed_output, detail::OptimizedGemmPackedRole::A);
    }
    return tt::tt_metal::TensorSpec(
        tensors.q.logical_shape(),
        tt::tt_metal::TensorLayout(
            attributes.output_dtype, tt::tt_metal::PageConfig(Layout::TILE), attributes.sdpa.output_mem_config));
}

OptimizedAttentionPrefillDeviceOperation::tensor_return_value_t
OptimizedAttentionPrefillDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    return create_device_tensor(compute_output_specs(attributes, tensors), tensors.q.device());
}

}  // namespace ttnn::experimental::prim
