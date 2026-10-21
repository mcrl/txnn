#include "research/attention_decode/kernel/optimized_attention_kv_cache_update_device_operation.hpp"

#include <cstdint>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt;
using namespace tt::tt_metal;
using namespace optimized_attention_config;

constexpr uint32_t update_scratch_bytes = 4096;

// Creates the grouped-bank in-place cache update program descriptor.
ProgramDescriptor OptimizedAttentionKvCacheUpdateDeviceOperation::create_descriptor(
    const operation_attributes_t& attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t&,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& config = attributes.program_config;
    const auto& workers = select_workers(config, tensor_args.key, mesh_dispatch_coordinate);
    const auto& token_shape = tensor_args.key.logical_shape();
    const uint32_t dim_tiles = token_shape[3] / 32;
    const uint32_t input_tile_bytes = kv_tile_bytes(tensor_args.key.dtype());
    const uint32_t cache_tile_bytes = kv_tile_bytes(packed_kv_dtype(tensor_args.packed_kv));
    const bool convert_input = input_tile_bytes != cache_tile_bytes;
    auto* packed_buffer = tensor_args.packed_kv.buffer();
    auto* key_buffer = tensor_args.key.buffer();
    auto* value_buffer = tensor_args.value.buffer();
    auto* position_buffer = tensor_args.current_position.buffer();

    const auto cores = plan_core_set(workers);

    ProgramDescriptor descriptor;
    const uint32_t position_bytes = position_buffer->aligned_page_size();
    append_attention_cb(descriptor, cores, CBIndex::c_0, DataFormat::UInt8, update_scratch_bytes);
    append_attention_cb(descriptor, cores, CBIndex::c_3, DataFormat::UInt32, position_bytes);
    if (convert_input) {
        append_attention_cb(descriptor, cores, CBIndex::c_1, DataFormat::Float16_b, input_tile_bytes, 2);
        append_attention_cb(descriptor, cores, CBIndex::c_2, DataFormat::UInt32, 32);
        append_attention_cb(descriptor, cores, CBIndex::c_16, DataFormat::Bfp8_b, cache_tile_bytes, 2);
        KernelDescriptor compute;
        compute.kernel_source = "research/attention_decode/kernel/device/kv_cache_update_compute.cpp";
        compute.core_ranges = cores;
        compute.config = ComputeConfigDescriptor{.bfp8_pack_precise = false};
        descriptor.kernels.push_back(std::move(compute));
    }

    std::vector<uint32_t> compile_args{
        dim_tiles,
        config.work_units_per_batch,
        position_bytes,
        config.kv_chunk_size,
        cache_tile_bytes,
        input_tile_bytes,
        tensor_args.key.padded_shape()[2] / 32};
    TensorAccessorArgs(*key_buffer).append_to(compile_args);
    TensorAccessorArgs(*value_buffer).append_to(compile_args);
    TensorAccessorArgs(*position_buffer).append_to(compile_args);

    append_noc_kernels(descriptor, workers, "research/attention_decode/kernel/device/kv_cache_update.cpp",
                       compile_args, {packed_buffer, key_buffer, value_buffer, position_buffer, tensor_args.metadata.buffer()});
    return descriptor;
}

}  // namespace ttnn::experimental::prim
