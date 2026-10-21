#include "research/attention_decode/kernel/optimized_attention_kv_cache_reorder_device_operation.hpp"

#include <cstdint>
#include <limits>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt;
using namespace tt::tt_metal;
using namespace optimized_attention_config;

// Creates the grouped-bank device-side KV reorder program descriptor.
ProgramDescriptor OptimizedAttentionKvCacheReorderDeviceOperation::create_descriptor(
    const operation_attributes_t& attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& config = attributes.program_config;
    const auto& workers = select_workers(config, tensor_args.key, mesh_dispatch_coordinate);
    const auto& shape = attributes.source_shape;
    const uint32_t kv_heads = shape[1];
    const uint32_t sequence_tiles = shape[2] / 32;
    const uint32_t dim_tiles = shape[3] / 32;
    const uint32_t input_tile_bytes = kv_tile_bytes(tensor_args.key.dtype());
    const uint32_t page_bytes = kv_page_bytes(tensor_args.key.dtype());
    auto* key_buffer = tensor_args.key.buffer();
    auto* value_buffer = tensor_args.value.buffer();
    auto* output_buffer = tensor_return_value.buffer();
    const uint64_t bytes_per_bank =
        static_cast<uint64_t>(output_buffer->num_pages() / config.bank_count) * page_bytes;
    TT_FATAL(
        static_cast<uint64_t>(output_buffer->address()) + bytes_per_bank <= std::numeric_limits<uint32_t>::max(),
        "optimized attention reorder bank-local address range exceeds 32 bits");

    const auto cores = plan_core_set(workers);

    ProgramDescriptor descriptor;
    append_attention_cb(descriptor, cores, CBIndex::c_0, DataFormat::UInt8, page_bytes);

    std::vector<uint32_t> compile_args{
        kv_heads,
        sequence_tiles,
        dim_tiles,
        config.bank_count,
        config.kv_chunk_size / 32,
        input_tile_bytes,
        static_cast<uint32_t>(!tensor_args.output_tensor.has_value()),
        0,  // Number of key-layout words, zero for ordinary tiled inputs.
        static_cast<uint32_t>(tensor_args.additional_slot_kv.size())};
    TensorAccessorArgs(*key_buffer).append_to(compile_args);
    TensorAccessorArgs(*value_buffer).append_to(compile_args);
    TensorAccessorArgs(*output_buffer).append_to(compile_args);
    KernelDescriptor::RTArgList sources;
    for (const auto& [k, v] : tensor_args.additional_slot_kv) {
        sources.push_back(k.buffer());
        sources.push_back(v.buffer());
    }
    if (!attributes.key_layout.empty()) {
        const auto& coord = mesh_dispatch_coordinate.value();
        const uint32_t streams = shape[0] * kv_heads;
        const auto k = prefill_kv::producer_layout(
            attributes.key_layout, tensor_args.key, coord, streams, sequence_tiles, dim_tiles, tensor_args.key.dtype());
        compile_args[7] = k.size();
        sources.append(k);
        sources.append(prefill_kv::producer_layout(
            attributes.value_layout, tensor_args.value, coord, streams, sequence_tiles, dim_tiles, tensor_args.key.dtype()));
    }

    append_noc_kernels(descriptor, workers, "research/attention_decode/kernel/device/kv_cache_reorder.cpp",
                       compile_args, {output_buffer, attributes.batch_idx.value_or(UINT32_MAX), tensor_args.metadata.buffer(), key_buffer, value_buffer});
    for (auto& kernel : descriptor.kernels) {
        kernel.emplace_common_runtime_args(sources);
    }
    return descriptor;
}

}  // namespace ttnn::experimental::prim
