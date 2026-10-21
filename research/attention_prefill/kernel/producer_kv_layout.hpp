#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/types.hpp"

namespace ttnn::experimental::prefill_kv {

using DeviceLayouts = std::map<uint32_t, std::vector<uint32_t>>;

inline bool has_standard_tiles(const Tensor& tensor) {
    const auto& tile = tensor.tensor_spec().tile();
    return tensor.layout() == Layout::TILE && tile.get_height() == 32 && tile.get_width() == 32 &&
           !tile.get_transpose_of_faces() && !tile.get_transpose_within_face();
}

// Views can share device addresses while exposing different MeshBuffer objects.
inline void check_packed_target(const Tensor& input, const Tensor& target) {
    TT_FATAL(input.storage_type() == StorageType::DEVICE && input.is_allocated() &&
                 target.storage_type() == StorageType::DEVICE && target.is_allocated() &&
                 input.device() == target.device() && target.memory_config() == DRAM_MEMORY_CONFIG,
             "Packed prefill output must be allocated in interleaved DRAM on the input mesh");
    const auto* src = input.buffer();
    if (src->buffer_type() == BufferType::DRAM) {
        const auto* dst = target.buffer();
        const uint64_t src_begin = src->address(), dst_begin = dst->address();
        TT_FATAL(src_begin + src->aligned_size_per_bank() <= dst_begin ||
                     dst_begin + dst->aligned_size_per_bank() <= src_begin,
                 "Packed prefill output must not overlap an input");
    }
}

// Validate full-width interleaved page origins before encoding the rank's kernel arguments.
inline std::vector<uint32_t> producer_layout(
    const DeviceLayouts& layouts, const Tensor& packed, const MeshCoordinate& coord,
    uint32_t streams, uint32_t sequence_tiles, uint32_t head_tiles, DataType dtype) {
    TT_FATAL(packed.storage_type() == StorageType::DEVICE && packed.dtype() == dtype &&
             packed.memory_config() == DRAM_MEMORY_CONFIG,
             "Packed prefill output must be a same-format tiled interleaved DRAM tensor");
    const auto& shape = packed.logical_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] % 32 == 0 && shape[3] == 32 &&
             packed.padded_shape() == shape && has_standard_tiles(packed),
             "Packed prefill output requires a [1,1,pages*32,32] buffer of standard tiles");
    auto* mesh = packed.device();
    auto* device = mesh->get_device(coord);
    const auto it = layouts.find(device->id());
    TT_FATAL(layouts.size() == mesh->num_devices() && it != layouts.end() && it->second.size() >= 4,
             "Missing packed prefill writer layout for device {}", device->id());
    const auto& words = it->second;
    const uint32_t rows = words[0], cols = words[1], blocks = words[2], chunks = words[3];
    const uint32_t banks = device->allocator()->get_num_banks(BufferType::DRAM);
    const uint64_t tiles = uint64_t(rows) * cols;
    TT_FATAL(streams && rows && cols && blocks && chunks && chunks <= banks && cols == head_tiles &&
             uint64_t(rows) * blocks == sequence_tiles && words.size() == 4 + uint64_t(streams) * chunks &&
             uint64_t(streams) * sequence_tiles <= std::numeric_limits<uint32_t>::max() / head_tiles &&
             tiles * chunks <= std::numeric_limits<uint32_t>::max(),
             "Invalid packed prefill writer block geometry or page table");
    const uint64_t pages_per_chunk = (tiles + chunks - 1) / chunks;
    const auto* buffer = packed.buffer();
    TT_FATAL(buffer != nullptr && buffer->num_pages() == shape[2] / 32 && buffer->page_size() == buffer->aligned_page_size(),
             "Packed prefill tile pages must fill the interleaved page stride");
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> bank_ranges(banks);
    for (size_t i = 4; i < words.size(); ++i) {
        const uint32_t chunk = (i - 4) % chunks;
        const uint64_t valid = (chunk + 1) * tiles / chunks - chunk * tiles / chunks;
        if (valid) {
            const uint32_t first = words[i];
            const uint64_t last = first + ((blocks - 1) * pages_per_chunk + valid - 1) * banks;
            TT_FATAL(last < buffer->num_pages(), "Packed prefill writer page exceeds its allocation");
            bank_ranges[first % banks].emplace_back(first / banks, last / banks);
        }
    }
    for (auto& ranges : bank_ranges) {
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            TT_FATAL(ranges[i - 1].second < ranges[i].first, "Packed prefill writer chunks overlap on a DRAM bank");
        }
    }
    const uint32_t max_origin = *std::max_element(words.begin() + 4, words.end());
    const uint32_t packing = max_origin <= UINT8_MAX ? 2 : max_origin <= UINT16_MAX ? 1 : 0;
    const uint32_t per_word = 1U << packing;
    std::vector<uint32_t> table{rows, cols, blocks, chunks, packing};
    table.resize(5 + (words.size() - 4 + per_word - 1) / per_word);
    for (size_t i = 0; i < words.size() - 4; ++i) {
        table[5 + (i >> packing)] |= words[4 + i] << ((i % per_word) * (32 / per_word));
    }
    return table;
}

inline void bind_packed_output(
    tt::tt_metal::KernelDescriptor& writer, const Tensor& target, const std::vector<uint32_t>& layout) {
    tt::tt_metal::TensorAccessorArgs(target.buffer()).append_to(writer.compile_time_args);
    tt::tt_metal::KernelDescriptor::RTArgList common;
    common.push_back(target.buffer());
    common.append(layout);
    writer.emplace_common_runtime_args(common);
}

inline void bind_rotary_output(
    tt::tt_metal::KernelDescriptor& writer, const Tensor& target, const Tensor& heads,
    const DeviceLayouts& layouts, const MeshCoordinate& coord, bool transpose, bool packed_only) {
    const auto& shape = heads.padded_shape();
    writer.defines.emplace_back("PREFILL_PACKED_TRANSPOSE", transpose ? "1" : "0");
    writer.defines.emplace_back("PREFILL_WRITE_HEADS", packed_only ? "0" : "1");
    bind_packed_output(writer, target,
        producer_layout(layouts, target, coord, shape[0] * shape[1], shape[2] / 32, shape[3] / 32, heads.dtype()));
}

}  // namespace ttnn::experimental::prefill_kv
