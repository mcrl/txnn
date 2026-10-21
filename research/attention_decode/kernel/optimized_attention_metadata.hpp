#pragma once

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "ttnn/distributed/api.hpp"

namespace ttnn::experimental {

struct OptimizedAttentionMetadataCache {
    int mesh_id;
    Tensor tensor;
};

// Uploads immutable worker metadata once per plan and mesh-device lifetime.
inline Tensor prepare_attention_metadata(const OptimizedAttentionProgramConfig& config, const Tensor& input) {
    using namespace tt::tt_metal;
    using namespace prim::optimized_attention_config;
    auto* device = input.device();
    if (config.metadata_cache && config.metadata_cache->mesh_id == device->id() &&
        config.metadata_cache->tensor.is_allocated()) {
        return config.metadata_cache->tensor;
    }

    std::vector<std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>>> tables;
    std::set<std::pair<uint32_t, uint32_t>> core_positions;
    uint32_t row_words = 0;
    for (const auto& coordinate : ttnn::MeshCoordinateRange(device->shape())) {
        const auto& workers = select_workers(config, input, coordinate);
        auto& table = tables.emplace_back();
        for (const auto& worker : workers) {
            const auto position = std::make_pair(worker.logical_core.y, worker.logical_core.x);
            auto words = pack_worker_metadata(workers, worker, input);
            row_words = std::max(row_words, static_cast<uint32_t>(words.size()));
            core_positions.insert(position);
            table.emplace(position, std::move(words));
        }
    }
    row_words = ((row_words + 31) / 32) * 32;
    TT_FATAL(row_words > 0 && uint64_t(row_words) * sizeof(uint32_t) < device->l1_size_per_core(),
             "optimized attention worker metadata exceeds local L1 capacity");
    std::set<CoreRange> ranges;
    for (const auto& [y, x] : core_positions) {
        ranges.emplace(CoreCoord{x, y}, CoreCoord{x, y});
    }
    const CoreRangeSet grid{ranges};
    const auto shard_cores = corerange_to_cores(grid, std::nullopt, true);
    const MemoryConfig memory{
        TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1,
        ShardSpec{grid, {1, row_words}, ShardOrientation::ROW_MAJOR}};
    const TensorSpec spec(
        Shape{static_cast<uint32_t>(core_positions.size()), row_words},
        TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    std::vector<Tensor> host_shards;
    for (const auto& table : tables) {
        std::vector<uint32_t> data(core_positions.size() * row_words, 0);
        size_t row = 0;
        for (const auto& core : shard_cores) {
            const auto position = std::make_pair(core.y, core.x);
            if (const auto entry = table.find(position); entry != table.end()) {
                std::copy(entry->second.begin(), entry->second.end(), data.begin() + row * row_words);
            }
            ++row;
        }
        host_shards.push_back(Tensor::from_vector(std::move(data), spec));
    }
    auto metadata = ttnn::distributed::from_host_shards(host_shards, device->shape()).to_device(device, memory);
    config.metadata_cache = std::make_shared<OptimizedAttentionMetadataCache>(device->id(), metadata);
    return metadata;
}

}  // namespace ttnn::experimental
