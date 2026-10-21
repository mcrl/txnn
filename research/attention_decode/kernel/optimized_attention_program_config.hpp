// Defines balanced output ownership, proportional routes, and shared metadata lifetime.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"

namespace ttnn::experimental {

inline constexpr uint32_t optimized_attention_no_worker = UINT32_MAX;
inline constexpr uint32_t optimized_attention_max_reduction_rounds = packed_kv_layout::reduction_rounds;
inline constexpr uint32_t optimized_attention_max_workers = 1u << optimized_attention_max_reduction_rounds;

struct OptimizedAttentionMetadataCache;

struct OptimizedAttentionReductionChildConfig {
    uint32_t worker_id = optimized_attention_no_worker;
    uint32_t shard_id = optimized_attention_no_worker;

    // Compares one output's child-reduction descriptor.
    bool operator==(const OptimizedAttentionReductionChildConfig&) const = default;
};

struct OptimizedAttentionChunkRunConfig {
    uint32_t first_work;
    uint32_t work_stride;
    uint32_t work_count;

    // Compares one cyclic run after exhausted participants leave the round robin.
    bool operator==(const OptimizedAttentionChunkRunConfig&) const = default;
};

struct OptimizedAttentionOutputTaskConfig {
    uint32_t batch;
    uint32_t kv_head;
    uint32_t work_count;
    uint32_t shard_id;
    uint32_t group_size;
    uint32_t mailbox_slot;
    uint32_t parent_mailbox_slot;
    uint32_t parent_worker_id;
    uint32_t send_round;
    uint32_t active_rounds;
    std::array<OptimizedAttentionReductionChildConfig, optimized_attention_max_reduction_rounds> children;
    std::vector<OptimizedAttentionChunkRunConfig> chunk_runs;

    // Compares ownership and reduction for one batch/KV-head output.
    bool operator==(const OptimizedAttentionOutputTaskConfig&) const = default;
};

struct OptimizedAttentionBankSegmentConfig {
    uint32_t work_item_count;
    uint32_t bank;
    uint32_t bank_slot;
    uint32_t work_item_base;
    uint32_t reader_noc;
    uint32_t bank_items_per_cycle;

    // Compares one route quota and its shared core/bank storage extent.
    bool operator==(const OptimizedAttentionBankSegmentConfig&) const = default;
};

struct OptimizedAttentionWorkerConfig {
    tt::tt_metal::CoreCoord logical_core;
    tt::tt_metal::NOC writer_noc;
    uint32_t work_item_count;
    std::vector<OptimizedAttentionOutputTaskConfig> tasks;
    std::vector<OptimizedAttentionBankSegmentConfig> bank_segments;
    std::vector<uint32_t> route_table;
    uint32_t route_period;
    uint32_t route_words_per_item;

    // Compares each core's immutable ownership, routes, and proportional schedule.
    bool operator==(const OptimizedAttentionWorkerConfig&) const = default;
};

struct OptimizedAttentionDeviceWorkers {
    uint32_t physical_device_id;
    std::vector<OptimizedAttentionWorkerConfig> workers;

    // Compares a physical chip and its complete ownership table.
    bool operator==(const OptimizedAttentionDeviceWorkers&) const = default;
};

struct OptimizedAttentionProgramConfig {
    uint32_t bank_count;
    uint32_t max_bank_slots;
    uint32_t work_units_per_batch;
    uint32_t work_items_per_bank;
    std::vector<OptimizedAttentionWorkerConfig> workers;
    uint32_t kv_chunk_size = 128;
    std::vector<OptimizedAttentionDeviceWorkers> device_workers;
    mutable std::shared_ptr<OptimizedAttentionMetadataCache> metadata_cache;

    // Supports operation attributes that default-construct their program configuration.
    OptimizedAttentionProgramConfig() = default;

    // Constructs immutable plan geometry without exposing the lazily populated metadata cache.
    OptimizedAttentionProgramConfig(
        uint32_t bank_count, uint32_t max_bank_slots, uint32_t work_units_per_batch,
        uint32_t work_items_per_bank, std::vector<OptimizedAttentionWorkerConfig> workers,
        uint32_t kv_chunk_size = 128, std::vector<OptimizedAttentionDeviceWorkers> device_workers = {}) :
        bank_count(bank_count), max_bank_slots(max_bank_slots), work_units_per_batch(work_units_per_batch),
        work_items_per_bank(work_items_per_bank), workers(std::move(workers)), kv_chunk_size(kv_chunk_size),
        device_workers(std::move(device_workers)) {}

    // Return the token capacity before narrowing to the device position ABI.
    uint64_t capacity() const { return uint64_t(work_units_per_batch) * kv_chunk_size; }

    static constexpr auto attribute_names = std::make_tuple(
        "bank_count", "max_bank_slots", "work_units_per_batch", "work_items_per_bank",
        "workers", "kv_chunk_size", "device_workers");

    // Excludes lazily prepared tensor lifetime from immutable program geometry.
    auto attribute_values() const {
        return std::tie(bank_count, max_bank_slots, work_units_per_batch, work_items_per_bank,
                        workers, kv_chunk_size, device_workers);
    }

    // Compares immutable geometry independently of metadata tensor addresses.
    bool operator==(const OptimizedAttentionProgramConfig& other) const {
        return attribute_values() == other.attribute_values();
    }
};

}  // namespace ttnn::experimental
