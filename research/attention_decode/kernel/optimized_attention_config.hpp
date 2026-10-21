#pragma once

#include <array>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <hostdevcommon/kernel_structs.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_device_view.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim::optimized_attention_config {

// Packs each core's chronological tasks, physical reduction endpoints, routes, and proportional lookup table.
inline std::vector<uint32_t> pack_worker_metadata(
    const std::vector<OptimizedAttentionWorkerConfig>& workers,
    const OptimizedAttentionWorkerConfig& worker,
    const Tensor& input) {
    std::vector<uint32_t> data(packed_kv_layout::header_words, 0);
    std::vector<std::array<uint32_t, 3>> items;
    for (uint32_t index = 0; index < worker.tasks.size(); ++index) {
        const auto& task = worker.tasks[index];
        tt::tt_metal::CoreCoord parent{UINT32_MAX, UINT32_MAX};
        if (task.parent_worker_id != optimized_attention_no_worker) {
            TT_FATAL(task.parent_worker_id < workers.size(), "attention metadata parent worker is out of range");
            parent = input.device()->worker_core_from_logical_core(workers[task.parent_worker_id].logical_core);
        }
        data.insert(data.end(), {task.batch, task.kv_head, task.work_count, task.shard_id,
            task.mailbox_slot, task.parent_mailbox_slot, static_cast<uint32_t>(parent.x),
            static_cast<uint32_t>(parent.y), task.send_round, task.active_rounds});
        for (const auto& child : task.children) {
            data.push_back(child.shard_id);
        }
        uint32_t ordinal = 0;
        for (const auto& run : task.chunk_runs) {
            for (uint32_t offset = 0; offset < run.work_count; ++offset) {
                items.push_back({run.first_work + offset * run.work_stride, index, ordinal++});
            }
        }
    }
    std::sort(items.begin(), items.end());
    data[0] = static_cast<uint32_t>(worker.tasks.size());
    data[1] = static_cast<uint32_t>(items.size());
    data[2] = static_cast<uint32_t>(data.size());
    for (const auto& item : items) {
        data.insert(data.end(), {item[1], item[0], item[2]});
    }
    data[3] = static_cast<uint32_t>(data.size());
    for (const auto& route : worker.bank_segments) {
        data.insert(data.end(), {route.bank, route.bank_slot, route.work_item_base,
                               route.reader_noc, route.bank_items_per_cycle});
    }
    data[4] = static_cast<uint32_t>(data.size());
    data[5] = worker.route_period;
    data[6] = worker.route_words_per_item;
    data.insert(data.end(), worker.route_table.begin(), worker.route_table.end());
    return data;
}

// Selects the physical chip's worker table for this mesh-coordinate descriptor.
inline const std::vector<OptimizedAttentionWorkerConfig>& select_workers(
    const OptimizedAttentionProgramConfig& config,
    const Tensor& input,
    const std::optional<ttnn::MeshCoordinate>& coordinate) {
    if (config.device_workers.empty()) {
        return config.workers;
    }
    TT_FATAL(coordinate.has_value(), "per-device attention plans require mesh-coordinate dispatch");
    const auto& view = input.device()->get_view();
    for (const auto& device : config.device_workers) {
        if (view.find_device(device.physical_device_id) == coordinate.value()) {
            return device.workers;
        }
    }
    TT_THROW("optimized attention has no worker plan for mesh coordinate {}", coordinate.value());
}

// Returns the standard tile size for the supported KV storage formats.
inline uint32_t kv_tile_bytes(const DataType dtype) {
    TT_FATAL(dtype == DataType::BFLOAT16 || dtype == DataType::BFLOAT8_B, "optimized attention KV must use BF16 or BFP8");
    return tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(dtype));
}

// Returns the packed page size for eight KV tiles.
inline uint32_t kv_page_bytes(const DataType dtype) { return 8 * kv_tile_bytes(dtype); }

// Identifies packed KV storage from its logical page width, which also specializes program caching.
inline DataType packed_kv_dtype(const Tensor& packed) {
    const auto& shape = packed.logical_shape();
    TT_FATAL(shape.size() == 2, "packed KV must have shape [pages, page_bytes]");
    if (shape[1] == kv_page_bytes(DataType::BFLOAT16)) {
        return DataType::BFLOAT16;
    }
    TT_FATAL(shape[1] == kv_page_bytes(DataType::BFLOAT8_B), "packed KV page width must be 16384 (BF16) or 8704 (BFP8)");
    return DataType::BFLOAT8_B;
}

// Returns the padded eight-tile page count for a packed KV layout.
inline uint64_t packed_kv_pages(
    const OptimizedAttentionProgramConfig& config, const uint32_t dim_tiles) {
    uint64_t pages = 1;
    for (const uint32_t factor : {config.bank_count, config.work_items_per_bank,
                                  dim_tiles, config.kv_chunk_size / 128}) {
        pages *= factor;
        TT_FATAL(pages <= std::numeric_limits<uint32_t>::max(), "optimized attention packed KV is too large");
    }
    return pages;
}

// Checks allocated BF16/BFP8/BFP4 tile storage independently of its placement.
inline void validate_tiled_input(const Tensor& tensor, const char* name) {
    TT_FATAL(
        tensor.storage_type() == StorageType::DEVICE && tensor.is_allocated(), "{} must be allocated on device", name);
    TT_FATAL(
        tensor.dtype() == DataType::BFLOAT16 || tensor.dtype() == DataType::BFLOAT8_B ||
            tensor.dtype() == DataType::BFLOAT4_B,
        "{} must use BFLOAT16, BFLOAT8_B, or BFLOAT4_B", name);
    TT_FATAL(tensor.layout() == Layout::TILE, "{} must use TILE layout", name);
    const auto& tile = tensor.tensor_spec().page_config().get_tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "{} must use ordinary 32x32 tiles",
        name);
    const uint32_t page_bytes = tile.get_tile_size(tt::tt_metal::datatype_to_dataformat_converter(tensor.dtype()));
    TT_FATAL(
        tensor.buffer()->page_size() == page_bytes && tensor.buffer()->aligned_page_size() == page_bytes,
        "{} must use standard tile pages", name);
}

// Checks BF16/BFP8/BFP4 interleaved DRAM inputs used by cache reorder.
inline void validate_input(const Tensor& tensor, const char* name) {
    validate_tiled_input(tensor, name);
    TT_FATAL(
        tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            tensor.memory_config().buffer_type() == BufferType::DRAM,
        "{} must use interleaved DRAM",
        name);
}

// Accepts decode heads in DRAM tiles or one BF16 height-sharded L1 source per batch.
inline void validate_decode_input(const Tensor& tensor, const char* name) {
    validate_tiled_input(tensor, name);
    const auto& shape = tensor.logical_shape();
    TT_FATAL(shape.size() == 4 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0 &&
                 shape[3] > 0 && shape[3] % tt::constants::TILE_WIDTH == 0,
             "{} requires [1,B,H,D] with positive dimensions and D divisible by 32", name);
    const auto& padded = tensor.padded_shape();
    TT_FATAL(padded[2] == ((uint64_t(shape[2]) + 31) / 32) * 32 && padded[3] == shape[3],
             "{} must use standard head tile padding", name);
    const auto& memory = tensor.memory_config();
    if (memory.memory_layout() == TensorMemoryLayout::INTERLEAVED && memory.buffer_type() == BufferType::DRAM) {
        return;
    }
    TT_FATAL(
        tensor.dtype() == DataType::BFLOAT16 && memory.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
            memory.buffer_type() == BufferType::L1,
        "{} must use interleaved DRAM or BF16 height-sharded L1", name);
    TT_FATAL(tensor.shard_spec().has_value(), "{} L1 input requires a shard specification", name);
    const auto& shard = tensor.shard_spec().value();
    TT_FATAL(
        shard.shape[0] == padded[2] && shard.shape[1] == shape[3] &&
            shard.grid.num_cores() == shape[1] && shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR,
        "{} L1 input requires one row-major [round_up(H, 32), D] shard per batch", name);
}

// Validates the shared per-batch decode or update position tensor.
inline void validate_position(const Tensor& position, const Tensor& input, const char* name) {
    const uint32_t batch = input.logical_shape()[1];
    TT_FATAL(position.storage_type() == StorageType::DEVICE, "{} must be a device tensor", name);
    TT_FATAL(position.is_allocated(), "{} must be allocated", name);
    TT_FATAL(position.device() == input.device(), "{} must be on the input device", name);
    TT_FATAL(position.dtype() == DataType::INT32, "{} must use INT32", name);
    TT_FATAL(position.layout() == Layout::ROW_MAJOR, "{} must use ROW_MAJOR layout", name);
    TT_FATAL(
        position.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            position.memory_config().buffer_type() == BufferType::DRAM,
        "{} must use interleaved DRAM",
        name);
    TT_FATAL(position.logical_shape() == Shape({batch}), "{} shape must match the batch", name);
    TT_FATAL(position.buffer()->page_size() == batch * sizeof(int32_t), "{} must use one packed INT32 page", name);
}

// Validates exact ownership, balanced core/bank counts, disjoint storage, and bounded reduction mailboxes.
inline void validate_workers(
    const std::vector<OptimizedAttentionWorkerConfig>& workers,
    const OptimizedAttentionProgramConfig& config, CoreCoord grid, uint32_t batch, uint32_t kv_heads,
    uint32_t max_group_size) {
    TT_FATAL(!workers.empty() && workers.size() <= grid.x * grid.y,
             "optimized attention worker count must fit the application grid");
    const uint64_t total = uint64_t(batch) * kv_heads * config.work_units_per_batch;
    TT_FATAL(total <= UINT32_MAX, "optimized attention work item indices exceed the kernel ABI");
    const uint64_t low = total / workers.size(), high = (total + workers.size() - 1) / workers.size();
    std::set<std::pair<uint32_t, uint32_t>> cores;
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> bank_ranges(config.bank_count);
    std::vector<std::vector<const OptimizedAttentionOutputTaskConfig*>> outputs(batch * kv_heads);
    std::vector<uint32_t> bank_counts(config.bank_count, 0);
    for (uint32_t id = 0; id < workers.size(); ++id) {
        const auto& worker = workers[id];
        TT_FATAL(worker.logical_core.x < grid.x && worker.logical_core.y < grid.y &&
                     cores.emplace(worker.logical_core.x, worker.logical_core.y).second,
                 "optimized attention requires distinct application cores");
        TT_FATAL(worker.work_item_count >= low && worker.work_item_count <= high && !worker.tasks.empty(),
                 "optimized attention requires floor/ceil balanced core work items");
        TT_FATAL(static_cast<uint32_t>(worker.writer_noc) < 2 && !worker.bank_segments.empty(),
                 "optimized attention requires explicit valid reader and writer NoCs");
        TT_FATAL(worker.route_period > 0 && worker.work_item_count % worker.route_period == 0 &&
                     (worker.route_words_per_item == 1 || worker.route_words_per_item == 2) &&
                     worker.route_table.size() == uint64_t(worker.route_period) * worker.route_words_per_item,
                 "optimized attention proportional route table is inconsistent");
        uint64_t assigned = 0;
        std::set<uint32_t> mailboxes;
        uint32_t previous_output = 0;
        bool first = true;
        for (const auto& task : worker.tasks) {
            TT_FATAL(task.batch < batch && task.kv_head < kv_heads && task.work_count > 0 &&
                         task.group_size > 0 && task.group_size <= max_group_size &&
                         task.shard_id < task.group_size,
                     "optimized attention task has invalid output ownership (maximum reduction group size {})",
                     max_group_size);
            const uint32_t output = task.batch * kv_heads + task.kv_head;
            TT_FATAL(first || previous_output < output, "optimized attention tasks must follow strict output order");
            previous_output = output;
            first = false;
            outputs[output].push_back(&task);
            uint64_t chunks = 0, previous_chunk = 0;
            for (const auto& run : task.chunk_runs) {
                const uint64_t last = uint64_t(run.first_work) + uint64_t(run.work_count - 1) * run.work_stride;
                TT_FATAL(run.work_count > 0 && run.work_stride > 0 && last < config.work_units_per_batch &&
                             (chunks == 0 ? run.first_work == task.shard_id : run.first_work > previous_chunk),
                         "optimized attention chunk runs must be ascending and fit the capacity");
                previous_chunk = last;
                chunks += run.work_count;
            }
            TT_FATAL(chunks == task.work_count, "optimized attention task work count disagrees with its chunk runs");
            assigned += chunks;
            TT_FATAL(task.active_rounds <= optimized_attention_max_reduction_rounds,
                     "optimized attention reduction exceeds the binomial tree ABI");
            if (task.group_size > 1) {
                TT_FATAL(task.mailbox_slot < 2 && mailboxes.insert(task.mailbox_slot).second,
                         "output-major core filling permits at most two disjoint reduction mailboxes");
            } else {
                TT_FATAL(task.mailbox_slot == optimized_attention_no_worker && task.active_rounds == 0,
                         "whole outputs require no reduction mailbox");
            }
            if (task.parent_worker_id != optimized_attention_no_worker) {
                TT_FATAL(task.parent_worker_id < id && task.send_round < optimized_attention_max_reduction_rounds &&
                             task.parent_mailbox_slot < 2, "optimized attention reduction parent must precede its child");
                const auto& parent_tasks = workers[task.parent_worker_id].tasks;
                const auto parent = std::find_if(parent_tasks.begin(), parent_tasks.end(), [&](const auto& candidate) {
                    return candidate.batch == task.batch && candidate.kv_head == task.kv_head;
                });
                TT_FATAL(parent != parent_tasks.end() && parent->mailbox_slot == task.parent_mailbox_slot &&
                             parent->shard_id == (task.shard_id & (task.shard_id - 1)) &&
                             parent->children[task.send_round].worker_id == id,
                         "optimized attention parent task or mailbox disagrees with the reduction tree");
            } else {
                TT_FATAL(task.shard_id == 0, "optimized attention roots must own the first cyclic chunk");
            }
            for (uint32_t round = 0; round < optimized_attention_max_reduction_rounds; ++round) {
                const auto& child = task.children[round];
                if (child.worker_id == optimized_attention_no_worker) {
                    continue;
                }
                TT_FATAL(round < task.active_rounds && child.worker_id < workers.size(),
                         "optimized attention has an invalid reduction child");
                const auto& child_tasks = workers[child.worker_id].tasks;
                const auto node = std::find_if(child_tasks.begin(), child_tasks.end(), [&](const auto& candidate) {
                    return candidate.batch == task.batch && candidate.kv_head == task.kv_head;
                });
                TT_FATAL(node != child_tasks.end() && node->parent_worker_id == id && node->send_round == round &&
                             node->shard_id == child.shard_id,
                         "optimized attention reduction edges must identify the same output task");
            }
        }
        TT_FATAL(assigned == worker.work_item_count, "optimized attention tasks must exhaust the core quota");
        std::map<uint32_t, std::pair<uint32_t, uint32_t>> extents;
        uint64_t route_count = 0;
        for (const auto& route : worker.bank_segments) {
            TT_FATAL(route.work_item_count > 0 && route.bank < config.bank_count &&
                         route.bank_slot < config.max_bank_slots && route.reader_noc < 2,
                     "optimized attention has an invalid bank/NoC quota");
            auto [entry, inserted] = extents.emplace(route.bank, std::make_pair(route.work_item_base, 0));
            TT_FATAL(inserted || entry->second.first == route.work_item_base,
                     "routes to one core/bank must share one contiguous bank-local range");
            entry->second.second += route.work_item_count;
            route_count += route.work_item_count;
            bank_counts[route.bank] += route.work_item_count;
        }
        TT_FATAL(route_count == worker.work_item_count, "optimized attention route quotas must exhaust core work");
        for (const auto& [bank, extent] : extents) {
            TT_FATAL(uint64_t(extent.first) + extent.second <= config.work_items_per_bank,
                     "optimized attention packed range exceeds its bank allocation");
            bank_ranges[bank].emplace_back(extent.first, uint64_t(extent.first) + extent.second);
        }
        std::vector<uint32_t> counts(worker.bank_segments.size(), 0);
        std::map<uint32_t, uint32_t> bank_ranks;
        for (uint32_t item = 0; item < worker.route_period; ++item) {
            const uint32_t word = worker.route_table[item * worker.route_words_per_item];
            const uint32_t route = worker.route_words_per_item == 1 ? word >> 27 : word;
            const uint32_t rank = worker.route_words_per_item == 1 ? word & ((1U << 27) - 1) : worker.route_table[2 * item + 1];
            TT_FATAL(route < worker.bank_segments.size(), "optimized attention route lookup selects a missing route");
            const auto& segment = worker.bank_segments[route];
            TT_FATAL(rank == bank_ranks[segment.bank]++, "optimized attention bank-local order must follow progress order");
            ++counts[route];
            for (uint32_t index = 0; index < counts.size(); ++index) {
                const uint64_t target = uint64_t(item + 1) * worker.bank_segments[index].work_item_count;
                TT_FATAL(counts[index] >= target / worker.work_item_count &&
                             counts[index] <= (target + worker.work_item_count - 1) / worker.work_item_count,
                         "optimized attention route table violates proportional prefix quotas");
            }
        }
        for (uint32_t route = 0; route < counts.size(); ++route) {
            const auto& segment = worker.bank_segments[route];
            TT_FATAL(uint64_t(counts[route]) * worker.work_item_count / worker.route_period == segment.work_item_count &&
                         segment.bank_items_per_cycle == bank_ranks[segment.bank],
                     "optimized attention route period does not reproduce its route and bank quotas");
        }
    }
    for (auto& output : outputs) {
        TT_FATAL(!output.empty(), "optimized attention must cover every batch/KV-head output");
        std::sort(output.begin(), output.end(), [](const auto* a, const auto* b) { return a->shard_id < b->shard_id; });
        std::vector<uint8_t> covered(config.work_units_per_batch, 0);
        for (uint32_t rank = 0; rank < output.size(); ++rank) {
            const auto& task = *output[rank];
            TT_FATAL(task.shard_id == rank && task.group_size == output.size(),
                     "optimized attention cyclic ranks must be a complete prefix");
            for (const auto& run : task.chunk_runs) {
                for (uint32_t index = 0; index < run.work_count; ++index) {
                    const uint32_t chunk = run.first_work + index * run.work_stride;
                    TT_FATAL(covered[chunk]++ == 0, "optimized attention chunk ownership must be disjoint");
                }
            }
        }
        TT_FATAL(std::all_of(covered.begin(), covered.end(), [](uint8_t value) { return value == 1; }),
                 "optimized attention must cover all capacity chunks");
    }
    for (uint32_t bank = 0; bank < config.bank_count; ++bank) {
        TT_FATAL(bank_counts[bank] >= total / config.bank_count &&
                     bank_counts[bank] <= (total + config.bank_count - 1) / config.bank_count,
                 "optimized attention requires floor/ceil balanced DRAM work items");
        auto& ranges = bank_ranges[bank];
        std::sort(ranges.begin(), ranges.end());
        for (size_t index = 1; index < ranges.size(); ++index) {
            TT_FATAL(ranges[index - 1].second <= ranges[index].first, "optimized attention packed core ranges overlap");
        }
    }
}

// Checks the default plan and one worker table for every chip in a per-device plan.
inline void validate_plan(
    const OptimizedAttentionProgramConfig& config, const Tensor& input, uint32_t batch, uint32_t kv_heads,
    uint32_t max_group_size = optimized_attention_max_workers) {
    auto* device = input.device();
    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(device->arch() == tt::ARCH::BLACKHOLE || device->arch() == tt::ARCH::WORMHOLE_B0,
             "optimized attention requires Blackhole or Wormhole B0");
    TT_FATAL(config.bank_count == device->num_dram_channels() && config.work_units_per_batch > 0 &&
                 config.work_items_per_bank > 0, "optimized attention requires matching nonempty DRAM storage");
    TT_FATAL(config.kv_chunk_size > 0 && config.kv_chunk_size % 128 == 0,
             "optimized attention KV chunk size must be a positive multiple of 128 tokens");
    TT_FATAL(config.capacity() <= UINT32_MAX, "optimized attention KV capacity exceeds 32 bits");
    validate_workers(config.workers, config, grid, batch, kv_heads, max_group_size);
    if (!config.device_workers.empty()) {
        const auto device_ids = device->get_device_ids();
        std::set<uint32_t> remaining(device_ids.begin(), device_ids.end());
        for (const auto& device_workers : config.device_workers) {
            TT_FATAL(remaining.erase(device_workers.physical_device_id) == 1,
                     "optimized attention device plans must identify every physical chip once");
            validate_workers(device_workers.workers, config, grid, batch, kv_heads, max_group_size);
        }
        TT_FATAL(remaining.empty(), "optimized attention requires a worker table for every physical chip");
    }
}

// Validates the exact packed-cache extent and bank-local address range.
inline DataType validate_packed_kv(
    const Tensor& packed, const OptimizedAttentionProgramConfig& config, uint32_t dim_tiles) {
    TT_FATAL(
        packed.storage_type() == StorageType::DEVICE && packed.is_allocated(), "packed KV must be allocated on device");
    TT_FATAL(packed.dtype() == DataType::UINT8, "packed KV must use UINT8 storage");
    TT_FATAL(packed.layout() == Layout::ROW_MAJOR, "packed KV must use ROW_MAJOR layout");
    TT_FATAL(
        packed.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            packed.memory_config().buffer_type() == BufferType::DRAM,
        "packed KV must use interleaved DRAM");
    const uint64_t pages = packed_kv_pages(config, dim_tiles);
    const DataType dtype = packed_kv_dtype(packed);
    const uint32_t packed_page_bytes = packed.logical_shape()[1];
    TT_FATAL(
        packed.logical_shape()[0] == pages,
        "packed KV shape does not match the supplied optimized attention program config");
    TT_FATAL(
        packed.buffer()->page_size() == packed_page_bytes &&
            packed.buffer()->aligned_page_size() == packed_page_bytes && packed.buffer()->num_pages() == pages,
        "packed KV must contain exact eight-tile pages");
    const uint64_t bytes_per_bank = pages / config.bank_count * packed_page_bytes;
    TT_FATAL(
        static_cast<uint64_t>(packed.buffer()->address()) + bytes_per_bank <= std::numeric_limits<uint32_t>::max(),
        "optimized attention bank-local address range exceeds 32 bits");
    return dtype;
}

// Converts the complete worker table into a logical core range set.
inline tt::tt_metal::CoreRangeSet plan_core_set(const std::vector<OptimizedAttentionWorkerConfig>& workers) {
    std::vector<tt::tt_metal::CoreCoord> cores;
    cores.reserve(workers.size());
    for (const auto& worker : workers) {
        cores.push_back(worker.logical_core);
    }
    return tt::tt_metal::CoreRangeSet(ttsl::Span<const tt::tt_metal::CoreCoord>(cores));
}

// Append one CB with the requested page count and optional compute tile geometry.
inline void append_attention_cb(
    tt::tt_metal::ProgramDescriptor& descriptor, const tt::tt_metal::CoreRangeSet& cores,
    tt::CBIndex index, tt::DataFormat format, uint32_t page_size, uint32_t pages = 1,
    std::optional<tt::tt_metal::TileDescriptor> tile = std::nullopt) {
    TT_FATAL(pages > 0 && pages <= UINT16_MAX && uint64_t(page_size) * pages <= UINT32_MAX,
             "attention CB page count or byte size exceeds its hardware ABI");
    descriptor.cbs.push_back({
        .total_size = page_size * pages, .core_ranges = cores,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size, .tile = tile}}},
    });
}

// Bind chip-local buffers once per kernel on the cores assigned to each NoC.
inline void append_noc_kernels(
    tt::tt_metal::ProgramDescriptor& descriptor, const std::vector<OptimizedAttentionWorkerConfig>& workers,
    const std::string& source, const std::vector<uint32_t>& compile_args,
    std::initializer_list<std::variant<uint32_t, tt::tt_metal::Buffer*>> runtime_args,
    tt::tt_metal::DataMovementProcessor processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
    tt::tt_metal::NOC_MODE noc_mode = tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC) {
    using namespace tt::tt_metal;
    std::array<std::vector<CoreCoord>, 2> by_noc;
    for (const auto& worker : workers) {
        const auto noc = processor == DataMovementProcessor::RISCV_1 ? worker.bank_segments.front().reader_noc
                                                                     : static_cast<uint32_t>(worker.writer_noc);
        by_noc[noc].push_back(worker.logical_core);
    }
    for (uint32_t noc = 0; noc < by_noc.size(); ++noc) {
        if (by_noc[noc].empty()) {
            continue;
        }
        auto& kernel = descriptor.kernels.emplace_back();
        kernel.kernel_source = source;
        kernel.core_ranges = CoreRangeSet(ttsl::Span<const CoreCoord>(by_noc[noc]));
        kernel.compile_time_args = compile_args;
        kernel.config = DataMovementConfigDescriptor{
            .processor = processor, .noc = static_cast<NOC>(noc), .noc_mode = noc_mode};
        kernel.emplace_common_runtime_args(runtime_args);
    }
}

}  // namespace ttnn::experimental::prim::optimized_attention_config
