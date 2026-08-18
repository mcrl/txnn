#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt_stl/assert.hpp>
#include <umd/device/types/arch.hpp>

namespace ttnn::experimental::detail {

enum class OptimizedGemmScheduleId : uint8_t;

struct OptimizedGemmSchedule {
    OptimizedGemmScheduleId id;
    tt::ARCH arch;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t harvest_mask;
    std::string_view kernel_header;
    uint32_t dram_banks;
    uint32_t a_read_chunks;
    uint32_t a_read_slots_per_bank;
    uint32_t b_read_chunks;
    uint32_t b_read_slots_per_bank;
    uint32_t c_write_chunks;
    uint32_t c_write_slots_per_bank;
    std::span<const std::array<uint32_t, 2>> worker_cores = {};
    bool has_generated_c_write = false;
};

#include "artifacts/schedule_registry.inc"

// Maps a schedule work slot to its physical device's logical worker coordinate.
inline tt::tt_metal::CoreCoord optimized_gemm_worker_core(
    const OptimizedGemmSchedule& schedule, const uint32_t x, const uint32_t y) {
    if (!schedule.worker_cores.empty()) {
        const auto& core = schedule.worker_cores[y * schedule.grid_width + x];
        return {core[0], core[1]};
    }
    return {x, y};
}

// Converts a shared logical placement into the worker set used by program configs.
inline tt::tt_metal::CoreRangeSet optimized_gemm_worker_cores(
    const std::span<const std::array<uint32_t, 2>> workers) {
    std::vector<tt::tt_metal::CoreRange> ranges;
    for (const auto& worker : workers) {
        const tt::tt_metal::CoreCoord core{worker[0], worker[1]};
        ranges.emplace_back(core, core);
    }
    auto cores = tt::tt_metal::CoreRangeSet(std::move(ranges));
    TT_FATAL(cores.num_cores() == workers.size(), "optimized_gemm registered workers must be distinct");
    return cores;
}

// Returns every participating worker while preserving the schedule's separate work geometry.
inline tt::tt_metal::CoreRangeSet optimized_gemm_worker_cores(const OptimizedGemmSchedule& schedule) {
    if (schedule.worker_cores.empty()) {
        return tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(
            {0, 0}, {schedule.grid_width - 1, schedule.grid_height - 1}));
    }
    TT_FATAL(
        schedule.grid_height == 1 && schedule.worker_cores.size() == schedule.grid_width,
        "optimized_gemm explicit workers must cover the one-row work grid");
    return optimized_gemm_worker_cores(schedule.worker_cores);
}

// Finds the exact registered worker set for one work grid and physical-chip harvest mask.
inline const OptimizedGemmSchedule* find_optimized_gemm_schedule(
    const tt::ARCH arch, const uint32_t grid_width, const uint32_t grid_height, const uint32_t harvest_mask,
    const tt::tt_metal::CoreRangeSet& worker_cores) {
    const OptimizedGemmSchedule* selected = nullptr;
    for (const auto& schedule : optimized_gemm_schedules) {
        if (schedule.arch == arch && schedule.grid_width == grid_width && schedule.grid_height == grid_height &&
            schedule.harvest_mask == harvest_mask && worker_cores.num_cores() == grid_width * grid_height &&
            worker_cores.contains(optimized_gemm_worker_cores(schedule))) {
            TT_FATAL(selected == nullptr, "optimized_gemm registered worker sets must identify one schedule");
            selected = &schedule;
        }
    }
    return selected;
}

// Returns the schedule selected in an opaque packed layout descriptor.
inline const OptimizedGemmSchedule& get_optimized_gemm_schedule(const OptimizedGemmScheduleId id) {
    for (const auto& schedule : optimized_gemm_schedules) {
        if (schedule.id == id) {
            return schedule;
        }
    }
    TT_FATAL(false, "Unknown optimized_gemm schedule id");
}

}  // namespace ttnn::experimental::detail
