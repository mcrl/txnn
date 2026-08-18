#pragma once

#include <array>
#include <map>
#include <sstream>
#include <vector>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/host_api.hpp>
#include "ttnn/types.hpp"
#include "research/gemm_prefill/kernel/optimized_gemm.hpp"
#include "research/gemm_prefill/kernel/packed_subblock_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::ccl {

// Select the full-grid geometry supported by the packed collectives.
inline const ttnn::experimental::detail::OptimizedGemmSchedule& packed_ccl_geometry(tt::ARCH arch) {
    TT_FATAL(arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE,
             "Packed CCL requires Wormhole B0 or Blackhole");
    using ttnn::experimental::detail::OptimizedGemmScheduleId;
    return ttnn::experimental::detail::get_optimized_gemm_schedule(
        arch == tt::ARCH::BLACKHOLE ? OptimizedGemmScheduleId::Blackhole_12x10_0x0
                                    : OptimizedGemmScheduleId::WormholeB0_8x8_0x300);
}

// Validate the packed neighbor geometry before passing it to a CCL kernel.
inline void validate_optimized_data_layout(const Tensor& tensor, const std::vector<uint32_t>& layout, bool is_a) {
    TT_FATAL(layout.size() == 10 || layout.size() == 11, "Packed GEMM CCL requires ten geometry fields and an optional predefined flag");
    for (uint32_t i = 0; i < 10; ++i) { TT_FATAL(layout[i] > 0, "Packed GEMM CCL geometry fields must be positive"); }
    TT_FATAL(layout.size() == 10 || layout[10] <= 1, "Packed GEMM CCL predefined flag must be zero or one");
    const auto& schedule = packed_ccl_geometry(tensor.device()->arch());
    TT_FATAL(tensor.layout() == Layout::TILE && tensor.memory_config() == DRAM_MEMORY_CONFIG,
        "Packed CCL requires a DRAM TILE logical view");
    TT_FATAL(tensor.dtype() == DataType::BFLOAT16 || tensor.dtype() == DataType::BFLOAT8_B,
        "Packed CCL supports BF16/BFP8");
    const auto& shape = tensor.padded_shape();
    TT_FATAL(shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] >= 1024 && shape[2] <= 65536 && shape[2] % 32 == 0,
        "Packed CCL requires [1, 1, B*S, width] with tile-aligned B*S in 1024..65536");
    TT_FATAL(layout[0] == shape[2] / 32 && (is_a ? layout[1] : layout[2]) == shape[3] / 32,
        "Packed CCL logical view differs from GEMM layout");
    TT_FATAL(layout[1] % layout[5] == 0 && layout[3] % layout[6] == 0 && layout[4] % layout[7] == 0,
        "Packed CCL block geometry is invalid");
    TT_FATAL(layout[8] == (layout[0] + schedule.grid_height * layout[3] - 1) / (schedule.grid_height * layout[3]) &&
        layout[9] == (layout[2] + schedule.grid_width * layout[4] - 1) / (schedule.grid_width * layout[4]),
        "Packed CCL owner-slot geometry differs from GEMM");
    TT_FATAL(tensor.buffer()->num_pages() == schedule.dram_banks, "Packed CCL backing must have one page per DRAM bank");
    const uint64_t tile_bytes = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(tensor.dtype()));
    const uint64_t expected_page = is_a
        ? uint64_t(layout[8]) * (layout[1] / layout[5]) * schedule.a_read_slots_per_bank *
          ((layout[3] * layout[5] + schedule.a_read_chunks - 1) / schedule.a_read_chunks) * tile_bytes
        : uint64_t(layout[8]) * layout[9] * schedule.c_write_slots_per_bank *
          optimized_gemm_layout::packed_c_slot_tiles(layout[3], layout[4], layout[6], layout[7], schedule.c_write_chunks) * tile_bytes;
    TT_FATAL(tensor.buffer()->page_size() == expected_page, "Packed CCL backing page size differs from layout");
}

// Encode immutable geometry and each actual rank's harvest schedule in kernel defines.
inline void add_optimized_data_layout_defines(std::map<std::string, std::string>& defines,
    const std::vector<uint32_t>& layout, const Tensor& tensor, const MeshCoordinate& local,
    const std::optional<MeshCoordinate>& forward = std::nullopt,
    const std::optional<MeshCoordinate>& backward = std::nullopt) {
    std::ostringstream geometry;
    geometry << "{";
    for (uint32_t i = 0; i < 10; ++i) { geometry << layout[i] << ","; }
    geometry << "}";
    defines["OPTIMIZED_DATA_LAYOUT_GEOMETRY"] = geometry.str();
    defines["OPTIMIZED_DATA_LAYOUT_C_WRITE_PREDEFINED"] = (layout.size() == 10 || layout[10] != 0) ? "1" : "0";
    const std::array<std::pair<const char*, MeshCoordinate>, 3> targets = {{{"LOCAL", local},
        {"FORWARD", forward.value_or(local)}, {"BACKWARD", backward.value_or(local)}}};
    for (const auto& [name, coord] : targets) {
        auto* device = tensor.device()->get_device(coord);
        ttnn::experimental::detail::OptimizedGemmConfig geometry_config{};
        geometry_config.schedule_id = packed_ccl_geometry(device->arch()).id;
        const auto& schedule = ttnn::experimental::detail::optimized_gemm_schedule_for_device(geometry_config, device);
        const auto prefix = std::string("OPTIMIZED_DATA_LAYOUT_") + name;
        defines[prefix + "_HEADER"] = "\"" + std::string(schedule.kernel_header) + "\"";
        defines[prefix + "_SCHEDULE"] = std::to_string(static_cast<uint32_t>(schedule.id));
        if (std::string(name) == "LOCAL") {
            continue;
        }
        std::ostringstream banks;
        banks << "{";
        std::vector<CoreCoord> bank_coords(schedule.dram_banks);
        for (uint32_t channel = 0; channel < device->num_dram_channels(); ++channel) {
            const auto logical = device->logical_core_from_dram_channel(channel);
            for (auto bank : device->allocator()->get_bank_ids_from_logical_core(BufferType::DRAM, logical)) {
                bank_coords.at(bank) = device->virtual_core_from_logical_core(logical, tt::CoreType::DRAM);
            }
        }
        for (uint32_t bank = 0; bank < schedule.dram_banks; ++bank) {
            const auto xy = bank_coords[bank];
            banks << "{" << xy.x << "," << xy.y << ","
                  << device->allocator()->get_bank_offset(BufferType::DRAM, bank) << "},";
        }
        banks << "}";
        defines[prefix + "_BANKS"] = banks.str();
    }
}

}  // namespace ttnn::experimental::ccl
