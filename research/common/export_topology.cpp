#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <tt-metalium/dispatch_core_common.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/get_platform_architecture.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/tt_cluster.hpp"

namespace {

using MeshDevice = tt::tt_metal::distributed::MeshDevice;

// Parses one decimal physical device ID.
int parse_device_id(const std::string_view text) {
    int device_id = -1;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), device_id);
    if (error != std::errc{} || end != text.data() + text.size() || device_id < 0) {
        throw std::invalid_argument("physical device ID must be a non-negative decimal integer");
    }
    return device_id;
}

// Prints the exporter command line and required reset step.
void print_usage(const char* program) {
    std::cout << "Usage: " << program << " <physical-device-id> [output-json-or-directory]\n"
              << "Run `tt-smi -r` immediately before invoking this NPU-accessing utility.\n";
}

// Opens one physical device with architecture-specific dispatch and the ETH fallback.
std::shared_ptr<MeshDevice> open_device(const int device_id) {
    const auto architecture = tt::tt_metal::get_physical_architecture();
    const auto dispatch_type = architecture == tt::ARCH::BLACKHOLE ? tt::tt_metal::DispatchCoreType::WORKER
                                                                   : tt::tt_metal::DispatchCoreType::ETH;
    try {
        return MeshDevice::create_unit_mesh(
            device_id,
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            1,
            tt::tt_metal::DispatchCoreConfig{dispatch_type});
    } catch (const std::exception&) {
        if (dispatch_type == tt::tt_metal::DispatchCoreType::WORKER) {
            throw;
        }
        return MeshDevice::create_unit_mesh(device_id);
    }
}

// Export the scheduler geometry and both physical and virtual worker maps.
void export_topology_json(const MeshDevice& device, int device_id, const std::filesystem::path& path) {
    using json = nlohmann::json;
    const auto& cluster = tt::tt_metal::MetalContext::instance(tt::tt_metal::extract_context_id(&device)).get_cluster();
    const auto& soc = cluster.get_soc_desc(device_id);
    const auto arch = device.arch();
    if (arch != tt::ARCH::WORMHOLE_B0 && arch != tt::ARCH::BLACKHOLE) {
        throw std::runtime_error("research topology export supports only Wormhole B0 and Blackhole");
    }
    const auto name = tt::arch_to_str(arch);
    const auto mask = cluster.get_harvesting_mask(device_id);
    const auto active = device.compute_with_storage_grid_size();
    const auto physical = device.grid_size();
    const auto functional = device.logical_grid_size();
    const auto banks = soc.get_num_dram_views();
    json topology = {
        {"schema_version", 1}, {"name", name}, {"arch", name},
        {"device_signature", fmt::format("{}_{}x{}_{:#x}", name, active.x, active.y, mask)},
        {"physical_device_id", device_id}, {"tensix_harvest_mask", mask},
        {"tensix_harvest_mask_hex", fmt::format("{:#x}", mask)},
        {"physical_h", physical.y}, {"physical_w", physical.x},
        {"functional_logical_h", functional.y}, {"functional_logical_w", functional.x},
        {"active_grid_h", active.y}, {"active_grid_w", active.x}, {"logical_h", active.y}, {"logical_w", active.x},
        {"worker_core_count", soc.get_cores(tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL).size()},
        {"active_worker_core_count", active.x * active.y},
        {"harvested_worker_count", soc.get_harvested_cores(tt::CoreType::TENSIX, tt::CoordSystem::NOC0).size()},
        {"dram_bank_count", banks}, {"dram_bank_coord_system", "physical_noc0"},
        {"logical_to_physical_map_coord_system", "physical_noc0"}, {"logical_to_virtual_noc0_map_coord_system", "virtual_noc0"},
        {"routing_profile", arch == tt::ARCH::BLACKHOLE ? "blackhole_torus_v1" : "wormhole_torus_v1"},
    };
    if (arch == tt::ARCH::BLACKHOLE) {
        topology["dram_harvest_mask"] = soc.harvesting_masks.dram_harvesting_mask;
    }
    for (uint32_t bank = 0; bank < banks; ++bank) {
        json endpoints = json::array();
        for (uint8_t noc = 0; noc < 2; ++noc) {
            const auto translated = soc.get_preferred_worker_core_for_dram_view(bank, noc);
            const auto port = soc.translate_coord_to(
                {translated, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED}, tt::CoordSystem::NOC0);
            endpoints.push_back({port.x, port.y});
        }
        topology["dram_bank_coords"].push_back(endpoints.front());
        topology["dram_banks"].push_back({{"physical_noc0_endpoints", endpoints}});
    }
    for (uint32_t y = 0; y < active.y; ++y) {
        json physical_row = json::array(), virtual_row = json::array();
        for (uint32_t x = 0; x < active.x; ++x) {
            const auto core = soc.get_physical_tensix_core_from_logical({x, y});
            const auto virt = device.worker_core_from_logical_core({x, y});
            physical_row.push_back({core.x, core.y});
            virtual_row.push_back({virt.x, virt.y});
        }
        topology["logical_to_physical_map"].push_back(std::move(physical_row));
        topology["logical_to_virtual_noc0_map"].push_back(std::move(virtual_row));
    }

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << topology.dump(2) << '\n';
    out.close();
}

}  // namespace

// Opens one NPU and exports its harvest-aware scheduler topology.
int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        print_usage(argv[0]);
        return 0;
    }
    if (argc < 2 || argc > 3) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        const int physical_device_id = parse_device_id(argv[1]);
        auto device = open_device(physical_device_id);
        const auto device_ids = device->get_device_ids();
        if (device_ids.size() != 1 || device_ids.front() != physical_device_id) {
            throw std::runtime_error("unit mesh did not open the requested physical device");
        }

        std::filesystem::path output_path = argc == 3 ? argv[2] : "";
        if (output_path.empty()) {
            output_path = std::filesystem::path(RESEARCH_COMMON_SOURCE_DIR) / "results" / "topologies";
        }
        if (output_path.extension() != ".json") {
            output_path /= "device-" + std::to_string(physical_device_id) + ".json";
        }
        export_topology_json(*device, physical_device_id, output_path);
        device->close();

        std::cout << "Exported topology to " << std::filesystem::absolute(output_path) << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
