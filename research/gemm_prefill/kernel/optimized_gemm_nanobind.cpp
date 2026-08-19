#include "research/gemm_prefill/kernel/optimized_gemm_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <variant>

#include "research/gemm_prefill/kernel/optimized_gemm.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config.hpp"

namespace ttnn::operations::experimental::optimized_gemm::detail {

// Select native 2D multicast geometry for research without launching a matmul or changing TTNN defaults.
ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig prefill_gemm_2d_program_config(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    const tt::tt_metal::CoreCoord& core_grid,
    const tt::tt_metal::DataType output_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config) {
    TT_FATAL(core_grid.x > 0 && core_grid.y > 0, "Prefill GEMM requires a nonempty core grid");
    auto program = ttnn::operations::matmul::create_simple_matmul_program_config(
        input_tensor_a, input_tensor_b, false, false, 0, compute_kernel_config, core_grid,
        tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG, output_dtype, /*force_2d_variant=*/true);
    return std::get<ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>(program);
}

// Registers the experimental optimized GEMM Python API.
void bind_optimized_gemm(nb::module_& mod) {
    ttnn::bind_function<"prefill_gemm_2d_program_config", "ttnn.experimental.">(
        mod, "Selects native 2D multicast geometry for unbatched DRAM-interleaved prefill GEMM.",
        &prefill_gemm_2d_program_config,
        nb::arg("input_tensor_a").noconvert(), nb::arg("input_tensor_b").noconvert(), nb::kw_only(),
        nb::arg("core_grid"), nb::arg("output_dtype"), nb::arg("compute_kernel_config"));
    using Config = ttnn::experimental::detail::OptimizedGemmConfig;
    nb::class_<Config>(mod, "OptimizedGemmPackedConfig")
        .def_ro("matrix_m", &Config::matrix_m)
        .def_ro("matrix_k", &Config::matrix_k)
        .def_ro("matrix_n", &Config::matrix_n)
        .def_ro("block_m", &Config::block_m)
        .def_ro("block_n", &Config::block_n)
        .def_ro("block_k", &Config::block_k)
        .def_ro("subblock_m", &Config::subblock_m)
        .def_ro("subblock_n", &Config::subblock_n)
        .def_ro("row_slots", &Config::row_slots)
        .def_ro("column_slots", &Config::column_slots)
        .def_ro("predefined", &Config::predefined)
        // Expose the immutable packed schedule identity for runtime records.
        .def_prop_ro("schedule_id", [](const Config& config) { return static_cast<uint32_t>(config.schedule_id); })
        // Resolve the work-grid width needed to invert the packed layout.
        .def_prop_ro("grid_width", [](const Config& config) {
            return ttnn::experimental::detail::get_optimized_gemm_schedule(config.schedule_id).grid_width;
        })
        // Resolve the work-grid height independently of worker placement.
        .def_prop_ro("grid_height", [](const Config& config) {
            return ttnn::experimental::detail::get_optimized_gemm_schedule(config.schedule_id).grid_height;
        })
        // Return ordered logical workers independently of the packed work-grid coordinates.
        .def_prop_ro("worker_cores", [](const Config& config) {
            const auto& schedule = ttnn::experimental::detail::get_optimized_gemm_schedule(config.schedule_id);
            std::vector<tt::tt_metal::CoreCoord> cores;
            for (uint32_t y = 0; y < schedule.grid_height; ++y) {
                for (uint32_t x = 0; x < schedule.grid_width; ++x) {
                    cores.push_back(ttnn::experimental::detail::optimized_gemm_worker_core(schedule, x, y));
                }
            }
            return cores;
        });
    nb::class_<ttnn::experimental::OptimizedGemmPackedTensor>(mod, "OptimizedGemmPackedTensor")
        .def_prop_ro("tensor", &ttnn::experimental::OptimizedGemmPackedTensor::tensor, nb::rv_policy::copy)
        .def_prop_ro("config", &ttnn::experimental::OptimizedGemmPackedTensor::config, nb::rv_policy::copy);

    ttnn::bind_function<"optimized_gemm_prepare_b", "ttnn.experimental.">(
        mod, "Packs B using activation metadata without allocating ordinary A.",
        &ttnn::experimental::optimized_gemm_prepare_b,
        nb::arg("input_shape"), nb::arg("input_dtype"), nb::arg("input_tensor_b").noconvert(),
        nb::kw_only(), nb::arg("program_config").noconvert(),
        nb::arg("output_dtype") = nb::none(), nb::arg("fp32_dest_acc_en").noconvert() = false);
    ttnn::bind_function<"optimized_gemm_allocate_b", "ttnn.experimental.">(
        mod, "Allocates packed B for a producer on the device weight's mesh.",
        &ttnn::experimental::optimized_gemm_allocate_b,
        nb::arg("input_shape"), nb::arg("input_dtype").noconvert(), nb::arg("weight_shape"),
        nb::arg("device_weight").noconvert(), nb::kw_only(), nb::arg("program_config").noconvert(),
        nb::arg("output_dtype") = nb::none(), nb::arg("fp32_dest_acc_en").noconvert() = false);
    ttnn::bind_function<"optimized_gemm_allocate_a", "ttnn.experimental.">(
        mod, "Allocates packed A for a neighboring producer.", &ttnn::experimental::optimized_gemm_allocate_a,
        nb::arg("packed_b").noconvert());
    ttnn::bind_function<"optimized_gemm_logical_view", "ttnn.experimental.">(
        mod, "Aliases packed storage with logical TILE metadata; requires a packed-aware consumer.",
        &ttnn::experimental::optimized_gemm_logical_view, nb::arg("packed").noconvert());
    ttnn::bind_function<"optimized_gemm_silu_mul_pack_a", "ttnn.experimental.">(
        mod, "Applies SiLU and multiplication directly between packed C and packed A.",
        &ttnn::experimental::optimized_gemm_silu_mul_pack_a,
        nb::arg("gate_c").noconvert(), nb::arg("up_c").noconvert(), nb::arg("target_b").noconvert());

    ttnn::bind_function<"optimized_gemm_pack_input", "ttnn.experimental.">(
        mod,
        "Packs two standard TILE tensors into the selected Wormhole B0 or Blackhole schedule layout.",
        &ttnn::experimental::optimized_gemm_pack_input,
        nb::arg("input_tensor_a").noconvert(),
        nb::arg("input_tensor_b").noconvert(),
        nb::kw_only(),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("fp32_dest_acc_en").noconvert() = false);

    ttnn::bind_function<"optimized_gemm_pack_b", "ttnn.experimental.">(
        mod,
        "Packs only B using the validated standard operands and program config.",
        &ttnn::experimental::optimized_gemm_pack_b,
        nb::arg("input_tensor_a").noconvert(),
        nb::arg("input_tensor_b").noconvert(),
        nb::kw_only(),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("program_config") = nb::none(),
        nb::arg("fp32_dest_acc_en").noconvert() = false);

    ttnn::bind_function<"optimized_gemm_pack_a", "ttnn.experimental.">(
        mod,
        "Packs a same-shape A tensor using an already packed B tensor's schedule layout.",
        &ttnn::experimental::optimized_gemm_pack_a,
        nb::arg("input_tensor_a").noconvert(),
        nb::arg("packed_b").noconvert());

    using Packed = ttnn::experimental::OptimizedGemmPackedTensor;
    using PackedGemm = Packed (*)(
        const Packed&, const Packed&, std::optional<tt::tt_metal::MathFidelity>, uint32_t, bool, bool);
    using ResidentGemm = ttnn::Tensor (*)(
        const ttnn::Tensor&, const Packed&, const tt::tt_metal::MemoryConfig&,
        std::optional<tt::tt_metal::MathFidelity>, uint32_t, bool);
    ttnn::bind_function<"optimized_gemm", "ttnn.experimental.">(
        mod, "Multiplies packed DRAM operands, or resident L1 activation shards and packed B into L1 output shards.",
        ttnn::overload_t(
            static_cast<PackedGemm>(&ttnn::experimental::optimized_gemm),
            nb::arg("input_tensor_a").noconvert(), nb::arg("input_tensor_b").noconvert(), nb::kw_only(),
            nb::arg("math_fidelity") = nb::none(), nb::arg("input_cb_blocks") = 2,
            nb::arg("enable_input_read_lookahead") = false,
            nb::arg("predefined") = true),
        ttnn::overload_t(
            static_cast<ResidentGemm>(&ttnn::experimental::optimized_gemm),
            nb::arg("input_tensor_a").noconvert(), nb::arg("input_tensor_b").noconvert(), nb::kw_only(),
            nb::arg("output_memory_config").noconvert(), nb::arg("math_fidelity") = nb::none(),
            nb::arg("input_cb_blocks") = 2, nb::arg("enable_input_read_lookahead") = false));

    ttnn::bind_function<"optimized_gemm_unpack_output", "ttnn.experimental.">(
        mod,
        "Restores an opaque packed GEMM output to a standard TILE tensor.",
        &ttnn::experimental::optimized_gemm_unpack_output,
        nb::arg("output_tensor").noconvert());
}

}  // namespace ttnn::operations::experimental::optimized_gemm::detail
