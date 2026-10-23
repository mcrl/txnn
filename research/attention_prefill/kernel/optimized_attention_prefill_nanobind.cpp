#include "research/attention_prefill/kernel/optimized_attention_prefill_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "research/attention_prefill/kernel/optimized_attention_prefill.hpp"
#include "research/attention_prefill/kernel/producer_kv_layout.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::optimized_attention_prefill::detail {

// Registers the optimized causal prefill Attention operation.
void bind_optimized_attention_prefill(nb::module_& mod) {
    mod.def("prefill_kv_layouts", [](const ttnn::experimental::prefill_kv::DeviceLayouts& layouts,
                                      const Tensor& packed, uint32_t streams, uint32_t rows, uint32_t cols) {
        ttnn::experimental::prefill_kv::DeviceLayouts result;
        auto* mesh = packed.device();
        TT_FATAL(mesh != nullptr, "Packed prefill pages require an allocated device tensor");
        for (const auto& coord : MeshCoordinateRange(mesh->shape())) {
            result.emplace(mesh->get_device(coord)->id(), ttnn::experimental::prefill_kv::producer_layout(
                layouts, packed, coord, streams, rows, cols, packed.dtype()));
        }
        return result;
    }, "Validate and pack each rank's prefill page origins for kernel descriptors.");
    ttnn::bind_function<"optimized_rotary_embedding_prefill", "ttnn.experimental.">(
        mod, "Returns ordinary rotated heads in the destination dtype and also writes the packed destination.",
        &ttnn::experimental::optimized_rotary_embedding_prefill,
        nb::arg("heads").noconvert(), nb::arg("cos").noconvert(), nb::arg("sin").noconvert(),
        nb::arg("packed").noconvert(), nb::arg("device_layouts"), nb::kw_only(),
        nb::arg("transformation_mat") = std::nullopt, nb::arg("compute_kernel_config") = std::nullopt,
        nb::arg("transpose_tiles") = true);
    ttnn::bind_function<"optimized_rotary_embedding_prefill_packed", "ttnn.experimental.">(
        mod, "Writes only the packed destination and returns a head-shaped view for the Attention descriptor.",
        &ttnn::experimental::optimized_rotary_embedding_prefill_packed,
        nb::arg("heads").noconvert(), nb::arg("cos").noconvert(), nb::arg("sin").noconvert(),
        nb::arg("packed").noconvert(), nb::arg("device_layouts"), nb::kw_only(),
        nb::arg("transformation_mat") = std::nullopt, nb::arg("compute_kernel_config") = std::nullopt,
        nb::arg("transpose_tiles") = true);
    ttnn::bind_function<"optimized_attention_prefill", "ttnn.experimental.">(
        mod,
        "Runs causal attention on Q and bank-packed K/V prepared for placement_plan. "
        "With head_record=True, query supplies the logical shape and both key and value must be the combined Q/K/V record. "
        "device_placement_plans can supply one plan per physical chip, each with its own chunks. "
        "Chunk arguments describe the representative placement_plan. Output dtype defaults to Q's dtype.",
        &ttnn::experimental::optimized_attention_prefill,
        nb::arg("query").noconvert(),
        nb::arg("key").noconvert(),
        nb::arg("value").noconvert(),
        nb::kw_only(),
        nb::arg("q_chunk_size") = std::nullopt,
        nb::arg("k_chunk_size") = std::nullopt,
        nb::arg("scale") = std::nullopt,
        nb::arg("compute_kernel_config") = std::nullopt,
        nb::arg("output_dtype") = std::nullopt,
        nb::arg("exp_approx_mode") = true,
        nb::arg("placement_plan"), nb::arg("head_record") = false,
        nb::arg("device_placement_plans") = ttnn::experimental::PrefillDevicePlacementPlans{});
    ttnn::bind_function<"optimized_attention_prefill_packed", "ttnn.experimental.">(
        mod, "Writes SDPA output [B,Hq,S,D] directly to the target GEMM packed A of shape [B*S,Hq*D]. "
             "With head_record=True, key and value must be the same resident Q/K/V record. "
             "device_placement_plans maps physical chip IDs to their packed-input placements.",
        &ttnn::experimental::optimized_attention_prefill_packed,
        nb::arg("query").noconvert(), nb::arg("key").noconvert(), nb::arg("value").noconvert(),
        nb::arg("target_b").noconvert(), nb::kw_only(), nb::arg("q_chunk_size") = std::nullopt,
        nb::arg("k_chunk_size") = std::nullopt, nb::arg("scale") = std::nullopt,
        nb::arg("compute_kernel_config") = std::nullopt, nb::arg("exp_approx_mode") = true,
        nb::arg("placement_plan"), nb::arg("head_record") = false,
        nb::arg("device_placement_plans") = ttnn::experimental::PrefillDevicePlacementPlans{});
    ttnn::bind_function<"optimized_split_qkv", "ttnn.experimental.">(
        mod, "Returns tiled Q/K/V and writes packed_v. With packed_v_only=True the third output is packed_v.",
        &ttnn::experimental::optimized_split_qkv, nb::arg("input").noconvert(), nb::arg("packed_v").noconvert(),
        nb::kw_only(), nb::arg("num_heads"), nb::arg("num_kv_heads"), nb::arg("device_packing"),
        nb::arg("packed_v_only") = false);
    ttnn::bind_function<"optimized_qkv_head", "ttnn.experimental.">(
        mod, "Reads batch-major GEMM rows into heads. Optional RMSNorm and Meta RoPE can share the program. "
             "rotary_destination receives rotated heads in the planned layout. packed_v_only writes just packed V.",
        &ttnn::experimental::optimized_qkv_head, nb::arg("packed_c").noconvert(), nb::kw_only(),
        nb::arg("num_heads"), nb::arg("head_dim"), nb::arg("column_offset"),
        nb::arg("weight") = std::nullopt, nb::arg("epsilon") = 1e-5f,
        nb::arg("compute_kernel_config") = std::nullopt, nb::arg("packed_v") = std::nullopt,
        nb::arg("device_packing") = std::map<uint32_t, std::vector<uint32_t>>{}, nb::arg("packed_v_only") = false,
        nb::arg("batch_size") = 1, nb::arg("rotary_tables") = std::vector<Tensor>{},
        nb::arg("rotary_destination") = std::nullopt, nb::arg("transpose_rotary") = false);
}

}  // namespace ttnn::operations::experimental::optimized_attention_prefill::detail
