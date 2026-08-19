#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::optimized_gemm::detail {

namespace nb = nanobind;

// Registers the experimental optimized GEMM Python API.
void bind_optimized_gemm(nb::module_& mod);

}  // namespace ttnn::operations::experimental::optimized_gemm::detail
