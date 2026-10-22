#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::optimized_attention::detail {

namespace nb = nanobind;

// Registers the optimized attention decode and cache lifecycle APIs.
void bind_optimized_attention(nb::module_& mod);

}  // namespace ttnn::operations::experimental::optimized_attention::detail
