#pragma once

#include <nanobind/nanobind.h>

namespace ttnn::operations::experimental::optimized_attention_prefill::detail {

namespace nb = nanobind;

// Registers the optimized causal prefill Attention operation.
void bind_optimized_attention_prefill(nb::module_& mod);

}  // namespace ttnn::operations::experimental::optimized_attention_prefill::detail
