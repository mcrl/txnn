#pragma once

#include "research/attention_prefill/kernel/optimized_attention_prefill_device_operation.hpp"

namespace ttnn::experimental::prim::prefill_placement {

struct Header {
    uint32_t batch, query_heads, kv_heads, sequence, head_dim, q_chunk, k_chunk;
    uint32_t banks, bank_chunks, phases, group_count, width;
    std::vector<uint8_t> query_order;
};

struct Group {
    std::vector<CoreCoord> lanes;
    uint32_t q_start = 0;
    uint32_t q_count = 0;
    CoreCoord sender{0, 0};
    uint32_t multicast_encoding = 0;
    std::vector<uint32_t> read_routes;
};

// Read the placement header shared by shape inference and kernel setup.
Header read_header(const std::vector<uint32_t>& words);

// Decode work ranges, workers and NoC routes against the live device.
std::vector<Group> read_groups(
    const Header& plan, const std::vector<uint32_t>& words, const tt::tt_metal::IDevice* device,
    const OptimizedAttentionPrefillDeviceOperation::tensor_args_t& tensors, bool head_record = false);

// Configure the participating cores and data movers for the planned bank chunk reads.
void configure(tt::tt_metal::ProgramDescriptor& descriptor, const Header& plan, const std::vector<Group>& groups);

}  // namespace ttnn::experimental::prim::prefill_placement
