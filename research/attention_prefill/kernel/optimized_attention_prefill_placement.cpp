#include "research/attention_prefill/kernel/optimized_attention_prefill_placement.hpp"

#include <algorithm>
#include <array>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>

namespace ttnn::experimental::prim::prefill_placement {

using namespace tt::tt_metal;

constexpr size_t header_words = 14;

// Decode the placement dimensions and the group width used by the packed K/V reader.
Header read_header(const std::vector<uint32_t>& words) {
    // Version 3 reserves word 12 for the former root barrier flag.
    TT_FATAL(words.size() >= header_words && (words[0] == 3 || words[0] == 4) && words[12] <= 1,
             "invalid prefill placement plan header");
    Header plan{words[1], words[2], words[3], words[4], words[5], words[6], words[7],
                words[8], words[9], words[10], words[11], words[13], {}};
    if (words[0] == 4) {
        TT_FATAL(plan.q_chunk && plan.k_chunk && plan.sequence && plan.sequence % plan.q_chunk == 0 &&
                 plan.sequence % plan.k_chunk == 0, "query-order placement requires whole Q and K chunks");
        const uint32_t count = plan.sequence / plan.q_chunk;
        TT_FATAL(count <= 256 && words.size() >= header_words + count, "invalid prefill query-order length");
        std::array<bool, 256> seen{};
        for (size_t i = header_words; i < header_words + count; ++i) {
            const auto q = words[i];
            TT_FATAL(q < count && !seen[q], "prefill query order must permute one head");
            seen[q] = true;
            plan.query_order.push_back(static_cast<uint8_t>(q));
        }
    }
    TT_FATAL(plan.kv_heads && plan.query_heads && plan.query_heads % plan.kv_heads == 0, "invalid prefill plan GQA ratio");
    TT_FATAL(plan.width && (plan.query_heads / plan.kv_heads) % plan.width == 0,
             "multicast width must divide the logical GQA ratio");
    return plan;
}

// Decode logical groups and validate each multicast rectangle against the live worker mapping.
std::vector<Group> read_groups(
    const Header& plan, const std::vector<uint32_t>& words, const IDevice* device,
    const OptimizedAttentionPrefillDeviceOperation::tensor_args_t& tensors, bool head_record) {
    const uint32_t subgroups_per_head = plan.query_heads / plan.kv_heads / plan.width;
    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(plan.banks == device->allocator()->get_num_banks(BufferType::DRAM) &&
             plan.bank_chunks > 0 && plan.bank_chunks <= plan.banks && plan.phases > 0 &&
             plan.group_count > 0 && plan.group_count <= grid.x * grid.y / plan.width,
             "invalid prefill plan bank, bank chunk, phase or group count");
    const uint32_t extent = tensors.q.padded_shape()[2];
    const uint32_t q_chunks = extent / plan.q_chunk, k_chunks = extent / plan.k_chunk;
    const uint32_t block_tiles = (plan.k_chunk / 32) * (plan.head_dim / 32);
    const uint32_t pages_per_head = k_chunks * tt::div_up(block_tiles, plan.bank_chunks);
    const uint32_t total_work = plan.batch * (plan.query_heads / plan.width) * q_chunks;
    std::vector<Group> groups;
    std::vector<std::pair<uint32_t, uint32_t>> intervals;
    size_t pos = header_words + plan.query_order.size();
    for (uint32_t g = 0; g < plan.group_count; ++g) {
        TT_FATAL(words.size() - pos >= 7 + 2 * plan.width, "truncated prefill group");
        auto& group = groups.emplace_back();
        group.q_start = words[pos++];
        group.q_count = words[pos++];
        const auto mcast_noc = words[pos++];
        const CoreRange receivers = plan.width == 1 ? CoreRange({0, 0}) :
            CoreRange({words[pos], words[pos + 1]}, {words[pos + 2], words[pos + 3]});
        pos += 4;
        TT_FATAL(group.q_start < total_work && group.q_count > 0 && group.q_count <= total_work - group.q_start &&
                 mcast_noc < 2, "invalid prefill group work or multicast plane");
        const uint32_t end = group.q_start + group.q_count;
        intervals.emplace_back(group.q_start, end);
        for (uint32_t i = 0; i < plan.width; ++i) {
            CoreCoord core{words[pos], words[pos + 1]};
            pos += 2;
            TT_FATAL(core.x < grid.x && core.y < grid.y, "prefill lane exceeds live worker grid");
            group.lanes.push_back(core);
            const auto xy = device->worker_core_from_logical_core(core);
            if (i == 0) {
                group.sender = xy;
            } else {
                TT_FATAL(receivers.contains(xy), "prefill receiver falls outside its live multicast rectangle");
            }
        }
        if (plan.width > 1) {
            TT_FATAL(receivers.size() == plan.width - 1 + receivers.contains(group.sender),
                     "prefill rectangle contains an unassigned receiver");
            group.multicast_encoding = device->get_noc_multicast_encoding(mcast_noc, receivers);
        }
        const uint32_t first_stream = group.q_start / q_chunks / subgroups_per_head;
        const uint32_t last_stream = (end - 1) / q_chunks / subgroups_per_head;
        // The Tensix kernel configuration accepts 4096 words, including two reserved watcher words.
        TT_FATAL(head_record || 11 + 8ull * plan.bank_chunks * (last_stream - first_stream + 1) <= 4094,
                 "planned prefill bank chunk routes exceed the Tensix reader runtime argument limit");
        group.read_routes = {mcast_noc, first_stream};
        for (uint32_t stream = first_stream; stream <= last_stream; ++stream) {
            for (auto* buffer : {tensors.k.buffer(), tensors.v.buffer()}) {
                uint32_t previous = 0;
                std::vector<std::array<uint32_t, 5>> routes;
                for (uint32_t j = 0; j < plan.bank_chunks; ++j) {
                    TT_FATAL(words.size() - pos >= 4, "truncated prefill bank chunk route");
                    const uint32_t bank = words[pos], base = words[pos + 1], noc = words[pos + 2], phase = words[pos + 3];
                    const uint64_t last_page = (uint64_t(base) + pages_per_head - 1) * plan.banks + bank;
                    TT_FATAL(bank < plan.banks && (!j || previous < bank) && (head_record || last_page < buffer->num_pages()) &&
                             noc < 2 && phase < plan.phases, "invalid prefill bank chunk route or backing storage");
                    if (!head_record) {
                        routes.push_back({phase, j, bank, base, noc});
                    }
                    pos += 4;
                    previous = bank;
                }
                // Emit the reader's issue order once, using the original bank chunk index for the CB offset.
                std::sort(routes.begin(), routes.end());
                for (const auto& [phase, bank_chunk, bank, base, noc] : routes) {
                    group.read_routes.insert(group.read_routes.end(), {bank, base, noc, bank_chunk});
                }
            }
        }
    }
    TT_FATAL(pos == words.size(), "trailing data in prefill plan");
    std::sort(intervals.begin(), intervals.end());
    uint32_t end = 0;
    for (const auto& [begin, next] : intervals) {
        TT_FATAL(begin == end, "prefill group work overlaps or skips a query block");
        end = next;
    }
    TT_FATAL(end == total_work, "prefill group work misses the final query blocks");
    return groups;
}

// Apply the placement plan to the shared SDPA program descriptor.
void configure(ProgramDescriptor& descriptor, const Header& plan, const std::vector<Group>& groups) {
    std::vector<CoreCoord> workers;
    for (const auto& group : groups) {
        workers.insert(workers.end(), group.lanes.begin(), group.lanes.end());
    }
    const CoreRangeSet all_cores{ttsl::Span<const CoreCoord>(workers)};
    std::string query_order;
    TT_FATAL(plan.query_order.empty() || descriptor.kernels[0].compile_time_args[28] == 1,
             "query-order placement requires streaming prefill Attention");
    for (auto q : plan.query_order) {
        if (!query_order.empty()) {
            query_order += ',';
        }
        query_order += std::to_string(q);
    }
    for (auto& kernel : descriptor.kernels) {
        kernel.core_ranges = all_cores;
        if (!query_order.empty()) {
            kernel.defines.emplace_back("PREFILL_QUERY_ORDER", query_order);
        }
    }
    for (auto& cb : descriptor.cbs) {
        cb.core_ranges = all_cores;
    }
    descriptor.kernels[1].compile_time_args[14] = workers.size();
    descriptor.kernels[2].compile_time_args[22] = workers.size();
    auto& reader = descriptor.kernels[0];
    reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};
    descriptor.kernels[1].config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};
    reader.defines.emplace_back("PLAN_BANK_CHUNKS", std::to_string(plan.bank_chunks));
}

}  // namespace ttnn::experimental::prim::prefill_placement
