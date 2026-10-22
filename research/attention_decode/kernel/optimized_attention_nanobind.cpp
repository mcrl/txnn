#include "research/attention_decode/kernel/optimized_attention_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "research/attention_decode/kernel/optimized_attention_config.hpp"
#include "research/attention_decode/kernel/optimized_attention_decode.hpp"
#include "research/attention_decode/kernel/optimized_attention_kv_cache.hpp"
#include "research/attention_decode/kernel/optimized_attention_program_config.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::optimized_attention::detail {

// Reuse the C++ packed-cache geometry for Python's allocation and zero-fill path.
static std::array<uint64_t, 2> packed_kv_geometry(
    const ttnn::experimental::OptimizedAttentionProgramConfig& config,
    uint32_t head_dim, DataType dtype) {
    using namespace ttnn::experimental::prim::optimized_attention_config;
    return {packed_kv_pages(config, head_dim / tt::constants::TILE_WIDTH), kv_page_bytes(dtype)};
}

// Fill the optional Python argument from the plan before calling the native API.
static Tensor decode_with_plan_capacity(
    const Tensor& query, const Tensor& packed_kv, std::optional<uint32_t> sequence_length,
    const ttnn::experimental::OptimizedAttentionProgramConfig& program_config, uint32_t kv_heads,
    const std::optional<Tensor>& current_position, std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    bool fp32_dest_acc_en, std::optional<DataType> output_dtype, bool exp_approx_mode, bool concat_heads) {
    return ttnn::experimental::optimized_attention_decode(
        query, packed_kv, sequence_length.value_or(program_config.capacity()), program_config, kv_heads,
        current_position, math_fidelity, fp32_dest_acc_en, output_dtype, exp_approx_mode, concat_heads);
}

// Registers the optimized attention decode and cache lifecycle APIs.
void bind_optimized_attention(nb::module_& mod) {
    using ReductionChildConfig = ttnn::experimental::OptimizedAttentionReductionChildConfig;
    using ChunkRunConfig = ttnn::experimental::OptimizedAttentionChunkRunConfig;
    using OutputTaskConfig = ttnn::experimental::OptimizedAttentionOutputTaskConfig;
    using BankSegmentConfig = ttnn::experimental::OptimizedAttentionBankSegmentConfig;
    using WorkerConfig = ttnn::experimental::OptimizedAttentionWorkerConfig;
    using DeviceWorkers = ttnn::experimental::OptimizedAttentionDeviceWorkers;
    using ProgramConfig = ttnn::experimental::OptimizedAttentionProgramConfig;

    nb::class_<ReductionChildConfig>(mod, "OptimizedAttentionReductionChildConfig")
        .def(nb::init<>())
        .def(nb::init<uint32_t, uint32_t>(), nb::kw_only(), nb::arg("worker_id"), nb::arg("shard_id"))
        .def_ro("worker_id", &ReductionChildConfig::worker_id)
        .def_ro("shard_id", &ReductionChildConfig::shard_id);

    nb::class_<ChunkRunConfig>(mod, "OptimizedAttentionChunkRunConfig")
        .def(nb::init<uint32_t, uint32_t, uint32_t>(), nb::kw_only(),
             nb::arg("first_work"), nb::arg("work_stride"), nb::arg("work_count"))
        .def_ro("first_work", &ChunkRunConfig::first_work)
        .def_ro("work_stride", &ChunkRunConfig::work_stride)
        .def_ro("work_count", &ChunkRunConfig::work_count);

    nb::class_<OutputTaskConfig>(mod, "OptimizedAttentionOutputTaskConfig")
        .def(nb::init<
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                 std::array<ReductionChildConfig, ttnn::experimental::optimized_attention_max_reduction_rounds>,
                 std::vector<ChunkRunConfig>>(),
             nb::kw_only(), nb::arg("batch"), nb::arg("kv_head"), nb::arg("work_count"),
             nb::arg("shard_id"), nb::arg("group_size"), nb::arg("mailbox_slot"),
             nb::arg("parent_mailbox_slot"), nb::arg("parent_worker_id"), nb::arg("send_round"),
             nb::arg("active_rounds"), nb::arg("children"), nb::arg("chunk_runs"))
        .def_ro("batch", &OutputTaskConfig::batch)
        .def_ro("kv_head", &OutputTaskConfig::kv_head)
        .def_ro("work_count", &OutputTaskConfig::work_count)
        .def_ro("shard_id", &OutputTaskConfig::shard_id)
        .def_ro("group_size", &OutputTaskConfig::group_size)
        .def_ro("mailbox_slot", &OutputTaskConfig::mailbox_slot)
        .def_ro("parent_mailbox_slot", &OutputTaskConfig::parent_mailbox_slot)
        .def_ro("parent_worker_id", &OutputTaskConfig::parent_worker_id)
        .def_ro("send_round", &OutputTaskConfig::send_round)
        .def_ro("active_rounds", &OutputTaskConfig::active_rounds)
        .def_ro("children", &OutputTaskConfig::children)
        .def_ro("chunk_runs", &OutputTaskConfig::chunk_runs);

    nb::class_<BankSegmentConfig>(mod, "OptimizedAttentionBankSegmentConfig")
        .def(nb::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(), nb::kw_only(),
             nb::arg("work_item_count"), nb::arg("bank"), nb::arg("bank_slot"),
             nb::arg("work_item_base"), nb::arg("reader_noc"), nb::arg("bank_items_per_cycle"))
        .def_ro("work_item_count", &BankSegmentConfig::work_item_count)
        .def_ro("bank", &BankSegmentConfig::bank)
        .def_ro("bank_slot", &BankSegmentConfig::bank_slot)
        .def_ro("work_item_base", &BankSegmentConfig::work_item_base)
        .def_ro("reader_noc", &BankSegmentConfig::reader_noc)
        .def_ro("bank_items_per_cycle", &BankSegmentConfig::bank_items_per_cycle);

    nb::class_<WorkerConfig>(mod, "OptimizedAttentionWorkerConfig")
        .def(
            nb::init<
                tt::tt_metal::CoreCoord,
                tt::tt_metal::NOC,
                uint32_t,
                std::vector<OutputTaskConfig>,
                std::vector<BankSegmentConfig>,
                std::vector<uint32_t>, uint32_t, uint32_t>(),
            nb::kw_only(),
            nb::arg("logical_core"),
            nb::arg("writer_noc"),
            nb::arg("work_item_count"),
            nb::arg("tasks"),
            nb::arg("bank_segments"),
            nb::arg("route_table"),
            nb::arg("route_period"),
            nb::arg("route_words_per_item"))
        .def_ro("logical_core", &WorkerConfig::logical_core)
        .def_ro("writer_noc", &WorkerConfig::writer_noc)
        .def_ro("work_item_count", &WorkerConfig::work_item_count)
        .def_ro("tasks", &WorkerConfig::tasks)
        .def_ro("bank_segments", &WorkerConfig::bank_segments)
        .def_ro("route_table", &WorkerConfig::route_table)
        .def_ro("route_period", &WorkerConfig::route_period)
        .def_ro("route_words_per_item", &WorkerConfig::route_words_per_item);

    nb::class_<DeviceWorkers>(mod, "OptimizedAttentionDeviceWorkers")
        .def(
            nb::init<uint32_t, std::vector<WorkerConfig>>(),
            nb::kw_only(),
            nb::arg("physical_device_id"),
            nb::arg("workers"))
        .def_ro("physical_device_id", &DeviceWorkers::physical_device_id)
        .def_ro("workers", &DeviceWorkers::workers);

    nb::class_<ProgramConfig>(mod, "OptimizedAttentionProgramConfig")
        .def(
            nb::init<
                uint32_t, uint32_t, uint32_t, uint32_t,
                std::vector<WorkerConfig>, uint32_t, std::vector<DeviceWorkers>>(),
            nb::kw_only(),
            nb::arg("bank_count"),
            nb::arg("max_bank_slots"),
            nb::arg("work_units_per_batch"),
            nb::arg("work_items_per_bank"),
            nb::arg("workers"),
            nb::arg("kv_chunk_size") = 128,
            nb::arg("device_workers") = std::vector<DeviceWorkers>{})
        .def_ro("bank_count", &ProgramConfig::bank_count)
        .def_ro("max_bank_slots", &ProgramConfig::max_bank_slots)
        .def_ro("work_units_per_batch", &ProgramConfig::work_units_per_batch)
        .def_ro("work_items_per_bank", &ProgramConfig::work_items_per_bank)
        .def_ro("workers", &ProgramConfig::workers)
        .def_ro("kv_chunk_size", &ProgramConfig::kv_chunk_size)
        .def_ro("device_workers", &ProgramConfig::device_workers);

    mod.attr("OPTIMIZED_ATTENTION_NO_WORKER") = ttnn::experimental::optimized_attention_no_worker;
    mod.def(
        "_optimized_attention_kv_cache_geometry", &packed_kv_geometry,
        nb::arg("program_config"), nb::arg("head_dim"), nb::arg("dtype"));

    ttnn::bind_function<"optimized_attention_decode", "ttnn.experimental.">(
        mod,
        "Runs decode attention with independent BF16/BFP8/BFP4 Q and output over packed BF16/BFP8 KV. "
        "An explicit sequence_length must match the capacity in program_config. "
        "BF16 Q may use height-sharded L1. output_dtype defaults to Q's dtype. "
        "concat_heads writes BF16 output directly to [1,1,32,Hq*D] width-sharded L1 for batch 1 or 32. "
        "Only active batch rows have defined values. "
        "fp32_dest_acc_en defaults to False and exp_approx_mode defaults to True.",
        &decode_with_plan_capacity,
        nb::arg("query").noconvert(),
        nb::arg("packed_kv").noconvert(),
        nb::kw_only(),
        nb::arg("sequence_length") = nb::none(),
        nb::arg("program_config"),
        nb::arg("kv_heads") = 1,
        nb::arg("current_position") = nb::none(),
        nb::arg("math_fidelity") = nb::none(),
        nb::arg("fp32_dest_acc_en") = false,
        nb::arg("output_dtype") = nb::none(),
        nb::arg("exp_approx_mode") = true,
        nb::arg("concat_heads") = false);
    ttnn::bind_function<"optimized_attention_reorder_kv_cache", "ttnn.experimental.">(
        mod,
        "Fills a tile-aligned BF16/BFP8 K/V prefix into a capacity-sized packed cache. "
        "batch_idx fills one destination batch from B=1 inputs. An output_tensor preserves other batches "
        "and the untouched suffix; a new cache's remaining logical work items are zeroed. "
        "Pass source_shape and the producer's key_layout and value_layout to read packed prefill tiles. "
        "For separate B=1 producers, pass slot zero as key/value and every later slot's pair in additional_slot_kv.",
        &ttnn::experimental::optimized_attention_reorder_kv_cache,
        nb::arg("key").noconvert(),
        nb::arg("value").noconvert(),
        nb::kw_only(),
        nb::arg("program_config"),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("batch_idx") = nb::none(),
        nb::arg("source_shape") = nb::none(),
        nb::arg("key_layout") = ttnn::experimental::prefill_kv::DeviceLayouts{},
        nb::arg("value_layout") = ttnn::experimental::prefill_kv::DeviceLayouts{},
        nb::arg("additional_slot_kv") = std::vector<std::array<Tensor, 2>>{});
    ttnn::bind_function<"optimized_attention_update_kv_cache", "ttnn.experimental.">(
        mod,
        "Writes one K/V token per batch into a BF16/BFP8 cache. BF16 inputs may use height-sharded L1 "
        "and are converted inside the update when the cache uses BFP8.",
        &ttnn::experimental::optimized_attention_update_kv_cache,
        nb::arg("packed_kv").noconvert(),
        nb::arg("key").noconvert(),
        nb::arg("value").noconvert(),
        nb::arg("current_position").noconvert(),
        nb::kw_only(),
        nb::arg("program_config"));
}

}  // namespace ttnn::operations::experimental::optimized_attention::detail
