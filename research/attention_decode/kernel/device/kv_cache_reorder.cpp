#include <algorithm>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"
#include "research/attention_prefill/kernel/device/producer_kv_layout.hpp"

constexpr uint32_t cb_scratch = tt::CBIndex::c_0;
constexpr uint32_t tiles_per_page = 8;

// Fills selected tiled prefixes and zeros all other logical work items only for a new cache.
void kernel_main() {
    constexpr uint32_t kv_heads = get_compile_time_arg_val(0);
    constexpr uint32_t sequence_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t dim_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t bank_count = get_compile_time_arg_val(3);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr bool initialize_output = get_compile_time_arg_val(6) == 1;
    constexpr uint32_t key_layout_words = get_compile_time_arg_val(7);
    constexpr uint32_t extra_slots = get_compile_time_arg_val(8);
    constexpr uint32_t packed_page_bytes = tiles_per_page * tile_bytes;
    // Each bank-local read fits the selected architecture's burst limit and the scratch page.
#ifdef ARCH_WORMHOLE
    constexpr uint32_t read_limit = 4096;
#else
    constexpr uint32_t read_limit = NOC_MAX_BURST_SIZE;
#endif
    constexpr uint32_t read_tiles = std::min<uint32_t>(tiles_per_page, read_limit / tile_bytes);
    constexpr uint32_t max_read_bytes = read_tiles * tile_bytes;
    constexpr uint32_t work_item_pages = 2 * chunk_tiles * dim_tiles / tiles_per_page;
    constexpr auto key_args = TensorAccessorArgs<9>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t selected_batch = get_common_arg_val<uint32_t>(1);
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(2));
    Noc noc;
    const auto output_writer = TensorAccessor(output_args, output_addr);
    CircularBuffer scratch_cb(cb_scratch);
    const uint32_t scratch_addr = scratch_cb.get_write_ptr();
    for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
        const auto* item = packed_kv_layout::item(metadata, ordinal);
        const auto* task = packed_kv_layout::task(metadata, item[0]);
        const uint32_t head = task[1];
        const uint32_t chunk = item[1];
        const uint32_t source_batch = extra_slots ? 0U : selected_batch == UINT32_MAX ? task[0] :
                                      (selected_batch == task[0] ? 0U : UINT32_MAX);
        if (!initialize_output && (source_batch == UINT32_MAX || chunk * chunk_tiles >= sequence_tiles)) {
            continue;
        }
        const uint32_t source_arg = 3 + (extra_slots ? 2 * task[0] : 0);
        const auto key_reader = TensorAccessor(key_args, get_common_arg_val<uint32_t>(source_arg));
        const auto value_reader = TensorAccessor(value_args, get_common_arg_val<uint32_t>(source_arg + 1));
        uint32_t work_item = 0, target_bank = 0, target_slot = 0, reader_noc = 0;
        packed_kv_layout::resolve_work_item(ordinal, metadata, target_bank, target_slot, work_item, reader_noc);
        const NocOptVals noc_options{.vc = (target_bank + target_slot) & 3U};
        for (uint32_t page_in_work_item = 0; page_in_work_item < work_item_pages; ++page_in_work_item) {
            uint32_t valid_lanes = 0;
            for (uint32_t lane = 0; lane < tiles_per_page; ++lane) {
                uint32_t tile_in_work_item = page_in_work_item * tiles_per_page + lane;
                const bool is_key = tile_in_work_item < chunk_tiles * dim_tiles;
                uint32_t sequence_tile;
                uint32_t dim_tile;
                if (is_key) {
                    dim_tile = tile_in_work_item / chunk_tiles;
                    sequence_tile = tile_in_work_item % chunk_tiles;
                } else {
                    tile_in_work_item -= chunk_tiles * dim_tiles;
                    sequence_tile = tile_in_work_item / dim_tiles;
                    dim_tile = tile_in_work_item % dim_tiles;
                }
                if (source_batch == UINT32_MAX || chunk * chunk_tiles + sequence_tile >= sequence_tiles) {
                    if constexpr (initialize_output) {
                        noc.async_write_zeros(scratch_cb, tile_bytes, {.offset_bytes = lane * tile_bytes});
                        valid_lanes |= 1U << lane;
                    }
                    continue;
                }
                uint32_t source_page =
                    ((source_batch * kv_heads + head) * sequence_tiles + chunk * chunk_tiles + sequence_tile) *
                        dim_tiles +
                    dim_tile;
                // Ordinary interleaved K advances one bank-local tile when its row spans all DRAM banks.
                uint32_t bank_run = is_key && dim_tiles == NUM_DRAM_BANKS ? read_tiles : 1;
                if constexpr (key_layout_words != 0) {
                    const auto* k = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                        get_common_arg_addr(5 + 2 * extra_slots));
                    const auto location = is_key ? prefill_kv_page_run<true>(source_page, k)
                                                 : prefill_kv_page_run<false>(source_page, k + key_layout_words);
                    source_page = location.first;
                    bank_run = location.second;
                }
                const uint32_t rows_left = std::min(sequence_tiles - chunk * chunk_tiles, chunk_tiles) - sequence_tile;
                const uint32_t operand_run = is_key ? rows_left : rows_left * dim_tiles - dim_tile;
                const uint32_t run = std::min(std::min(bank_run, operand_run), std::min(read_tiles, tiles_per_page - lane));
                valid_lanes |= ((1U << run) - 1) << lane;
                const CoreLocalMem<uint32_t> destination(scratch_addr + lane * tile_bytes);
                if (is_key) {
                    noc.async_read<NocOptions::CUSTOM_VC, max_read_bytes>(
                        key_reader, destination, run * tile_bytes, {.page_id = source_page}, {}, noc_options);
                } else {
                    noc.async_read<NocOptions::CUSTOM_VC, max_read_bytes>(
                        value_reader, destination, run * tile_bytes, {.page_id = source_page}, {}, noc_options);
                }
                lane += run - 1;
            }
            if constexpr (initialize_output) {
                // WH/BH zero-fill and input reads share the same NoC read completion barrier.
                noc.write_zeros_l1_barrier();
            } else {
                noc.async_read_barrier();
            }
            const uint32_t bank_local_page = work_item * work_item_pages + page_in_work_item;
            const uint32_t output_page = bank_local_page * bank_count + target_bank;
            if (valid_lanes == (1U << tiles_per_page) - 1) {
                noc.async_write<NocOptions::CUSTOM_VC, packed_page_bytes>(
                    CoreLocalMem<uint32_t>(scratch_addr),
                    output_writer,
                    packed_page_bytes,
                    {},
                    {.page_id = output_page},
                    noc_options);
            } else {
                for (uint32_t lane = 0; lane < tiles_per_page; ++lane) {
                    if (valid_lanes & (1U << lane)) {
                        noc.async_write<NocOptions::CUSTOM_VC, tile_bytes>(
                            CoreLocalMem<uint32_t>(scratch_addr + lane * tile_bytes),
                            output_writer,
                            tile_bytes,
                            {},
                            {.page_id = output_page, .offset_bytes = lane * tile_bytes},
                            noc_options);
                    }
                }
            }
            noc.async_write_barrier();
        }
    }
}
