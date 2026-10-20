#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"

constexpr uint32_t cb_scratch = tt::CBIndex::c_0;
constexpr uint32_t cb_input = tt::CBIndex::c_1;
constexpr uint32_t cb_control = tt::CBIndex::c_2;
constexpr uint32_t cb_converted = tt::CBIndex::c_16;

// Writes the owned K/V token and head range into the worker's packed work items.
void kernel_main() {
    constexpr uint32_t dim_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t capacity_chunks = get_compile_time_arg_val(1);
    constexpr uint32_t position_page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t chunk_tokens = get_compile_time_arg_val(3);
    constexpr uint32_t update_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t input_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t head_tiles = get_compile_time_arg_val(6);
    constexpr bool convert_input = input_tile_bytes != update_tile_bytes;
    constexpr bool bfp8 = update_tile_bytes == 1088;
    constexpr uint32_t update_line_bytes = bfp8 ? 16 : 32;
    constexpr uint32_t exponent_bytes = bfp8 ? 64 : 0;
    constexpr uint32_t update_chunk_tiles = chunk_tokens / 32;
    constexpr uint32_t plane_bytes = update_chunk_tiles * dim_tiles * update_tile_bytes;
    constexpr uint32_t work_item_bytes = 2 * plane_bytes;
    constexpr auto key_args = TensorAccessorArgs<7>();
    constexpr auto value_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    const uint32_t packed_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t key_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t value_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t position_addr = get_common_arg_val<uint32_t>(3);
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(4));
    Noc noc;
    const auto key_reader = TensorAccessor(key_args, key_addr);
    const auto value_reader = TensorAccessor(value_args, value_addr);
    const auto position_reader = TensorAccessor(position_args, position_addr);
    const uint32_t scratch = CircularBuffer(cb_scratch).get_write_ptr();
    const uint32_t position_scratch = CircularBuffer(tt::CBIndex::c_3).get_write_ptr();
    noc.async_read(position_reader, CoreLocalMem<uint32_t>(position_scratch), position_page_bytes, {.page_id = 0}, {});
    noc.async_read_barrier();
    const auto* positions = reinterpret_cast<const volatile uint32_t*>(position_scratch);
    if constexpr (convert_input) {
        uint32_t active_items = 0;
        for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
            const auto* item = packed_kv_layout::item(metadata, ordinal);
            const auto* task = packed_kv_layout::task(metadata, item[0]);
            const uint32_t position = positions[task[0]];
            active_items += position < capacity_chunks * chunk_tokens && item[1] == position / chunk_tokens;
        }
        CircularBuffer control(cb_control);
        control.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control.get_write_ptr()) = active_items * 2 * dim_tiles;
        control.push_back(1);
    }
    for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
        const auto* item = packed_kv_layout::item(metadata, ordinal);
        const auto* task = packed_kv_layout::task(metadata, item[0]);
        const uint32_t batch = task[0];
        const uint32_t head = task[1];
        const uint32_t position = positions[batch];
        if (position >= capacity_chunks * chunk_tokens || item[1] != position / chunk_tokens) {
            continue;
        }
        const uint32_t sequence_tile = position / 32 % update_chunk_tiles;
        const uint32_t destination_row = packed_kv_layout::tile_face_row(position % 32);
        const uint32_t first_page = (batch * head_tiles + head / 32) * dim_tiles;
        const uint32_t source_row = packed_kv_layout::tile_face_row(head % 32);
        const NocOptVals noc_options{.vc = 0};
        uint32_t work_item = 0, target_bank = 0, target_slot = 0, reader_noc = 0;
        packed_kv_layout::resolve_work_item(ordinal, metadata, target_bank, target_slot, work_item, reader_noc);
        const uint32_t work_item_vc = (target_bank + target_slot) & 3U;
        const uint32_t work_item_address = packed_addr + work_item * work_item_bytes;
        for (uint32_t dim_tile = 0; dim_tile < dim_tiles; ++dim_tile) {
            const uint32_t source_page = first_page + dim_tile;
            uint32_t input_address = scratch;
            if constexpr (convert_input) {
                CircularBuffer(cb_input).reserve_back(2);
                input_address = CircularBuffer(cb_input).get_write_ptr();
            }
            noc.async_read<NocOptions::CUSTOM_VC, input_tile_bytes>(
                key_reader,
                CoreLocalMem<uint32_t>(input_address),
                input_tile_bytes,
                {.page_id = source_page},
                {},
                noc_options);
            noc.async_read<NocOptions::CUSTOM_VC, input_tile_bytes>(
                value_reader,
                CoreLocalMem<uint32_t>(input_address + input_tile_bytes),
                input_tile_bytes,
                {.page_id = source_page},
                {},
                noc_options);
            noc.async_read_barrier();
            uint32_t packed_input_address = input_address;
            if constexpr (convert_input) {
                CircularBuffer(cb_input).push_back(2);
                CircularBuffer(cb_converted).wait_front(2);
                packed_input_address = CircularBuffer(cb_converted).get_read_ptr();
            }

            const uint32_t key_address =
                work_item_address + (dim_tile * update_chunk_tiles + sequence_tile) * update_tile_bytes;
            const uint32_t value_address =
                work_item_address + plane_bytes + (sequence_tile * dim_tiles + dim_tile) * update_tile_bytes;
            const uint32_t key_exponent_scratch = scratch + 2 * update_tile_bytes;
            const uint32_t value_exponent_scratch = key_exponent_scratch + exponent_bytes;
            if constexpr (bfp8) {
                // Preserve neighboring token exponents; narrow DRAM writes can modify adjacent bytes on Wormhole.
                noc_async_read<exponent_bytes>(
                    get_noc_addr_from_bank_id<true>(target_bank, key_address),
                    key_exponent_scratch,
                    exponent_bytes);
                noc_async_read<exponent_bytes>(
                    get_noc_addr_from_bank_id<true>(target_bank, value_address),
                    value_exponent_scratch,
                    exponent_bytes);
                noc_async_read_barrier();
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t source_exponent = source_row + face * 16;
                const uint32_t destination_exponent = destination_row + face * 16;
                const uint32_t source_face_offset = exponent_bytes + source_exponent * update_line_bytes;
                const uint32_t destination_face_offset = exponent_bytes + destination_exponent * update_line_bytes;
                noc_async_write<update_line_bytes>(
                    packed_input_address + source_face_offset,
                    get_noc_addr_from_bank_id<true>(
                        target_bank, key_address + destination_face_offset),
                    update_line_bytes,
                    noc_index,
                    work_item_vc);
                noc_async_write<update_line_bytes>(
                    packed_input_address + update_tile_bytes + source_face_offset,
                    get_noc_addr_from_bank_id<true>(
                        target_bank, value_address + destination_face_offset),
                    update_line_bytes,
                    noc_index,
                    work_item_vc);
                if constexpr (bfp8) {
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(key_exponent_scratch + destination_exponent) =
                        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(packed_input_address + source_exponent);
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(value_exponent_scratch + destination_exponent) =
                        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                            packed_input_address + update_tile_bytes + source_exponent);
                }
            }
            if constexpr (bfp8) {
                noc_async_write<exponent_bytes>(
                    key_exponent_scratch,
                    get_noc_addr_from_bank_id<true>(target_bank, key_address),
                    exponent_bytes,
                    noc_index,
                    work_item_vc);
                noc_async_write<exponent_bytes>(
                    value_exponent_scratch,
                    get_noc_addr_from_bank_id<true>(target_bank, value_address),
                    exponent_bytes,
                    noc_index,
                    work_item_vc);
                noc_async_writes_flushed();
            }
            noc_async_write_barrier();
            if constexpr (convert_input) {
                CircularBuffer(cb_converted).pop_front(2);
            }
        }
    }
}
