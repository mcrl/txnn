#pragma once

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"

// A BF16 tile row comprises two 32-byte writes separated by one 16x16 face.
template <typename WriterType>
FORCE_INLINE void write_bf16_face_rows(
    Noc& noc, const WriterType& writer, uint32_t source, uint32_t page, uint32_t row_offset) {
    constexpr uint32_t row_bytes = 32, face_bytes = 16 * row_bytes;
    noc.async_write(CoreLocalMem<uint32_t>(source), writer, row_bytes, {}, {.page_id = page, .offset_bytes = row_offset});
    noc.async_write(CoreLocalMem<uint32_t>(source + face_bytes), writer, row_bytes, {},
                    {.page_id = page, .offset_bytes = row_offset + face_bytes});
}

// Move the two BF16 face rows for (batch, head) into the O projection's width shard.
template <uint32_t heads_per_kv, uint32_t dim_tiles, typename WriterType>
void write_concatenated_heads(
    Noc& noc, CircularBuffer& output, const WriterType& writer, uint32_t batch, uint32_t kv_head) {
    constexpr uint32_t tile_bytes = 2048, row_bytes = 32;
    const uint32_t read_base = output.get_read_ptr();
    const uint32_t dst_row = packed_kv_layout::tile_face_row(batch) * row_bytes;
    for (uint32_t head = 0; head < heads_per_kv; ++head) {
        const uint32_t src_row = packed_kv_layout::tile_face_row(head % 32) * row_bytes;
        for (uint32_t d = 0; d < dim_tiles; ++d) {
            const uint32_t src = read_base + (head / 32 * dim_tiles + d) * tile_bytes + src_row;
            const uint32_t page = (kv_head * heads_per_kv + head) * dim_tiles + d;
            write_bf16_face_rows(noc, writer, src, page, dst_row);
        }
    }
}

// Write full tiles for exclusive head groups and face rows for shared tiles.
template <uint32_t query_heads, uint32_t kv_heads, uint32_t dim_tiles, typename WriterType>
void write_head_output(
    Noc& noc,
    CircularBuffer& output_cb,
    const WriterType& output_writer,
    const uint32_t first_page,
    const uint32_t kv_head) {
    constexpr uint32_t heads_per_kv = query_heads / kv_heads;
    constexpr uint32_t tile_size = 32;
    constexpr uint32_t tile_bytes = get_tile_size(tt::CBIndex::c_20);
    constexpr bool bfp = tile_bytes != 2048;
    constexpr uint32_t face_line_bytes = bfp ? (tile_bytes - 64) / 64 : 32;
    constexpr uint32_t face_bytes = 16 * face_line_bytes;
    const uint32_t read_base = output_cb.get_read_ptr();
    if constexpr (kv_heads == 1 || heads_per_kv % tile_size == 0) {
        constexpr uint32_t output_tiles = ((heads_per_kv + tile_size - 1) / tile_size) * dim_tiles;
        for (uint32_t tile = 0; tile < output_tiles; ++tile) {
            noc.async_write(
                CoreLocalMem<uint32_t>(read_base + tile * tile_bytes),
                output_writer,
                tile_bytes,
                {},
                {.page_id = first_page + kv_head * output_tiles + tile});
        }
        return;
    }
    uint32_t scratch_base = 0;
    if constexpr (bfp) {
        CircularBuffer scratch(tt::CBIndex::c_9);
        scratch.reserve_back(1);
        scratch_base = scratch.get_write_ptr();
    }
    for (uint32_t hidden_tile = 0; hidden_tile < dim_tiles; ++hidden_tile) {
        for (uint32_t local_head = 0; local_head < heads_per_kv; ++local_head) {
            const uint32_t global_head = kv_head * heads_per_kv + local_head;
            const uint32_t source_row = packed_kv_layout::tile_face_row(local_head % tile_size);
            const uint32_t destination_row = packed_kv_layout::tile_face_row(global_head % tile_size);
            const uint32_t source_head_tile = local_head / tile_size;
            const uint32_t destination_head_tile = global_head / tile_size;
            const uint32_t source_row_offset = source_row * face_line_bytes;
            const uint32_t destination_row_offset = destination_row * face_line_bytes;
            const uint32_t source_tile = source_head_tile * dim_tiles + hidden_tile;
            const uint32_t destination_tile = destination_head_tile * dim_tiles + hidden_tile;
            const uint32_t source = read_base + source_tile * tile_bytes + source_row_offset;
            if constexpr (!bfp) {
                write_bf16_face_rows(noc, output_writer, source, first_page + destination_tile, destination_row_offset);
            } else {
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t source_exponent = source_row + face * 16;
                    const uint32_t destination_exponent = destination_row + face * 16;
                    const uint32_t exponent_scratch = scratch_base + 32 + face * 16 + destination_exponent % 16;
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(exponent_scratch) =
                        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(read_base + source_tile * tile_bytes + source_exponent);
                    const uint32_t payload_offset = 64 + destination_row_offset + face * face_bytes;
                    uint32_t payload_source = source + 64 + face * face_bytes;
                    if constexpr (face_line_bytes == 8) {
                        // Stage BFP4 rows at the destination's alignment within a 16-byte NoC word.
                        const uint32_t payload_scratch = scratch_base + face * 16 + payload_offset % 16;
                        for (uint32_t word = 0; word < 2; ++word) {
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload_scratch)[word] =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload_source)[word];
                        }
                        payload_source = payload_scratch;
                    }
                    noc.async_write(
                        CoreLocalMem<uint32_t>(payload_source),
                        output_writer,
                        face_line_bytes,
                        {},
                        {.page_id = first_page + destination_tile, .offset_bytes = payload_offset});
                    if constexpr (heads_per_kv % 2 == 0) {
                        // Wormhole DRAM writes preserve exponents only as complete two-byte pairs.
                        if (local_head % 2 == 1) {
                            noc.async_write(
                                CoreLocalMem<uint32_t>(exponent_scratch - 1),
                                output_writer,
                                2,
                                {},
                                {.page_id = first_page + destination_tile, .offset_bytes = destination_exponent - 1});
                        }
                    } else {
                        // Odd fragments are accepted only on Blackhole by the host validator.
                        noc.async_write(
                            CoreLocalMem<uint32_t>(exponent_scratch),
                            output_writer,
                            1,
                            {},
                            {.page_id = first_page + destination_tile, .offset_bytes = destination_exponent});
                    }
                }
                noc.async_writes_flushed();
            }
        }
    }
}
