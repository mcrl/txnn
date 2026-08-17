#pragma once

#include <utility>

#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/packed_c_layout.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

namespace schedule = optimized_gemm_schedule;
constexpr uint32_t bridge_workers = schedule::GRID_W * schedule::GRID_H;
constexpr uint32_t dest_chunks = schedule::A_READ_CHUNKS_PER_CORE;
constexpr uint32_t dest_slots = schedule::A_READ_valid_slots_per_bank_count;
static_assert(schedule::GRID_H * dest_chunks == schedule::DRAM_BANK_COUNT * dest_slots);
#if OPTIMIZED_GEMM_BRIDGE_SINGLE_CHUNK
static_assert(schedule::C_WRITE_CHUNKS_PER_CORE == 1);
#endif

constexpr uint32_t bridge_m = get_compile_time_arg_val(0);
constexpr uint32_t bridge_n = get_compile_time_arg_val(1);
constexpr uint32_t source_bm = get_compile_time_arg_val(2);
constexpr uint32_t source_bn = get_compile_time_arg_val(3);
constexpr uint32_t source_sm = get_compile_time_arg_val(4);
constexpr uint32_t source_sn = get_compile_time_arg_val(5);
constexpr uint32_t source_rows = get_compile_time_arg_val(6);
constexpr uint32_t source_columns = get_compile_time_arg_val(7);
constexpr uint32_t dest_bm = get_compile_time_arg_val(8);
constexpr uint32_t dest_bk = get_compile_time_arg_val(9);
constexpr uint32_t dest_rows = get_compile_time_arg_val(10);
constexpr uint32_t batch_tiles = get_compile_time_arg_val(11);
constexpr uint32_t dest_block_tiles = dest_bm * dest_bk;
constexpr uint32_t dest_kblocks = bridge_n / dest_bk;
constexpr uint32_t bridge_tile_bytes = get_compile_time_arg_val(12);
constexpr uint32_t dest_slot_tiles = (dest_block_tiles + dest_chunks - 1) / dest_chunks;
constexpr uint32_t dest_page_bytes = dest_rows * dest_kblocks * dest_slots * dest_slot_tiles * bridge_tile_bytes;
constexpr uint32_t source_slot_bytes = optimized_gemm_layout::packed_c_slot_tiles(
    source_bm, source_bn, source_sm, source_sn, schedule::C_WRITE_CHUNKS_PER_CORE) * bridge_tile_bytes;
constexpr uint32_t source_page_bytes = source_rows * source_columns * schedule::C_WRITE_valid_slots_per_bank_count * source_slot_bytes;

struct BridgeSlot {
    uint32_t bank;
    uint32_t local_slot;
    uint32_t row_start;
    uint32_t local_row;
    uint32_t row_count;
    uint32_t kblock;
    uint32_t chunk;
};

// Invert one bank-interleaved destination task into its original packed-A row/chunk.
FORCE_INLINE BridgeSlot bridge_slot(const uint32_t task) {
    const uint32_t bank = task % schedule::DRAM_BANK_COUNT;
    const uint32_t local_slot = task / schedule::DRAM_BANK_COUNT;
    const uint32_t ordinal = local_slot % dest_slots;
    const uint32_t repetition = local_slot / dest_slots;
    uint32_t owner = 0;
    uint32_t selected_chunk = 0;
    for (uint32_t y = 0; y < schedule::GRID_H; ++y) {
        for (uint32_t chunk = 0; chunk < dest_chunks; ++chunk) {
            const auto slot = schedule::input_read_slot<true>(y, chunk);
            if (slot.bank == bank && slot.ordinal == ordinal) {
                owner = y;
                selected_chunk = chunk;
            }
        }
    }
    const uint32_t blocks = (bridge_m + dest_bm - 1) / dest_bm;
    return {bank, local_slot, balanced_chunk_start(blocks, schedule::GRID_H, owner), repetition / dest_kblocks,
            balanced_chunk_size(blocks, schedule::GRID_H, owner), repetition % dest_kblocks, selected_chunk};
}

// Resolve a destination slot tile to its logical coordinate or required zero padding.
FORCE_INLINE bool bridge_coordinate(const BridgeSlot& slot, const uint32_t tile, uint32_t& m, uint32_t& n) {
    const uint32_t count = balanced_chunk_size(dest_block_tiles, dest_chunks, slot.chunk);
    const uint32_t start = balanced_chunk_start(dest_block_tiles, dest_chunks, slot.chunk);
    const uint32_t block_tile = start + tile;
    m = (slot.row_start + slot.local_row) * dest_bm + block_tile / dest_bk;
    n = slot.kblock * dest_bk + block_tile % dest_bk;
    return tile < count && slot.local_row < slot.row_count && m < bridge_m;
}

// Locate the bank and byte offset shared by the gate and up tensors for a logical C tile.
FORCE_INLINE std::pair<uint32_t, uint32_t> bridge_source_offset(const uint32_t m, const uint32_t n) {
    const auto position = optimized_gemm_layout::packed_c_position(
        m, n, bridge_m, bridge_n, source_bm, source_bn, source_sm, source_sn, source_columns,
        schedule::GRID_H, schedule::GRID_W, schedule::C_WRITE_CHUNKS_PER_CORE,
        schedule::C_WRITE_valid_slots_per_bank_count);
    const uint32_t record = schedule::C_WRITE_packed_at<OPTIMIZED_GEMM_C_WRITE_PREDEFINED>(
        position.chunk, position.y, position.x);
    const uint32_t bank = schedule::C_WRITE_bank(record);
    const uint32_t ordinal = schedule::C_WRITE_slot_ordinal(record);
    const uint32_t tile_offset = position.tile_offset + ordinal * position.slot_tiles;
    return {bank, tile_offset * bridge_tile_bytes};
}
