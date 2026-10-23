#pragma once

#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/packed_c_layout.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

// Map a [batch, head, sequence, depth] tile to GEMM's [batch * sequence, head * depth] grid.
template <uint32_t m, uint32_t sequence_tiles, uint32_t heads, uint32_t dt>
FORCE_INLINE void head_tile_coordinates(uint32_t tile, uint32_t& row, uint32_t& column) {
    const uint32_t batch_head = tile / dt / sequence_tiles;
    const uint32_t batch = m == sequence_tiles ? 0 : batch_head / heads;
    const uint32_t head = batch_head - batch * heads;
    row = batch * sequence_tiles + (tile / dt) % sequence_tiles;
    column = head * dt + tile % dt;
}

template <uint32_t args>
struct PackedHeadReader {
    uint32_t address;
    uint32_t tile_bytes;
    static constexpr uint32_t m = get_compile_time_arg_val(args);
    static constexpr uint32_t n = get_compile_time_arg_val(args + 1);
    static constexpr uint32_t bm = get_compile_time_arg_val(args + 2);
    static constexpr uint32_t bn = get_compile_time_arg_val(args + 3);
    static constexpr uint32_t sm = get_compile_time_arg_val(args + 4);
    static constexpr uint32_t sn = get_compile_time_arg_val(args + 5);
    static constexpr uint32_t columns = get_compile_time_arg_val(args + 7);
    static constexpr uint32_t dt = get_compile_time_arg_val(args + 8);
    static constexpr uint32_t head_offset = get_compile_time_arg_val(args + 9);
    static constexpr uint32_t sequence_tiles = get_compile_time_arg_val(args + 10);
    static constexpr uint32_t heads = get_compile_time_arg_val(args + 11);

    // Reads a head-major tile directly from the selected GEMM packed-C schedule.
    FORCE_INLINE uint64_t get_noc_addr(uint32_t tile, uint32_t offset, uint8_t noc) const {
        uint32_t row, column;
        head_tile_coordinates<m, sequence_tiles, heads, dt>(tile, row, column);
        constexpr uint32_t chunks = optimized_gemm_schedule::C_WRITE_CHUNKS_PER_CORE;
        constexpr uint32_t slots = optimized_gemm_schedule::C_WRITE_valid_slots_per_bank_count;
        const auto position = optimized_gemm_layout::packed_c_position(
            row, head_offset + column, m, n, bm, bn, sm, sn, columns,
            optimized_gemm_schedule::GRID_H, optimized_gemm_schedule::GRID_W, chunks, slots);
        const uint32_t record = optimized_gemm_schedule::C_WRITE_packed_at<OPTIMIZED_GEMM_C_WRITE_PREDEFINED>(
            position.chunk, position.y, position.x);
        const uint32_t bank = optimized_gemm_schedule::C_WRITE_bank(record);
        const uint32_t slot = optimized_gemm_schedule::C_WRITE_slot_ordinal(record);
        const uint32_t tile_offset = position.tile_offset + slot * position.slot_tiles;
        return get_noc_addr_from_bank_id<true>(bank, address + tile_offset * tile_bytes + offset, noc);
    }
};

template <uint32_t args, uint32_t sequence_tiles>
struct PackedHeadWriter {
    uint32_t address;
    uint32_t tile_bytes;
    static constexpr uint32_t m = get_compile_time_arg_val(args);
    static constexpr uint32_t k = get_compile_time_arg_val(args + 1);
    static constexpr uint32_t bm = get_compile_time_arg_val(args + 2);
    static constexpr uint32_t bk = get_compile_time_arg_val(args + 3);
    static constexpr uint32_t rows = get_compile_time_arg_val(args + 4);
    static constexpr uint32_t dt = get_compile_time_arg_val(args + 5);
    static constexpr uint32_t query_heads = k / dt;  // GEMM A has Hq * D columns.
    static constexpr uint32_t chunks = optimized_gemm_schedule::A_READ_CHUNKS_PER_CORE;
    static constexpr uint32_t slots = optimized_gemm_schedule::A_READ_valid_slots_per_bank_count;
    static constexpr uint32_t slot_tiles = (bm * bk + chunks - 1) / chunks;
    static constexpr uint32_t k_blocks = k / bk;
    static constexpr uint32_t row_blocks = (m + bm - 1) / bm;

    // Used for both live tiles and the padding owned by this packed-A slot.
    FORCE_INLINE uint64_t slot_address(uint32_t y, uint32_t chunk, uint32_t repetition, uint32_t offset, uint8_t noc) const {
        const auto slot = optimized_gemm_schedule::input_read_slot<true>(y, chunk);
        const uint32_t first_tile = (repetition * slots + slot.ordinal) * slot_tiles;
        return get_noc_addr_from_bank_id<true>(slot.bank, address + first_tile * tile_bytes + offset, noc);
    }

    FORCE_INLINE uint64_t get_noc_addr(uint32_t tile, uint32_t offset, uint8_t noc) const {
        uint32_t row, column;
        head_tile_coordinates<m, sequence_tiles, query_heads, dt>(tile, row, column);
        uint32_t y, local_row;
        optimized_gemm_layout::packed_c_owner(row / bm, row_blocks, optimized_gemm_schedule::GRID_H, y, local_row);
        const uint32_t block_tile = (row % bm) * bk + column % bk;
        uint32_t chunk, within;
        optimized_gemm_layout::packed_c_owner(block_tile, bm * bk, chunks, chunk, within);
        return slot_address(y, chunk, local_row * k_blocks + column / bk, within * tile_bytes + offset, noc);
    }

    // Clears only unused destination slots and tail tiles, each owned by one writer core.
    FORCE_INLINE void clear_padding(uint32_t scratch, uint32_t core, uint32_t cores) const {
        zero_l1_range(scratch, tile_bytes);
        for (uint32_t task = core; task < optimized_gemm_schedule::GRID_H * rows * k_blocks * chunks; task += cores) {
            const uint32_t chunk = task % chunks;
            const uint32_t repetition = (task / chunks) % (rows * k_blocks);
            const uint32_t local_row = repetition / k_blocks;
            const uint32_t y = task / chunks / (rows * k_blocks);
            const uint32_t count = balanced_chunk_size(row_blocks, optimized_gemm_schedule::GRID_H, y);
            const uint32_t start = balanced_chunk_start(row_blocks, optimized_gemm_schedule::GRID_H, y);
            const uint32_t chunk_start = balanced_chunk_start(bm * bk, chunks, chunk);
            const uint32_t chunk_count = balanced_chunk_size(bm * bk, chunks, chunk);
            for (uint32_t tile = 0; tile < slot_tiles; ++tile) {
                const uint32_t row = (start + local_row) * bm + (chunk_start + tile) / bk;
                if (local_row >= count || tile >= chunk_count || row >= m) {
                    noc_async_write(scratch, slot_address(y, chunk, repetition, tile * tile_bytes, noc_index), tile_bytes);
                }
            }
        }
        // The zero tile stays private and immutable until the output writer's final acknowledgement.
    }
};
