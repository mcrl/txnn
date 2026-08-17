#pragma once

#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

enum class InputOperand { A, B };
enum class ReadMode { Direct, Tagged, MergedTagged };

#ifdef OPTIMIZED_GEMM_L1_AC
constexpr auto activation_args = TensorAccessorArgs<10>();
#endif

// Read this RISC's chunks of one input block using its row or column schedule.
template <InputOperand operand, ReadMode mode = ReadMode::Direct>
FORCE_INLINE void read_scheduled_input(
    uint32_t input_address, uint32_t l1_address, uint32_t x, uint32_t y, uint32_t local_slot,
    uint32_t k_block, uint32_t num_kblocks, uint32_t tiles_per_block, uint32_t slot_bytes,
    uint32_t bank_page_bytes, uint32_t tile_bytes, uint32_t trid = 0) {
    using namespace optimized_gemm_schedule;
    constexpr bool operand_a = operand == InputOperand::A;
    constexpr bool tagged = mode != ReadMode::Direct;
#ifndef OPTIMIZED_GEMM_EXPLICIT_WORKERS
    if (operand_a ? x != A_SCHEDULED_MASTER_COL[y] : y != B_SCHEDULED_MASTER_ROW[x]) {
        return;
    }
#endif
#ifdef OPTIMIZED_GEMM_L1_AC
    if constexpr (operand_a) {
        const auto input = TensorAccessor(activation_args, input_address);
        for (uint32_t tile = noc_index; tile < tiles_per_block; tile += 2) {
            read_dram_chunk<tagged>(input.get_noc_addr(k_block * tiles_per_block + tile, 0, noc_index),
                                    l1_address + tile * tile_bytes, tile_bytes, trid);
        }
        return;
    }
#endif
    constexpr uint32_t chunks = operand_a ? A_READ_CHUNKS_PER_CORE : B_READ_CHUNKS_PER_CORE;
    constexpr uint32_t slots_per_bank = operand_a ? A_READ_valid_slots_per_bank_count : B_READ_valid_slots_per_bank_count;
    const InterleavedAddrGen<true> input = {.bank_base_address = input_address, .page_size = bank_page_bytes};
    const uint32_t repetition = local_slot * num_kblocks + k_block;
    const uint32_t owner = operand_a ? y : x;
    for (uint32_t chunk = 0; chunk < chunks;) {
        const auto slot = input_read_slot<operand_a>(owner, chunk);
        uint32_t bytes = balanced_chunk_size(tiles_per_block, chunks, chunk) * tile_bytes;
        if (slot.noc != noc_index || bytes == 0) {
            ++chunk;
            continue;
        }
        uint32_t next = chunk + 1;
        if constexpr (mode == ReadMode::MergedTagged) {
            // The traffic probe combines successive chunks only when both byte ranges are contiguous.
            while (next < chunks && bytes == (next - chunk) * slot_bytes) {
                const auto other = input_read_slot<operand_a>(owner, next);
                if (other.bank != slot.bank || other.noc != slot.noc || other.ordinal != slot.ordinal + next - chunk) {
                    break;
                }
                bytes += balanced_chunk_size(tiles_per_block, chunks, next) * tile_bytes;
                ++next;
            }
        }
        const uint32_t offset = (repetition * slots_per_bank + slot.ordinal) * slot_bytes;
        const uint32_t destination = l1_address + balanced_chunk_start(tiles_per_block, chunks, chunk) * tile_bytes;
        read_dram_chunk<tagged>(input.get_noc_addr(slot.bank, offset, slot.noc), destination, bytes, trid);
        chunk = next;
    }
}
