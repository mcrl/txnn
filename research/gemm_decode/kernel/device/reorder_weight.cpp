#include <algorithm>

#include "api/dataflow/dataflow_api.h"
#include "research/gemm_prefill/kernel/device/data_utils.hpp"
#include "work_item_metadata.hpp"

#ifdef OPTIMIZED_GEMM_SCHEDULE_HEADER
#include "research/gemm_prefill/kernel/device/packed_c_layout.hpp"
#include "research/gemm_prefill/kernel/device/schedule.hpp"

namespace prefill_b {
namespace schedule = optimized_gemm_schedule;
constexpr uint32_t matrix_k = get_compile_time_arg_val(1), matrix_n = get_compile_time_arg_val(2);
constexpr uint32_t bk = get_compile_time_arg_val(7), bn = get_compile_time_arg_val(8);
constexpr uint32_t columns = get_compile_time_arg_val(9), bank_bytes = get_compile_time_arg_val(10);
constexpr uint32_t chunks = schedule::B_READ_CHUNKS_PER_CORE, slots = schedule::B_READ_valid_slots_per_bank_count;
constexpr uint32_t slot_tiles = (bk * bn + chunks - 1) / chunks, tile_bytes = get_tile_size(0);
constexpr uint32_t k_blocks = matrix_k / bk, n_blocks = (matrix_n + bn - 1) / bn;
static_assert(matrix_k % bk == 0 && bank_bytes == uint64_t(columns) * k_blocks * slots * slot_tiles * tile_bytes);

// Invert the prefill B packer's balanced column blocks and bank chunks for one logical tile.
FORCE_INLINE uint64_t tile_address(uint32_t address, uint32_t k, uint32_t n) {
    uint32_t x, column, chunk, within;
    optimized_gemm_layout::packed_c_owner(n / bn, n_blocks, schedule::GRID_W, x, column);
    optimized_gemm_layout::packed_c_owner((k % bk) * bn + n % bn, bk * bn, chunks, chunk, within);
    const auto slot = schedule::input_read_slot<false>(x, chunk);
    const uint32_t repetition = column * k_blocks + k / bk;
    const uint32_t tile = (repetition * slots + slot.ordinal) * slot_tiles + within;
    const InterleavedAddrGen<true> source = {.bank_base_address = address, .page_size = bank_bytes};
    return source.get_noc_addr(slot.bank, tile * tile_bytes);
}

// Clear only the prefill slots and edge tiles that have no logical tile to scatter from decode.
FORCE_INLINE void zero_padding(uint32_t address, uint32_t scratch, uint32_t first_item, uint32_t item_count) {
    if constexpr (n_blocks % schedule::GRID_W || matrix_n % bn || (bk * bn) % chunks) {
        constexpr uint32_t decode_bn = get_compile_time_arg_val(4);
        constexpr uint32_t decode_items = get_compile_time_arg_val(5) * ((matrix_n + decode_bn - 1) / decode_bn);
        constexpr uint32_t tasks = columns * k_blocks * schedule::GRID_W * chunks;
        const uint32_t begin = balanced_chunk_start(tasks, decode_items, first_item);
        const uint32_t end = balanced_chunk_start(tasks, decode_items, first_item + item_count);
        const InterleavedAddrGen<true> dest = {.bank_base_address = address, .page_size = bank_bytes};
        zero_l1_range(scratch, tile_bytes);
        for (uint32_t task = begin; task < end; ++task) {
            const uint32_t chunk = task % chunks, x = task / chunks % schedule::GRID_W;
            const uint32_t rep = task / (chunks * schedule::GRID_W), col = rep / k_blocks;
            const uint32_t block = balanced_chunk_start(n_blocks, schedule::GRID_W, x) + col;
            const bool live = col < balanced_chunk_size(n_blocks, schedule::GRID_W, x);
            const uint32_t count = balanced_chunk_size(bk * bn, chunks, chunk);
            const uint32_t first = balanced_chunk_start(bk * bn, chunks, chunk);
            if (live && (block + 1) * bn <= matrix_n && count == slot_tiles) {
                continue;
            }
            const auto slot = schedule::input_read_slot<false>(x, chunk);
            const uint32_t offset = (rep * slots + slot.ordinal) * slot_tiles;
            for (uint32_t i = 0; i < slot_tiles; ++i) {
                if (!live || i >= count || block * bn + (first + i) % bn >= matrix_n) {
                    noc_async_write(scratch, dest.get_noc_addr(slot.bank, (offset + i) * tile_bytes), tile_bytes);
                }
            }
        }
        noc_async_write_barrier();
    }
}
}  // namespace prefill_b
#endif

// Visit each decode work item and copy its tiles in bank-local order, zeroing block padding on pack.
void kernel_main() {
    constexpr bool unpack = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t block_k = get_compile_time_arg_val(3);
    constexpr uint32_t block_n = get_compile_time_arg_val(4);
    constexpr uint32_t k_blocks = get_compile_time_arg_val(5);
    constexpr uint32_t scratch_tiles = get_compile_time_arg_val(6);
    const uint32_t logical_address = get_common_arg_val<uint32_t>(0);
#ifndef OPTIMIZED_GEMM_SCHEDULE_HEADER
    constexpr uint32_t ordinary_row_tiles = get_compile_time_arg_val(7);
    constexpr auto ordinary_args = TensorAccessorArgs<8>();
    const auto ordinary = TensorAccessor(ordinary_args, logical_address);
#endif
    const uint32_t packed_address = get_common_arg_val<uint32_t>(1);
    const auto* metadata = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(2));
    constexpr uint32_t tile_bytes = get_tile_size(noc_index);
    cb_reserve_back(noc_index, scratch_tiles);
    const uint32_t scratch = get_write_ptr(noc_index);
    const uint32_t split = metadata[4] / 2;
    const uint32_t first_item = noc_index == 0 ? 0 : split;
    const uint32_t stop_item = noc_index == 0 ? split : metadata[4];
#ifdef OPTIMIZED_GEMM_SCHEDULE_HEADER
    if constexpr (unpack) {
        prefill_b::zero_padding(logical_address, scratch, metadata[3] + first_item, stop_item - first_item);
    }
#endif
    for (uint32_t item = first_item; item < stop_item; ++item) {
        const uint32_t global_item = metadata[3] + item;
        const uint32_t n_first = (global_item / k_blocks) * block_n;
        const uint32_t k_first = (global_item % k_blocks) * block_k;
        uint32_t bank, offset, reader_noc, vc;
        gemm_work_item(metadata, item, bank, offset, reader_noc, vc);
        // The packed side is contiguous within each work item in either transfer direction.
        constexpr uint32_t block_tiles = block_k * block_n;
        for (uint32_t first = 0; first < block_tiles; first += scratch_tiles) {
            const uint32_t count = std::min(scratch_tiles, block_tiles - first);
            const uint32_t addr = packed_address + (offset * block_tiles + first) * tile_bytes;
            const uint64_t packed_noc = get_noc_addr_from_bank_id<true>(bank, addr);
            if constexpr (unpack) {
                noc_async_read(packed_noc, scratch, count * tile_bytes);
                noc_async_read_barrier();
            }
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t k = k_first + (first + i) / block_n, n = n_first + (first + i) % block_n;
                const uint32_t local = scratch + i * tile_bytes;
                if (k < k_tiles && n < n_tiles) {
#ifdef OPTIMIZED_GEMM_SCHEDULE_HEADER
                    const uint64_t logical_noc = prefill_b::tile_address(logical_address, k, n);
#else
                    const uint64_t logical_noc = ordinary.get_noc_addr(k * ordinary_row_tiles + n);
#endif
                    if constexpr (unpack) {
                        noc_async_write<tile_bytes>(local, logical_noc, tile_bytes);
                    } else {
                        noc_async_read<tile_bytes>(logical_noc, local, tile_bytes);
                    }
                } else if constexpr (!unpack) {
                    zero_l1_range(local, tile_bytes);
                }
            }
            if constexpr (!unpack) {
                noc_async_read_barrier();
                noc_async_write(scratch, packed_noc, count * tile_bytes);
            }
            noc_async_write_barrier();
        }
    }
}
