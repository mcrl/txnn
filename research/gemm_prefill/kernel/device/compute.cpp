#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

// Computes blocked GEMM slots and accumulates partial K blocks through c24.
void kernel_main() {
    const uint32_t row_count = get_arg_val<uint32_t>(0);  // Valid output block rows owned by this core.
    const uint32_t column_count = get_arg_val<uint32_t>(1);  // Valid output block columns owned by this core.
    const uint32_t row_slots = get_arg_val<uint32_t>(2);  // Scheduled block rows, including padding.
    const uint32_t column_slots = get_arg_val<uint32_t>(3);  // Scheduled block columns, including padding.

    constexpr uint32_t block_m = get_compile_time_arg_val(0);  // Output block height in tiles.
    constexpr uint32_t block_n = get_compile_time_arg_val(1);  // Output block width in tiles.
    constexpr uint32_t block_k = get_compile_time_arg_val(2);  // Reduction tiles per input block.
    constexpr uint32_t subblock_m = get_compile_time_arg_val(3);  // Tile rows computed together in Dst.
    constexpr uint32_t subblock_n = get_compile_time_arg_val(4);  // Tile columns computed together in Dst.
    constexpr uint32_t num_kblocks = get_compile_time_arg_val(5);
    constexpr bool packer_l1_acc_en = num_kblocks > 2;
    constexpr uint32_t input_block_tiles_a = block_m * block_k;
    constexpr uint32_t input_block_tiles_b = block_k * block_n;
    constexpr uint32_t subblock_tiles = subblock_m * subblock_n;
    static_assert(subblock_tiles <= (DST_ACCUM_MODE ? 4 : 8));
    static_assert(block_m % subblock_m == 0 && block_n % subblock_n == 0);
    constexpr uint32_t output_block_tiles = block_m * block_n;
    constexpr uint32_t input_cb_a = tt::CBIndex::c_0;
    constexpr uint32_t input_cb_b = tt::CBIndex::c_1;
    constexpr uint32_t output_cb = tt::CBIndex::c_16;
    constexpr uint32_t partial_cb = tt::CBIndex::c_24;  // Full output block of intermediate K sums.

    compute_kernel_hw_startup<SrcOrder::Reverse>(input_cb_a, input_cb_b, partial_cb);
    matmul_block_init(input_cb_a, input_cb_b, false, subblock_n, subblock_m, block_k);

    for (uint32_t local_row = 0; local_row < row_slots; ++local_row) {
        for (uint32_t local_column = 0; local_column < column_slots; ++local_column) {
            const bool slot_has_work = local_row < row_count && local_column < column_count;
            for (uint32_t k_block = 0; k_block < num_kblocks; ++k_block) {
                cb_wait_front(input_cb_a, input_block_tiles_a);
                cb_wait_front(input_cb_b, input_block_tiles_b);

                if (slot_has_work) {
                    const bool final_k_block = k_block == num_kblocks - 1;
                    const bool reload_partial = packer_l1_acc_en ? final_k_block : k_block > 0;  // Restore prior sums into Dst.
                    for (uint32_t block_row = 0; block_row < block_m; block_row += subblock_m) {
                        for (uint32_t block_column = 0; block_column < block_n; block_column += subblock_n) {
                            tile_regs_acquire();
                            if (reload_partial) {
                                copy_tile_to_dst_init_short_with_dt(input_cb_b, partial_cb);
                                cb_wait_front(partial_cb, subblock_tiles);
                                copy_block(partial_cb, 0, 0, subblock_tiles);
                                cb_pop_front(partial_cb, subblock_tiles);
                                reconfig_data_format_srca(partial_cb, input_cb_b);
                                matmul_block_init(input_cb_a, input_cb_b, false, subblock_n, subblock_m, block_k);
                            }

                            for (uint32_t k = 0; k < block_k; ++k) {
                                const uint32_t input_tile_a = block_row * block_k + k;
                                const uint32_t input_tile_b = k * block_n + block_column;
                                matmul_block(
                                    input_cb_a,
                                    input_cb_b,
                                    input_tile_a,
                                    input_tile_b,
                                    0,
                                    false,
                                    subblock_n,
                                    subblock_m,
                                    block_k);
                            }

                            tile_regs_commit();
                            const uint32_t destination_cb = final_k_block ? output_cb : partial_cb;
                            cb_reserve_back(destination_cb, subblock_tiles);
                            tile_regs_wait();
                            if (block_row == 0 && block_column == 0 && (k_block == 0 || final_k_block)) {
                                pack_reconfig_data_format(destination_cb);
                            }
                            if constexpr (packer_l1_acc_en) {
                                // The accumulation mode is constant across this K block's subblocks.
                                if (block_row == 0 && block_column == 0) {
                                    if (final_k_block || k_block == 0) {
                                        pack_reconfig_l1_acc(0);
                                    } else if (k_block == 1) {
                                        pack_reconfig_l1_acc(1);
                                    }
                                }
                            }
                            pack_block(0, destination_cb, subblock_tiles);
                            tile_regs_release();
                            cb_push_back(destination_cb, subblock_tiles);
                        }
                    }

                    if constexpr (packer_l1_acc_en) {
                        if (k_block < num_kblocks - 2) {
                            // c24 holds a whole block; popping preserves bytes for the next L1 accumulation.
                            cb_wait_front(partial_cb, output_block_tiles);
                            cb_pop_front(partial_cb, output_block_tiles);
                        }
                    }
                }

                cb_pop_front(input_cb_a, input_block_tiles_a);
                cb_pop_front(input_cb_b, input_block_tiles_b);
            }
        }
    }
}
