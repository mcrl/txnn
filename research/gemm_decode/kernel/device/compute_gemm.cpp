#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "work_item_metadata.hpp"

// Merge each child's matching output range using one temporary Dst tile.
template <uint32_t lane_n, uint32_t subblock_n>
void merge_child_partials(uint32_t weight_id, uint32_t remote_id, uint32_t offset, uint32_t child_count) {
    copy_tile_to_dst_init_short_with_dt(weight_id, remote_id);
    add_binary_tile_init();
    for (uint32_t child = 0; child < child_count; ++child) {
        for (uint32_t tile = 0; tile < subblock_n; ++tile) {
            if constexpr (!DST_ACCUM_MODE) {
                // Complete the previous SFPU read before ordinary unpack overwrites the temporary.
#ifdef TRISC_MATH
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
#endif
            }
            copy_tile(remote_id, child * lane_n + offset + tile, subblock_n);
            add_binary_tile(tile, subblock_n, tile);
        }
    }
}

// Accumulate each consecutive output piece and merge its binomial-tree children.
void kernel_main() {
    constexpr uint32_t block_k = get_compile_time_arg_val(0);
    constexpr uint32_t lane_n = get_compile_time_arg_val(1);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t subblock_n = get_compile_time_arg_val(3);
    constexpr bool resident_dst = get_compile_time_arg_val(4) != 0;
    constexpr bool reduce_children = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(6);
    constexpr uint32_t dst_capacity = (DST_ACCUM_MODE ? 4 : 8) *
        (DST_SYNC_MODE == DstSync::SyncFull ? 2 : 1);
    static_assert(block_k > 0 && lane_n > 0 && subblock_n > 0);
    static_assert(subblock_n + reduce_children <= dst_capacity);
    static_assert(!resident_dst || lane_n + reduce_children <= dst_capacity);
    static_assert(lane_n % subblock_n == 0 && subblock_n <= 8);
    constexpr uint32_t weight_tiles = block_k * lane_n;
    constexpr uint32_t activation_id = 0, weight_id = 1, partials_id = 5, remote_id = 16;
    DataflowBuffer activation(activation_id), weight(weight_id), partials(partials_id);
    const auto* metadata = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    const auto* tasks = gemm_tasks(metadata);
    compute_kernel_hw_startup<SrcOrder::Reverse>(activation_id, weight_id, partials_id);
    for (uint32_t task = 0; task < metadata[5]; ++task) {
        const auto* descriptor = tasks + 10 * task;
        const uint32_t first_k = descriptor[0];
        const uint32_t blocks = descriptor[1];
        const uint32_t child_count = descriptor[8];
        const uint32_t output_id = descriptor[4] == UINT32_MAX ? 4 : 17;
        DataflowBuffer output(output_id);
        matmul_block_init(activation_id, weight_id, false, subblock_n, 1, block_k);
        PACK((pack_reconfig_data_format(resident_dst ? output_id : partials_id)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        if constexpr (resident_dst) {
            tile_regs_acquire();
            for (uint32_t block = 0; block < blocks; ++block) {
                const uint32_t remaining = k_tiles - first_k - block * block_k;
                const uint32_t current_k = remaining < block_k ? remaining : block_k;
                activation.wait_front(block_k);
                weight.wait_front(weight_tiles);
                for (uint32_t k = 0; k < current_k; ++k) {
                    for (uint32_t offset = 0; offset < lane_n; offset += subblock_n) {
                        matmul_block(activation_id, weight_id, k, offset + k * lane_n, offset,
                                     false, subblock_n, 1, block_k);
                    }
                }
                activation.pop_front(block_k);
                weight.pop_front(weight_tiles);
            }
            if constexpr (reduce_children) {
                if (child_count != 0) {
                    DataflowBuffer remote(remote_id);
                    remote.wait_front(mailbox_stride);
                    merge_child_partials<lane_n, lane_n>(weight_id, remote_id, 0, child_count);
                    remote.pop_front(mailbox_stride);
                    reconfig_data_format_srca(remote_id, weight_id);
                }
            }
            tile_regs_commit();
            output.reserve_back(lane_n);
            tile_regs_wait();
            pack_block(0, output_id, lane_n);
            tile_regs_release();
            output.push_back(lane_n);
        } else {
            for (uint32_t block = 0; block < blocks; ++block) {
                const bool last = block == blocks - 1;
                const uint32_t remaining = k_tiles - first_k - block * block_k;
                const uint32_t current_k = remaining < block_k ? remaining : block_k;
                auto& destination = last ? output : partials;
                activation.wait_front(block_k);
                weight.wait_front(weight_tiles);
                if constexpr (reduce_children) {
                    if (last && child_count != 0) {
                        DataflowBuffer(remote_id).wait_front(mailbox_stride);
                    }
                }
                for (uint32_t offset = 0; offset < lane_n; offset += subblock_n) {
                    tile_regs_acquire();
                    if (last && block != 0) {
                        copy_tile_to_dst_init_short_with_dt(weight_id, partials_id);
                        partials.wait_front(subblock_n);
                        copy_block(partials_id, 0, 0, subblock_n);
                        partials.pop_front(subblock_n);
                        reconfig_data_format_srca(partials_id, weight_id);
                        matmul_block_init(activation_id, weight_id, false, subblock_n, 1, block_k);
                    }
                    for (uint32_t k = 0; k < current_k; ++k) {
                        matmul_block(activation_id, weight_id, k, offset + k * lane_n, 0,
                                     false, subblock_n, 1, block_k);
                    }
                    if constexpr (reduce_children) {
                        if (last && child_count != 0) {
                            merge_child_partials<lane_n, subblock_n>(weight_id, remote_id, offset, child_count);
                            reconfig_data_format_srca(remote_id, weight_id);
                            matmul_block_init(activation_id, weight_id, false, subblock_n, 1, block_k);
                        }
                    }
                    tile_regs_commit();
                    destination.reserve_back(subblock_n);
                    tile_regs_wait();
                    if (last) {
                        PACK((pack_reconfig_data_format(output_id)));
                        PACK((llk_pack_reconfig_l1_acc(0)));
                    } else if (block == 0) {
                        PACK((llk_pack_reconfig_l1_acc(0)));
                    } else if (block == 1) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                    pack_block(0, destination.get_id(), subblock_n);
                    tile_regs_release();
                    destination.push_back(subblock_n);
                }
                if constexpr (reduce_children) {
                    if (last && child_count != 0) {
                        DataflowBuffer(remote_id).pop_front(mailbox_stride);
                    }
                }
                if (block + 2 < blocks) {
                    for (uint32_t offset = 0; offset < lane_n; offset += subblock_n) {
                        partials.wait_front(subblock_n);
                        partials.pop_front(subblock_n);
                    }
                }
                activation.pop_front(block_k);
                weight.pop_front(weight_tiles);
            }
        }
    }
}
