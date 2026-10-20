// Computes each assigned head range with cyclic sequence ownership and online-softmax reduction.

#include <cstdint>
#include <utility>

#include <tt-metalium/constants.hpp>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

// Share fixed circular-buffer slots between attention and tree reduction.
constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
constexpr uint32_t cb_identity_scale_in = tt::CBIndex::c_5;
constexpr uint32_t cb_m_in = tt::CBIndex::c_6;
constexpr uint32_t cb_l_in = tt::CBIndex::c_7;
constexpr uint32_t cb_cur_pos = tt::CBIndex::c_15;
constexpr uint32_t cb_out_o = tt::CBIndex::c_16;
constexpr uint32_t cb_out_m = tt::CBIndex::c_17;
constexpr uint32_t cb_out_l = tt::CBIndex::c_18;
constexpr uint32_t cb_out_final = tt::CBIndex::c_20;
constexpr uint32_t cb_send_output = tt::CBIndex::c_21;
constexpr uint32_t cb_exp_max_diff_2 = tt::CBIndex::c_22;
constexpr uint32_t cb_out_accumulate_im_2 = tt::CBIndex::c_23;
constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
constexpr uint32_t cb_out_im = tt::CBIndex::c_25;
constexpr uint32_t cb_out_accumulate_im = tt::CBIndex::c_26;
constexpr uint32_t cb_max_1 = tt::CBIndex::c_27;
constexpr uint32_t cb_max_2 = tt::CBIndex::c_28;
constexpr uint32_t cb_sum_1 = tt::CBIndex::c_29;
constexpr uint32_t cb_sum_2 = tt::CBIndex::c_30;
constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_31;

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Merges two online-softmax states while keeping at most three SFPU vectors live.
inline void calculate_optimized_attention_correction_4dst(int scale_bf16) {
    constexpr int iterations_half_face = 4;
    constexpr uint32_t prev_max_base = 0;
    constexpr uint32_t worker_max_base = 32;
    constexpr uint32_t prev_sum_base = 64;
    constexpr uint32_t worker_sum_base = 96;

    for (int d = 0; d < iterations_half_face; ++d) {
        sfpi::vFloat cur_max;
        {
            sfpi::vFloat prev_max = sfpi::dst_reg[prev_max_base];
            sfpi::vFloat worker_max = sfpi::dst_reg[worker_max_base];
            v_if(prev_max < worker_max) { cur_max = worker_max; }
            v_else { cur_max = prev_max; }
            v_endif;
        }
        {
            sfpi::vFloat prev_max = sfpi::dst_reg[prev_max_base];
            sfpi::dst_reg[prev_max_base] =
                ckernel::sfpu::_ckernel_sfpu_exp_accurate_<true, DST_ACCUM_MODE>(prev_max - cur_max, scale_bf16);
        }
        {
            sfpi::vFloat worker_max = sfpi::dst_reg[worker_max_base];
            sfpi::dst_reg[worker_max_base] =
                ckernel::sfpu::_ckernel_sfpu_exp_accurate_<true, DST_ACCUM_MODE>(worker_max - cur_max, scale_bf16);
        }
        {
            sfpi::vFloat exp_prev = sfpi::dst_reg[prev_max_base];
            sfpi::vFloat prev_sum = sfpi::dst_reg[prev_sum_base];
            sfpi::dst_reg[prev_sum_base] = exp_prev * prev_sum;
        }
        {
            sfpi::vFloat exp_worker = sfpi::dst_reg[worker_max_base];
            sfpi::vFloat worker_sum = sfpi::dst_reg[worker_sum_base];
            sfpi::dst_reg[worker_sum_base] = exp_worker * worker_sum;
        }
        sfpi::vFloat corrected_prev_sum = sfpi::dst_reg[prev_sum_base];
        sfpi::vFloat corrected_worker_sum = sfpi::dst_reg[worker_sum_base];
        sfpi::dst_reg[worker_sum_base] = corrected_worker_sum + corrected_prev_sum;
        sfpi::dst_reg[prev_sum_base] = cur_max;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu

// Dispatches the four-Dst online-softmax correction.
template <VectorMode vector_mode = VectorMode::C>
void optimized_attention_correction_4dst_tile(int scale_bf16) {
    SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_optimized_attention_correction_4dst, 0, vector_mode, scale_bf16);
}
#endif

// Combines two online-softmax states without exceeding FP32 half-Dst capacity.
template <uint32_t scale_fp32, VectorMode vector_mode = VectorMode::C>
void optimized_attention_correction_block(
    uint32_t cb_cur_max,
    uint32_t cb_prev_max,
    uint32_t cb_cur_sum,
    uint32_t cb_prev_sum,
    uint32_t num_head_tiles) {
    CircularBuffer worker_max(cb_m_in);
    CircularBuffer worker_sum(cb_l_in);
    CircularBuffer cur_max(cb_cur_max);
    CircularBuffer prev_max(cb_prev_max);
    CircularBuffer cur_sum(cb_cur_sum);
    CircularBuffer prev_sum(cb_prev_sum);
    CircularBuffer exp_max_diff(cb_exp_max_diff);
    CircularBuffer exp_max_diff_2(cb_exp_max_diff_2);
    worker_max.wait_front(num_head_tiles);
    worker_sum.wait_front(num_head_tiles);
    prev_max.wait_front(num_head_tiles);
    prev_sum.wait_front(num_head_tiles);
    cur_max.reserve_back(num_head_tiles);
    cur_sum.reserve_back(num_head_tiles);
    exp_max_diff.reserve_back(num_head_tiles);
    exp_max_diff_2.reserve_back(num_head_tiles);

    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
    for (uint32_t i = 0; i < num_head_tiles; ++i) {
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_m_in);
        exp_tile_init<EXP_APPROX_MODE>();
        copy_tile(cb_prev_max, i, 0);
        copy_tile(cb_m_in, i, 1);
        copy_tile(cb_prev_sum, i, 2);
        copy_tile(cb_l_in, i, 3);
        MATH((optimized_attention_correction_4dst_tile<vector_mode>(scale_bf16)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_exp_max_diff);
        pack_tile(1, cb_exp_max_diff_2);
        pack_tile(2, cb_cur_max);
        pack_tile(3, cb_cur_sum);
        tile_regs_release();
        cur_max.push_back(1);
        cur_sum.push_back(1);
        exp_max_diff.push_back(1);
        exp_max_diff_2.push_back(1);
    }
    prev_sum.pop_front(num_head_tiles);
    worker_sum.pop_front(num_head_tiles);
}

// Copies output tiles in destination-register batches instead of one lifecycle per tile.
template <uint32_t num_tiles>
void move_output_block(uint32_t input_cb, uint32_t output_cb) {
    constexpr uint32_t tiles_per_batch = DHT_GRANULARITY;
    static_assert(num_tiles % tiles_per_batch == 0);
    CircularBuffer input(input_cb);
    CircularBuffer output(output_cb);
    copy_tile_to_dst_init_short(input_cb);
    input.wait_front(num_tiles);
    output.reserve_back(num_tiles);
    for (uint32_t tile = 0; tile < num_tiles; tile += tiles_per_batch) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < tiles_per_batch; ++i) {
            copy_tile(input_cb, tile + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < tiles_per_batch; ++i) {
            pack_tile(i, output_cb);
        }
        tile_regs_release();
    }
    input.pop_front(num_tiles);
    output.push_back(num_tiles);
}

// Merge active tree children and publish or normalize the current softmax state.
template <uint32_t scale_fp32, VectorMode vector_mode, uint32_t Sq_chunk_t, uint32_t DHt, uint32_t tree_rounds>
inline void reduce_tree_state(
    const volatile uint32_t* children, uint32_t active_chunks, bool is_tree_root,
    uint32_t cb_cur_max, uint32_t cb_prev_max, uint32_t cb_cur_sum, uint32_t cb_prev_sum) {
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * DHt;

    // The writer publishes child states in round order as (sum, max, output).
    for (uint32_t round = 0; round < tree_rounds; ++round) {
        if (children[round] >= active_chunks) {
            continue;
        }
        optimized_attention_correction_block<scale_fp32, vector_mode>(
            cb_cur_max, cb_prev_max, cb_cur_sum, cb_prev_sum, Sq_chunk_t);

        if constexpr (DST_ACCUM_MODE) {
            // Preserve the separate copy, scaling, and add sequence for FP32 destination registers.
            move_output_block<out_chunk_tiles>(cb_out_o, cb_out_accumulate_im_2);
            mul_block_bcast_cols_inplace<Sq_chunk_t, DHt>(cb_out_accumulate_im, cb_exp_max_diff);
            mul_block_bcast_cols_inplace<Sq_chunk_t, DHt>(cb_out_accumulate_im_2, cb_exp_max_diff_2);
            add_block_inplace<true>(cb_out_accumulate_im, cb_out_accumulate_im_2, out_chunk_tiles);
        } else {
            mul_block_bcast_cols_inplace<Sq_chunk_t, DHt>(cb_out_accumulate_im, cb_exp_max_diff);
            // Accumulate the scaled child directly into the resident BF16 local state.
            mul_block_bcast_cols<Sq_chunk_t, DHt, false, true>(
                cb_out_o, cb_exp_max_diff_2, cb_out_accumulate_im);
        }

        CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);
        CircularBuffer(cb_m_in).pop_front(Sq_chunk_t);
        std::swap(cb_cur_max, cb_prev_max);
        std::swap(cb_cur_sum, cb_prev_sum);
    }
    if (is_tree_root) {
        recip_block_inplace(cb_prev_sum, Sq_chunk_t);
        mul_block_bcast_cols_inplace<Sq_chunk_t, DHt>(cb_out_accumulate_im, cb_prev_sum);
        pack_reconfig_data_format(cb_out_final);
        CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);
        move_output_block<out_chunk_tiles>(cb_out_accumulate_im, cb_out_final);
    } else if constexpr (tree_rounds > 0) {
        move_output_block<out_chunk_tiles>(cb_out_accumulate_im, cb_send_output);
        move_block<true>(cb_prev_max, cb_out_m, Sq_chunk_t);
        move_block<true>(cb_prev_sum, cb_out_l, Sq_chunk_t);
    }
}

// Returns the original compute-CB base in the pinned WH/BH 16-byte address units.
inline uint32_t state_buffer_base(uint32_t cb_id) {
    uint32_t base = 0;
    UNPACK(base = get_local_cb_interface(cb_id).fifo_limit - get_local_cb_interface(cb_id).fifo_size;);
    PACK(base = get_local_cb_interface(cb_id).fifo_limit - get_local_cb_interface(cb_id).fifo_size;);
    return base;
}

// Selects an empty task slice through the pinned WH/BH CB interface without resetting page counters.
inline void select_state_window(uint32_t cb_id, uint32_t base, uint32_t task_index, uint32_t tiles) {
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
    auto& cb = get_local_cb_interface(cb_id);
    const uint32_t size = tiles * cb.fifo_page_size;
    const uint32_t start = base + task_index * size;
    cb.fifo_size = size;
    cb.fifo_limit = start + size;
    UNPACK(cb.fifo_rd_ptr = start;);
    PACK(cb.fifo_wr_ptr = start; cb.fifo_wr_tile_ptr = 0; cb.fifo_num_pages = tiles;);
#endif
}

// Publishes a completed resident slice without moving or reformatting its tiles.
inline void publish_state(uint32_t cb_id, uint32_t tiles) {
    CircularBuffer state(cb_id);
    state.reserve_back(tiles);
    state.push_back(tiles);
    state.wait_front(tiles);
}

// Retires the working view only after Pack finishes, leaving its L1 contents resident.
inline void retire_state(uint32_t cb_id, uint32_t tiles) {
    CircularBuffer state(cb_id);
    state.wait_front(tiles);
    state.pop_front(tiles);
}

// Accumulates chronological chunks into resident per-output states, then reduces outputs in order.
void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(2);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(3);
    constexpr uint32_t qk_subblock_w = get_compile_time_arg_val(4);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(5);
    constexpr bool is_causal = get_compile_time_arg_val(6) == 1;
    constexpr bool use_half_tile = get_compile_time_arg_val(7);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(8);
    constexpr uint32_t tree_rounds = get_compile_time_arg_val(9);
    constexpr uint32_t storage_tasks = get_compile_time_arg_val(10);
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t qk_chunk_tiles = Sq_chunk_t * Sk_chunk_t;
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t k_chunk_tokens = Sk_chunk_t * tt::constants::TILE_HEIGHT;
    constexpr VectorMode vector_mode = use_half_tile ? VectorMode::R : VectorMode::RC;
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(0));
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
    const volatile uint32_t* positions = nullptr;
    if constexpr (is_causal) {
        CircularBuffer(cb_cur_pos).wait_front(1);
        positions = reinterpret_cast<const volatile uint32_t*>(CircularBuffer(cb_cur_pos).get_tile_address(0));
    }
    matmul_init(cb_q_in, cb_k_in);
    CircularBuffer(cb_q_in).wait_front(metadata[0] * q_chunk_tiles);
    const uint32_t query_base = state_buffer_base(cb_q_in);
    const bool switch_tasks = storage_tasks > 1 && metadata[0] > 1;
    constexpr uint32_t state_cbs[] = {cb_out_accumulate_im, cb_max_1, cb_max_2, cb_sum_1, cb_sum_2};
    uint32_t state_bases[5] = {};
    if constexpr (storage_tasks > 1) {
        for (uint32_t i = 0; i < 5; ++i) {
            state_bases[i] = state_buffer_base(state_cbs[i]);
            if (!switch_tasks) {
                select_state_window(state_cbs[i], state_bases[i], 0, i == 0 ? out_chunk_tiles : Sq_chunk_t);
            }
        }
    }
    uint32_t completed_parities[is_causal ? (storage_tasks + 31) / 32 : 1] = {};
    for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
        const auto* item = packed_kv_layout::item(metadata, ordinal);
        const uint32_t task_index = item[0];
        const auto* task = packed_kv_layout::task(metadata, task_index);
        const uint32_t position = is_causal ? positions[task[0]] : St * 32 - 1;
        if constexpr (is_causal) {
            if (position == UINT32_MAX || item[1] > position / k_chunk_tokens) {
                continue;
            }
        }
        const bool first_in_group = item[2] == 0;
        const bool apply_mask = is_causal && item[1] == position / k_chunk_tokens;
        UNPACK(get_local_cb_interface(cb_q_in).fifo_rd_ptr =
                   query_base + task_index * q_chunk_tiles * get_local_cb_interface(cb_q_in).fifo_page_size;);
        const bool odd_chunk = (item[2] & 1U) != 0;
        const uint32_t cb_cur_max = odd_chunk ? cb_max_2 : cb_max_1;
        const uint32_t cb_prev_max = odd_chunk ? cb_max_1 : cb_max_2;
        const uint32_t cb_cur_sum = odd_chunk ? cb_sum_2 : cb_sum_1;
        const uint32_t cb_prev_sum = odd_chunk ? cb_sum_1 : cb_sum_2;
        const uint32_t cb_out_mm = first_in_group ? cb_out_accumulate_im : cb_out_im;
        if (switch_tasks) {
            for (uint32_t i = 0; i < 5; ++i) {
                select_state_window(state_cbs[i], state_bases[i], task_index, i == 0 ? out_chunk_tiles : Sq_chunk_t);
            }
            if (!first_in_group) {
                publish_state(cb_out_accumulate_im, out_chunk_tiles);
                publish_state(cb_prev_max, Sq_chunk_t);
                publish_state(cb_prev_sum, Sq_chunk_t);
            }
        }
        reconfig_data_format(cb_k_in, cb_q_in);
        pack_reconfig_data_format(cb_qk_im);
        matmul_blocks(
            cb_q_in,
            cb_k_in,
            cb_qk_im,
            Sq_chunk_t,
            Sk_chunk_t,
            DHt,
            1,
            Sq_chunk_t,
            Sk_chunk_t / qk_subblock_w,
            DHt,
            1,
            qk_subblock_w,
            true);

        if (apply_mask) {
            reconfig_data_format(cb_qk_im, cb_mask_in);
            add_block_inplace<true>(cb_qk_im, cb_mask_in, qk_chunk_tiles);
        }

        // Keep logits unscaled; the scale is fused into the exponential and state correction.
        reconfig_data_format(cb_qk_im, cb_identity_scale_in);
        pack_reconfig_data_format(cb_cur_max);
        reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
            cb_cur_max, cb_prev_max, Sk_chunk_t, !first_in_group);
        reconfig_data_format(cb_qk_im, cb_cur_max);
        pack_reconfig_data_format(cb_qk_im);
        sub_exp_block_bcast_cols_inplace<cb_qk_im, Sq_chunk_t, scale_fp32, true, false, vector_mode>(
            cb_cur_max, cb_cur_sum, Sk_chunk_t);
        CircularBuffer(cb_qk_im).wait_front(qk_chunk_tiles);

        reconfig_data_format(cb_qk_im, cb_identity_scale_in);
        pack_reconfig_data_format(cb_cur_sum);
        reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
            cb_cur_sum, cb_cur_sum, Sk_chunk_t, false);

        reconfig_data_format(cb_v_in, cb_qk_im);
        pack_reconfig_data_format(cb_out_im);
        matmul_blocks(
            cb_qk_im,
            cb_v_in,
            cb_out_mm,
            Sq_chunk_t,
            DHt,
            Sk_chunk_t,
            1,
            Sq_chunk_t,
            DHt / out_subblock_w,
            Sk_chunk_t,
            1,
            out_subblock_w,
            false);
        reconfig_data_format_srca(cb_out_im);
        CircularBuffer(cb_qk_im).pop_front(qk_chunk_tiles);

        if (!first_in_group) {
            reconfig_data_format(cb_prev_max, cb_cur_max);
            pack_reconfig_data_format(cb_exp_max_diff);
            sub_exp_block<scale_fp32>(cb_prev_max, cb_cur_max, cb_exp_max_diff, Sq_chunk_t);
            CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);
            mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq_chunk_t);

            reconfig_data_format(cb_out_accumulate_im, cb_exp_max_diff);
            pack_reconfig_data_format(cb_out_accumulate_im);
            mul_block_bcast_cols<Sq_chunk_t, DHt, true, false>(
                cb_out_accumulate_im, cb_exp_max_diff, cb_out_accumulate_im);

            reconfig_data_format(cb_cur_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_cur_sum);
            add_block_inplace<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);

            reconfig_data_format(cb_out_accumulate_im, cb_out_im);
            pack_reconfig_data_format(cb_out_accumulate_im);
            add_block_inplace<true>(cb_out_accumulate_im, cb_out_im, out_chunk_tiles);
        }

        if (switch_tasks) {
            retire_state(cb_out_accumulate_im, out_chunk_tiles);
            retire_state(cb_cur_max, Sq_chunk_t);
            retire_state(cb_cur_sum, Sq_chunk_t);
        }
        if constexpr (is_causal) {
            const uint32_t mask = 1U << (task_index & 31U);
            auto& word = completed_parities[task_index / 32];
            word = (word & ~mask) | (odd_chunk ? 0U : mask);
        }
    }
    UNPACK(get_local_cb_interface(cb_q_in).fifo_rd_ptr = query_base;);
    CircularBuffer(cb_q_in).pop_front(metadata[0] * q_chunk_tiles);
    for (uint32_t index = 0; index < metadata[0]; ++index) {
        const auto* task = packed_kv_layout::task(metadata, index);
        const uint32_t position = is_causal ? positions[task[0]] : St * 32 - 1;
        if constexpr (is_causal) {
            if (position == UINT32_MAX || task[3] > position / k_chunk_tokens) {
                continue;
            }
        }
        const bool odd_count = is_causal ? ((completed_parities[index / 32] >> (index & 31U)) & 1U) != 0
                                         : (task[2] & 1U) != 0;
        uint32_t cb_prev_max = odd_count ? cb_max_1 : cb_max_2;
        uint32_t cb_cur_max = odd_count ? cb_max_2 : cb_max_1;
        uint32_t cb_prev_sum = odd_count ? cb_sum_1 : cb_sum_2;
        uint32_t cb_cur_sum = odd_count ? cb_sum_2 : cb_sum_1;
        if (switch_tasks) {
            for (uint32_t i = 0; i < 5; ++i) {
                select_state_window(state_cbs[i], state_bases[i], index, i == 0 ? out_chunk_tiles : Sq_chunk_t);
            }
            publish_state(cb_out_accumulate_im, out_chunk_tiles);
            publish_state(cb_prev_max, Sq_chunk_t);
            publish_state(cb_prev_sum, Sq_chunk_t);
        }
        const uint32_t active_chunks = position / k_chunk_tokens + 1;
        reduce_tree_state<scale_fp32, vector_mode, Sq_chunk_t, DHt, tree_rounds>(
            task + packed_kv_layout::child_offset, active_chunks, task[3] == 0,
            cb_cur_max, cb_prev_max, cb_cur_sum, cb_prev_sum);
    }
    if constexpr (is_causal) {
        CircularBuffer(cb_cur_pos).pop_front(1);
    }
}
