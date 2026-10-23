#include <algorithm>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

#if (defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)) && defined(TRISC_PACK)
namespace prefill_streaming {

// The exponential replay and scalar PACK shortcut both assume full BF16 tiles.
constexpr bool full_bf16_tile(uint32_t cb) {
    return pack_dst_format[cb] == static_cast<uint32_t>(DataFormat::Float16_b) &&
           pack_src_format[cb] == pack_dst_format[cb] && pack_tile_num_faces[cb] == 4 &&
           pack_tile_face_r_dim[cb] == 16 && !pack_partial_face[cb] && !pack_narrow_tile[cb];
}

#ifdef ARCH_WORMHOLE
// Reuse the scalar MOP only if every streaming destination has the same descriptor.
constexpr bool uniform_pack() {
    for (uint32_t arg = 42; arg <= 51; ++arg) {
        if (!full_bf16_tile(kernel_compile_time_args[arg])) {
            return false;
        }
    }
    return true;
}
#endif
}  // namespace prefill_streaming
#endif

#if defined(ARCH_WORMHOLE) && defined(TRISC_PACK)
// Reuse the scalar MOP across matching CBs when configure_pack_width refreshes the packer.
template <>
inline void llk_pack_init<ckernel::PackMode::Default, false, true, true>(uint32_t cb, uint32_t width) {
    if constexpr (prefill_streaming::uniform_pack()) {
        if (width == 1 && llk_pack_internal::configured_num_tiles == 1 &&
            llk_pack_internal::configured_zero_output == p_pacr::P_ZERO_OUTPUT_DISABLED) {
            return;
        }
    }
    const uint32_t id = get_output_id(cb);
    _llk_pack_init_<ckernel::PackMode::Default, false, true, true>(
        pack_dst_format[id], get_output_face_r_dim(id), get_output_num_faces(id),
        get_output_partial_face(id), get_output_narrow_tile(id), width);
}
#endif

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp"
#include "research/attention_prefill/kernel/device/exp_replay.hpp"

namespace prefill_streaming {
constexpr uint32_t q_rows = get_compile_time_arg_val(6);
constexpr uint32_t k_rows = get_compile_time_arg_val(8);
constexpr uint32_t q_chunks = get_compile_time_arg_val(7);
constexpr uint32_t d = get_compile_time_arg_val(4);
constexpr uint32_t vd = get_compile_time_arg_val(5);
constexpr uint32_t planned_qk_h = get_compile_time_arg_val(12);
constexpr uint32_t planned_qk_w = get_compile_time_arg_val(11);
#ifdef ARCH_BLACKHOLE
// One row of eight scores also supplies eight K tiles to the first PV accumulation.
constexpr bool wide_d64 =
    d == 2 && vd == 2 && q_rows == 8 && k_rows == 32 && planned_qk_h == 2 && planned_qk_w == 4;
constexpr bool batch_exp = wide_d64;
#else
constexpr bool wide_d64 = false;
constexpr bool batch_exp = true;
#endif
constexpr uint32_t qk_h = wide_d64 ? 1 : planned_qk_h;
constexpr uint32_t qk_w = wide_d64 ? 8 : planned_qk_w;
constexpr uint32_t pv_w = get_compile_time_arg_val(17);
constexpr uint32_t dst_tiles = compute_kernel_lib::DEST_AUTO_LIMIT;
constexpr uint32_t pv_h = ttnn::transformer::sdpa::streaming_qktv_h(get_compile_time_arg_val(18), pv_w, dst_tiles, q_rows);
constexpr uint32_t scale = get_compile_time_arg_val(27);
constexpr uint32_t q = get_compile_time_arg_val(34);
constexpr uint32_t k = get_compile_time_arg_val(35);
constexpr uint32_t v = get_compile_time_arg_val(36);
constexpr uint32_t mask = get_compile_time_arg_val(37);
constexpr uint32_t identity = get_compile_time_arg_val(39);
constexpr uint32_t col_identity = get_compile_time_arg_val(40);
constexpr uint32_t recip = get_compile_time_arg_val(42);
constexpr uint32_t output = get_compile_time_arg_val(43);
constexpr uint32_t score = get_compile_time_arg_val(44);
constexpr uint32_t correction = get_compile_time_arg_val(51);
constexpr uint32_t qk_groups = q_rows / qk_h;
constexpr uint32_t pv_groups = (q_rows + pv_h - 1) / pv_h;

// Run the score exponential on eight adjacent BF16 DST tiles with a single SFPU start and drain.
static void subtract_exp(
    const AccumulatorHalf& cur, uint32_t group, uint32_t col, uint32_t width, bool configured = false) {
#if (defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)) && defined(TRISC_PACK) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (batch_exp && !DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf && APPROX &&
                  full_bf16_tile(score) && qk_h * qk_w == 8) {
        if (width == qk_w) {
            const uint32_t row = group * qk_h;
            sub_bcast_cols_init_short_custom(score, cur.max, width);
            tile_regs_wait();
            llk_pack_relu_config(ReluConfig::zero());
            replay_exp_tiles(8);
            TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
            if (!configured) {
                configure_row_pack_width(score, width);
            }
            pack_contiguous_rows_nocfg(score, row, qk_h, k_rows, col, width);
            configure_single_tile_pack(cur.sum);
            // Initialize every independent row before switching the packer to accumulation mode.
            if (col == 0) {
                llk_pack_reconfig_l1_acc(0);
                for (uint32_t r = 0; r < qk_h; ++r) {
                    pack_tile<true>(r * width, cur.sum, row + r);
                }
            }
            const uint32_t first = col == 0 ? 1 : 0;
            if (first < width) {
                llk_pack_reconfig_l1_acc(1);
                for (uint32_t r = 0; r < qk_h; ++r) {
                    for (uint32_t c = first; c < width; ++c) {
                        pack_tile<true>(r * width + c, cur.sum, row + r);
                    }
                }
            }
            tile_regs_release();
            llk_pack_relu_config(ReluConfig::none());
            llk_pack_reconfig_l1_acc(0);
            return;
        }
    }
#endif
    sub_exp_block_bcast_cols<false, scale, true>(score, cur.max, cur.sum, k_rows, group, col, qk_h, width, configured);
}

// Acquire the PACK publication before UNPACK first consumes its in-place probabilities.
inline void wait_for_scores() {
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
}

#ifdef ARCH_WORMHOLE
// Specialize the hot no-MOP loop so UNPACK and MATH see constant tile dimensions and strides.
static __attribute__((noinline)) void full_qk_subblock(uint32_t group, uint32_t col) {
    const uint32_t row = group * qk_h;
    tile_regs_acquire();
    for (uint32_t i = 0; i < d; ++i) {
        matmul_block_no_mop(q, k, row * d + i, col + i * k_rows, 0, true, qk_w, qk_h, d);
    }
    tile_regs_commit();
    tile_regs_wait();
    if (group != 0) {
        configure_row_pack_width(score, qk_w);
    }
    pack_contiguous_rows_nocfg(score, row, qk_h, k_rows, col, qk_w);
    tile_regs_release();
}
#endif

// Stream QK subblocks, mask the diagonal and reduce the maximum of each Q row.
static void produce_scores(
    const AccumulatorHalf& prev, const AccumulatorHalf& cur, uint32_t q_start, uint32_t k_start,
    uint32_t active_k, uint32_t width, bool first, bool last, bool keep_kv) {
    const bool trigger = active_k == k_rows && k_rows % 2 == 0 && k_rows / width > 1;
    const uint32_t half = active_k / 2;
    exp_packthread_tile_init<true, scale, InputClamping::None>();
    CircularBuffer(score).reserve_back(q_rows * k_rows);
    CircularBuffer(cur.sum).reserve_back(q_rows);
    CircularBuffer(k).wait_front(d * k_rows);
    for (uint32_t group = 0; group < qk_groups; ++group) {
        sdpa_maybe_pack_reconfig_data_format<output, score>();
        sdpa_maybe_reconfig_data_format<score, k, identity, q>();
        mm_no_mop_init_short(q, k, true, width, qk_h, d);
        configure_row_pack_width(score, width);
        // A diagonal at or after the midpoint leaves the first half ready before mask stamping.
        const bool overlap = trigger && q_start + group * qk_h >= k_start + half;
        for (uint32_t col = 0; col < active_k; col += width) {
            if (group != 0) {
                sdpa_maybe_reconfig_data_format<k, score, q, score>();
                subtract_exp(cur, group - 1, col, width, true);
                sdpa_maybe_pack_reconfig_data_format<recip, score>();
                sdpa_maybe_reconfig_data_format<score, k, score, q>();
                mm_no_mop_reinit_short(q, k, true, width, qk_h, d);
            }
#ifdef ARCH_WORMHOLE
            if ((d == 2 || d == 4) && width == qk_w) {
                full_qk_subblock(group, col);
            } else
#endif
            {
                blocked_matmul_and_pack<true, k_rows, k_rows>(
                    q, k, score, group * qk_h * d, col, group, col, width, qk_h, d, d, group == 0);
            }
            if (overlap && col < half && col + width >= half) {
                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::UNPACK_MATH_DONE)));
            }
        }
        sdpa_maybe_reconfig_data_format<k, score, q, score>();
        // Softmax and PV read only active_k columns; earlier complete K blocks need no causal stamp.
        if (q_start + group * qk_h < k_start + active_k) {
            begin_mask_l1_accumulate<false>(score, mask);
            apply_lightweight_mask_streaming<k_rows, true>(
                mask, score, group, 0, false, 0, qk_h, true, 0, 1, 0, 0, 0, q_start, k_start, active_k);
            end_mask_l1_accumulate();
        }
        cb_push_back_hold_wr_ptr(score, qk_h * k_rows);
        if (trigger) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::FPU_SFPU)));
        }
        CircularBuffer(cur.max).reserve_back(qk_h);
        configure_single_tile_pack(cur.max);
        reduce_c_row_group<score, identity, k_rows>(
            cur.max, prev.max, group, !first, qk_h, active_k, trigger, INVALID_CB, overlap);
        CircularBuffer(cur.max).push_back(qk_h);
    }
    if (!keep_kv) {
        CircularBuffer(k).pop_front(d * k_rows);
    }
    if (last) {
        sdpa_cb_pop_front_out_of_line(q, q_rows * d);
    }
}

// Compute one PV section, keeping the physical score-row stride for shortened causal tails.
static void multiply_values(
    uint32_t out, uint32_t row, uint32_t out_group, uint32_t height, uint32_t k_begin, uint32_t inner) {
    sdpa_maybe_reconfig_data_format<output, v, output, score>(out, out);
#ifdef TRISC_MATH
    if constexpr (MATH_FIDELITY == MathFidelity::LoFi) {
        mm_no_mop_init_short(score, v, false, pv_w, height, k_rows);
    } else
#endif
    {
        mm_no_mop_reinit_short(score, v, false, pv_w, height, k_rows);
    }
    configure_row_pack_width(out, pv_w);
    for (uint32_t col = 0; col < vd; col += pv_w) {
        blocked_matmul_and_pack<false, vd, vd>(
            score, v, out, row * k_rows + k_begin, k_begin * vd + col, out_group, col,
            pv_w, height, inner, k_rows, true);
    }
    sdpa_maybe_reconfig_data_format<v, score, score, score>();
}

// Drain the final QK group and widen the first PV only when its input rows are already normalized.
static void start_values(const AccumulatorHalf& cur, uint32_t active_k, uint32_t width) {
    constexpr bool first_pv_ready = pv_h <= q_rows - qk_h;
    uint32_t band = width;
#ifdef ARCH_WORMHOLE
    if (first_pv_ready && width < 8 && 8 % width == 0 && active_k % 8 == 0) {
        band = 8;
    }
#endif
    CircularBuffer(cur.out).reserve_back(q_rows * vd);
    for (uint32_t begin = 0; begin < active_k; begin += band) {
        // Waiting for the final group's max also establishes that the whole score block was published.
        for (uint32_t col = begin; col < begin + band; col += width) {
            subtract_exp(cur, qk_groups - 1, col, width);
        }
        // Earlier rows can enter PV while the last score group is still being packed.
        if (!first_pv_ready || begin + band == active_k) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        }
        if constexpr (!first_pv_ready) {
            wait_for_scores();
        }
        if (begin == 0) {
            CircularBuffer(v).wait_front(k_rows * vd);
        } else {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        multiply_values(cur.out, 0, 0, pv_h, begin, band);
        if (begin != 0) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        }
    }
}

// Publish each corrected PV group and normalize to output on the last K block.
template <uint32_t height>
static void finish_rows(
    const AccumulatorHalf& prev, const AccumulatorHalf& cur, uint32_t row, bool first, bool last) {
    if (!first) {
        PACK((llk_pack_reconfig_l1_acc(1)));
        salad_correct_fused<height, vd, dst_tiles>(prev.out, prev.sum, correction, cur.out, cur.sum, 0, row / height, 0);
        CircularBuffer(correction).pop_front(height);
        CircularBuffer(prev.out).pop_front(height * vd);
        PACK((llk_pack_reconfig_l1_acc(0)));
    }
    CircularBuffer(cur.sum).push_back(height);
    CircularBuffer(cur.out).push_back(height * vd);
    if (last) {
        normalize_row_streaming<false, vd, dst_tiles, col_identity, recip, output, scale>(
            cur.sum, cur.out, height, cur.max);
    }
}

// Produce a correction factor for the current PV row group's old numerator and denominator.
static void prepare_correction(const AccumulatorHalf& prev, const AccumulatorHalf& cur, uint32_t row, uint32_t height) {
    CircularBuffer(correction).reserve_back(height);
    sub_exp_first_col_blocks<false, scale>(prev.max, cur.max, correction, row / height, height);
    CircularBuffer(correction).push_back(height);
}

// Interleave later PV groups with online correction and retire the score tile rectangle.
static void finish_values(
    const AccumulatorHalf& prev, const AccumulatorHalf& cur, uint32_t active_k, bool first, bool last, bool keep_kv) {
    exp_packthread_tile_init<EXP_APPROX_MODE>();
    for (uint32_t group = 1; group < pv_groups; ++group) {
        const uint32_t row = group * pv_h;
        const uint32_t height = std::min(q_rows - row, pv_h);
        if (!first) {
            prepare_correction(prev, cur, row - pv_h, pv_h);
        }
        // Earlier outputs have been published except for the previous full group.
        if constexpr (pv_h <= q_rows - qk_h) {
            if (group == (q_rows - qk_h) / pv_h) {
                wait_for_scores();
            }
        }
        multiply_values(cur.out, row, pv_h / height, height, 0, active_k);
        if (!first && group + 1 == pv_groups) {
            prepare_correction(prev, cur, row, height);
        }
        finish_rows<pv_h>(prev, cur, row - pv_h, first, last);
    }
    constexpr uint32_t tail = q_rows - (pv_groups - 1) * pv_h;
    if (pv_groups == 1 && !first) {
        prepare_correction(prev, cur, 0, tail);
    }
    finish_rows<tail>(prev, cur, q_rows - tail, first, last);
    if (!keep_kv) {
        CircularBuffer(v).pop_front(k_rows * vd);
    }
    CircularBuffer(score).pop_front(q_rows * k_rows);
}
}  // namespace prefill_streaming

// Execute the causal prefill schedule with the same Q remapping and K/V ownership as the reader.
void kernel_main() {
    using namespace prefill_streaming;
    static_assert(get_compile_time_arg_val(23) && get_compile_time_arg_val(30) && !get_compile_time_arg_val(24) &&
                  !get_compile_time_arg_val(25) && !get_compile_time_arg_val(26) && !get_compile_time_arg_val(28) &&
                  !get_compile_time_arg_val(29));
    static_assert(q_rows % qk_h == 0 && vd % pv_w == 0 && qk_h * qk_w <= dst_tiles && pv_h * pv_w <= dst_tiles);
    static_assert(q_rows % pv_h == 0 || q_rows % pv_h == 1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(q, k, output);
    matmul_init(q, k);
    CircularBuffer(identity).wait_front(1);
    CircularBuffer(mask).wait_front(2 + (get_compile_time_arg_val(32) != 0));
    init_sdpa_streaming_semaphores();
    const uint32_t start = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t flat = start + i;
        const uint32_t q_chunk = remap_q_index(flat, q_chunks, get_compile_time_arg_val(33)) % q_chunks;
        const uint32_t q_start = q_chunk * q_rows;
        const uint32_t end = q_start + q_rows;
        const bool retain = retain_first_kv_after<q_rows, k_rows, PREFILL_REUSE_FIRST_KV>(
            q_chunk, flat, q_chunks, i + 1 < count);
        AccumulatorHalf prev = {get_compile_time_arg_val(49), get_compile_time_arg_val(47), get_compile_time_arg_val(45)};
        AccumulatorHalf cur = {get_compile_time_arg_val(50), get_compile_time_arg_val(48), get_compile_time_arg_val(46)};
        CircularBuffer(q).wait_front(q_rows * d);
        for (uint32_t k_start = 0; k_start < end; k_start += k_rows) {
            const uint32_t active_k = std::min(end - k_start, k_rows);
            // Causal prefixes end on a Q or K block boundary.
            constexpr bool fixed_width = q_rows % qk_w == 0 && k_rows % qk_w == 0;
            const uint32_t width = fixed_width || active_k == k_rows ? qk_w : largest_factor_le(active_k, qk_w);
            const bool first = k_start == 0;
            const bool last = end - k_start <= k_rows;
            produce_scores(prev, cur, q_start, k_start, active_k, width, first, last, retain);
            start_values(cur, active_k, width);
            finish_values(prev, cur, active_k, first, last, retain);
            if (!first) {
                sdpa_cb_pop_front_out_of_line(prev.max, q_rows);
                sdpa_cb_pop_front_out_of_line(prev.sum, q_rows);
            }
            if (last) {
                sdpa_cb_pop_front_out_of_line(cur.max, q_rows);
            } else {
                std::swap(prev, cur);
            }
        }
    }
}
