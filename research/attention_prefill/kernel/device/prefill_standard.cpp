#include <algorithm>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/experimental/sdpa_sub_custom.h"
#include "research/attention_prefill/kernel/device/exp_replay.hpp"
#include "research/attention_prefill/kernel/device/kv_reuse.hpp"

namespace {

constexpr uint32_t q_rows = get_compile_time_arg_val(6);
constexpr uint32_t k_cols = get_compile_time_arg_val(8);
constexpr uint32_t q_chunks = get_compile_time_arg_val(7);
constexpr uint32_t q_depth = get_compile_time_arg_val(4);
constexpr uint32_t v_depth = get_compile_time_arg_val(5);
constexpr uint32_t qk_h = get_compile_time_arg_val(12);
constexpr uint32_t qk_w = get_compile_time_arg_val(11);
constexpr uint32_t scale_bits = get_compile_time_arg_val(27);
constexpr uint32_t dst_limit = compute_kernel_lib::DEST_AUTO_LIMIT;
constexpr uint32_t group_rows = PREFILL_QK_GROUP_ROWS;
constexpr uint32_t q = get_compile_time_arg_val(34);
constexpr uint32_t k = get_compile_time_arg_val(35);
constexpr uint32_t v = get_compile_time_arg_val(36);
constexpr uint32_t mask = get_compile_time_arg_val(37);
constexpr uint32_t identity = get_compile_time_arg_val(39);
constexpr uint32_t column_identity = get_compile_time_arg_val(40);
constexpr uint32_t out = get_compile_time_arg_val(43);
constexpr uint32_t score = get_compile_time_arg_val(44);
constexpr uint32_t correction = get_compile_time_arg_val(51);
constexpr bool single_score = q_rows == 1 && k_cols == 1 && get_compile_time_arg_val(9) == 1;
constexpr bool positive_scale = scale_bits >= 0x00800000u && scale_bits < 0x7f800000u;
#if defined(PREFILL_STANDARD_FAST_MATH) && !defined(DISABLE_SFPLOADMACRO)
constexpr bool fast_math = positive_scale;
#else
constexpr bool fast_math = false;
#endif
static_assert(q_rows % group_rows == 0 && group_rows % qk_h == 0 && k_cols % qk_w == 0);
static_assert(get_compile_time_arg_val(23) == 1 && get_compile_time_arg_val(24) == 0 &&
              get_compile_time_arg_val(25) == 0 && get_compile_time_arg_val(26) == 0 &&
              get_compile_time_arg_val(28) == 0 && get_compile_time_arg_val(29) == 0 &&
              get_compile_time_arg_val(30) == 0 && get_compile_time_arg_val(32) == 0);
static_assert(compute_kernel_lib::get_fp32_dest_acc_enabled() && dst_limit >= 4);

// Pick the widest legal single-row PV subblock that tiles the complete output head.
constexpr uint32_t pv_width() {
    for (uint32_t width = std::min<uint32_t>(4, v_depth); width > 1; --width) {
        if (v_depth % width == 0) {
            return width;
        }
    }
    return 1;
}

// A zero or negative scale needs the explicitly masked suffix just as in standard SDPA.
inline uint32_t live_cols(uint32_t row, uint32_t q_begin, uint32_t k_begin) {
    return positive_scale && q_begin >= k_begin ? std::min(k_cols, q_begin + row - k_begin + 1) : k_cols;
}

// Paint the causal diagonal before packing QK and materialize masked suffixes on dense rows.
inline void prepare_mask(uint32_t q_begin, uint32_t k_begin) {
    if (q_begin >= k_begin + k_cols) {
        return;
    }
    reconfig_data_format_srca(mask);
    copy_tile_to_dst_init_short(mask);
    pack_reconfig_data_format(score);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_acquire();
    copy_tile(mask, 1, 0);
    copy_tile(mask, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < group_rows; ++r) {
        const uint32_t q_pos = q_begin + r;
        if (q_pos >= k_begin && q_pos - k_begin < k_cols) {
            pack_tile<true>(0, score, r * k_cols + q_pos - k_begin);
        }
        if (!positive_scale || q_begin < k_begin) {
            const uint32_t first_masked = q_pos < k_begin ? 0 : q_pos - k_begin + 1;
            for (uint32_t c = first_masked; c < k_cols; ++c) {
                pack_tile<true>(1, score, r * k_cols + c);
            }
        }
    }
    tile_regs_release();
}

// Compute QK through its last live column subblock while retaining the original row stride.
inline void query_key(uint32_t q_first, uint32_t q_begin, uint32_t k_begin) {
    CircularBuffer(score).reserve_back(group_rows * k_cols);
    if constexpr (!single_score) {
        prepare_mask(q_begin, k_begin);
    }
    reconfig_data_format(k, q);
    pack_reconfig_data_format(score);
    matmul_block_init(q, k, true, qk_w, qk_h, q_depth);
    for (uint32_t row = 0; row < group_rows; row += qk_h) {
        const uint32_t stop = live_cols(row + qk_h - 1, q_begin, k_begin);
        for (uint32_t col = 0; col < stop; col += qk_w) {
            tile_regs_acquire();
            for (uint32_t inner = 0; inner < q_depth; ++inner) {
                matmul_block(q, k, (q_first + row) * q_depth + inner, col + inner * k_cols,
                             0, true, qk_w, qk_h, q_depth);
            }
            if constexpr (single_score) {
                reconfig_data_format_srca(mask);
                copy_tile_to_dst_init_short(mask);
                copy_tile(mask, 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < qk_h; ++r) {
                for (uint32_t c = 0; c < qk_w; ++c) {
                    const uint32_t query_tile = q_begin + row + r;
                    const uint32_t key_tile = k_begin + col + c;
                    const bool dense = !positive_scale || q_begin < k_begin;
                    const bool accumulate = !single_score &&
                        (key_tile == query_tile || (dense && key_tile > query_tile));
                    if (accumulate) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                    pack_tile<true>(r * qk_w + c, score, r * k_cols + col + c);
                    if (accumulate) {
                        PACK((llk_pack_reconfig_l1_acc(0)));
                    }
                }
            }
            tile_regs_release();
        }
        CircularBuffer(score).push_back(qk_h * k_cols);
    }
}

#if (defined(TRISC_UNPACK) || defined(TRISC_MATH)) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
// Full FP32 score tiles unpack to TF32; the identity scaler has four BF16 faces.
constexpr bool full_score_faces =
    unpack_src_format[score] == 0 && unpack_dst_format[score] == 4 &&
    unpack_src_format[identity] == 5 && unpack_dst_format[identity] == 5 &&
    unpack_tile_num_faces[score] == 4 && unpack_tile_r_dim[score] == 32 && unpack_tile_c_dim[score] == 32 &&
    unpack_tile_num_faces[identity] == 4 && unpack_tile_r_dim[identity] == 32 && unpack_tile_c_dim[identity] == 32;
#endif

#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
// Advance one score page in the current Blackhole unpack context, after outstanding THCON work.
template <uint32_t reg>
ALWI void next_score_address() {
    TTI_RDCFG(p_gpr_unpack::TMP0, reg);
    TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP_LO);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, p_cfg::WRCFG_32b, reg);
    TTI_NOP;
}

// Feed contiguous score pages and the same scaler to each ordinary four-face reduction MOP.
ALWI void unpack_score_span(uint32_t tile, uint32_t count) {
    const uint32_t score_id = get_operand_id(score);
    const uint32_t scale_id = get_operand_id(identity);
    const auto& src = get_local_cb_interface(score_id);
    const auto& scalar = get_local_cb_interface(scale_id);
    LLK_ASSERT(cb_access_within_bounds(score_id, tile, count), "Score span exceeds circular buffer");
    LLK_ASSERT(cb_access_within_bounds(scale_id, 0, 1), "Missing row reduction scaler");
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(
        src.fifo_rd_ptr - 1 + src.fifo_page_size * tile, scalar.fifo_rd_ptr - 1, get_cfg_pointer());
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TT_SETDMAREG(0, LOWER_HALFWORD(src.fifo_page_size), 0, LO_16(p_gpr_unpack::TMP_LO));
    TTI_SETDMAREG(0, 0, 0, HI_16(p_gpr_unpack::TMP_LO));
    for (uint32_t j = 0; j < count; ++j) {
        if (j != 0) {
            if (unp_cfg_context == 0) {
                next_score_address<THCON_SEC0_REG3_Base_address_ADDR32>();
            } else {
                next_score_address<THCON_SEC0_REG3_Base_cntx1_address_ADDR32>();
            }
        }
        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        ckernel::ckernel_template::run();
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

// Carry face maxima directly between consecutive full tiles and transpose on the last live tile.
inline void max_tile(uint32_t tile, uint32_t slot, bool last) {
#if defined(TRISC_MATH) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
    if constexpr (fast_math && full_score_faces) {
        if (!last) {
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(slot);
            reduce_row_pool_all_faces<PoolType::MAX, is_high_fidelity(MATH_FIDELITY)>(2);
            reduce_row_advance_dest(false);
            reduce_row_pool_all_faces<PoolType::MAX, is_high_fidelity(MATH_FIDELITY)>(2);
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_BD);
            return;
        }
    }
#endif
    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(score, identity, tile, 0, slot);
}

// Reduce each live score row and merge the preceding block maximum when present.
inline void row_max(uint32_t first, uint32_t q_begin, uint32_t k_begin, uint32_t cur, uint32_t prev, bool merge) {
    CircularBuffer(score).wait_front(group_rows * k_cols);
    CircularBuffer(cur).reserve_back(group_rows);
    if (merge) {
        CircularBuffer(prev).wait_front(first + group_rows);
    }
    reconfig_data_format(score, identity);
    pack_reconfig_data_format(cur);
    binary_max_tile_init();
#ifdef ARCH_BLACKHOLE
    const uint32_t width = merge ? 3 : 4;
#else
    constexpr uint32_t width = 1;
#endif
    for (uint32_t base = 0; base < group_rows; base += width) {
        const uint32_t count = std::min(group_rows - base, width);
        reconfig_data_format_srca(score);
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(score, identity, cur);
        for (uint32_t slot = 0; slot < count; ++slot) {
            const uint32_t r = base + slot, live = live_cols(r, q_begin, k_begin);
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
            if constexpr (fast_math && full_score_faces && k_cols > 1) {
                for (uint32_t c = 0; c < live; c += 32) {
                    unpack_score_span(r * k_cols + c, std::min<uint32_t>(32, live - c));
                }
                continue;
            }
#endif
            for (uint32_t c = 0; c < live; ++c) {
                max_tile(r * k_cols + c, slot, c + 1 == live);
            }
        }
        reduce_uninit();
        if (merge) {
            reconfig_data_format_srca(prev);
            copy_tile_to_dst_init_short(prev);
            for (uint32_t slot = 0; slot < count; ++slot) {
                copy_tile(prev, first + base + slot, 3);
                binary_max_tile(slot, 3, slot, VectorMode::C);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_block(0, cur, count);
        tile_regs_release();
    }
    CircularBuffer(cur).push_back(group_rows);
}

// Execute each full tile's exp macro twice and drain the SFPU once per contiguous DST group.
inline void exponentiate(uint32_t tiles) {
#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && !defined(DISABLE_SFPLOADMACRO)
    if constexpr (fast_math) {
#ifdef TRISC_MATH
        replay_exp_tiles(tiles);
#endif
        return;
    }
#endif
    for (uint32_t j = 0; j < tiles; ++j) {
        exp_tile<true, false, InputClamping::None, 32>(j, VectorMode::None);
    }
}

// Replace score pages with probabilities and accumulate each row's partial denominator in FP32.
inline void probabilities(uint32_t first, uint32_t q_begin, uint32_t k_begin, uint32_t maximum, uint32_t sum) {
    constexpr uint32_t batch = std::min<uint32_t>(4, k_cols);
    CircularBuffer(maximum).wait_front(first + group_rows);
    if constexpr (!single_score) {
        CircularBuffer(sum).reserve_back(group_rows);
    }
    reconfig_data_format(score, maximum);
    if constexpr (fast_math) {
        sub_bcast_cols_init_short_custom(score, maximum, batch);
    } else {
        sub_bcast_cols_init_short(score, maximum);
    }
    exp_tile_init<true, scale_bits, InputClamping::None>();
    pack_reconfig_data_format(score);
    PACK((llk_pack_relu_config(ReluConfig::zero())));
    for (uint32_t r = 0; r < group_rows; ++r) {
        const uint32_t live = live_cols(r, q_begin, k_begin);
        for (uint32_t col = 0; col < live; col += batch) {
            const uint32_t tiles = std::min(batch, live - col);
            tile_regs_acquire();
            if constexpr (fast_math) {
                sub_tiles_bcast_cols_custom(score, maximum, 0, first + r, 0, tiles);
            } else {
                for (uint32_t j = 0; j < tiles; ++j) {
                    sub_tiles_bcast_cols(score, maximum, j, first + r, j);
                }
            }
            exponentiate(tiles);
            tile_regs_commit();
            CircularBuffer(score).pop_front(tiles);
            CircularBuffer(score).reserve_back(tiles);
            tile_regs_wait();
            if constexpr (!single_score) {
                pack_reconfig_data_format(sum, score);
            }
            pack_block(0, score, tiles);
            CircularBuffer(score).push_back(tiles);
            if constexpr (!single_score) {
                pack_reconfig_data_format(score, sum);
                for (uint32_t j = 0; j < tiles; ++j) {
                    PACK((llk_pack_reconfig_l1_acc(col != 0 || j != 0)));
                    pack_tile<true>(j, sum, r);
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
            tile_regs_release();
        }
        if (live < k_cols) {
            CircularBuffer(score).pop_front(k_cols - live);
            CircularBuffer(score).reserve_back(k_cols - live);
            CircularBuffer(score).push_back(k_cols - live);
        }
    }
    PACK((llk_pack_relu_config(ReluConfig::none())));
    if constexpr (!single_score) {
        CircularBuffer(sum).push_back(group_rows);
    }
}

// Multiply each probability row by only the value tiles it consumed.
inline void probability_value(uint32_t q_begin, uint32_t k_begin, uint32_t dest) {
    constexpr uint32_t width = pv_width();
    reconfig_data_format(v, score);
    pack_reconfig_data_format(dest);
    matmul_block_init(score, v, false, width, 1, k_cols);
    CircularBuffer(score).wait_front(group_rows * k_cols);
    CircularBuffer(dest).reserve_back(group_rows * v_depth);
    for (uint32_t r = 0; r < group_rows; ++r) {
        const uint32_t live = live_cols(r, q_begin, k_begin);
        for (uint32_t col = 0; col < v_depth; col += width) {
            tile_regs_acquire();
            for (uint32_t inner = 0; inner < live; ++inner) {
                matmul_block(score, v, r * k_cols + inner, col + inner * v_depth, 0, false, width, 1, k_cols);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_block(0, dest, width);
            tile_regs_release();
        }
    }
    CircularBuffer(dest).push_back(group_rows * v_depth);
    if constexpr (!single_score) {
        CircularBuffer(score).pop_front(group_rows * k_cols);
    }
}

// Add the scaled preceding denominator directly to the current FP32 row sum.
inline void correct_sum(uint32_t previous, uint32_t current) {
    reconfig_data_format(previous, correction);
    pack_reconfig_data_format(current);
    mul_bcast_cols_init_short(previous, correction);
    CircularBuffer(previous).wait_front(q_rows);
    CircularBuffer(current).wait_front(q_rows);
    CircularBuffer(correction).wait_front(q_rows);
    PACK((llk_pack_reconfig_l1_acc(1)));
    for (uint32_t row = 0; row < q_rows; ++row) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(previous, correction, row, row, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, current, row);
        tile_regs_release();
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    CircularBuffer(previous).pop_front(q_rows);
    CircularBuffer(current).pop_front(q_rows);
    CircularBuffer(current).reserve_back(q_rows);
    CircularBuffer(current).push_back(q_rows);
}

// Reduce the single probability tile and take its reciprocal in the same DST section.
inline void single_reciprocal() {
    matmul_block_init(score, column_identity, false, 1, 1, 1);
    reconfig_data_format(column_identity, score);
    pack_reconfig_data_format(score);
    tile_regs_acquire();
    matmul_block(score, column_identity, 0, 0, 0, false, 1, 1, 1);
    recip_tile_init();
    MATH((recip_tile_first_column(0)));
    tile_regs_commit();
    CircularBuffer(score).pop_front(1);
    CircularBuffer(score).reserve_back(1);
    tile_regs_wait();
    pack_tile(0, score);
    tile_regs_release();
    CircularBuffer(score).push_back(1);
}
}  // namespace

// Run standard causal attention on the worker's contiguous range of zigzag query chunks.
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(q, k, out);
    matmul_init(q, k);
    CircularBuffer(mask).wait_front(2);
    CircularBuffer(identity).wait_front(1);
    if constexpr (single_score) {
        CircularBuffer(column_identity).wait_front(1);
    }
    const uint32_t begin = get_arg_val<uint32_t>(5);
    const uint32_t count = get_arg_val<uint32_t>(6);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t flat = begin + i;
        const uint32_t chunk = remap_q_index(flat, q_chunks, get_compile_time_arg_val(33) == 1) % q_chunks;
        const uint32_t q_begin = chunk * q_rows;
        const bool keep = retain_first_kv_after<q_rows, k_cols, PREFILL_REUSE_FIRST_KV, false>(
            chunk, flat, q_chunks, i + 1 < count);
        uint32_t previous_max = get_compile_time_arg_val(47), current_max = get_compile_time_arg_val(48);
        uint32_t previous_sum = get_compile_time_arg_val(49);
        uint32_t current_sum = single_score ? score : get_compile_time_arg_val(50);
        uint32_t previous_out = get_compile_time_arg_val(45), current_out = get_compile_time_arg_val(46);
        CircularBuffer(q).wait_front(q_rows * q_depth);
        for (uint32_t k_begin = 0; k_begin < q_begin + q_rows; k_begin += k_cols) {
            CircularBuffer(k).wait_front(k_cols * q_depth);
            for (uint32_t first = 0; first < q_rows; first += group_rows) {
                const uint32_t group_begin = q_begin + first;
                query_key(first, group_begin, k_begin);
                if (first + group_rows == q_rows && !keep) {
                    CircularBuffer(k).pop_front(k_cols * q_depth);
                }
                row_max(first, group_begin, k_begin, current_max, previous_max, k_begin != 0);
                probabilities(first, group_begin, k_begin, current_max, current_sum);
                if (first == 0) {
                    CircularBuffer(v).wait_front(k_cols * v_depth);
                }
                probability_value(group_begin, k_begin, current_out);
            }
            if (!keep) {
                CircularBuffer(v).pop_front(k_cols * v_depth);
            }
            if (k_begin != 0) {
                reconfig_data_format(previous_max, current_max);
                sub_exp_block<scale_bits>(previous_max, current_max, correction, q_rows);
                CircularBuffer(previous_max).pop_front(q_rows);
                correct_sum(previous_sum, current_sum);
                mul_block_bcast_cols<q_rows, v_depth, false, true>(previous_out, correction, current_out);
            }
            std::swap(previous_max, current_max);
            std::swap(previous_sum, current_sum);
            std::swap(previous_out, current_out);
        }
        if constexpr (single_score) {
            single_reciprocal();
        } else {
            matmul_reduce<q_rows>(column_identity, previous_sum);
            recip_block_inplace(previous_sum, q_rows);
        }
        mul_block_bcast_cols<q_rows, v_depth, false, false>(previous_out, previous_sum, out);
        CircularBuffer(previous_max).pop_front(q_rows);
        CircularBuffer(q).pop_front(q_rows * q_depth);
    }
}
