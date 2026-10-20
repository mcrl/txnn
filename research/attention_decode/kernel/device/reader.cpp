#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "research/attention_decode/kernel/device/packed_kv_layout.hpp"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"

constexpr uint32_t cb_q = tt::CBIndex::c_0;
constexpr uint32_t cb_k = tt::CBIndex::c_1;
constexpr uint32_t cb_v = tt::CBIndex::c_2;
constexpr uint32_t cb_q_stage = tt::CBIndex::c_4;
constexpr uint32_t cb_writer_position = tt::CBIndex::c_8;
constexpr uint32_t cb_position = tt::CBIndex::c_15;
constexpr uint32_t burst_bytes = NOC_MAX_BURST_SIZE;
constexpr uint32_t face_line_bytes = 32;

// Reads normalized per-batch positions once and publishes independent compute and writer pages.
template <uint32_t position_page_bytes, uint32_t batch_count, typename ReaderType>
uint32_t read_positions(Noc& noc, const ReaderType& position_reader, const uint32_t maximum_position) {
    CircularBuffer writer_position(cb_writer_position);
    CircularBuffer compute_position(cb_position);
    writer_position.reserve_back(1);
    compute_position.reserve_back(1);
    const uint32_t writer_ptr = writer_position.get_write_ptr();
    noc.async_read(position_reader, CoreLocalMem<uint32_t>(writer_ptr), position_page_bytes, {.page_id = 0}, {});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(writer_ptr);
    volatile tt_l1_ptr uint32_t* compute_positions =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(compute_position.get_write_ptr());
    for (uint32_t batch = 0; batch < batch_count; ++batch) {
        const uint32_t position = positions[batch] <= maximum_position ? positions[batch] : UINT32_MAX;
        positions[batch] = position;
        compute_positions[batch] = position;
    }
    writer_position.push_back(1);
    compute_position.push_back(1);
    return writer_ptr;
}

// Reads one packed K or V plane and completes its selected NoC before publishing the buffer.
template <uint32_t cb_id, uint32_t plane_tiles, uint32_t plane_bytes>
void read_plane(
    const uint32_t packed_addr,
    const uint32_t bank,
    const uint32_t source_offset,
    const uint32_t plane_offset,
    const uint32_t vc,
    const uint32_t source_noc) {
    CircularBuffer cb(cb_id);
    cb.reserve_back(plane_tiles);
    const uint32_t write_ptr = cb.get_write_ptr();
    const uint64_t source_noc_addr = get_noc_addr_from_bank_id<true>(bank, packed_addr, source_noc);
    const uint32_t source_base_addr = static_cast<uint32_t>(source_noc_addr);
    if constexpr (plane_bytes <= burst_bytes) {
        noc_async_read_one_packet_set_state<true>(source_noc_addr, plane_bytes, vc, source_noc);
        noc_async_read_one_packet_with_state<true, true>(
            source_base_addr + source_offset + plane_offset, write_ptr, vc, source_noc);
        noc_async_read_barrier(source_noc);
    } else {
        noc_async_read_one_packet_set_state<true>(source_noc_addr, burst_bytes, vc, source_noc);
        constexpr uint32_t num_packets = (plane_bytes + burst_bytes - 1) / burst_bytes;
        if constexpr (NOC_MAX_BURST_SIZE == 8 * 1024) {
            for (uint32_t packet = 0; packet < num_packets; ++packet) {
                if (packet != 0 && packet % 4 == 0) {
                    noc_async_read_barrier(source_noc);
                }
                const uint32_t packet_offset = packet * burst_bytes;
                constexpr uint32_t tail_bytes = plane_bytes % burst_bytes;
                if constexpr (tail_bytes != 0) {
                    if (packet == num_packets - 1) {
                        noc_async_read_one_packet_set_state<true>(source_noc_addr, tail_bytes, vc, source_noc);
                    }
                }
                noc_async_read_one_packet_with_state<true, true>(
                    source_base_addr + source_offset + plane_offset + packet_offset,
                    write_ptr + packet_offset, vc, source_noc);
            }
            noc_async_read_barrier(source_noc);
        } else {
            for (uint32_t packet = 0; packet < num_packets; ++packet) {
                const uint32_t trid = packet % 2 + 1;
                if (packet >= 2) {
                    noc_async_read_barrier_with_trid(trid, source_noc);
                }
                const uint32_t packet_offset = packet * burst_bytes;
                constexpr uint32_t tail_bytes = plane_bytes % burst_bytes;
                if constexpr (tail_bytes != 0) {
                    if (packet == num_packets - 1) {
                        noc_async_read_one_packet_set_state<true>(source_noc_addr, tail_bytes, vc, source_noc);
                    }
                }
                noc_async_read_set_trid(trid, source_noc);
                noc_async_read_one_packet_with_state_with_trid(
                    source_base_addr, source_offset + plane_offset + packet_offset,
                    write_ptr + packet_offset, trid, source_noc);
            }
            constexpr uint32_t active_trids = num_packets < 2 ? num_packets : 2;
            for (uint32_t trid = 1; trid <= active_trids; ++trid) {
                noc_async_read_barrier_with_trid(trid, source_noc);
            }
        }
    }
    cb.push_back(plane_tiles);
}

// Read consecutive query pages into the selected circular buffer.
template <uint32_t cb_id, uint32_t read_tiles, typename ReaderType>
void read_query(Noc& noc, const ReaderType& q_reader, const uint32_t first_page) {
    CircularBuffer cb(cb_id);
    cb.reserve_back(read_tiles);
    uint32_t write_ptr = cb.get_write_ptr();
    constexpr uint32_t tile_bytes = get_tile_size(cb_id);
    for (uint32_t tile = 0; tile < read_tiles; ++tile) {
        noc.async_read(
            q_reader, CoreLocalMem<uint32_t>(write_ptr), tile_bytes, {.page_id = first_page + tile}, {});
        write_ptr += tile_bytes;
    }
    noc.async_read_barrier();
    cb.push_back(read_tiles);
}

// Copies one KV head's compact rows from staged tiles or directly from BF16 query pages.
template <uint32_t heads_per_kv, uint32_t q_tiles, uint32_t dim_tiles, bool direct_read, typename ReaderType>
void pack_query_group(Noc& noc, const ReaderType& q_reader, const uint32_t first_page, const uint32_t kv_head) {
    CircularBuffer stage_cb(cb_q_stage);
    CircularBuffer q_cb(cb_q);
    q_cb.reserve_back(q_tiles);
    const uint32_t q_write_ptr = q_cb.get_write_ptr();
    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q);
    constexpr uint32_t stage_tile_bytes = get_tile_size(cb_q_stage);
    constexpr uint32_t q_tile_rows = get_tile_hw(cb_q) / 32;
    if constexpr (heads_per_kv % q_tile_rows != 0) {
        noc.async_write_zeros(q_cb, q_tiles * q_tile_bytes);
        noc.write_zeros_l1_barrier();
    }

    const uint32_t stage_base = direct_read ? 0 : stage_cb.get_read_ptr();
    const uint8_t noc_id = noc.get_noc_id();
    UnicastEndpoint local_source;
    uint32_t local_head = 0;
    while (local_head < heads_per_kv) {
        const uint32_t global_head = kv_head * heads_per_kv + local_head;
        const uint32_t source_face_rows = 16 - global_head % 16;
        const uint32_t destination_face_rows = 16 - local_head % 16;
        const uint32_t remaining_rows = heads_per_kv - local_head;
        const uint32_t run_rows =
            remaining_rows < source_face_rows
                ? (remaining_rows < destination_face_rows ? remaining_rows : destination_face_rows)
                : (source_face_rows < destination_face_rows ? source_face_rows : destination_face_rows);
        for (uint32_t hidden_tile = 0; hidden_tile < dim_tiles; ++hidden_tile) {
            const uint32_t source_tile = global_head / 32 * dim_tiles + hidden_tile;
            const uint32_t destination_tile = local_head / 32 * dim_tiles + hidden_tile;
            const uint32_t source = stage_base + source_tile * stage_tile_bytes;
            const uint32_t destination = q_write_ptr + destination_tile * q_tile_bytes;
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t source_row = packed_kv_layout::tile_face_row(global_head % 32) + face * 16;
                const uint32_t destination_row = packed_kv_layout::tile_face_row(local_head % 32) + face * 16;
                if constexpr (get_dataformat(cb_q) == DataFormat::Float16_b) {
                    if constexpr (direct_read) {
                        noc.async_read(
                            q_reader,
                            CoreLocalMem<uint32_t>(destination + destination_row * face_line_bytes),
                            run_rows * face_line_bytes,
                            {.page_id = first_page + source_tile, .offset_bytes = source_row * face_line_bytes},
                            {});
                    } else {
                        noc.async_read(
                            local_source,
                            CoreLocalMem<uint32_t>(destination + destination_row * face_line_bytes),
                            run_rows * face_line_bytes,
                            {.noc_x = my_x[noc_id], .noc_y = my_y[noc_id],
                             .addr = source + source_row * face_line_bytes},
                            {});
                    }
                } else {
                    constexpr uint32_t row_bytes = get_dataformat(cb_q) == DataFormat::Bfp8_b ? 16 : 8;
                    constexpr uint32_t exponent_bytes = 64;
                    // RISC-V copies permit arbitrary exponent offsets and BFP4 row alignment.
                    CoreLocalMem<volatile uint8_t> source_exponents(source + source_row);
                    CoreLocalMem<volatile uint8_t> destination_exponents(destination + destination_row);
                    for (uint32_t row = 0; row < run_rows; ++row) {
                        destination_exponents[row] = source_exponents[row];
                    }
                    CoreLocalMem<volatile uint32_t> source_payload(
                        source + exponent_bytes + source_row * row_bytes);
                    CoreLocalMem<volatile uint32_t> destination_payload(
                        destination + exponent_bytes + destination_row * row_bytes);
                    for (uint32_t word = 0; word < run_rows * row_bytes / sizeof(uint32_t); ++word) {
                        destination_payload[word] = source_payload[word];
                    }
                }
            }
        }
        local_head += run_rows;
    }
    noc.async_read_barrier();
    q_cb.push_back(q_tiles);
}

// Prepares each active output query once, then streams chronological KV work items.
void kernel_main() {
    constexpr uint32_t capacity_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t kv_heads = get_compile_time_arg_val(1);
    constexpr uint32_t heads_per_kv = get_compile_time_arg_val(2);
    constexpr uint32_t dim_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t position_page_bytes = get_compile_time_arg_val(4);
    constexpr bool use_current_position = position_page_bytes != 0;
    constexpr uint32_t batch_count = get_compile_time_arg_val(5);
    constexpr uint32_t chunk_tokens = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_tiles = chunk_tokens / 32;
    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr uint32_t query_read_alignment =
        q_args.is_dram ? NOC_DRAM_READ_ALIGNMENT_BYTES : NOC_L1_READ_ALIGNMENT_BYTES;
    constexpr bool whole_query_tiles = kv_heads == 1 || heads_per_kv % 32 == 0;
    constexpr bool direct_query_read = get_dataformat(cb_q) == DataFormat::Float16_b &&
                                       (heads_per_kv * 32) % query_read_alignment == 0;
    constexpr uint32_t q_tiles = ((heads_per_kv + 31) / 32) * dim_tiles;
    constexpr uint32_t global_q_tiles = ((heads_per_kv * kv_heads + 31) / 32) * dim_tiles;
    constexpr uint32_t plane_tiles = chunk_tiles * dim_tiles;
    constexpr uint32_t plane_bytes = plane_tiles * get_tile_size(cb_k);
    constexpr auto position_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t packed_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t position_addr = get_common_arg_val<uint32_t>(2);
    const auto* metadata = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(3));
    Noc noc;
    const auto q_reader = TensorAccessor(q_args, q_addr);
    const volatile uint32_t* positions = nullptr;
    if constexpr (use_current_position) {
        const auto position_reader = TensorAccessor(position_args, position_addr);
        positions = reinterpret_cast<const volatile uint32_t*>(
            read_positions<position_page_bytes, batch_count>(noc, position_reader, capacity_chunks * chunk_tokens - 1));
    }
    uint32_t staged_batch = UINT32_MAX;
    for (uint32_t index = 0; index < metadata[0]; ++index) {
        const auto* task = packed_kv_layout::task(metadata, index);
        const uint32_t batch = task[0];
        if constexpr (use_current_position) {
            const uint32_t position = positions[batch];
            if (position == UINT32_MAX || task[3] > position / chunk_tokens) {
                // Keep task-indexed slots without preparing queries that this core never reads.
                CircularBuffer(cb_q).reserve_back(q_tiles);
                CircularBuffer(cb_q).push_back(q_tiles);
                continue;
            }
        }
        const uint32_t first_page = batch * global_q_tiles;
        if constexpr (!whole_query_tiles && !direct_query_read) {
            if (staged_batch != batch) {
                if (staged_batch != UINT32_MAX) {
                    CircularBuffer(cb_q_stage).pop_front(global_q_tiles);
                }
                read_query<cb_q_stage, global_q_tiles>(noc, q_reader, first_page);
                CircularBuffer(cb_q_stage).wait_front(global_q_tiles);
                staged_batch = batch;
            }
        }
        if constexpr (whole_query_tiles) {
            read_query<cb_q, q_tiles>(noc, q_reader, first_page + task[1] * q_tiles);
        } else {
            pack_query_group<heads_per_kv, q_tiles, dim_tiles, direct_query_read>(
                noc, q_reader, first_page, task[1]);
        }
    }
    if constexpr (!whole_query_tiles && !direct_query_read) {
        if (staged_batch != UINT32_MAX) {
            CircularBuffer(cb_q_stage).pop_front(global_q_tiles);
        }
    }
    for (uint32_t ordinal = 0; ordinal < metadata[1]; ++ordinal) {
        const auto* item = packed_kv_layout::item(metadata, ordinal);
        const auto* task = packed_kv_layout::task(metadata, item[0]);
        if constexpr (use_current_position) {
            const uint32_t position = positions[task[0]];
            if (position == UINT32_MAX || item[1] > position / chunk_tokens) {
                continue;
            }
        }
        uint32_t work_item = 0, bank = 0, slot = 0, source_noc = 0;
        packed_kv_layout::resolve_work_item(ordinal, metadata, bank, slot, work_item, source_noc);
        const uint32_t vc = (bank + slot) & 3U;
        read_plane<cb_k, plane_tiles, plane_bytes>(
            packed_addr, bank, work_item * 2 * plane_bytes, 0, vc, source_noc);
        read_plane<cb_v, plane_tiles, plane_bytes>(
            packed_addr, bank, work_item * 2 * plane_bytes, plane_bytes, vc, source_noc);
    }
    for (uint32_t source_noc = 0; source_noc < 2; ++source_noc) {
        const uint32_t first_bank = metadata[metadata[3]];
        const uint64_t restore_addr = get_noc_addr_from_bank_id<true>(first_bank, packed_addr, source_noc);
        noc_async_read_one_packet_set_state<true>(restore_addr, burst_bytes, 1, source_noc);
        noc_async_read_set_trid(0, source_noc);
    }
}
