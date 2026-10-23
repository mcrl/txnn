#include <stdint.h>

#include <algorithm>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "research/attention_prefill/kernel/device/kv_reuse.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/dataflow_common.hpp"

namespace {

constexpr uint32_t ready_semaphore_id = get_compile_time_arg_val(29);
constexpr uint32_t receiver_semaphore_id = get_compile_time_arg_val(30);
constexpr uint32_t valid_semaphore_id = get_compile_time_arg_val(31);

// Send a reserved block and its valid signal down the same ordered multicast tree.
template <uint32_t receivers>
FORCE_INLINE void multicast_block(
    const Noc& noc, uint32_t encoding, uint32_t destination, uint32_t bytes) {
    Semaphore<> ready(ready_semaphore_id);
    ready.wait(receivers);
    ready.set(0);
    noc_async_write_multicast(destination, get_noc_addr_helper(encoding, destination), bytes, receivers, false,
                              noc.get_noc_id());
    // Both commands use the same sender, rectangle, NoC and multicast VC.
    // Drain the payload from local L1 before the flag can issue from a different command FIFO.
    noc.async_writes_flushed();
    noc_semaphore_set_multicast(get_semaphore(valid_semaphore_id),
                                get_noc_addr_helper(encoding, get_semaphore(receiver_semaphore_id)),
                                receivers, false, noc.get_noc_id());
}

// Reserve the local Q chunk and issue its reads before any overlapping K transfer.
template <uint32_t tile_bytes, typename ReaderType>
FORCE_INLINE void read_query(
    const Noc& noc, const ReaderType& reader, uint32_t cb_id, uint32_t source_tile, uint32_t tiles) {
    CircularBuffer cb(cb_id);
    cb.reserve_back(tiles);
    uint32_t destination = cb.get_write_ptr();
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        noc.async_read(reader, CoreLocalMem<uint32_t>(destination), tile_bytes, {.page_id = source_tile}, {});
        ++source_tile;
        destination += tile_bytes;
    }
}

// Publish the reserved Q chunk after its outstanding reads complete.
FORCE_INLINE void publish_query(const Noc& noc, uint32_t cb_id, uint32_t tiles) {
    noc.async_read_barrier();
    CircularBuffer(cb_id).push_back(tiles);
}

// Signal that the receiver owns its K/V slot before waiting on other incoming reads.
FORCE_INLINE void request_block(
    const Noc& noc,
    const uint32_t cb_id,
    const uint32_t tiles,
    const uint32_t sender_x,
    const uint32_t sender_y) {
    CircularBuffer cb(cb_id);
    cb.reserve_back(tiles);
    Semaphore<> valid(receiver_semaphore_id);
    valid.set(INVALID);
    Semaphore<>(ready_semaphore_id).up(noc, sender_x, sender_y, 1);
}

FORCE_INLINE void publish_received(uint32_t cb_id, uint32_t tiles) {
    Semaphore<>(receiver_semaphore_id).wait(VALID);
    CircularBuffer(cb_id).push_back(tiles);
}

template <uint32_t tag>
constexpr NocOptions read_options = tag == Noc::INVALID_TXN_ID ? NocOptions::DEFAULT : NocOptions::TXN_ID;

// Decode the packed routes in phase order and gather the valid prefix into its tile slots.
template <uint32_t tiles, uint32_t tile_bytes, uint32_t tag = Noc::INVALID_TXN_ID>
inline uint32_t read_bank_chunks(
    uint32_t base, uint32_t routes, uint32_t dst, uint32_t k_chunk = 0, uint32_t valid_tiles = UINT32_MAX) {
    constexpr uint32_t pages_per_bank_chunk = (tiles + PLAN_BANK_CHUNKS - 1) / PLAN_BANK_CHUNKS;
    constexpr uint32_t max_bytes = tag == Noc::INVALID_TXN_ID ? NOC_MAX_BURST_SIZE + 1 : pages_per_bank_chunk * tile_bytes;
    static_assert(tag == Noc::INVALID_TXN_ID || max_bytes <= NOC_MAX_BURST_SIZE);
    uint32_t planes = 0;
    for (uint32_t i = 0; i < PLAN_BANK_CHUNKS; ++i) {
        const uint32_t route = routes + 4 * i;
        const uint32_t bank_chunk = get_arg_val<uint32_t>(route + 3);
        const uint32_t first = bank_chunk * tiles / PLAN_BANK_CHUNKS;
        const uint32_t last = std::min((bank_chunk + 1) * tiles / PLAN_BANK_CHUNKS, valid_tiles);
        if (first >= last) {
            continue;
        }
        const uint32_t plane = get_arg_val<uint32_t>(route + 2);
        const uint32_t bank = get_arg_val<uint32_t>(route);
        const uint32_t page = get_arg_val<uint32_t>(route + 1) + k_chunk * pages_per_bank_chunk;
        Noc(plane).async_read<read_options<tag>, max_bytes>(
            AllocatorBank<AllocatorBankType::DRAM>{}, CoreLocalMem<uint32_t>(dst + first * tile_bytes),
            (last - first) * tile_bytes, {.bank_id = bank, .addr = base + page * tile_bytes}, {}, {.trid = tag});
        planes |= 1u << plane;
    }
    return planes;
}

// Retire reads only on NoCs carrying the operand.
template <uint32_t tag = Noc::INVALID_TXN_ID>
inline void finish_reads(uint32_t planes) {
    for (uint32_t plane = 0; plane < 2; ++plane) {
        if (planes & (1u << plane)) {
            Noc(plane).async_read_barrier<read_options<tag>>({.trid = tag});
        }
    }
}

// Copy a contiguous bank-local operand, splitting longer runs on the architecture's NoC packet boundary.
template <uint32_t bytes, uint32_t tag>
inline void read_record_operand(uint32_t bank, uint32_t addr, uint32_t dst) {
    constexpr uint32_t burst = std::min<uint32_t>(bytes, NOC_MAX_BURST_SIZE);
    for (uint32_t offset = 0; offset < bytes; offset += burst) {
        Noc(0).async_read<NocOptions::TXN_ID, burst>(
            AllocatorBank<AllocatorBankType::DRAM>{}, CoreLocalMem<uint32_t>(dst + offset),
            std::min(burst, bytes - offset), {.bank_id = bank, .addr = addr + offset}, {}, {.trid = tag});
    }
}

// Publish one independent head's Q and K as soon as both arrive, then release V on its own tag.
template <bool record, uint32_t tiles, uint32_t q_bytes, uint32_t kv_bytes, typename Accessor>
inline void read_head(const Accessor& q_reader, uint32_t q_page, uint32_t k_base, uint32_t v_base,
                      uint32_t head, uint32_t routes, CircularBuffer q, CircularBuffer k, CircularBuffer v) {
    static_assert(NOC_MAX_TRANSACTION_ID >= 3);
    q.reserve_back(tiles);
    k.reserve_back(tiles);
    v.reserve_back(tiles);
    uint32_t k_planes = 1, v_planes = 1;
    if constexpr (record) {
        static_assert(q_bytes == kv_bytes);
        constexpr uint32_t bytes = tiles * kv_bytes;
        const uint32_t bank = head % NUM_DRAM_BANKS;
        const uint32_t addr = k_base + head / NUM_DRAM_BANKS * 3 * bytes;
        read_record_operand<bytes, 2>(bank, addr, q.get_write_ptr());
        read_record_operand<bytes, 2>(bank, addr + bytes, k.get_write_ptr());
        read_record_operand<bytes, 3>(bank, addr + 2 * bytes, v.get_write_ptr());
    } else {
        const uint32_t dst = q.get_write_ptr();
        for (uint32_t i = 0; i < tiles; ++i) {
            Noc(0).async_read<NocOptions::TXN_ID, q_bytes>(
                q_reader, CoreLocalMem<uint32_t>(dst + i * q_bytes), q_bytes, {.page_id = q_page + i}, {}, {.trid = 2});
        }
        k_planes |= read_bank_chunks<tiles, kv_bytes, 2>(k_base, routes, k.get_write_ptr());
        v_planes = read_bank_chunks<tiles, kv_bytes, 3>(v_base, routes + 4 * PLAN_BANK_CHUNKS, v.get_write_ptr());
    }
    finish_reads<2>(k_planes);
    q.push_back(tiles);
    k.push_back(tiles);
    finish_reads<3>(v_planes);
    v.push_back(tiles);
}

}  // namespace

// Streams causal Attention inputs with one K/V DRAM reader per multicast group.
void kernel_main() {
    Noc noc;

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t NKH = get_compile_time_arg_val(2);
    constexpr uint32_t NVH = get_compile_time_arg_val(3);
    constexpr uint32_t valid_Sqt = get_compile_time_arg_val(6);
    constexpr uint32_t DHt = get_compile_time_arg_val(8);
    constexpr uint32_t vDHt = get_compile_time_arg_val(9);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(10);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(11);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(12);
    constexpr bool is_causal = get_compile_time_arg_val(15) == 1;
    constexpr bool use_provided_mask = get_compile_time_arg_val(16) == 1;
    constexpr bool is_chunked = get_compile_time_arg_val(20) == 1;
    constexpr bool use_attention_sink = get_compile_time_arg_val(23) == 1;
    constexpr bool use_mla = get_compile_time_arg_val(24) == 1;
    constexpr bool multicast_enabled = get_compile_time_arg_val(32) == 1;
    constexpr bool use_zigzag_balancing = get_compile_time_arg_val(33) == 1;

    static_assert(noc_index == 0 && noc_mode == DM_DYNAMIC_NOC);
    static_assert(B > 0 && NKH > 0 && NQH % NKH == 0 && NKH == NVH);
    constexpr uint32_t logical_gqa_ratio = NQH / NKH;
    constexpr uint32_t multicast_width = GQA_HEAD_GROUP_WIDTH;
    static_assert(multicast_width > 0 && logical_gqa_ratio % multicast_width == 0);
    constexpr uint32_t receiver_count = multicast_width - 1;
    static_assert(DHt == vDHt);
    static_assert(is_causal && !use_provided_mask && !is_chunked && !use_attention_sink && !use_mla);
    static_assert(multicast_enabled == (receiver_count > 0) && use_zigzag_balancing);

    constexpr auto q_args = TensorAccessorArgs<34>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();
    constexpr auto chunk_start_idx_args = TensorAccessorArgs<attention_sink_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_arg_offset = chunk_start_idx_args.next_compile_time_args_offset();
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(cb_arg_offset + 0);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(cb_arg_offset + 1);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(cb_arg_offset + 2);
    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t kv_chunk_tiles = Sk_chunk_t * DHt;

    uint32_t arg = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t k_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t v_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_x = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_y = get_arg_val<uint32_t>(arg++);
    const uint32_t multicast_encoding = get_arg_val<uint32_t>(arg++);
    const uint32_t global_q_start = get_arg_val<uint32_t>(arg++);
    const uint32_t global_q_count = get_arg_val<uint32_t>(arg++);
    const uint32_t head_lane = get_arg_val<uint32_t>(arg++);

    const auto q_reader = TensorAccessor(q_args, q_addr);
    constexpr bool use_streaming_compute = get_compile_time_arg_val(28) == 1;
    uint32_t multicast_plane = 0;
    uint32_t first_stream = 0;
    if (head_lane == 0) {
        multicast_plane = get_arg_val<uint32_t>(arg++);
        first_stream = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t route_args = arg;
    const Noc multicast_noc(multicast_plane);
    const TensorTileShape q_shape(B, NQH, valid_Sqt, DHt);

    constexpr bool overlap_query = q_num_chunks == 1 && get_compile_time_arg_val(13) == 1;
    static_assert(!overlap_query || Sq_chunk_t == Sk_chunk_t);
    // On short schedules, publish Q and send K to the group before reserving V.
    constexpr bool short_schedule = get_compile_time_arg_val(13) <= 8;
    constexpr bool independent_head = logical_gqa_ratio == 1 && multicast_width == 1 && overlap_query;
#ifdef PREFILL_HEAD_RECORD
    constexpr bool head_record = true;
    static_assert(independent_head && q_tile_bytes == k_tile_bytes && k_tile_bytes == v_tile_bytes);
#else
    constexpr bool head_record = false;
#endif
    constexpr uint32_t max_bank_chunk_bytes = ((kv_chunk_tiles + PLAN_BANK_CHUNKS - 1) / PLAN_BANK_CHUNKS) * k_tile_bytes;
    constexpr bool tagged = independent_head && k_tile_bytes == v_tile_bytes && max_bank_chunk_bytes <= NOC_MAX_BURST_SIZE &&
                            q_tile_bytes <= NOC_MAX_BURST_SIZE && kv_chunk_tiles < NOC_MAX_TRANSACTION_ID_COUNT;
    uint32_t first_k = 0;
    for (uint32_t iteration = 0; iteration < global_q_count; ++iteration) {
        const uint32_t flat_q = global_q_start + iteration;
        const auto decoded = decompose_global_q_index(
            flat_q, q_num_chunks, NQH / multicast_width, use_zigzag_balancing);
        const uint32_t query_head = decoded.nq * multicast_width + head_lane;
        const uint32_t q_row = decoded.q_chunk * Sq_chunk_t;
        if constexpr (head_record || tagged) {
            const uint32_t head = decoded.nb * NKH + query_head;
            read_head<head_record, kv_chunk_tiles, q_tile_bytes, k_tile_bytes>(
                q_reader, q_shape.id_of(decoded.nb, query_head, q_row, 0), k_addr, v_addr, head,
                route_args + (head - first_stream) * 8 * PLAN_BANK_CHUNKS,
                CircularBuffer(cb_q_in), CircularBuffer(cb_k_in), CircularBuffer(cb_v_in));
            continue;
        }
        constexpr uint32_t q_tiles = Sq_chunk_t * DHt;
        read_query<q_tile_bytes>(noc, q_reader, cb_q_in, q_shape.id_of(decoded.nb, query_head, q_row, 0), q_tiles);
        // A retained K0/V0 may occupy the only slots; publish Q before reserving K1 or V1.
        if ((short_schedule && !overlap_query) || first_k != 0) {
            publish_query(noc, cb_q_in, q_tiles);
        }
        const uint32_t q_high = q_row + Sq_chunk_t;
        const uint32_t kv_head = query_head / logical_gqa_ratio;
        for (uint32_t k_chunk = first_k; k_chunk * Sk_chunk_t < q_high; ++k_chunk) {
            const bool pending_query = (!short_schedule || overlap_query) && first_k == 0 && k_chunk == 0;
            if (receiver_count > 0 && head_lane != 0) {
                request_block(noc, cb_k_in, kv_chunk_tiles, sender_x, sender_y);
                if (pending_query) {
                    publish_query(noc, cb_q_in, q_tiles);
                }
                publish_received(cb_k_in, kv_chunk_tiles);
                request_block(noc, cb_v_in, kv_chunk_tiles, sender_x, sender_y);
                publish_received(cb_v_in, kv_chunk_tiles);
            } else {
                const uint32_t stream = decoded.nb * NKH + kv_head;
                const uint32_t k_records = route_args + (stream - first_stream) * 8 * PLAN_BANK_CHUNKS;
                const uint32_t v_records = k_records + 4 * PLAN_BANK_CHUNKS;
                uint32_t active_rows = Sk_chunk_t;
                if constexpr (use_streaming_compute && Sq_chunk_t % Sk_chunk_t != 0) {
                    active_rows = std::min(Sk_chunk_t, q_high - k_chunk * Sk_chunk_t);
                }
                // Packed K is transposed, so only its last column has a contiguous suffix to omit.
                const uint32_t k_tiles = (DHt - 1) * Sk_chunk_t + active_rows;
                static_assert(k_tile_bytes % interleaved_addr_gen::get_allocator_alignment<true>() == 0);
                static_assert(v_tile_bytes % interleaved_addr_gen::get_allocator_alignment<true>() == 0);
                CircularBuffer k(cb_k_in), v(cb_v_in);
                k.reserve_back(kv_chunk_tiles);
                const uint32_t k_dst = k.get_write_ptr();
                const uint32_t k_planes =
                    read_bank_chunks<kv_chunk_tiles, k_tile_bytes>(k_addr, k_records, k_dst, k_chunk, k_tiles);
                finish_reads(k_planes | (pending_query ? 1u : 0u));
                if (pending_query) {
                    CircularBuffer(cb_q_in).push_back(q_tiles);
                }
                // Local compute reads this slot; only this reader can overwrite it in a later iteration.
                k.push_back(kv_chunk_tiles);
                if constexpr (receiver_count > 0 && short_schedule) {
                    multicast_block<receiver_count>(multicast_noc, multicast_encoding, k_dst, k_tiles * k_tile_bytes);
                }
                // V occupies a separate CB; issue its DRAM reads before waiting for K receiver credits.
                const uint32_t v_tiles = active_rows * vDHt;
                v.reserve_back(kv_chunk_tiles);
                const uint32_t v_dst = v.get_write_ptr();
                const uint32_t v_planes =
                    read_bank_chunks<kv_chunk_tiles, v_tile_bytes>(v_addr, v_records, v_dst, k_chunk, v_tiles);
                if constexpr (receiver_count > 0 && !short_schedule) {
                    multicast_block<receiver_count>(multicast_noc, multicast_encoding, k_dst, k_tiles * k_tile_bytes);
                }
                finish_reads(v_planes);
                v.push_back(kv_chunk_tiles);
                if constexpr (receiver_count > 0) {
                    multicast_block<receiver_count>(multicast_noc, multicast_encoding, v_dst, v_tiles * v_tile_bytes);
                }
            }
        }
        first_k = retain_first_kv_after<Sq_chunk_t, Sk_chunk_t, logical_gqa_ratio / multicast_width, use_streaming_compute>(
            decoded.q_chunk, flat_q, q_num_chunks, iteration + 1 < global_q_count);
    }
    if constexpr (receiver_count > 0) {
        if (head_lane == 0) {
            multicast_noc.async_write_barrier();
        } else {
            noc.async_atomic_barrier();
        }
    }
    if constexpr (head_record || tagged) {
        noc_async_read_set_trid(0, 0);
        noc_async_read_set_trid(0, 1);
    }
}
