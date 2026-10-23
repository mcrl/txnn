#include "research/attention_prefill/kernel/device/packed_head_accessors.hpp"
#include "research/attention_prefill/kernel/device/producer_kv_layout.hpp"

// Copies V head tiles directly from packed QKV, preserving the original tile bytes.
void kernel_main() {
    const uint32_t source = get_arg_val<uint32_t>(0);
    const uint32_t begin = get_arg_val<uint32_t>(2);
    const uint32_t end = get_arg_val<uint32_t>(3);
    constexpr uint32_t scratch_cb = 0;
    const uint32_t tile_bytes = get_tile_size(scratch_cb);
    cb_reserve_back(scratch_cb, 16);
    const uint32_t scratch = get_write_ptr(scratch_cb);
    const PackedHeadReader<PACKED_ARGS_OFFSET> input{source, tile_bytes};
#if !defined(PREFILL_PACKED_V_ONLY) || !PREFILL_PACKED_V_ONLY
    const auto heads = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(1));
#endif
#ifdef PREFILL_V_ACCESSOR_OFFSET
    const auto packed = TensorAccessor(TensorAccessorArgs<PREFILL_V_ACCESSOR_OFFSET>(), get_common_arg_val<uint32_t>(0));
    const auto* layout = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_addr(1));
#endif
    for (uint32_t tile = begin; tile < end; tile += 16) {
        const uint32_t count = std::min<uint32_t>(16U, end - tile);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(input.get_noc_addr(tile + i, 0, noc_index), scratch + i * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t src = scratch + i * tile_bytes, page = tile + i;
#if !defined(PREFILL_PACKED_V_ONLY) || !PREFILL_PACKED_V_ONLY
            noc_async_write(src, heads.get_noc_addr(page), tile_bytes);
#endif
#ifdef PREFILL_V_ACCESSOR_OFFSET
            noc_async_write(src, packed.get_noc_addr(prefill_kv_page<false>(page, layout)), tile_bytes);
#endif
        }
        noc_async_write_barrier();
    }
}
