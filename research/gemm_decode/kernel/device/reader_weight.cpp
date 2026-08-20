#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "work_item_metadata.hpp"

// Stream proportional fixed blocks and publish each output's binomial reduction or final tiles.
void kernel_main() {
    constexpr uint32_t block_k = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(2);
    constexpr uint32_t block_tiles = block_k * width;
    constexpr auto output_args = TensorAccessorArgs<3>();
    const uint32_t weight_address = get_common_arg_val<uint32_t>(0);
    const auto destination = TensorAccessor(output_args, get_common_arg_val<uint32_t>(1));
    const auto* metadata = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(2));
    const auto* tasks = gemm_tasks(metadata);
    DataflowBuffer weight(1);
    AllocatorBank<AllocatorBankType::DRAM> dram;
    Noc noc;
    const uint32_t item_bytes = block_tiles * get_tile_size(1);
    const uint32_t partial_bytes = get_tile_size(17);
    uint32_t mailbox_base = 0;
    if constexpr (mailbox_stride != 0) {
        mailbox_base = DataflowBuffer(16).get_write_ptr();
    }
    uint32_t local_item = 0;
    for (uint32_t task = 0; task < metadata[5]; ++task) {
        const auto* descriptor = tasks + 10 * task;
        const uint32_t blocks = descriptor[1];
        const bool root = descriptor[4] == UINT32_MAX;
        for (uint32_t block = 0; block < blocks; ++block, ++local_item) {
            uint32_t bank, item_offset, reader_noc, vc;
            gemm_work_item(metadata, local_item, bank, item_offset, reader_noc, vc);
            weight.reserve_back(block_tiles);
            Noc(reader_noc).async_read<NocOptions::CUSTOM_VC>(
                dram, CoreLocalMem<uint32_t>(weight.get_write_ptr()), item_bytes,
                {.bank_id = bank, .addr = weight_address + item_offset * item_bytes}, {},
                NocOptVals{.vc = vc});
            // Count issued reads so an unaccepted command cannot look like a completed transaction.
            Noc(reader_noc).async_read_barrier();
            weight.push_back(block_tiles);
        }
        if constexpr (mailbox_stride != 0) {
            if (descriptor[8] != 0) {
                DataflowBuffer remote(16);
                remote.reserve_back(mailbox_stride);
                Semaphore(descriptor[9]).wait(descriptor[8]);
                remote.push_back(mailbox_stride);
            }
        }
        DataflowBuffer output(root ? 4 : 17);
        output.wait_front(width);
        if (root) {
            const uint32_t tile_bytes = get_tile_size(4);
            for (uint32_t tile = 0; tile < descriptor[3]; ++tile) {
                noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr() + tile * tile_bytes),
                                destination, tile_bytes, {}, {.page_id = descriptor[2] + tile});
            }
            noc.async_write_barrier();
        } else {
            UnicastEndpoint parent;
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()), parent, width * partial_bytes, {},
                {.noc_x = descriptor[4], .noc_y = descriptor[5],
                 .addr = mailbox_base + (descriptor[7] * mailbox_stride + descriptor[6] * width) * partial_bytes});
            noc.async_write_barrier();
            Semaphore(descriptor[7]).up(noc, descriptor[4], descriptor[5], 1);
            noc.async_atomic_barrier();
        }
        output.pop_front(width);
    }
    // Restore firmware read transaction state after using either reader NoC.
    for (uint32_t reader_noc = 0; reader_noc < 2; ++reader_noc) {
        Noc(reader_noc).set_async_read_state<NocOptions::CUSTOM_VC | NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
            dram, get_tile_size(1), {.bank_id = metadata[6], .addr = weight_address}, NocOptVals{.vc = 1, .trid = 0});
    }
}
