#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

// Quantizes BF16 K/V tiles with the same precise packer used by TTNN typecast.
void kernel_main() {
    constexpr uint32_t cb_input = tt::CBIndex::c_1;
    constexpr uint32_t cb_control = tt::CBIndex::c_2;
    constexpr uint32_t cb_output = tt::CBIndex::c_16;
    CircularBuffer control(cb_control);
    control.wait_front(1);
    const uint32_t tile_count = read_tile_value(cb_control, 0, 0);
    control.pop_front(1);
    if (tile_count == 0) {
        return;
    }

    init_sfpu(cb_input, cb_output);
    CircularBuffer input(cb_input);
    CircularBuffer output(cb_output);
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        output.reserve_back(1);
        tile_regs_acquire();
        input.wait_front(1);
        copy_tile(cb_input, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_output);
        input.pop_front(1);
        tile_regs_release();
        output.push_back(1);
    }
}
