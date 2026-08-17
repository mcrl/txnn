// Match TTNN multiply's BF16 SFPU and BFP8 FPU paths with same-dtype SiLU intermediates.
#define SFPU_OP_COMPUTE_KERNEL_API_INCLUDE 1
#define PROCESS_LHS_ACTIVATIONS(i) silu_tile_init(); silu_tile(i);
#define PROCESS_RHS_ACTIVATIONS(i)
#define PROCESS_POST_ACTIVATIONS(i)
#if BRIDGE_FPU
#define BINARY_OP mul_tiles
#define BINARY_OP_TYPE EltwiseBinaryType::ELWMUL
#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_no_bcast.cpp"
#else
#define BINARY_SFPU_INIT mul_binary_tile_init();
#define BINARY_SFPU_OP mul_binary_tile
#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_no_bcast.cpp"
#endif
