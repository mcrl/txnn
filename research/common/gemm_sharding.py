"""Construct width-sharded TTNN memory configurations for research GEMM."""

import ttnn


# Represent an explicit logical worker list without adding unused cores.
def core_set(coordinates):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coordinates])


# Construct a width-sharded memory configuration with the supplied logical cores.
def width_sharded(coordinates, shape, buffer_type):
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type,
                             ttnn.ShardSpec(core_set(coordinates), shape, ttnn.ShardOrientation.ROW_MAJOR))


# Build the A/C storage shards shared by decode and prefill wrappers.
def activation_output_memory_configs(k, n, grid):
    assert k > 0 and k % 32 == 0 and grid.x > 0 and grid.y > 0
    kt, nt = k // 32, (n + 31) // 32
    columns = min(8, grid.x)
    ac = next(c for c in range(min(64, columns * grid.y), 0, -1) if kt % c == 0)
    cc = next(c for c in range(min(nt, grid.x * grid.y), 0, -1) if nt % c == 0)
    return (width_sharded([(i % columns, i // columns) for i in range(ac)], [32, k // ac], ttnn.BufferType.L1),
            width_sharded([(i % grid.x, i // grid.x) for i in range(cc)], [32, 32 * nt // cc], ttnn.BufferType.L1))
