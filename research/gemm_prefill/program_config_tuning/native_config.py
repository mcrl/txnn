"""Build native TTNN 2D multicast configs for prefill GEMM."""

TTNN_2D_PROGRAM_TYPE = "MatmulMultiCoreReuseMultiCastProgramConfig"


# Convert explicit dense or sparse worker geometry without mutating the recorded settings.
def program_config_from_settings(settings):
    import ttnn

    arguments = dict(settings)
    arguments["compute_with_storage_grid_size"] = ttnn.CoreCoord(*settings["compute_with_storage_grid_size"])
    if "allowed_worker_cores" in settings:
        workers = [ttnn.CoreCoord(*core) for core in settings["allowed_worker_cores"]]
        arguments["allowed_worker_cores"] = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in workers])
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(**arguments)


# Resolve the native 2D heuristic before execution and retain its explicit geometry for reports.
def create_ttnn_2d_program_config(input_tensor_a, input_tensor_b, *, grid, output_dtype, compute_kernel_config):
    import ttnn

    program = ttnn.experimental.prefill_gemm_2d_program_config(
        input_tensor_a, input_tensor_b, core_grid=ttnn.CoreCoord(*grid),
        output_dtype=output_dtype, compute_kernel_config=compute_kernel_config)
    selected_grid = program.compute_with_storage_grid_size
    settings = dict(compute_with_storage_grid_size=[selected_grid.x, selected_grid.y])
    settings.update({field: getattr(program, field) for field in (
        "in0_block_w", "out_subblock_h", "out_subblock_w", "out_block_h", "out_block_w",
        "per_core_M", "per_core_N", "transpose_mcast", "fuse_batch")})
    return program, settings
