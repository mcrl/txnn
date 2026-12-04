"""Look up decode attention plans by local heads, exact capacity, and numerical mode."""

from research.common.program_config import database_path, lookup_row


_KEY_FIELDS = (
    "batch_size", "query_heads", "kv_heads", "head_dim", "capacity", "kv_dtype",
    "query_dtype", "output_dtype", "math_fidelity", "fp32_dest_acc_en", "dst_full_sync_en", "exp_approx_mode",
)


# Match the exact operation shape only within the recorded hardware and numerical mode.
def lookup_program_config(*, arch, compute_grid, bank_count, dst_full_sync_en=False, exp_approx_mode=True, **case):
    header = dict(arch=arch, compute_grid=list(compute_grid), bank_count=bank_count)
    case = dict(case, dst_full_sync_en=dst_full_sync_en, exp_approx_mode=exp_approx_mode)
    config, source = lookup_row(database_path(__file__, arch, compute_grid), _KEY_FIELDS, header, case,
                                required=True, operation="optimized decode SDPA")
    if "kv_chunk_size" not in config:
        raise ValueError(f"Incomplete optimized decode SDPA row in {source['file']} for {header | case}")
    return config, source
