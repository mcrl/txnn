"""Look up decode attention plans by local heads, exact capacity, and numerical mode."""

from research.common.program_config import database_path, lookup_row


_KEY_FIELDS = (
    "batch_size", "query_heads", "kv_heads", "head_dim", "capacity", "kv_dtype",
    "query_dtype", "output_dtype", "math_fidelity", "fp32_dest_acc_en", "dst_full_sync_en", "exp_approx_mode",
)


# Select the largest native K chunk up to 512 tokens that is a power of two and divides the capacity.
def default_ttnn_program_config(capacity):
    largest_power_of_two_divisor = capacity & -capacity
    return dict(k_chunk_size=min(512, largest_power_of_two_divisor), max_cores_per_head_batch=64)


# Match the exact operation shape only within the recorded hardware and numerical mode.
def lookup_program_config(*, arch, compute_grid, bank_count, dst_full_sync_en=False, exp_approx_mode=True, **case):
    header = dict(arch=arch, compute_grid=list(compute_grid), bank_count=bank_count)
    case = dict(case, dst_full_sync_en=dst_full_sync_en, exp_approx_mode=exp_approx_mode)
    config, source = lookup_row(database_path(__file__, arch, compute_grid), _KEY_FIELDS, header, case,
                                required=True, operation="optimized decode SDPA")
    if "kv_chunk_size" not in config:
        raise ValueError(f"Incomplete optimized decode SDPA row in {source['file']} for {header | case}")
    return config, source


# Require an exact TTNN row for the requested hardware, workload, and numerical mode.
def lookup_ttnn_program_config(*, arch, compute_grid, bank_count, dst_full_sync_en=None, exp_approx_mode=True, **case):
    header = dict(arch=arch, compute_grid=list(compute_grid), bank_count=bank_count)
    case = dict(case, dst_full_sync_en=case["fp32_dest_acc_en"] if dst_full_sync_en is None else dst_full_sync_en,
                exp_approx_mode=exp_approx_mode)
    return lookup_row(database_path(__file__, arch, compute_grid, backend="ttnn"), _KEY_FIELDS, header, case, required=True)
