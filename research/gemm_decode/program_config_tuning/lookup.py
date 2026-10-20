"""Look up decode GEMM settings by local shape and numerical mode."""

from research.common.program_config import database_path, lookup_row


_KEY_FIELDS = ("m", "k", "n", "dtype_a", "dtype_b", "dtype_c", "fp32_dest_acc_en",
               "math_fidelity", "packer_l1_acc", "dst_full_sync_en", "bfp8_pack_precise")
TTNN_KEY_FIELDS = (*_KEY_FIELDS, "placement")
_FIXED_NUMERICS = dict(packer_l1_acc=True, dst_full_sync_en=False, bfp8_pack_precise=False)


# Return the default execution settings in the runtime's worker-budget form.
def default_program_config(bank_count):
    return dict(worker_count=4 * bank_count, block_k=2, k_partitions=1)


# Resolve preserved DB settings into one complete canonical runtime configuration.
def lookup_program_config(*, arch, compute_grid, bank_count, **case):
    header = dict(arch=arch, compute_grid=list(compute_grid), bank_count=bank_count)
    config, source = lookup_row(database_path(__file__, arch, compute_grid), _KEY_FIELDS, header,
                                {**case, **_FIXED_NUMERICS}, required=True, operation="optimized decode GEMM")
    if "block_k" not in config or not {"worker_count", "cores_per_bank"}.intersection(config):
        raise ValueError(f"Incomplete optimized decode GEMM row in {source['file']} for {header | case | _FIXED_NUMERICS}")
    source = {**source, "selection": "exact_row"}
    worker_count = config.pop("worker_count", bank_count * config.pop("cores_per_bank", 4))
    return {**default_program_config(bank_count), **config, "worker_count": worker_count}, source


# Require an exact TTNN workload and placement row on the opened device's architecture.
def lookup_ttnn_program_config(*, arch, compute_grid, bank_count, **case):
    header = dict(arch=arch, compute_grid=list(compute_grid), bank_count=bank_count)
    return lookup_row(database_path(__file__, arch, compute_grid, backend="ttnn"), TTNN_KEY_FIELDS, header,
                      {**case, **_FIXED_NUMERICS}, required=True)
