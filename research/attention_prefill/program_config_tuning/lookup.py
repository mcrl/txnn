"""Resolve measured K/V placements for exact prefill workloads."""

from hashlib import sha256
import json
from pathlib import Path

from research.common.program_config import (
    MissingProgramConfig, load_program_config_database, lookup_record,
)


_KEY_FIELDS = (
    "batch_size", "num_heads", "num_kv_heads", "q_seq_len", "kv_seq_len", "head_dim",
    "dtype_q", "dtype_kv", "dtype_out", "math_fidelity", "math_approx_mode",
    "fp32_dest_acc_en", "exp_approx_mode", "is_causal", "dst_full_sync_en",
)
PLACEMENT_DIR = Path(__file__).with_name("placement")


# Index a placement plan and a tuning row by the same local tensor shape.
def shape_key(row):
    fields = ("B", "Hq", "Hkv", "S", "D") if "Hq" in row else (
        "batch_size", "num_heads", "num_kv_heads", "q_seq_len", "head_dim")
    return tuple(row[k] for k in fields)


# Return the sequence extent physically stored in 32-row tiles.
def tiled_sequence_length(q_seq_len):
    return (q_seq_len + 31) // 32 * 32


# Check that both Q and K chunks divide the padded sequence in whole tiles.
def valid_chunk_sizes(sequence_length, q_chunk, k_chunk):
    extent = tiled_sequence_length(sequence_length)
    return extent > 0 and all(size > 0 and size % 32 == 0 and extent % size == 0 for size in (q_chunk, k_chunk))


# The original architecture DB owns its measured topology; other digests have independent rows.
def placement_database_path(arch, topology_digest):
    reference = PLACEMENT_DIR / f"{arch}.json"
    database, _, _ = load_program_config_database(reference, _KEY_FIELDS)
    if database["topology_digest"] == topology_digest:
        return reference
    return PLACEMENT_DIR / arch / f"{topology_digest}.json"


# Resolve the confirmed plan for a validated live topology and exact workload key.
def selected_placement(database, topology, case, *, packed_output=False):
    topology_digest = topology.digest()
    header = dict(arch=topology.arch, compute_grid=list(topology.logical_grid_size), topology_digest=topology_digest)
    if database is None:
        try:
            database = placement_database_path(topology.arch, topology_digest)
        except FileNotFoundError as error:
            raise MissingProgramConfig(f"Missing optimized prefill SDPA DB {error.filename} for {header | case}") from error
    database = Path(database)
    row, source = lookup_record(database, _KEY_FIELDS, header, case, required=True, operation="optimized prefill SDPA")
    field = "packed_program_config" if packed_output and "packed_program_config" in row else "program_config"
    config = dict(row[field])
    if field == "packed_program_config":
        source = dict(source, config_field=field)
    if config.keys() != {"q_chunk_size", "k_chunk_size", "plan", "plan_sha256"}:
        raise ValueError(f"Incomplete optimized prefill SDPA row in {database} for {header | case}")
    path = (database.parent / config.pop("plan")).resolve()
    digest = config.pop("plan_sha256")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"The selected placement at {path} has changed since tuning")
    plan = json.loads(raw)
    if plan.get("version") == 4 and case["fp32_dest_acc_en"]:
        raise ValueError("Query-order placement requires streaming prefill Attention")
    if (plan["topology_digest"] != topology_digest or shape_key(plan) != shape_key(case)
            or plan["BQ"] != config["q_chunk_size"] or plan["BK"] != config["k_chunk_size"]):
        raise ValueError("Selected prefill placement and tuning key disagree")
    return config, plan, dict(source, selection="planned", topology_digest=topology_digest, plan=str(path), plan_sha256=digest,
                              groups=plan["G"], bank_chunks=plan["c"], stripes=plan["c"], phases=plan["T"])
