"""Resolve measured TTNN chunks and optimized K/V placements for exact prefill workloads."""

from hashlib import sha256
import json
from operator import itemgetter
from pathlib import Path

from research.common.program_config import (
    MissingProgramConfig, index_rows, load_program_config_database, lookup_record, lookup_row,
)


_KEY_FIELDS = (
    "batch_size", "num_heads", "num_kv_heads", "q_seq_len", "kv_seq_len", "head_dim",
    "dtype_q", "dtype_kv", "dtype_out", "math_fidelity", "math_approx_mode",
    "fp32_dest_acc_en", "exp_approx_mode", "is_causal", "dst_full_sync_en",
)
PLACEMENT_DIR = Path(__file__).with_name("placement")
TTNN_DEFAULT_CHUNKS = dict(q_chunk_size=32, k_chunk_size=32)
# Fingerprints of the published workload keys for IDs 0–191, in order, excluding tuned configurations.
_LEGACY_KEYS_SHA256 = {
    "blackhole": "f087337a7da87c9d94826e8085e0106bdd735ebdaab7bbe36fb2ea93c060f493",
    "wormhole_b0": "3d802a5f884bb84afa8e49c27cf8ab82a5162af638e078c5ead73e201e895a72",
}


# Index a placement plan and a tuning row by the same local tensor shape.
def shape_key(row):
    fields = ("B", "Hq", "Hkv", "S", "D") if "Hq" in row else (
        "batch_size", "num_heads", "num_kv_heads", "q_seq_len", "head_dim")
    return tuple(row[k] for k in fields)


def placement_plan_path(plan):
    family = "b{B}_hq{Hq}_hkv{Hkv}".format_map(plan)
    stem = "s{S}_d{D}_bq{BQ}_bk{BK}_g{G}_w{width}".format_map(plan)
    solver = plan["solver"]
    mode = "_standard" if solver.get("standard_kv") else "_reuse" if solver.get("reuse_first_kv") else ""
    order = "_ordered" if "query_order" in plan else ""
    return Path(family) / f"{stem}{mode}{order}.json"


# Group the tuning keys by the workload families in research/benchmark.md.
def family(row):
    b, q, k, s, d = shape_key(row)
    if row.get("fp32_dest_acc_en"):
        return "fp32"
    if b == 32:
        return "model-batched"
    if b != 1:
        return "standalone"
    if q in (32, 64) and k in (2, 8) and d in (128, 256) and s in (1024, 2048, 4096, 8192, 16384, 32768):
        return "regular"
    if (q, k, s, d) in ((32, 2, 65536, 128), (32, 1, 8192, 128)):
        return "capacity" if s == 65536 else "mqa"
    if (q, k, s, d) in ((7, 1, 8192, 128), (8, 2, 1024, 64)):
        return "cli" if q == 7 else "example"
    return "model-sequential"


# IDs 0–191 use the published DB order. Each later regular length repeats the 2K grid in that order.
def load_placement_workloads(path):
    path = Path(path)
    db = json.loads(path.read_bytes())
    registered = path.resolve()
    if registered.parent != PLACEMENT_DIR.resolve() or registered.name not in {
        f"{arch}.json" for arch in _LEGACY_KEYS_SHA256
    }:
        return db
    if db["arch"] != registered.stem:
        raise ValueError(f"{path}: expected architecture {registered.stem}, got {db['arch']}")

    measured = index_rows(db["rows"], _KEY_FIELDS)
    legacy_keys = list(measured)[:192]
    encoded = json.dumps(legacy_keys, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != _LEGACY_KEYS_SHA256[db["arch"]]:
        raise ValueError(f"{path}: expected published workload IDs 0–191 in their original order")
    rows = [measured.pop(k) for k in legacy_keys]
    grid = [r for r in rows if r["q_seq_len"] == 2048 and family(r) == "regular"]
    key = itemgetter(*_KEY_FIELDS)
    for length in (4096, 16384, 1024):
        for template in grid:
            case = {field: template[field] for field in _KEY_FIELDS}
            case.update(q_seq_len=length, kv_seq_len=length)
            case_key = key(case)
            if case_key in legacy_keys:  # The original 1K smoke cases already have IDs.
                continue
            row = measured.pop(case_key, None)
            if row is None:
                case["candidate_chunks"] = {k: template["program_config"][k] for k in ("q_chunk_size", "k_chunk_size")}
                row = case
            rows.append(row)

    # IDs 284–292 cover Llama-3.2-3B TP2 generation. Seed the chunk search from its TP1 row at the same B and S.
    tp1 = [r for r in rows if (r["num_heads"], r["num_kv_heads"], r["head_dim"]) == (24, 8, 128)]
    for template in sorted(tp1, key=itemgetter("batch_size", "q_seq_len")):
        if template["batch_size"] == 1 and template["q_seq_len"] not in (128, 1024, 2048):
            continue
        case = {field: template[field] for field in _KEY_FIELDS}
        case.update(num_heads=12, num_kv_heads=4)
        case["candidate_chunks"] = {k: template["program_config"][k] for k in ("q_chunk_size", "k_chunk_size")}
        rows.append(measured.pop(key(case), case))

    db["rows"] = rows + list(measured.values())
    return db


# Return the sequence extent physically stored in 32-row tiles.
def tiled_sequence_length(q_seq_len):
    return (q_seq_len + 31) // 32 * 32


# Check that both Q and K chunks divide the padded sequence in whole tiles.
def valid_chunk_sizes(sequence_length, q_chunk, k_chunk):
    extent = tiled_sequence_length(sequence_length)
    return extent > 0 and all(size > 0 and size % 32 == 0 and extent % size == 0 for size in (q_chunk, k_chunk))


# Keep the Blackhole model's 8x8 SDPA rows separate from full-grid benchmark rows.
def ttnn_database_path(arch, compute_grid):
    suffix = "_8x8" if arch == "blackhole" and tuple(compute_grid) == (8, 8) else ""
    return Path(__file__).with_name(f"ttnn_{arch}{suffix}.json")


# Require an exact TTNN row for the requested hardware, workload, and numerical mode.
def lookup_ttnn_program_config(*, arch, compute_grid, is_causal=True, dst_full_sync_en=False, required=True, **case):
    case = dict(case, is_causal=is_causal, dst_full_sync_en=dst_full_sync_en)
    return lookup_row(ttnn_database_path(arch, compute_grid), _KEY_FIELDS,
                      dict(arch=arch, compute_grid=list(compute_grid)), case, required=required)


# Resolve the optional SDPA baseline using its own hardware grid and exact DB key.
def baseline_chunks(row, grid, arch, *, required=True):
    ttnn_grid = [8, 8] if family(row).startswith("model-") else grid
    key = {k: row[k] for k in _KEY_FIELDS}
    chunks, _ = lookup_ttnn_program_config(arch=arch, compute_grid=ttnn_grid, required=required, **key)
    return chunks, ttnn_grid, "ttnn-db"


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
