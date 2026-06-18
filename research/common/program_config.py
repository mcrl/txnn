"""Load and index operation-local program configuration tuning databases."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


class MissingProgramConfig(ValueError):
    """The database matches the hardware but has no row for the requested workload."""


# Select the dedicated Blackhole 12x10 DB while preserving existing hardware paths.
def database_path(module_file, arch, compute_grid, *, backend="optimized"):
    suffix = "_12x10" if arch == "blackhole" and tuple(compute_grid) == (12, 10) else ""
    prefix = "ttnn_" if backend == "ttnn" else ""
    return Path(module_file).with_name(f"{prefix}{arch}{suffix}.json")


# Parse a program config database, accepting only the current schema.
def _parse_database(raw):
    database = json.loads(raw)
    if database.get("schema_version") != 2:
        raise ValueError(f"Unsupported program config DB schema version: {database.get('schema_version')}")
    return database


# Index complete rows so program, execution and placement settings share one workload key.
def index_rows(records, key_fields):
    rows = {}
    for record in records:
        missing = [field for field in (*key_fields, "program_config") if field not in record]
        if missing:
            raise ValueError(f"Program config tuning row is missing key fields: {missing}")
        key = tuple(record[field] for field in key_fields)
        if key in rows:
            raise ValueError(f"Duplicate program config tuning key: {key}")
        rows[key] = record
    return rows


# Read and index each database once, retaining the identity of the parsed bytes.
@lru_cache(maxsize=None)
def load_program_config_database(path, key_fields):
    path = Path(path)
    raw = path.read_bytes()
    database = _parse_database(raw)
    rows = index_rows(database["rows"], key_fields)
    source = dict(file=str(path.resolve()), sha256=sha256(raw).hexdigest())
    return database, rows, source


# Return the complete indexed row, including any topology-specific placement.
def lookup_record(path, key_fields, header, case, required=False, *, operation="program config"):
    key = tuple(case[field] for field in key_fields)
    try:
        database, rows, source = load_program_config_database(path, key_fields)
    except FileNotFoundError as error:
        if not required:
            raise
        raise MissingProgramConfig(f"Missing {operation} DB {path} for {header | dict(zip(key_fields, key))}") from error
    mismatch = [name for name, value in header.items() if database.get(name) != value]
    if mismatch or key not in rows:
        if required:
            identity = header | dict(zip(key_fields, key))
            if mismatch:
                raise ValueError(f"Incompatible {operation} DB {path} fields {mismatch} for {identity}")
            raise MissingProgramConfig(f"No exact {operation} row in {path} for {identity}")
        return {}, source
    return rows[key], source


def lookup_row(path, key_fields, header, case, required=False, *, operation="program config"):
    row, source = lookup_record(path, key_fields, header, case, required, operation=operation)
    return dict(row.get("program_config", {})), source


# Atomically merge one complete workload key while preserving other modes and hardware constraints.
def write_database(path, header, row, key_fields):
    path = Path(path)
    if set(header) & set(key_fields):
        raise ValueError("Program config DB header must not fix row key fields")
    database = _parse_database(path.read_bytes()) if path.exists() else {"schema_version": 2, **header, "rows": []}
    for key, value in header.items():
        if database.get(key) != value:
            raise ValueError(f"DB {path} has incompatible {key}: {database.get(key)!r} != {value!r}")
    rows = index_rows(database["rows"], key_fields)
    rows.update(index_rows([row], key_fields))
    database["rows"] = list(rows.values())
    raw = (json.dumps(database, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)
    load_program_config_database.cache_clear()
    return dict(file=str(path.resolve()), sha256=sha256(raw).hexdigest())
