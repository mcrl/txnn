"""Read, resolve and store prefill GEMM configurations by local shape and numerical mode."""

from copy import deepcopy
from pathlib import Path

from research.common.program_config import (
    MissingProgramConfig, index_rows, load_program_config_database, lookup_record, lookup_row, write_database,
)
from research.gemm_prefill.program_config_tuning.native_config import TTNN_2D_PROGRAM_TYPE
from research.gemm_prefill.scheduler.manifest import load_schedule_manifest


_FIXED_NUMERICS = dict(packer_l1_acc=True, dst_full_sync_en=False, bfp8_pack_precise=False)
_DEFAULT_KEY_FIELDS = ("math_fidelity", "k", "n", "dtype_a", "dtype_b", "dtype_c", "fp32_dest_acc_en", *_FIXED_NUMERICS)
_ROW_KEY_FIELDS = ("m", *_DEFAULT_KEY_FIELDS)
BLOCK_FIELDS = ("in0_block_w", "out_block_h", "out_block_w", "out_subblock_h", "out_subblock_w")
EXECUTION_DEFAULTS = dict(input_cb_blocks=2, enable_input_read_lookahead=False)
FULL_GRID = {"blackhole": (12, 10), "wormhole_b0": (8, 8)}


# Select the architecture's full-grid optimized or native TTNN database.
def _database_path(arch, *, backend="optimized"):
    prefix = "ttnn_" if backend == "ttnn" else ""
    return Path(__file__).with_name(f"{prefix}{arch}.json")


# Require an explicit A/C placement before selecting a registered M32 database.
def _m32_database_path(arch, ac_memory):
    suffixes = {"packed_dram": "dram", "l1_width_sharded": "l1"}
    if ac_memory not in suffixes:
        raise ValueError("M32 A/C memory must be packed_dram or l1_width_sharded")
    return Path(__file__).with_name(f"{arch}_m32_{suffixes[ac_memory]}.json")


# Require an exact TTNN DB row compatible with the benchmark's hardware and numerics.
def lookup_ttnn_program_config(*, arch, available_grid, math_fidelity, m, k, n,
                             dtype_a, dtype_b, dtype_c, fp32_dest_acc_en):
    case = dict(m=m, math_fidelity=math_fidelity, k=k, n=n, dtype_a=dtype_a, dtype_b=dtype_b, dtype_c=dtype_c,
                fp32_dest_acc_en=fp32_dest_acc_en, **_FIXED_NUMERICS)
    config, source = lookup_row(_database_path(arch, backend="ttnn"), _ROW_KEY_FIELDS,
                                dict(arch=arch, program_config_type=TTNN_2D_PROGRAM_TYPE), case, required=True)
    if any(required > available for required, available in
           zip(config["compute_with_storage_grid_size"], available_grid)):
        raise ValueError("TTNN config DB entry exceeds the available worker grid")
    return config, {**source, "program_config_type": TTNN_2D_PROGRAM_TYPE}


# Persist a confirmed configuration in the database used by its runtime placement.
def update_database(case, backend, arch, grid, config, ac_memory="packed_dram", *, harvest_mask=None):
    settings = {**case, **_FIXED_NUMERICS}
    row = {field: settings[field] for field in _ROW_KEY_FIELDS}
    program = config["program_config"]
    header = dict(schema_version=2, arch=arch, compute_grid=grid)
    path = _database_path(arch, backend=backend)
    if backend == "ttnn":
        header["program_config_type"] = TTNN_2D_PROGRAM_TYPE
        if config.get("program_config_type", TTNN_2D_PROGRAM_TYPE) != TTNN_2D_PROGRAM_TYPE:
            raise ValueError("TTNN DB updates require a 2D multicast winner")
        row.update(program_config=dict(program), program_config_type=TTNN_2D_PROGRAM_TYPE)
    else:
        row["program_config"] = {field: program[field] for field in BLOCK_FIELDS}
        row["execution_config"] = {name: value for name, value in config["execution_config"].items()
                                   if value != EXECUTION_DEFAULTS[name]}
        if case["m"] == 32:
            path = _m32_database_path(arch, ac_memory)
            header = dict(schema_version=2, arch=arch, ac_memory=ac_memory)
            gx, gy = program["compute_with_storage_grid_size"]
            workers = program.get("allowed_worker_cores", [[x, y] for y in range(gy) for x in range(gx)])
            _, placements, _ = load_schedule_manifest()
            schedule = placements.get((arch, gx, gy, harvest_mask, tuple(map(tuple, workers))))
            if not _supports_m32_schedule(schedule, arch, ac_memory):
                raise ValueError("M32 winner must match a registered schedule for this placement and harvest mask")
            if arch == "wormhole_b0":
                header["worker_placement"] = "distributed_uniform"
            else:
                row["schedule"] = schedule["artifact_stem"]
        elif program["compute_with_storage_grid_size"] != grid:
            raise ValueError("Winner does not use this full-grid database's schedule")
    source = write_database(path, header, row, _ROW_KEY_FIELDS)
    return dict(status="updated", **source, row=row)


# Require exact measured blocks in production and retain shape/default seeds for explicit sweeps.
def lookup_program_config(*, arch, compute_grid, math_fidelity, m, k, n, dtype_a, dtype_b, dtype_c,
                          fp32_dest_acc_en, allow_untuned=False):
    case = dict(m=m, math_fidelity=math_fidelity, k=k, n=n, dtype_a=dtype_a, dtype_b=dtype_b,
                dtype_c=dtype_c, fp32_dest_acc_en=fp32_dest_acc_en, **_FIXED_NUMERICS)
    header = dict(arch=arch, compute_grid=list(compute_grid))
    path = _database_path(arch)
    row, source = lookup_record(path, _ROW_KEY_FIELDS, header, case, required=not allow_untuned,
                                operation="optimized prefill GEMM")
    if not row:  # Only an explicit tuning sweep may start from shape defaults.
        database, _, _ = load_program_config_database(path, _ROW_KEY_FIELDS)
        if any(database.get(field) != value for field, value in header.items()):
            return {}, {}, source
        defaults = index_rows(database["defaults"], _DEFAULT_KEY_FIELDS)
        key = tuple(case[field] for field in _DEFAULT_KEY_FIELDS)
        return defaults.get(key, {}).get("program_config", {}), {}, source
    blocks = dict(row["program_config"])
    if set(blocks) != set(BLOCK_FIELDS):
        raise ValueError(f"Incomplete optimized prefill GEMM blocks in {path} for {header | case}")
    return blocks, {**EXECUTION_DEFAULTS, **row.get("execution_config", {})}, {**source, "selection": "exact_row"}


# Distribute whole output blocks across the multicast grid and bind any sparse workers.
def block_program(grid, m, n, blocks, *, transpose=False, workers=None):
    gx, gy = reversed(grid) if transpose else grid
    bm, bn = blocks["out_block_h"], blocks["out_block_w"]
    program = {"compute_with_storage_grid_size": list(grid), "transpose_mcast": transpose, "fuse_batch": False, **blocks,
               "per_core_M": (m // 32 + gy * bm - 1) // (gy * bm) * bm,
               "per_core_N": (n // 32 + gx * bn - 1) // (gx * bn) * bn}
    if workers is not None:
        program["allowed_worker_cores"] = workers
    return program


# Resolve fidelity-specific blocks and per-core tile counts before either operand is packed.
def resolve_program_config(*, arch, compute_grid, m, k, n, dtype_a, dtype_b, dtype_c,
                           fp32_dest_acc_en, math_fidelity="HiFi2", allow_untuned=False):
    blocks, execution, source = lookup_program_config(
        arch=arch, compute_grid=compute_grid, math_fidelity=math_fidelity, m=m, k=k, n=n,
        dtype_a=dtype_a, dtype_b=dtype_b, dtype_c=dtype_c, fp32_dest_acc_en=fp32_dest_acc_en,
        allow_untuned=allow_untuned)
    if allow_untuned and set(blocks) != set(BLOCK_FIELDS):
        gx, gy = compute_grid
        large = arch == "blackhole" and min(m // 32 // gy, n // 32 // gx) >= 4 and k // 32 % 8 == 0
        block, kb, sub = (4, 8, 2) if large else (1, 2 if k // 32 % 2 == 0 else 1, 1)
        blocks = dict(in0_block_w=kb, out_block_h=block, out_block_w=block, out_subblock_h=sub,
                      out_subblock_w=sub) | blocks
    return block_program(compute_grid, m, n, blocks), {**EXECUTION_DEFAULTS, **execution}, source


# Bind M32 blocks and execution controls to a physical schedule from the manifest.
def _m32_config(schedule, n, blocks, execution, source):
    program = block_program((schedule["grid_w"], schedule["grid_h"]), 32, n, blocks,
                            workers=deepcopy(schedule.get("worker_cores") or None))
    _, _, manifest = load_schedule_manifest()
    source = {**source, "schedule": schedule["artifact_stem"], "manifest": manifest}
    return program, {**EXECUTION_DEFAULTS, **execution}, source


# Construct the functional baseline when the architecture has a registered sparse placement.
def _m32_baseline(schedule, k, n):
    if schedule is None:
        return None
    blocks = dict(in0_block_w=2 if k // 32 % 2 == 0 else 1, out_block_h=1, out_block_w=1,
                  out_subblock_h=1, out_subblock_w=1)
    return _m32_config(schedule, n, blocks, {}, {"selection": "fixed_functional_baseline"})


# Require registered one-row workers for resident A/C and all Wormhole M32 programs.
def _supports_m32_schedule(schedule, arch, ac_memory):
    needs_sparse_workers = arch == "wormhole_b0" or ac_memory == "l1_width_sharded"
    return (schedule is not None and schedule["arch"] == arch
            and (not needs_sparse_workers or (schedule["grid_h"] == 1 and bool(schedule.get("worker_cores")))))


# Retrieve the registered M32 schedule and measured shape, allowing functional seeds only during tuning.
def lookup_m32_program_config(*, arch, ac_memory, harvest_mask, m, k, n,
                              dtype_a, dtype_b, dtype_c, fp32_dest_acc_en, math_fidelity="HiFi2", allow_untuned=False):
    path = _m32_database_path(arch, ac_memory)
    if m != 32:
        return None
    uniform = arch == "wormhole_b0"
    if uniform and (min(k, n) <= 0 or k % 32 or n % 32):
        raise ValueError("Wormhole M32 requires positive tile-aligned K and N")

    schedules, _, _ = load_schedule_manifest()
    placement = "distributed_uniform" if uniform else "diagonal"
    baseline = schedules.get(f"{arch}_12x1_0x{harvest_mask:x}_{placement}_schedule")
    if not path.is_file() or (uniform and baseline is None):
        return _m32_baseline(baseline, k, n) if allow_untuned else None
    database, rows, source = load_program_config_database(path, _ROW_KEY_FIELDS)
    key = (m, math_fidelity, k, n, dtype_a, dtype_b, dtype_c, fp32_dest_acc_en, *_FIXED_NUMERICS.values())
    if (database["arch"] != arch or database["ac_memory"] != ac_memory
            or uniform and database.get("worker_placement") != "distributed_uniform"):
        identity = dict(arch=arch, ac_memory=ac_memory, harvest_mask=harvest_mask, **dict(zip(_ROW_KEY_FIELDS, key)))
        raise ValueError(f"Incompatible optimized prefill GEMM M32 DB {path} for {identity}")
    row = rows.get(key)
    if row is None:
        return _m32_baseline(baseline, k, n) if allow_untuned and (uniform or ac_memory == "l1_width_sharded") else None
    if uniform:
        if row.get("worker_placement", "distributed_uniform") != "distributed_uniform":
            raise ValueError("Wormhole M32 configuration requires uniform workers")
        schedule, execution = baseline, row.get("execution_config", {})
    else:
        schedule, execution = schedules.get(row["schedule"]), row["execution_config"]
    if not _supports_m32_schedule(schedule, arch, ac_memory):
        raise ValueError("Invalid registered schedule for this M32 placement")
    if int(schedule["harvest_mask"], 0) != harvest_mask:
        return None
    blocks = {field: row["program_config"][field] for field in BLOCK_FIELDS}
    return _m32_config(schedule, n, blocks, execution, {**source, "selection": "tuning_db"})


# Require a supported M32 configuration for an explicit resident or packed call.
def resolve_m32_program_config(**workload):
    result = lookup_m32_program_config(**workload)
    if result is None:
        raise MissingProgramConfig(f"No exact optimized prefill GEMM M32 row for {workload | _FIXED_NUMERICS}")
    return result


# Check the placement's physical bounds and any full-grid requirement from its consumer.
def _fits_device(program, available_grid, *, require_full_grid=False):
    gx, gy = program["compute_with_storage_grid_size"]
    workers = program.get("allowed_worker_cores", ((gx - 1, gy - 1),))
    return (not (require_full_grid and program.get("allowed_worker_cores"))
            and all(x < available_grid[0] and y < available_grid[1] for x, y in workers))


# Keep Wormhole M32 on uniform workers while retaining other architectures' existing selection.
def select_program_config(*, arch, harvest_masks, available_grid, ac_memory="packed_dram",
                          require_full_grid=False, program_config=None, execution_config=None, allow_untuned=False, **workload):
    full_grid = FULL_GRID[arch]
    if ac_memory not in ("packed_dram", "l1_width_sharded"):
        raise ValueError("A/C memory must be packed_dram or l1_width_sharded")
    if require_full_grid and ac_memory != "packed_dram":
        raise ValueError("Full-grid consumers require packed DRAM A/C")
    if ac_memory == "l1_width_sharded" and workload["m"] != 32:
        raise ValueError("Resident L1 preparation requires padded M=32")
    result = None
    placement_source = {}
    if arch == "wormhole_b0" and workload["m"] == 32:
        if require_full_grid:
            raise ValueError("Wormhole M32 uses uniform sparse workers; full-grid fused consumers are unsupported")
        if not harvest_masks:
            raise ValueError("Wormhole M32 selection requires every physical chip's harvest mask")
        selected = {
            mask: resolve_m32_program_config(arch=arch, ac_memory=ac_memory, harvest_mask=mask,
                                             allow_untuned=allow_untuned or program_config is not None, **workload)
            for mask in dict.fromkeys(harvest_masks)
        }
        program, execution, source = next(iter(selected.values()))
        if not _fits_device(program, available_grid):
            raise ValueError("Wormhole M32 uniform workers exceed the available worker grid")
        workers = set(map(tuple, program["allowed_worker_cores"]))
        if program_config is not None and (
                tuple(program_config["compute_with_storage_grid_size"]) != tuple(program["compute_with_storage_grid_size"])
                or set(map(tuple, program_config.get("allowed_worker_cores", ()))) != workers):
            raise ValueError("Wormhole M32 requires the registered uniform workers")
        placement_source = dict(schedule=source["schedule"], manifest=source["manifest"],
                                schedules={f"0x{mask:x}": item[2]["schedule"] for mask, item in selected.items()})
        result = program, execution, {**source, **placement_source}
    elif program_config is None and workload["m"] == 32 and len(set(harvest_masks)) == 1:
        result = lookup_m32_program_config(
            arch=arch, ac_memory=ac_memory, harvest_mask=harvest_masks[0], allow_untuned=allow_untuned, **workload)
        if result is not None and not _fits_device(result[0], available_grid, require_full_grid=require_full_grid):
            result = None
    if program_config is not None:
        if require_full_grid and tuple(program_config["compute_with_storage_grid_size"]) != full_grid:
            raise ValueError("The explicit configuration must use the full grid for this consumer")
        result = deepcopy(program_config), EXECUTION_DEFAULTS, {"selection": "explicit", **placement_source}
    elif result is None:
        if ac_memory != "packed_dram":
            identity = dict(arch=arch, ac_memory=ac_memory, harvest_masks=list(harvest_masks),
                            available_grid=list(available_grid), **workload, **_FIXED_NUMERICS)
            raise MissingProgramConfig(f"No exact optimized prefill GEMM M32 row for {identity}")
        if any(required > available for required, available in zip(full_grid, available_grid)):
            raise ValueError("The available worker grid cannot run the full-grid fallback")
        result = resolve_program_config(arch=arch, compute_grid=full_grid, allow_untuned=allow_untuned, **workload)
    program, execution, source = result
    return program, {**execution, **(execution_config or {})}, source


# Seed the active runtime placement and each other registered Blackhole M32 packed placement.
def sweep_program_configs(case, arch, available_grid, harvest_masks, ac_memory):
    active = select_program_config(arch=arch, available_grid=available_grid, harvest_masks=harvest_masks,
                                   ac_memory=ac_memory, allow_untuned=True, **case)
    yield active
    if arch != "blackhole" or case["m"] != 32 or ac_memory != "packed_dram":
        return
    current = active[0]
    if current.get("allowed_worker_cores"):
        yield select_program_config(arch=arch, available_grid=available_grid, harvest_masks=harvest_masks,
                                    require_full_grid=True, allow_untuned=True, **case)
    else:
        schedules, _, _ = load_schedule_manifest()
        for schedule in schedules.values():
            workers = schedule.get("worker_cores")
            if (schedule["arch"] == arch and workers and schedule["grid_h"] == 1
                    and set(harvest_masks) == {int(schedule["harvest_mask"], 0)}
                    and all(x < available_grid[0] and y < available_grid[1] for x, y in workers)):
                yield _m32_baseline(schedule, case["k"], case["n"])
