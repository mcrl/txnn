"""Pack fixed GEMM work items and execute balanced multi-output core streams."""

from math import prod
import os
from pathlib import Path

import ttnn

from research.common.gemm_sharding import activation_output_memory_configs, core_set, width_sharded
from research.common.work_item_allocation import make_route_table, resolve_work_item
from research.gemm_decode.execution_plan import NO_WORKER, validate_work_plan

A_READER = "research/gemm_decode/kernel/device/reader_l1_activation.cpp"
W_READER = "research/gemm_decode/kernel/device/reader_weight.cpp"
COMPUTE = "research/gemm_decode/kernel/device/compute_gemm.cpp"
L1_RESERVE_BYTES = 4096


# Describe the circular buffers present on every GEMM worker as (index, tile count, dtype).
def worker_circular_buffers(block_k, block_n, activation_dtype, weight_dtype, output_dtype, partial_dtype, *,
                            max_task_blocks):
    return (
        (0, 2 * block_k, activation_dtype),
        (1, min(3, max_task_blocks) * block_k * block_n, weight_dtype),
        (4, block_n, output_dtype),
        (5, block_n, partial_dtype),   # Local accumulation across K blocks.
        (17, block_n, partial_dtype),  # Partial result sent to the parent worker.
    )


# Lay out each DRAM bank's packed weight tiles as one width shard.
def _packed_weight_layout(plan):
    tiles = plan["work_items_per_bank"] * plan["block_k"] * plan["block_n"]
    memory = width_sharded([(b, 0) for b in range(plan["bank_count"])], [32, tiles * 32], ttnn.BufferType.DRAM)
    return tiles, memory


# Build the activation, packed weight, and output shards for a validated plan.
def memory_configs(k, n, grid, *, plan):
    validate_work_plan(plan)
    assert (plan["k"], plan["n"]) == (k, n) and plan["worker_count"] <= grid.x * grid.y
    a_memory, c_memory = activation_output_memory_configs(k, n, grid)
    _, w_memory = _packed_weight_layout(plan)
    return a_memory, w_memory, c_memory


# Store each fixed-size block in its proportional route's bank-local processing order.
def pack_weights(weight, *, plan):
    validate_work_plan(plan)
    k, n = weight.shape
    assert (k, n) == (plan["k"], plan["n"])
    bk, bn, kb, nb = (plan[key] for key in ("block_k", "block_n", "k_blocks", "n_blocks"))
    ordinary = weight.new_zeros((kb * bk * 32, nb * bn * 32))
    ordinary[:k, :n] = weight
    tiles = ordinary.reshape(kb * bk, 32, nb * bn, 32).permute(0, 2, 1, 3)
    packed = weight.new_zeros((plan["bank_count"], plan["work_items_per_bank"], bk * bn, 32, 32))
    for worker in plan["workers"]:
        routes = worker["bank_routes"]
        table, period, words = make_route_table(routes)
        for local in range(worker["work_item_count"]):
            output, block = divmod(worker["first_work_item"] + local, kb)
            bank, _, offset, _ = resolve_work_item(routes, table, period, words, local)
            packed[bank, offset] = tiles[block * bk:(block + 1) * bk, output * bn:(output + 1) * bn].reshape(-1, 32, 32)
    return packed.reshape(plan["bank_count"], -1, 32, 32).permute(2, 0, 1, 3).reshape(32, -1)


# Resolve a shared plan or one plan per physical chip and validate it before allocating buffers.
def _mesh_plans(mesh, plan, plans):
    assert (plan is None) != (plans is None)
    device_ids = mesh.get_device_ids()
    if plan is not None:
        validate_work_plan(plan)
        return dict.fromkeys(device_ids, plan)
    assert set(plans) == set(device_ids)
    for selected in plans.values():
        validate_work_plan(selected)
    return plans


# Upload each core's route period and output tasks into caller-owned L1 metadata before capture.
def prepare_route_table(mesh, *, plan=None, plans=None):
    return _upload_route_table(mesh, _mesh_plans(mesh, plan, plans))


# Materialize validated plans in the mesh's per-core L1 shards.
def _upload_route_table(mesh, plans):
    import torch

    grid = mesh.compute_with_storage_grid_size()
    records, maximum = {}, 8
    for device_id, selected in plans.items():
        records[device_id] = {}
        for worker in selected["workers"]:
            routes = worker["bank_routes"]
            table, period, words = make_route_table(routes)
            payload = [period, words, len(routes), worker["first_work_item"], worker["work_item_count"], len(worker["tasks"])]
            for route in routes:
                payload.extend((route["bank"], route["work_item_base"], route["reader_noc"],
                                (route["bank"] + route["bank_slot"]) % 4, route["bank_items_per_cycle"]))
            for task in worker["tasks"]:
                parent = task["parent_worker_id"]
                px = py = NO_WORKER
                if parent != NO_WORKER:
                    physical = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*selected["workers"][parent]["logical_core"]))
                    px, py = physical.x, physical.y
                group = selected["groups"][task["group_id"]]
                payload.extend((task["k_first"], task["work_item_count"], group["n_first"], group["n_count"],
                                px, py, task["parent_mailbox_slot"], task["parent_mailbox_event"],
                                len(task["children"]), task["mailbox_event"]))
            payload.extend(table)
            assert all(0 <= value < 2**32 for value in payload), "GEMM metadata exceeds its uint32 ABI"
            records[device_id][tuple(worker["logical_core"])] = payload
            maximum = max(maximum, len(payload))
    words_per_core = (maximum + 7) // 8 * 8
    available = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    if words_per_core * 4 + L1_RESERVE_BYTES > available:
        raise ValueError("GEMM proportional route table exceeds available L1")
    coordinates = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    host = torch.zeros((mesh.get_num_devices(), 1, grid.x * grid.y * words_per_core), dtype=torch.int64)
    for index, coord in enumerate(ttnn.MeshCoordinateRange(mesh.shape)):
        device_id = mesh.get_device_id(coord)
        for (x, y), payload in records[device_id].items():
            begin = (y * grid.x + x) * words_per_core
            host[index, 0, begin:begin + len(payload)] = torch.tensor(payload, dtype=torch.int64)
    return ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=width_sharded(coordinates, [1, words_per_core], ttnn.BufferType.L1),
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


# Allocate a destination and copy fixed-size blocks through the same immutable route table.
def _reorder(source, original_shape, unpack, plan, plans, route_table, *, prefill=None, dtype=None,
             output_memory=ttnn.DRAM_MEMORY_CONFIG):
    original_shape = tuple(original_shape)
    assert len(original_shape) >= 2 and prod(original_shape[:-2]) == 1
    k, n = original_shape[-2:]
    assert source.storage_type() == ttnn.StorageType.DEVICE
    assert source.memory_config().buffer_type == ttnn.BufferType.DRAM
    if prefill is None or unpack:
        assert source.layout == ttnn.TILE_LAYOUT
        dtype = source.dtype
    assert dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)
    page_bytes = ttnn.tile_size(dtype)
    mesh = source.device()
    plans = _mesh_plans(mesh, plan, plans)
    base = next(iter(plans.values()))
    grid = mesh.compute_with_storage_grid_size()
    for selected in plans.values():
        assert (selected["k"], selected["n"]) == (k, n)
        assert all(selected[key] == base[key] for key in ("bank_count", "block_k", "block_n", "work_items_per_bank"))
        for worker in selected["workers"]:
            x, y = worker["logical_core"]
            assert 0 <= x < grid.x and 0 <= y < grid.y
    tiles, memory = _packed_weight_layout(base)
    packed_shape = (32, base["bank_count"] * tiles * 32)
    assert tiles * page_bytes < 2**32 and packed_shape[1] < 2**32
    if unpack:
        assert tuple(source.shape) == tuple(source.padded_shape) == packed_shape and source.memory_config() == memory
        output = (prefill.tensor if prefill is not None else
                  ttnn.allocate_tensor_on_device(ttnn.Shape(original_shape), dtype, ttnn.TILE_LAYOUT, mesh, output_memory))
    else:
        output = ttnn.allocate_tensor_on_device(ttnn.Shape(packed_shape), dtype, ttnn.TILE_LAYOUT, mesh, memory)
    logical, packed = (output, source) if unpack else (source, output)
    if prefill is None:
        assert tuple(logical.tile.tile_shape) == (32, 32)
        assert not logical.tile.transpose_within_face and not logical.tile.transpose_of_faces
        # TensorAccessor maps this tensor-wide tile index through each bank's physical shard stride.
        layout_args = [logical.padded_shape[-1] // 32, *ttnn.TensorAccessorArgs(logical).get_compile_time_args()]
    else:
        from research.gemm_prefill.op import packed_b_schedules
        from research.gemm_prefill.scheduler.manifest import schedule_header

        assert logical.device() == mesh and logical.dtype == ttnn.uint8 and logical.layout == ttnn.ROW_MAJOR_LAYOUT
        assert logical.memory_config() == ttnn.DRAM_MEMORY_CONFIG and len(logical.shape) == 2
        assert logical.shape[0] == base["bank_count"]
        config = prefill.config
        assert (config.matrix_k * 32, config.matrix_n * 32) == (k, n)
        schedules = packed_b_schedules(mesh, config)
    owned_table = route_table is None
    route_table = _upload_route_table(mesh, plans) if owned_table else route_table
    tile_limit = 2 if mesh.arch() == ttnn.device.Arch.WORMHOLE_B0 else 4
    scratch_tiles = min(tile_limit, base["block_k"] * base["block_n"])
    movers = [(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
              (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1)]
    descriptors = ttnn.MeshProgramDescriptor()
    for coord in ttnn.MeshCoordinateRange(mesh.shape):
        chip = mesh.get_device_id(coord)
        selected = plans[chip]
        coordinates = [worker["logical_core"] for worker in selected["workers"]]
        cores = core_set(coordinates)
        defines = []
        if prefill is not None:
            defines = [("OPTIMIZED_GEMM_SCHEDULE_HEADER", f'"{schedule_header(schedules[chip])}"')]
            layout_args = [config.block_k, config.block_n, config.column_slots, logical.shape[-1]]
        descriptors[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name("kernel") / "device" / "reorder_weight.cpp"),
                core_ranges=cores, compile_time_args=[int(unpack), k // 32, (n + 31) // 32,
                    base["block_k"], base["block_n"], base["k_blocks"], scratch_tiles, *layout_args], defines=defines,
                common_runtime_args=[logical.buffer_address(), packed.buffer_address(), route_table.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)) for processor, noc in movers],
            cbs=[ttnn.CBDescriptor(total_size=page_bytes * scratch_tiles, core_ranges=cores,
                                  format_descriptors=[ttnn.CBFormatDescriptor(i, dtype, page_bytes)])
                 for i in range(len(movers))])
    ttnn.generic_op([source, output, route_table], descriptors)
    if owned_table:
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(route_table)
    return output


# Pack ordinary TP-local weights; pass a retained route table when capturing this conversion.
def pack_weight(source, *, plan=None, plans=None, route_table=None):
    return _reorder(source, source.shape, False, plan, plans, route_table)


# Copy scheduled B tiles directly into decode work items using each chip's two placements.
def pack_prefill_weight(packed_b, dtype, *, plans, route_table):
    config = packed_b.config
    return _reorder(packed_b.tensor, (config.matrix_k * 32, config.matrix_n * 32), False, None, plans, route_table,
                    prefill=packed_b, dtype=dtype)


# Restore ordinary tiles or scatter into a preallocated scheduled B using the decode route table.
def unpack_weight(packed, original_shape, *, plan=None, plans=None, route_table=None, prefill=None,
                  output_memory=ttnn.DRAM_MEMORY_CONFIG):
    return _reorder(packed, original_shape, True, plan, plans, route_table, prefill=prefill, output_memory=output_memory)


# Build one multi-output GEMM program using caller-owned immutable per-core L1 metadata.
def create_program(device, a, weight, output, *, plan, route_table,
                   math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=True):
    k, n, m = a.shape[-1], output.shape[-1], a.shape[-2]
    assert device.arch() in (ttnn.device.Arch.WORMHOLE_B0, ttnn.device.Arch.BLACKHOLE)
    grid, dram = device.compute_with_storage_grid_size(), device.dram_grid_size()
    assert dram.y == 1 and 1 <= m <= 32 and output.shape[-2] == m
    assert prod(a.shape) == m * k and prod(output.shape) == m * n
    nt = (n + 31) // 32
    assert prod(a.padded_shape) == 32 * k and prod(output.padded_shape) == 32 * 32 * nt
    validate_work_plan(plan)
    assert (k, n, dram.x) == (plan["k"], plan["n"], plan["bank_count"])
    block_k = plan["block_k"]
    assert all(t.dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b) and t.layout == ttnn.TILE_LAYOUT for t in (a, weight, output))
    assert a.device() == weight.device() == output.device() == route_table.device()
    assert route_table.dtype == ttnn.uint32 and route_table.layout == ttnn.ROW_MAJOR_LAYOUT
    assert route_table.memory_config().buffer_type == ttnn.BufferType.L1
    workers = plan["workers"]
    coordinates = [tuple(w["logical_core"]) for w in workers]
    assert all(0 <= x < grid.x and 0 <= y < grid.y for x, y in coordinates)
    tiles, wm = _packed_weight_layout(plan)
    assert list(weight.shape) == list(weight.padded_shape) == [32, dram.x * tiles * 32]
    assert weight.memory_config() == wm and weight.buffer_address() + tiles * ttnn.tile_size(weight.dtype) < 2**32
    for tensor, extent in ((a, k), (output, nt * 32)):
        memory = tensor.memory_config()
        assert memory.buffer_type == ttnn.BufferType.L1 and memory.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        assert memory.shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR and memory.shard_spec.shape[0] == 32
        assert memory.shard_spec.shape[1] % 32 == 0 and memory.shard_spec.grid.num_cores() * memory.shard_spec.shape[1] == extent
    block_n = plan["block_n"]
    partial_dtype = ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16
    tasks = [task for worker in workers for task in worker["tasks"]]
    maximum_children = max(len(task["children"]) for task in tasks)
    mailbox_stride = maximum_children * block_n

    buffers = []
    if maximum_children:
        buffers.append((16, 2 * mailbox_stride, partial_dtype))
    buffers.extend(worker_circular_buffers(block_k, block_n, a.dtype, weight.dtype, output.dtype, partial_dtype,
                                           max_task_blocks=max(task["work_item_count"] for task in tasks)))
    assert all(tiles <= 65535 for _, tiles, _ in buffers), "GEMM circular buffer exceeds the page-count ABI"

    cores = core_set(coordinates)
    cbs = []
    for cb_index, tile_count, dtype in buffers:
        tile_bytes = ttnn.tile_size(dtype)
        cbs.append(ttnn.CBDescriptor(
            total_size=tile_count * tile_bytes,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(cb_index, dtype, tile_bytes)],
        ))
    required_l1_bytes = L1_RESERVE_BYTES + sum(cb.total_size for cb in cbs)
    l1 = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    if required_l1_bytes > l1.largest_contiguous_bytes_free_per_bank:
        raise ValueError(f"GEMM circular buffers require {required_l1_bytes} bytes")
    kernels = [ttnn.KernelDescriptor(kernel_source=source, core_ranges=cores, compile_time_args=args, common_runtime_args=runtime,
                config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC))
               for source, args, runtime, processor, noc in (
                   (A_READER, [block_k, k // 32, *ttnn.TensorAccessorArgs(a).get_compile_time_args()],
                    [a.buffer_address(), route_table.buffer_address()],
                    ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
                   (W_READER, [block_k, block_n, mailbox_stride, *ttnn.TensorAccessorArgs(output).get_compile_time_args()],
                    [weight.buffer_address(), output.buffer_address(), route_table.buffer_address()],
                    ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0))]
    half_dst = 4 if fp32_dest_acc_en else 8
    workers_by_reduction = {}
    for worker in workers:
        has_children = any(task["children"] for task in worker["tasks"])
        workers_by_reduction.setdefault(has_children, []).append(worker)
    compute_groups = {}
    for has_children, assigned in sorted(workers_by_reduction.items()):
        resident = block_n + has_children <= 2 * half_dst
        full_sync = resident and block_n + has_children > half_dst
        # Matmul unpack uses an eight-bit context mask even when full Dst holds more tiles.
        call_width = 8 if resident else half_dst - has_children
        subblock = next(s for s in range(min(block_n, call_width), 0, -1) if block_n % s == 0)
        # Share reduction-capable code only when Dst ownership and spill boundaries are identical.
        key = (resident, full_sync, subblock)
        group = compute_groups.setdefault(key, [[], False])
        group[0].extend(assigned)
        group[1] |= has_children
    for (resident, full_sync, subblock), (assigned, has_children) in compute_groups.items():
        config = ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, math_approx_mode=math_approx_mode,
            fp32_dest_acc_en=fp32_dest_acc_en, dst_full_sync_en=full_sync, bfp8_pack_precise=False)
        if fp32_dest_acc_en:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for index in (5, 16):
                modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
            config.unpack_to_dest_mode = modes
        kernels.append(ttnn.KernelDescriptor(kernel_source=COMPUTE,
            core_ranges=core_set([w["logical_core"] for w in assigned]),
            compile_time_args=[block_k, block_n, k // 32, subblock, int(resident), int(has_children), mailbox_stride],
            common_runtime_args=[route_table.buffer_address()], config=config))
    semaphores = [ttnn.SemaphoreDescriptor(id=index, core_ranges=cores, initial_value=0) for index in range(2)] if maximum_children else []
    if os.getenv("TT_RESEARCH_DECODE_COMPACT_DISPATCH") == "1" and device.is_default_sub_device_manager():
        # Broadcast uniform configuration; only the original workers execute kernels.
        config_cores = ttnn.CoreRangeSet([cores.bounding_box()])
        for config in (*cbs, *semaphores):
            config.core_ranges = config_cores
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores)


# Bind each chip's explicit ownership to one mesh program while retaining shared metadata storage.
def create_mesh_program(mesh, a, weight, output, *, plans, route_table,
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=True):
    assert set(plans) == set(mesh.get_device_ids())
    descriptor = ttnn.MeshProgramDescriptor()
    for coord in ttnn.MeshCoordinateRange(mesh.shape):
        descriptor[ttnn.MeshCoordinateRange(coord, coord)] = create_program(mesh, a, weight, output,
            plan=plans[mesh.get_device_id(coord)], route_table=route_table, math_fidelity=math_fidelity,
            fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=math_approx_mode)
    return descriptor
