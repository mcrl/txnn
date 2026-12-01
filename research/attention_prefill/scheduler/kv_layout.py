"""Prepare K/V bank chunks or a bank-local Q/K/V record for resident prefill Attention."""

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from research.attention_prefill.program_config_tuning.lookup import tiled_sequence_length, valid_chunk_sizes
from research.attention_prefill.scheduler.verify import verify_plan
from research.common.topology import NpuTopology, load_mesh_topologies, validate_registered_blackhole_topology


_BLACKHOLE_MAX_BURST_BYTES = 16384
_KERNEL_DIR = Path(__file__).resolve().parents[1] / "kernel/device"


# Resolve a placement topology for each physical chip on the mesh.
def placement_topologies(device, path=None):
    import ttnn

    path = path or os.getenv("TT_RESEARCH_TOPOLOGY")
    if not path and device.arch() == ttnn.device.Arch.BLACKHOLE:
        registered = Path(__file__).resolve().parents[2] / "common/topologies/blackhole_13x10_0x0_topology.json"
        topology = NpuTopology.load_json(registered)
        validate_registered_blackhole_topology(device, topology)
        topologies = dict.fromkeys(device.get_device_ids(), topology)
    else:
        topologies = load_mesh_topologies(device, path)
    width, height = next(iter(topologies.values())).logical_grid_size
    virtual = [[device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(width)]
               for y in range(height)]
    virtual = [[(p.x, p.y) for p in row] for row in virtual]
    return {chip: (topology, dict(topology.to_dict(), logical_to_virtual_noc0_map=virtual))
            for chip, topology in topologies.items()}


# A caller supplying one plan needs matching physical routes on every rank.
def placement_topology(device, path=None):
    topologies = placement_topologies(device, path)
    topology, payload = next(iter(topologies.values()))
    if any(chip.digest() != topology.digest() for chip, _ in topologies.values()):
        raise ValueError("A shared prefill placement requires the same physical topology on every mesh device")
    return topology, payload


# Reserve consecutive pages for a stream's K/V blocks on each assigned bank.
def _bank_rows(layout, bank_count, pages_per_stream_bank):
    rows = [0] * bank_count
    bases = []
    for banks in layout:
        bases.append({bank: rows[bank] for bank in banks})
        for bank in banks:
            rows[bank] += pages_per_stream_bank
    return bases, max(rows) * bank_count


# Both packers copy native tile bytes and therefore require the same face layout and sequence padding.
def _validate_pack_input(tensor, shape, *, require_interleaved_dram=True):
    import ttnn

    batch, heads, seq, dim = shape
    if (tuple(tensor.shape) != shape or tuple(tensor.padded_shape) != (batch, heads, tiled_sequence_length(seq), dim)
            or tensor.storage_type() != ttnn.StorageType.DEVICE
            or (require_interleaved_dram and tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG)
            or tensor.layout != ttnn.TILE_LAYOUT or tuple(tensor.tile.tile_shape) != (32, 32)
            or tensor.tile.transpose_within_face or tensor.tile.transpose_of_faces
            or tensor.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)):
        raise ValueError("Prefill tile copying requires the expected shape, storage layout, dtype and 32x32 tiles")


# The allocation height encodes all interleaved tile pages in one native tensor dimension.
def _allocate_pages(device, dtype, pages, banks):
    import ttnn

    bank_bytes = (pages // banks) * ttnn.tile_size(dtype)
    if pages * 32 >= 2**32 or bank_bytes >= 2**32:
        raise ValueError("Packed prefill dimensions and bank offsets must fit in 32 bits")
    tensor = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages * 32, 32]), dtype,
                                            ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    if tensor.buffer_address() + bank_bytes > 2**32:
        raise ValueError("Packed prefill allocation exceeds the bank address range")
    return tensor


# Match the packer's row-wise CoreRangeSet to contiguous intervals of input work.
def _pack_workers(device, work):
    import ttnn

    grid = device.compute_with_storage_grid_size()
    count = min(work, grid.x * grid.y)
    cores = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
    return cores, [(i % grid.x, i // grid.x, i * work // count, (i + 1) * work // count) for i in range(count)]


# Choose the measured tile batch and whether reads and writes run on separate NoCs.
def _bank_chunk_batch(arch, count, dtype, pages):
    import ttnn

    if arch == ttnn.device.Arch.BLACKHOLE:
        if count == 130 and dtype == ttnn.bfloat16:
            return min(pages, 32), True
        if count <= 16 or (count == 32 and dtype == ttnn.bfloat8_b):
            return min(pages, 16 if count <= 8 else 8), False
    elif arch == ttnn.device.Arch.WORMHOLE_B0:
        if ((count in (24, 48, 64) and dtype == ttnn.bfloat16)
                or (count in (24, 36, 48, 64) and dtype == ttnn.bfloat8_b)):
            return min(pages, 32), True
        if (count == 6 and dtype == ttnn.bfloat16) or (count <= 12 and dtype == ttnn.bfloat8_b):
            return min(pages, 8), False
    return 1, False


# Pages reserved on one bank for its part of a single K or V block.
def _bank_chunk_pages(plan):
    tiles = (plan["BK"] // 32) * (plan["D"] // 32)
    return (tiles + plan["c"] - 1) // plan["c"]


# Assign the local layout's bank and base row to each chunk handled by a worker.
def _resident_pack_program(source, out, plan, operand, banks, bases):
    import ttnn

    batch, heads, seq, dim, block, bank_chunks = (plan[k] for k in ("B", "Hkv", "S", "D", "BK", "c"))
    rows, cols = block // 32, dim // 32
    blocks = tiled_sequence_length(seq) // block
    device = source.device()
    layout = plan["layout"][operand]
    streams = batch * heads
    cores, workers = _pack_workers(device, streams * bank_chunks * blocks)
    batch_tiles, duplex = _bank_chunk_batch(device.arch(), len(workers), source.dtype, _bank_chunk_pages(plan))
    arguments = ttnn.RuntimeArgs()
    for x, y, start, end in workers:
        args = [start, end]
        for slot in range(start // blocks, (end - 1) // blocks + 1):
            stream, bank_chunk = divmod(slot, bank_chunks)
            bank = layout[stream][bank_chunk]
            args.extend([bank, bases[stream][bank]])
        arguments[x][y] = args
    tile_bytes = ttnn.tile_size(source.dtype)
    processors = ttnn.DataMovementProcessor
    reader = "pack_planned_kv_read.cpp" if duplex else "pack_planned_kv.cpp"
    kernels = [(reader, processors.RISCV_0, ttnn.NOC.NOC_0)]
    if duplex:
        kernels.append(("pack_planned_kv_write.cpp", processors.RISCV_1, ttnn.NOC.NOC_1))
    compile_args = [rows, cols, bank_chunks, blocks, banks, int(operand == "k"), batch_tiles,
                    *ttnn.TensorAccessorArgs(source).get_compile_time_args(),
                    *ttnn.TensorAccessorArgs(out).get_compile_time_args(), streams]
    return ttnn.ProgramDescriptor(
        kernels=[ttnn.KernelDescriptor(
            kernel_source=str(_KERNEL_DIR / name), core_ranges=cores, runtime_args=arguments,
            compile_time_args=compile_args, common_runtime_args=[source.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)) for name, processor, noc in kernels],
        cbs=[ttnn.CBDescriptor(total_size=len(kernels) * batch_tiles * tile_bytes, core_ranges=cores,
                               format_descriptors=[ttnn.CBFormatDescriptor(0, source.dtype, tile_bytes)])])


# Allocate a common mesh capacity and retain each chip's bank-local base rows.
def _allocate_operand(device, dtype, plans, operand, banks):
    rows = {}
    for chip, plan in plans.items():
        blocks = tiled_sequence_length(plan["S"]) // plan["BK"]
        rows[chip] = _bank_rows(plan["layout"][operand], banks, _bank_chunk_pages(plan) * blocks)
    capacity = max(pages for _, pages in rows.values())
    return _allocate_pages(device, dtype, capacity, banks), {chip: bases for chip, (bases, _) in rows.items()}


def _pack_resident(source, plans, operand, banks):
    import ttnn

    for plan in plans.values():
        _validate_pack_input(source, (plan["B"], plan["Hkv"], plan["S"], plan["D"]))
    out, bases = _allocate_operand(source.device(), source.dtype, plans, operand, banks)
    if None in plans:
        program = _resident_pack_program(source, out, plans[None], operand, banks, bases[None])
    else:
        mesh = source.device()
        program = ttnn.MeshProgramDescriptor()
        for coord in ttnn.MeshCoordinateRange(mesh.shape):
            chip = mesh.get_device_id(coord)
            program[ttnn.MeshCoordinateRange(coord, coord)] = _resident_pack_program(
                source, out, plans[chip], operand, banks, bases[chip])
    ttnn.generic_op([source, out], program)
    return out, bases


# Serialize the bank rows from K/V packing alongside the group placement and read routes.
def _placement_words(plan, bank_count, bases):
    bq, kv_heads = plan["BQ"], plan["Hkv"]
    # Keep the former root barrier word at its version 3 ABI offset.
    words = [plan["version"], plan["B"], plan["Hq"], kv_heads, plan["S"], plan["D"], bq, plan["BK"],
             bank_count, plan["c"], plan["T"], plan["G"], 0, plan["width"]]
    if plan["version"] == 4:
        words.extend(plan["query_order"])
    for group in plan["groups"]:
        start, end = group["query_range"]
        words.extend([start, end - start, group["multicast_noc"], *group["rectangle"]])
        for x, y in group["lanes"]:
            words.extend([x, y])
        for batch, head, op, bank, noc, phase in sorted(group["reads"]):
            words.extend([bank, bases[op][batch * kv_heads + head][bank], noc, phase])
    return words


def _placement_config(plan, words):
    config = dict(q_chunk_size=plan["BQ"], k_chunk_size=plan["BK"], placement_plan=next(iter(words.values())))
    if None not in words:
        config["device_placement_plans"] = words
    return config


def _resident_config(plan, plans, banks, bases):
    words = {chip: _placement_words(local, banks, {op: bases[op][chip] for op in ("k", "v")})
             for chip, local in plans.items()}
    return _placement_config(plan, words)


# Check scheduler constraints and native tile geometry once before using a placement.
def validate_placement(plan, payload):
    try:
        verify_plan(plan, payload)
    except (KeyError, TypeError, IndexError, ZeroDivisionError) as error:
        raise ValueError(f"Malformed placement plan: {error}") from error
    if plan["D"] % 32 or not valid_chunk_sizes(plan["S"], plan["BQ"], plan["BK"]):
        raise ValueError("Head dimension must use whole tiles and Q/K chunks must divide the padded sequence in whole tiles")


# Pack newly produced K/V tensors for a previously validated placement.
def pack_resident_kv(key, value, plan, banks, device_plans=None):
    if key.device() != value.device() or key.dtype != value.dtype:
        raise ValueError("K/V must have the same device and dtype")
    plans = {None: plan} if device_plans is None else device_plans
    packed_k, k_bases = _pack_resident(key, plans, "k", banks)
    packed_v, v_bases = _pack_resident(value, plans, "v", banks)
    return packed_k, packed_v, _resident_config(plan, plans, banks, {"k": k_bases, "v": v_bases})


# Every rank packs its part of the same logical workload; blocks, bank rows and routes may vary.
def _checked_mesh_plans(mesh, plans):
    if set(plans) != set(mesh.get_device_ids()):
        raise ValueError("K/V packing requires a placement for every physical chip on the mesh")
    first = next(iter(plans.values()))
    if all(plan is first or plan == first for plan in plans.values()):
        return first, None
    if any(plan[key] != first[key] for plan in plans.values() for key in ("arch", "B", "Hq", "Hkv", "S", "D")):
        raise ValueError("All mesh placements must use the same architecture and logical Q/K/V shapes")
    return first, plans


# Validate a shared plan or per-device plans on the live mesh and prepare reusable K/V.
def prepare_resident_kv(key, value, plan, topology_path=None):
    if "version" not in plan:
        topologies = placement_topologies(key.device(), topology_path)
        first, device_plans = _checked_mesh_plans(key.device(), plan)
        for chip, (_, payload) in topologies.items():
            validate_placement(plan[chip], payload)
        bank_count = len(next(iter(topologies.values()))[0].dram_banks)
        return pack_resident_kv(key, value, first, bank_count, device_plans)
    topology, payload = placement_topology(key.device(), topology_path)
    validate_placement(plan, payload)
    return pack_resident_kv(key, value, plan, len(topology.dram_banks))


def _head_record_plan(plan):
    return (plan["arch"] == "blackhole" and plan["Hq"] == plan["Hkv"] and plan["width"] == 1
            and plan["BQ"] == plan["BK"] == tiled_sequence_length(plan["S"]))


def _head_record_inputs(query, key, value):
    import ttnn

    return (query.device().arch() == ttnn.device.Arch.BLACKHOLE
            and query.dtype == key.dtype == value.dtype and query.dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)
            and all(tensor.memory_config() == ttnn.DRAM_MEMORY_CONFIG for tensor in (query, key, value)))


def _use_head_record(plans, dtype):
    import ttnn

    modes = {_head_record_plan(p) and (p["BQ"] // 32) * (p["D"] // 32) * ttnn.tile_size(dtype) <= _BLACKHOLE_MAX_BURST_BYTES
             for p in plans.values()}
    if len(modes) != 1:
        raise ValueError("Selected placements mix head-record and bank-packed K/V on the same mesh")
    return modes == {True}


def _allocate_record(device, dtype, plan, banks):
    heads = plan["B"] * plan["Hq"]
    tiles = (tiled_sequence_length(plan["S"]) // 32) * (plan["D"] // 32)
    return _allocate_pages(device, dtype, ((heads + banks - 1) // banks) * banks * 3 * tiles, banks)


def _head_record_config(plan, plans, banks):
    words = {}
    for chip, local in plans.items():
        pages = _bank_chunk_pages(local)
        bases = {op: _bank_rows(local["layout"][op], banks, pages)[0] for op in ("k", "v")}
        words[chip] = _placement_words(local, banks, bases)
    return dict(_placement_config(plan, words), head_record=True)


# Head records use the same bank for a head on every rank, independent of its worker placement.
def _pack_head_record(query, key, value, plan, banks, device_plans=None):
    import ttnn

    shape = (plan["B"], plan["Hq"], plan["S"], plan["D"])
    rows, cols = tiled_sequence_length(plan["S"]) // 32, plan["D"] // 32
    device = query.device()
    accessor = list(ttnn.TensorAccessorArgs(query).get_compile_time_args())
    for tensor in (query, key, value):
        _validate_pack_input(tensor, shape)
        if tensor.device() != device or list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args()) != accessor:
            raise ValueError("Head-record operands must share a device and a DRAM tile accessor")
    heads, tiles = shape[0] * shape[1], rows * cols
    bytes_per_tile = ttnn.tile_size(query.dtype)
    record_tiles = 3 * tiles
    record = _allocate_record(device, query.dtype, plan, banks)
    cores, workers = _pack_workers(device, heads)
    args = ttnn.RuntimeArgs()
    for x, y, start, end in workers:
        args[x][y] = [start, end]
    batch_tiles = min(record_tiles, _BLACKHOLE_MAX_BURST_BYTES // bytes_per_tile)
    sources = [query, key, value, record]
    ttnn.generic_op(sources, ttnn.ProgramDescriptor(
        kernels=[ttnn.KernelDescriptor(kernel_source=str(_KERNEL_DIR / "pack_planned_kv.cpp"), core_ranges=cores, runtime_args=args,
            defines=[("PREFILL_HEAD_RECORD", "1")], compile_time_args=[banks, rows, cols, batch_tiles, *accessor],
            common_runtime_args=[t.buffer_address() for t in sources],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))],
        cbs=[ttnn.CBDescriptor(total_size=batch_tiles * bytes_per_tile, core_ranges=cores,
                               format_descriptors=[ttnn.CBFormatDescriptor(0, query.dtype, bytes_per_tile)])]))
    return record, _head_record_config(plan, device_plans or {None: plan}, banks)


# Validate the placement and prepare a reusable record for tiled or GEMM-packed Attention output.
def prepare_head_record(query, key, value, plan, topology_path=None):
    topology, payload = placement_topology(query.device(), topology_path)
    validate_placement(plan, payload)
    if not _head_record_plan(plan) or not _head_record_inputs(query, key, value):
        raise ValueError("Head records require single-block Blackhole MHA with matching BF16, BFP8 or BFP4 DRAM operands")
    return _pack_head_record(query, key, value, plan, len(topology.dram_banks))


# The producer writes ordinary head tiles directly into these bank chunks or Q/K/V record segments.
@contextmanager
def producer_kv(mesh, dtype, device_plans, banks):
    import ttnn

    first, different = _checked_mesh_plans(mesh, device_plans)
    plans = different or {None: first}
    layouts = {}
    with ExitStack() as allocations:
        if _use_head_record(plans, dtype):
            packed_k = packed_v = _allocate_record(mesh, dtype, first, banks)
            allocations.callback(ttnn.deallocate, packed_k)
            rows, cols = first["BK"] // 32, first["D"] // 32
            for index, op in enumerate(("q", "k", "v")):
                origins = [((head // banks) * 3 + index) * rows * cols * banks + head % banks
                           for head in range(first["B"] * first["Hq"])]
                layouts[op] = dict.fromkeys(device_plans, [rows, cols, 1, 1, *origins])
            config = _head_record_config(first, plans, banks)
        else:
            outputs, bases = {}, {}
            for op in ("k", "v"):
                outputs[op], bases[op] = _allocate_operand(mesh, dtype, plans, op, banks)
                allocations.callback(ttnn.deallocate, outputs[op])
                per_chip = {}
                for chip, plan in plans.items():
                    blocks = tiled_sequence_length(plan["S"]) // plan["BK"]
                    origins = [bases[op][chip][stream][bank] * banks + bank
                               for stream, layout in enumerate(plan["layout"][op]) for bank in layout]
                    per_chip[chip] = [plan["BK"] // 32, plan["D"] // 32, blocks, plan["c"], *origins]
                layouts[op] = per_chip if different else dict.fromkeys(device_plans, per_chip[None])
            packed_k, packed_v = outputs["k"], outputs["v"]
            config = _resident_config(first, plans, banks, bases)
        yield (packed_k, packed_v), config, layouts


# Copy producer tiles directly into the ordinary contiguous or paged cache used by TTNN decode.
def fill_ttnn_cache(packed_k, packed_v, cache_k, cache_v, source_shape, layouts, *, slots, page_table=None,
                    max_seq_len=None):
    import ttnn

    batch, heads, seq, dim = source_shape
    mesh = packed_k.device()
    tensors = [packed_k, packed_v, cache_k, cache_v]
    for tensor in tensors:
        if tensor.device() != mesh or tensor.dtype != packed_k.dtype:
            raise ValueError("Packed prefill and decode-cache tiles must share a device and dtype")
        packed = tensor is packed_k or tensor is packed_v
        shape = tuple(tensor.shape)
        if packed and (len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != 32 or shape[2] % 32):
            raise ValueError("Expected packed prefill pages in [1,1,pages*32,32] storage")
        _validate_pack_input(tensor, shape, require_interleaved_dram=packed)
    blocks, cache_heads, extent, cache_dim = cache_k.shape
    if (tuple(cache_k.shape) != tuple(cache_v.shape) or (heads, dim) != (cache_heads, cache_dim)
            or min(batch, heads, seq, dim, blocks, extent) <= 0 or dim % 32):
        raise ValueError("Decode cache geometry differs from the prefill KV shape")
    slots = tuple(slots)
    rows, cols = tiled_sequence_length(seq) // 32, dim // 32
    block_rows = tiled_sequence_length(extent) // 32
    table_rows = table_bytes = 0
    capacity = min(extent, max_seq_len) if max_seq_len is not None else extent
    if page_table is not None:
        if (page_table.device() != mesh or page_table.dtype != ttnn.int32 or page_table.layout != ttnn.ROW_MAJOR_LAYOUT
                or page_table.is_sharded() or len(page_table.shape) != 2 or min(page_table.shape) <= 0 or extent % 32):
            raise ValueError("Paged fill requires an interleaved int32 page table and tile-aligned cache blocks")
        table_rows, table_cols = page_table.shape
        capacity = table_cols * extent
        table_bytes = 4 * ((min(seq, capacity) + extent - 1) // extent)
    slot_limit = table_rows or blocks
    if batch == 1 and table_rows == 1:
        # A single-row table already contains the selected user's mapping.
        slot_limit = 2**32
    elif batch > 1:
        slot_limit = min(slot_limit, batch)
    if (len(set(slots)) != len(slots) or any(not 0 <= s < slot_limit for s in slots)
            or (batch == 1 and len(slots) > 1)):
        raise ValueError("Prefill cache fill requires distinct valid source and destination slots")
    if not slots:
        return
    copy_rows = tiled_sequence_length(min(seq, capacity)) // 32
    if capacity <= 0 or max(batch * heads * rows * cols, blocks * heads * block_rows * cols) >= 2**32:
        raise ValueError("Prefill cache tile indices must fit in uint32")
    cores, workers = _pack_workers(mesh, len(slots) * heads * copy_rows * cols)
    args = ttnn.RuntimeArgs()
    for worker, (x, y, _, _) in enumerate(workers):
        args[x][y] = [worker]
    # The shared scratch holds a K/V tile pair plus the live portion of one page-table row.
    tile_bytes = ttnn.tile_size(packed_k.dtype)
    scratch_tiles = 2 + (table_bytes + tile_bytes - 1) // tile_bytes
    common = [t.buffer_address() for t in tensors] + [page_table.buffer_address() if table_rows else 0, *slots]
    accessors = []
    for tensor in (*tensors, page_table if table_rows else cache_v):
        accessors.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    descriptors = ttnn.MeshProgramDescriptor()
    pack = ttnn._ttnn.operations.experimental.prefill_kv_layouts
    key_layouts = pack(layouts["k"], packed_k, batch * heads, rows, cols)
    value_layouts = pack(layouts["v"], packed_v, batch * heads, rows, cols)
    for coord in ttnn.MeshCoordinateRange(mesh.shape):
        chip = mesh.get_device_id(coord)
        k, v = key_layouts[chip], value_layouts[chip]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(_KERNEL_DIR / "fill_ttnn_cache.cpp"), core_ranges=cores, runtime_args=args,
            compile_time_args=[batch, heads, rows, cols, block_rows, copy_rows, blocks, table_rows, table_bytes,
                               len(slots), len(workers), len(k), *accessors],
            common_runtime_args=[*common, *k, *v],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
        descriptors[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=[kernel], cbs=[
            ttnn.CBDescriptor(total_size=scratch_tiles * tile_bytes, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(0, packed_k.dtype, tile_bytes)])])
    ttnn.generic_op([packed_k, packed_v, *([page_table] if table_rows else []), cache_k, cache_v], descriptors)


# Own all packed buffers through the call and select head records for one-packet-per-operand Blackhole reads.
@contextmanager
def prepared_qkv(qkv, plan, banks, device_plans=None):
    import ttnn

    query, key, value = qkv
    if _head_record_inputs(query, key, value) and _use_head_record(device_plans or {None: plan}, query.dtype):
        packed_k, config = _pack_head_record(query, key, value, plan, banks, device_plans)
        packed_v = packed_k
    else:
        packed_k, packed_v, config = pack_resident_kv(key, value, plan, banks, device_plans)
    try:
        yield (query, packed_k, packed_v), config
    finally:
        if packed_v is not packed_k:
            ttnn.deallocate(packed_v)
        ttnn.deallocate(packed_k)


# Use one descriptor when all ranks share a plan and retain each rank's selected input mode.
def prepared_mesh_qkv(qkv, plans, banks):
    mesh = qkv[0].device()
    if any(t.device() != mesh for t in qkv[1:]):
        raise ValueError("Q/K/V must belong to the same mesh")
    first, device_plans = _checked_mesh_plans(mesh, plans)
    return prepared_qkv(qkv, first, banks, device_plans)
