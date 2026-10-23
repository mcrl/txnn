"""Own the decode plan, persistent packed KV cache, and optimized decode calls."""

from pathlib import Path

import ttnn


# Bound worker quotas by the topology and keep wide GQA outputs whole.
def plan_settings(batch_size, query_heads, kv_heads, *, capacity=None, available_workers=None,
                  sequence_worker_limit=None, kv_chunk_size=128):
    from research.attention_decode.scheduler import DEFAULT_SEQUENCE_WORKERS, MAX_WORKERS

    if min(batch_size, kv_heads, kv_chunk_size) < 1:
        raise ValueError("Batch size, KV head count and KV chunk size must be positive")
    limit = max(DEFAULT_SEQUENCE_WORKERS, batch_size) if sequence_worker_limit is None else sequence_worker_limit
    limit = min(limit, MAX_WORKERS)
    if available_workers is not None:
        limit = min(limit, available_workers)
    outputs = batch_size * kv_heads
    if capacity is not None:
        limit = min(limit, outputs * (capacity // kv_chunk_size))
    if limit < 1:
        raise ValueError("Decode requires at least one worker and one KV chunk")
    # A single chunk already keeps every output whole; multiple chunks need equal whole-output quotas.
    if query_heads // kv_heads > 32 and capacity != kv_chunk_size:
        limit = next(workers for workers in range(min(limit, outputs), 0, -1) if outputs % workers == 0)
    return dict(sequence_worker_limit=limit, kv_chunk_size=kv_chunk_size)


# Resolve tuning defaults and build the shared plan configuration for the mesh.
def resolve_program_config(mesh_device, topologies, capacity, kv_heads, *, batch_size=1, query_heads, head_dim, kv_dtype):
    from research.attention_decode.program_config_tuning.lookup import lookup_program_config

    grid = mesh_device.compute_with_storage_grid_size()
    dram_grid = mesh_device.dram_grid_size()
    tuned, source = lookup_program_config(
        arch=mesh_device.arch().name.lower(), compute_grid=(grid.x, grid.y),
        bank_count=dram_grid.x * dram_grid.y,
        batch_size=batch_size, query_heads=query_heads,
        kv_heads=kv_heads, head_dim=head_dim,
        capacity=capacity, kv_dtype=kv_dtype.name.lower(),
        query_dtype="bfloat16", output_dtype="bfloat16",
        math_fidelity="HiFi2", fp32_dest_acc_en=False, dst_full_sync_en=False, exp_approx_mode=False,
    )
    settings = plan_settings(batch_size, query_heads, kv_heads, capacity=capacity,
                             available_workers=min(len(t.worker_cores) for t in topologies.values()), **tuned)
    config = make_program_config(topologies, capacity, kv_heads, batch_size=batch_size, **settings)
    return config, settings, source


# Build and bind the per-physical-chip plans used throughout the KV cache lifecycle.
def make_program_config(topologies, capacity, kv_heads, *, batch_size=1, sequence_worker_limit=48, kv_chunk_size=128,
                        device_plans=None):
    from research.attention_decode.scheduler import make_decode_plan

    device_plans = device_plans or {}
    plans = {device_id: device_plans[device_id] if device_id in device_plans else make_decode_plan(
        topology, batch_size=batch_size, sequence_length=capacity, kv_heads=kv_heads,
        sequence_worker_limit=sequence_worker_limit, kv_chunk_size=kv_chunk_size,
    ) for device_id, topology in topologies.items()}
    work_items_per_bank = max(plan.work_items_per_bank for plan in plans.values())
    max_bank_slots = max(plan.max_bank_slots for plan in plans.values())
    if any(plan.work_items_per_bank != work_items_per_bank for plan in device_plans.values()):
        raise ValueError("The mesh changes the confirmed Attention plan's packed bank extent")
    base = next(iter(plans.values()))
    geometry = ("bank_count", "work_units_per_batch", "kv_chunk_size")
    if any(getattr(plan, key) != getattr(base, key) for plan in plans.values() for key in geometry):
        raise ValueError("Per-chip decode plans must share packed-cache geometry")
    api = ttnn._ttnn.operations.experimental
    device_workers = [
        api.OptimizedAttentionDeviceWorkers(physical_device_id=device_id, workers=plan.to_worker_configs(ttnn))
        for device_id, plan in plans.items()
    ]
    return api.OptimizedAttentionProgramConfig(
        **{key: getattr(base, key) for key in geometry}, max_bank_slots=max_bank_slots,
        work_items_per_bank=work_items_per_bank, workers=device_workers[0].workers, device_workers=device_workers,
    )


# Record allocation geometry without duplicating chunk settings or worker tables.
def program_config_metadata(config):
    return dict(
        **{name: getattr(config, name) for name in (
            "bank_count", "max_bank_slots", "work_units_per_batch", "work_items_per_bank")},
        worker_count=len(config.workers),
    )


# Allocate the eight-tile pages and zero every bank without a host-sized temporary.
def allocate_packed_kv_cache(mesh, config, kv_heads, head_dim, dtype):
    if kv_heads < 1 or head_dim < 32 or head_dim % 32:
        raise ValueError("Packed KV requires positive Hkv and D divisible by 32")
    if mesh.arch() not in (ttnn.device.Arch.BLACKHOLE, ttnn.device.Arch.WORMHOLE_B0):
        raise ValueError("Packed KV requires Blackhole or Wormhole B0")
    dram = mesh.dram_grid_size()
    if (dram.x, dram.y) != (config.bank_count, 1):
        raise ValueError("Packed KV plan bank count must match the device")
    if (config.kv_chunk_size < 128 or config.kv_chunk_size % 128
            or config.max_bank_slots <= 0 or config.work_items_per_bank <= 0):
        raise ValueError("Packed KV requires positive slot capacity and chunks divisible by 128")
    pages, page_bytes = ttnn._ttnn.operations.experimental._optimized_attention_kv_cache_geometry(
        config, head_dim, dtype,
    )
    if pages // config.bank_count * page_bytes >= 2**32:
        raise ValueError("Packed KV exceeds the 32-bit page/address range")
    packed = ttnn.allocate_tensor_on_device(
        ttnn.Shape((pages, page_bytes)), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG,
    )
    if packed.buffer_address() + pages // config.bank_count * page_bytes > 2**32 - 1:
        raise ValueError("Packed KV bank-local address range exceeds 32 bits")
    grid = mesh.compute_with_storage_grid_size()
    cores = ttnn.num_cores_to_corerangeset(config.bank_count, grid, row_wise=True)
    program = ttnn.ProgramDescriptor(
        kernels=[ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).resolve().parent / "kernel/device/zero_kv_cache.cpp"),
            core_ranges=cores,
            compile_time_args=[pages, page_bytes, config.bank_count, grid.x,
                               *ttnn.TensorAccessorArgs(packed).get_compile_time_args()],
            common_runtime_args=[packed.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0,
            ),
        )],
        cbs=[ttnn.CBDescriptor(
            total_size=page_bytes, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, page_bytes)],
        )],
    )
    ttnn.generic_op([packed, packed], program)
    return packed


class DecodeOptimizedAttention:
    # Retain all chip plans and one layer's persistent packed cache.
    def __init__(self, program_config, capacity, kv_heads, *, batch_size=1):
        self.program_config = program_config
        self.capacity = capacity
        self.kv_heads = kv_heads
        self.batch_size = batch_size
        self.packed = None

    def _validate_cache_plan(self):
        config = self.program_config
        if self.capacity != config.work_units_per_batch * config.kv_chunk_size:
            raise ValueError("Packed KV capacity must match the prepared plan")
        expected = {(batch, head) for batch in range(self.batch_size) for head in range(self.kv_heads)}
        if {(task.batch, task.kv_head) for worker in config.workers for task in worker.tasks} != expected:
            raise ValueError("Packed KV batch and KV heads must match the prepared plan")

    def _set_cache(self, packed, dtype, head_dim):
        self.cache_dtype = dtype
        self.cache_shape = (self.batch_size, self.kv_heads, self.capacity, head_dim)
        self.cache_program_config = self.program_config
        self.packed = packed

    # Prepare an empty cache for decode without a packed prefill source.
    def prepare(self, mesh_device, dtype, head_dim):
        if self.packed is not None:
            if (dtype != self.cache_dtype or self.cache_shape != (self.batch_size, self.kv_heads, self.capacity, head_dim)
                    or mesh_device != self.packed.device() or self.program_config is not self.cache_program_config):
                raise ValueError("Prepared packed KV must retain its plan, shape, dtype, and device")
            return
        self._validate_cache_plan()
        packed = allocate_packed_kv_cache(mesh_device, self.program_config, self.kv_heads, head_dim, dtype)
        self._set_cache(packed, dtype, head_dim)

    def source_slot(self, batch, user_id):
        if batch == self.batch_size and user_id in (None, 0):
            return None
        if batch == 1 and isinstance(user_id, int) and 0 <= user_id < self.batch_size:
            return user_id
        raise ValueError("Packed KV requires an ordered full batch or a single valid destination slot")

    # Fill all slots in input order for a full batch, or the selected slot for one user.
    def fill_cache(self, key, value, *, user_id=0, source_shape=None, layouts=None, additional_slot_kv=()):
        if self.packed is None and source_shape is None:
            raise RuntimeError("Prepare the packed KV cache before filling it")
        if self.packed is not None and self.program_config is not self.cache_program_config:
            raise ValueError("Packed-cache refill must retain the prepared plan and layout")
        if (source_shape is None) != (layouts is None):
            raise ValueError("Packed prefill KV refill requires its logical shape and both producer layouts")
        shape = tuple(key.shape if source_shape is None else source_shape)
        if len(shape) != 4:
            raise ValueError("Packed-cache refill requires rank-4 K/V")
        slot = self.source_slot(1 + len(additional_slot_kv) if additional_slot_kv else shape[0], user_id)
        cache_shape = (self.batch_size, shape[1], self.capacity, shape[3])
        if shape[1] != self.kv_heads or (self.packed is not None and
                (key.dtype != self.cache_dtype or cache_shape != self.cache_shape)):
            raise ValueError("Packed-cache refill must preserve its dtype, batch, heads, and head dimension for decode traces")
        if self.packed is None:
            self._validate_cache_plan()
        source = {} if layouts is None else dict(source_shape=shape, key_layout=layouts["k"], value_layout=layouts["v"])
        if additional_slot_kv:
            source["additional_slot_kv"] = additional_slot_kv
        packed = ttnn.experimental.optimized_attention_reorder_kv_cache(
            key, value, program_config=self.program_config, output_tensor=self.packed, batch_idx=slot, **source,
        )
        if self.packed is None:
            self._set_cache(packed, key.dtype, shape[3])

    # Update the persistent KV cache and decode with the same capacity plan.
    def compute(self, q, k, v, current_pos, *, concat_heads=False):
        if self.packed is None:
            raise RuntimeError("Prepare the packed KV cache before decode")
        if self.program_config is not self.cache_program_config:
            raise ValueError("Packed-cache decode must retain the prepared plan and layout")
        ttnn.experimental.optimized_attention_update_kv_cache(
            self.packed, k, v, current_pos, program_config=self.program_config,
        )
        return ttnn.experimental.optimized_attention_decode(
            q, self.packed, kv_heads=self.kv_heads,
            current_position=current_pos, program_config=self.program_config,
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, exp_approx_mode=False,
            concat_heads=concat_heads,
        )
