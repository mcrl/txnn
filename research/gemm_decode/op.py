"""Adapt work-item-sharded decode GEMM to tensor-parallel model projections."""

import json
from hashlib import sha256
from pathlib import Path

import ttnn

from research.common.gemm_sharding import activation_output_memory_configs
from research.common.topology import validate_topology_grid
from research.common.weights import ZeroWeight
from research.gemm_decode.program import (
    create_mesh_program, pack_prefill_weight, pack_weight, prepare_route_table, unpack_weight,
)
from research.gemm_decode.metadata import ownership_metadata
from research.gemm_decode.execution_plan import make_work_plan
from research.gemm_decode.program_config_tuning.lookup import lookup_program_config


class DecodeGemm:
    # Plan each chip's projection and keep the source for the first active phase.
    def __init__(self, weight, *, mesh_device, topologies, cache_file_name=None,
                 math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=True):
        self.mesh_device = mesh_device
        zero_weight = isinstance(weight, ZeroWeight)
        self.dtype = dtype = weight.dtype
        self.original_shape = tuple(weight.shape)
        self.original_topology = weight.topology if zero_weight else weight.tensor_topology()
        self.math_fidelity = math_fidelity
        self.fp32_dest_acc_en = fp32_dest_acc_en
        self.math_approx_mode = math_approx_mode
        devices = mesh_device.get_num_devices()
        dram_grid = mesh_device.dram_grid_size()
        k, n = self.original_shape[-2:]
        arch = mesh_device.arch()
        grid = mesh_device.compute_with_storage_grid_size()
        if arch == ttnn.device.Arch.WORMHOLE_B0:
            if (
                tuple(mesh_device.shape) != (1, devices)
                or dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            ):
                raise ValueError("DecodeGemm on Wormhole requires BF16/BFP8 on a [1, TP] mesh")
        elif arch == ttnn.device.Arch.BLACKHOLE:
            if (dram_grid.x, dram_grid.y) != (8, 1):
                raise ValueError("DecodeGemm on Blackhole requires 8 DRAM banks")
            for topology in topologies.values():
                validate_topology_grid(topology, grid, dram_grid)
        else:
            raise ValueError("DecodeGemm requires Wormhole B0 or Blackhole")
        # Model projections and both LM-head modes consume one padded tile in the model dtype.
        self.effective_program_config, self.tuning_db_source = lookup_program_config(
            arch=arch.name.lower(), compute_grid=(grid.x, grid.y), bank_count=dram_grid.x,
            math_fidelity=math_fidelity.name, m=32, k=k, n=n,
            dtype_a=dtype.name.lower(), dtype_b=dtype.name.lower(), dtype_c=dtype.name.lower(),
            fp32_dest_acc_en=fp32_dest_acc_en,
        )
        planned = {
            device_id: make_work_plan(topology, k, n, **self.effective_program_config)
            for device_id, topology in topologies.items()
        }
        self.plans = {device_id: plan for device_id, (plan, _) in planned.items()}
        self.route_table = None
        self.effective_program_config["block_n"] = next(iter(self.plans.values()))["block_n"]
        self.work_item_allocation_reports = {device_id: report for device_id, (_, report) in planned.items()}
        self.c_memory = activation_output_memory_configs(k, n, grid)[1]
        self.weight = None
        self.weight_cache_file = (
            Path(f"{cache_file_name}_dtype_{dtype.name}_layout_{weight.layout.name}.tensorbin")
            if cache_file_name is not None and not zero_weight else None
        )
        self.original_weight = (weight if self.weight_cache_file is None or weight.storage_type() == ttnn.StorageType.DEVICE
                                else None)
        self.allocation_digest = sha256(json.dumps(self.plans, sort_keys=True).encode()).hexdigest()

    # Projections with the same per-chip plan can use one immutable L1 route table.
    def _weight_route_table(self, shared):
        if shared is None:
            return prepare_route_table(self.mesh_device, plans=self.plans)
        key = (self.mesh_device.id(), self.allocation_digest)
        if key not in shared:
            shared[key] = prepare_route_table(self.mesh_device, plans=self.plans)
        return shared[key]

    def _device_weight(self, source=None, memory=None):
        if source is None:
            source = self.original_weight
            if source is None and self.weight_cache_file is not None:
                source = ttnn.load_tensor(self.weight_cache_file)
        if source is None or tuple(source.shape) != self.original_shape or source.dtype != self.dtype:
            raise ValueError("Reloading DecodeGemm requires its original weight shape and dtype")
        if isinstance(source, ZeroWeight):
            return source.create_tensor(self.mesh_device, memory or ttnn.DRAM_MEMORY_CONFIG)
        if source.storage_type() == ttnn.StorageType.HOST:
            return source.to(self.mesh_device, memory or ttnn.DRAM_MEMORY_CONFIG)
        if source.device() != self.mesh_device:
            raise ValueError("DecodeGemm requires a weight on the target mesh")
        return source if memory is None else ttnn.to_memory_config(source, memory)

    # Consume an ordinary device weight from prefill, or load the original cache on first use.
    def load_device_weights(self, source=None, *, shared_route_tables=None):
        if self.weight is not None:
            if shared_route_tables is not None:
                shared_route_tables.setdefault((self.mesh_device.id(), self.allocation_digest), self.route_table)
            return
        device_weight = self._device_weight(source)
        table = self._weight_route_table(shared_route_tables)
        packed = pack_weight(device_weight, plans=self.plans, route_table=table)
        ttnn.synchronize_device(self.mesh_device)
        self.weight, self.route_table = packed, table
        # A no-argument load borrows a constructor-supplied device tensor used by native projections.
        if source is not None or device_weight is not self.original_weight:
            ttnn.deallocate(device_weight)
        if source is not None and source is self.original_weight:
            self.original_weight = None

    # Consume the prepared TP-local B directly after its prefill traces have retired.
    def load_prefill_weight(self, prefill, *, shared_route_tables=None):
        if (prefill.mesh_device != self.mesh_device or prefill.weight_shape != self.original_shape
                or prefill.weight_dtype != self.dtype):
            raise ValueError("Prefill and decode weights must share a mesh, local shape and dtype")
        if self.weight is not None:
            self.load_device_weights(shared_route_tables=shared_route_tables)
            if prefill.packed_b is not None or prefill.interleaved_b is not None:
                prefill.release_packed()
        elif prefill.packed_b is None:
            self.load_device_weights(prefill.take_device_weight(), shared_route_tables=shared_route_tables)
        else:
            table = self._weight_route_table(shared_route_tables)
            packed = pack_prefill_weight(prefill.packed_b, self.dtype, plans=self.plans, route_table=table)
            prefill.release_packed()  # Synchronizes the copy before releasing the source.
            self.weight, self.route_table = packed, table

    def release_packed(self):
        ttnn.synchronize_device(self.mesh_device)
        ttnn.deallocate(self.weight)
        self.weight = self.route_table = None

    # Fill the scheduled prefill destination before releasing the decode layout and routes.
    def write_prefill_weight(self, packed_b):
        unpack_weight(self.weight, self.original_shape, plans=self.plans, route_table=self.route_table, prefill=packed_b)
        self.release_packed()

    # Restore the requested ordinary layout, including a native projection's DRAM shards.
    def take_device_weight(self, *, memory_config=None):
        if self.weight is None:
            return None if memory_config is None else self._device_weight(memory=memory_config)
        source = unpack_weight(
            self.weight, self.original_shape,
            plans=self.plans, route_table=self.route_table,
            output_memory=ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config,
        )
        source.update_tensor_topology(self.original_topology)
        self.release_packed()
        return source

    # Report the selected local workload and allocation without rebuilding its settings.
    def metadata(self):
        return dict(
            m=32, k=self.original_shape[-2], n=self.original_shape[-1], dtype=str(self.dtype),
            math_fidelity=self.math_fidelity.name,
            fp32_dest_acc_en=self.fp32_dest_acc_en, math_approx_mode=self.math_approx_mode, bfp8_pack_precise=False,
            packer_l1_acc=True, requested_dst_full_sync_en=False,
            bank_count=next(iter(self.plans.values()))["bank_count"], allocation_digest=self.allocation_digest,
            tuning_db_source=self.tuning_db_source, **self.effective_program_config,
            device_ownership={device_id: ownership_metadata(plan) for device_id, plan in self.plans.items()},
            work_item_allocation=self.work_item_allocation_reports,
        )

    # Consume the caller's sharded activation and allocate the model-dtype GEMM output.
    def compute(self, a):
        if self.weight is None:
            raise ValueError("DecodeGemm requires load_device_weights() before execution")
        output = ttnn.allocate_tensor_on_device(
            ttnn.Shape([*list(a.shape)[:-1], self.original_shape[-1]]),
            self.dtype,
            ttnn.TILE_LAYOUT,
            self.mesh_device,
            self.c_memory,
        )
        program = create_mesh_program(
            self.mesh_device, a, self.weight, output,
            math_fidelity=self.math_fidelity,
            fp32_dest_acc_en=self.fp32_dest_acc_en, math_approx_mode=self.math_approx_mode,
            plans=self.plans, route_table=self.route_table,
        )
        ttnn.generic_op([a, self.weight, output, self.route_table], program)
        return output
