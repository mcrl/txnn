"""Run model prefill Attention with resident packed inputs and tiled or GEMM-packed output."""

import ttnn

from research.attention_prefill.program_config_tuning.lookup import selected_placement
from research.attention_prefill.scheduler.kv_layout import (
    placement_topologies, prepared_mesh_qkv, prepare_resident_kv as prepare_resident_kv, producer_kv, validate_placement,
)
from research.common.program_config import MissingProgramConfig


class PrefillOptimizedAttention:
    # Retain the execution context and effective settings for one layer's prefill attention.
    def __init__(self, mesh_device, *, output_dtype, compute_kernel_config, scale, topology=None):
        self.mesh_device = mesh_device
        device_ids = mesh_device.get_device_ids()
        if topology is None:
            topology = placement_topologies(mesh_device)
        elif isinstance(topology, tuple):
            if len(device_ids) == 1:
                topology = {device_ids[0]: topology}
            else:
                shared_digest = topology[0].digest()
                topology = placement_topologies(mesh_device)
                if any(chip.digest() != shared_digest for chip, _ in topology.values()):
                    raise ValueError("The shared prefill topology must match every physical chip in the mesh")
        if set(topology) != set(device_ids):
            raise ValueError("Prefill requires a topology for every physical device in the mesh")
        self.topologies = topology
        self.bank_count = len(topology[device_ids[0]][0].dram_banks)
        self.output_dtype = output_dtype
        self.compute_kernel_config = compute_kernel_config
        self.scale = scale
        self.program_config = None
        self.tuning_db_source = None

    # Use the execution dtypes and math settings for both DB lookup and reporting.
    def _numerics(self, dtype):
        kernel = self.compute_kernel_config
        return dict(
            dtype_q=dtype.name.lower(), dtype_kv=dtype.name.lower(), dtype_out=self.output_dtype.name.lower(),
            math_fidelity=kernel.math_fidelity.name, math_approx_mode=kernel.math_approx_mode,
            fp32_dest_acc_en=kernel.fp32_dest_acc_en, dst_full_sync_en=kernel.dst_full_sync_en,
        )

    # Resolve and verify each distinct physical topology before publishing the prepared configuration.
    def prepare(self, q_shape, k_shape, dtype, *, packed_output=False):
        q_shape, k_shape = tuple(q_shape), tuple(k_shape)
        if len(q_shape) != 4 or len(k_shape) != 4 or any(size <= 0 for size in (*q_shape, *k_shape)):
            raise ValueError("Prefill attention preparation requires nonempty rank-4 Q/K shapes")
        case = dict(
            batch_size=q_shape[0], num_heads=q_shape[1], num_kv_heads=k_shape[1],
            q_seq_len=q_shape[2], kv_seq_len=k_shape[2], head_dim=q_shape[3],
            exp_approx_mode=False, is_causal=True, **self._numerics(dtype),
        )
        by_digest, by_device = {}, {}
        for device_id, (topology, payload) in self.topologies.items():
            digest = topology.digest()
            if digest not in by_digest:
                try:
                    chunks, plan, source = selected_placement(None, topology, case, packed_output=packed_output)
                except MissingProgramConfig as error:
                    raise MissingProgramConfig(f"Prefill placement for physical device {device_id}: {error}") from error
                validate_placement(plan, payload)
                by_digest[digest] = chunks, plan, source
            by_device[device_id] = by_digest[digest]
        self.plans = {device_id: plan for device_id, (_, plan, _) in by_device.items()}
        if len(by_digest) == 1:
            chunks, self.plan, source = next(iter(by_digest.values()))
            self.program_config = dict(**chunks, exp_approx_mode=False)
            self.tuning_db_source = dict(source, device_ids=list(by_device))
        else:
            self.plan = None
            self.program_config = dict(exp_approx_mode=False, per_device={
                device_id: chunks for device_id, (chunks, _, _) in by_device.items()
            })
            self.tuning_db_source = dict(selection="per_device", per_device={
                device_id: source for device_id, (_, _, source) in by_device.items()
            })
        self.q_shape, self.k_shape, self.input_dtype = q_shape, k_shape, dtype
        self.packed_output = packed_output

    # Record the chunk sizes actually selected for each physical device.
    @property
    def effective_program_config(self):
        if self.program_config is None:
            return {}
        grid = self.mesh_device.compute_with_storage_grid_size()
        return dict(q_shape=list(self.q_shape), k_shape=list(self.k_shape), compute_grid=[grid.x, grid.y],
                    **self._numerics(self.input_dtype), **self.program_config)

    def producer_kv(self):
        if self.program_config is None:
            raise RuntimeError("Prepare prefill attention before allocating producer outputs")
        return producer_kv(self.mesh_device, self.input_dtype, self.plans, self.bank_count)

    # Consume the same physical pages whether the producer wrote them directly or a separate packer filled them.
    def compute_prepacked(self, q, packed_k, packed_v, config, packed_b=None):
        if self.program_config is None or tuple(q.shape) != self.q_shape:
            raise ValueError("Packed prefill attention requires a matching prepared Q shape")
        if any(tensor.dtype != self.input_dtype or tensor.device() != self.mesh_device for tensor in (q, packed_k, packed_v)):
            raise ValueError("Packed prefill attention inputs must match the prepared dtype and device")
        if packed_b is not None and self.output_dtype != self.input_dtype:
            raise ValueError("Packed prefill attention must preserve the prepared input dtype")
        self.program_config["head_record"] = config.get("head_record", False)
        settings = dict(config, scale=self.scale, compute_kernel_config=self.compute_kernel_config, exp_approx_mode=False)
        if packed_b is not None:
            return ttnn.experimental.optimized_attention_prefill_packed(q, packed_k, packed_v, packed_b, **settings)
        return ttnn.experimental.optimized_attention_prefill(q, packed_k, packed_v, output_dtype=self.output_dtype, **settings)

    # Pack the resident inputs and write directly to the requested output layout.
    def compute(self, q, k, v, packed_b=None):
        if self.program_config is None:
            raise RuntimeError("Prepare prefill attention before execution")
        if (tuple(q.shape) != self.q_shape or tuple(k.shape) != self.k_shape or tuple(v.shape) != self.k_shape
                or any(tensor.dtype != self.input_dtype or tensor.device() != self.mesh_device for tensor in (q, k, v))):
            raise ValueError("Prefill attention inputs must match the prepared shapes, dtype and device")
        if self.packed_output != (packed_b is not None):
            self.prepare(self.q_shape, self.k_shape, self.input_dtype, packed_output=packed_b is not None)
        with prepared_mesh_qkv((q, k, v), self.plans, self.bank_count) as (inputs, config):
            return self.compute_prepacked(*inputs, config, packed_b)

    # Write attention directly to the packed layout of the target GEMM.
    def compute_packed(self, q, k, v, packed_b):
        return self.compute(q, k, v, packed_b)
