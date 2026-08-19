"""Run BF16/BFP8 GEMM with scheduled DRAM, ordinary interleaved DRAM, or L1 sharded A/C."""

from copy import deepcopy
from functools import cache
from math import prod
from pathlib import Path

import ttnn
import yaml

from research.common.gemm_sharding import activation_output_memory_configs
from research.common.weights import ZeroWeight
from research.gemm_prefill.program_config_tuning.lookup import FULL_GRID, select_program_config
from research.gemm_prefill.program_config_tuning.native_config import program_config_from_settings
from research.gemm_prefill.scheduler.manifest import load_schedule_manifest, schedule_header


# Read immutable harvesting masks for every physical chip used by a mesh.
@cache
def device_harvest_masks(device_ids):
    harvesting = yaml.safe_load(Path(ttnn.cluster.serialize_cluster_descriptor()).read_text())["harvesting"]
    return tuple(harvesting[device_id]["harvest_mask"] for device_id in device_ids)


# Cache registered schedule headers for immutable physical-chip harvesting without retaining devices.
@cache
def _device_schedules(arch, device_ids, grid_x, grid_y, workers):
    _, schedules, _ = load_schedule_manifest()
    selected = {}
    for device_id, harvest_mask in zip(device_ids, device_harvest_masks(device_ids)):
        key = (arch, grid_x, grid_y, harvest_mask, workers)
        if key not in schedules:
            raise ValueError(f"No registered prefill weight schedule for device {device_id}: {key}")
        selected[device_id] = schedules[key]
    return selected


# Resolve the B read slots from the schedule registered on each physical chip.
def packed_b_schedules(mesh, config):
    workers = tuple((core.x, core.y) for core in config.worker_cores)
    return _device_schedules(mesh.arch().name.lower(), tuple(mesh.get_device_ids()),
                             config.grid_width, config.grid_height, workers)


# Copy packed B tile bytes back to an ordinary TP-local tensor without requantization.
def unpack_weight(packed_b, original_shape, dtype):
    if dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        raise ValueError("Prefill weight unpack supports BF16 or BFP8")
    tile_bytes = ttnn.tile_size(dtype)
    shape = tuple(original_shape)
    config = packed_b.config
    if not (2 <= len(shape) <= 4 and all(size == 1 for size in shape[:-2])
            and shape[-2:] == (config.matrix_k * 32, config.matrix_n * 32)):
        raise ValueError("Original weight shape must match packed B's local K/N and singleton leading axes")
    raw = packed_b.tensor
    mesh = raw.device()
    workers = tuple((core.x, core.y) for core in config.worker_cores)
    schedules = packed_b_schedules(mesh, config)
    geometry = next(iter(schedules.values()))
    grid_x = config.grid_width
    if tuple(raw.shape) != (geometry["dram_bank_count"], raw.shape[-1]):
        raise ValueError("Packed B bank geometry differs from the registered schedule")
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    cores = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in workers])
    column_blocks = (config.matrix_n + config.block_n - 1) // config.block_n
    base, extra = divmod(column_blocks, grid_x)
    runtime_args = ttnn.RuntimeArgs()
    for index, (worker_x, worker_y) in enumerate(workers):
        y, x = divmod(index, grid_x)
        runtime_args[worker_x][worker_y] = [raw.buffer_address(), output.buffer_address(),
                                           x * base + min(x, extra), base + (x < extra), x, y]
    compile_args = [config.matrix_k, config.matrix_n, config.block_k, config.block_n,
                    config.column_slots, raw.shape[-1], tile_bytes,
                    *ttnn.TensorAccessorArgs(output).get_compile_time_args()]
    program = ttnn.MeshProgramDescriptor()
    for coord in ttnn.MeshCoordinateRange(mesh.shape):
        device_id = mesh.get_device_id(coord)
        header = schedule_header(schedules[device_id])
        defines = [("OPTIMIZED_GEMM_SCHEDULE_HEADER", f'"{header}"')]
        kernels = [ttnn.KernelDescriptor(
            kernel_source=str(Path(__file__).resolve().parent / "kernel/device/unpack_b.cpp"),
            core_ranges=cores, compile_time_args=compile_args, runtime_args=runtime_args,
            defines=defines,
            config=ttnn.DataMovementConfigDescriptor(
                processor=processor, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC),
        ) for processor, noc in (
            (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        )]
        cbs = [ttnn.CBDescriptor(
            total_size=tile_bytes, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(index, dtype, tile_bytes)],
        ) for index in (0, 1)]
        program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs)
    ttnn.generic_op([raw, output], program)
    return output


# Pack activation A into the layout required by packed B.
def pack_a(x, packed_b):
    flat_shape = (1, 1, prod(tuple(x.shape)[:-1]), x.shape[-1])
    a = ttnn.reshape(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG), flat_shape)
    return ttnn.experimental.optimized_gemm_pack_a(a, packed_b)


# Size the NoSched buffers used by both L1 admission and descriptor construction.
def _nosched_buffers(a_dtype, b_dtype, c_dtype, program, depth):
    bm, bn, bk = (program[key] for key in ("out_block_h", "out_block_w", "in0_block_w"))
    return (
        (0, a_dtype, ttnn.tile_size(a_dtype), depth * bm * bk),
        (1, b_dtype, ttnn.tile_size(b_dtype), depth * bk * bn),
        (16, c_dtype, ttnn.tile_size(c_dtype), bm * bn),
        (24, ttnn.bfloat16, ttnn.tile_size(ttnn.bfloat16), bm * bn),
        (25, ttnn.uint32, 4, 1), (26, ttnn.uint32, 4, 1),
    )


# Mirror the native descriptor while selecting edge roots and tile-interleaved I/O.
def _nosched_program(program, execution, inputs, output, math_fidelity):
    gx, gy = program["compute_with_storage_grid_size"]
    bm, bn, bk, sm, sn = (program[key] for key in (
        "out_block_h", "out_block_w", "in0_block_w", "out_subblock_h", "out_subblock_w"))
    mt, nt, kt = prod(tuple(inputs[0].shape)[:-1]) // 32, inputs[1].shape[-1] // 32, inputs[0].shape[-1] // 32
    directory = Path(__file__).resolve().parent / "kernel/device"
    row_slots, column_slots = program["per_core_M"] // bm, program["per_core_N"] // bn
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dataflow_args = [bm, bn, bk, sm, sn, kt // bk, mt, nt,
                     int(execution["enable_input_read_lookahead"]), execution["input_cb_blocks"], gx, gy]
    for tensor in (*inputs, output):
        dataflow_args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    dataflow_runtime, compute_runtime = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    row_base, row_extra = divmod((mt + bm - 1) // bm, gy)
    column_base, column_extra = divmod((nt + bn - 1) // bn, gx)
    addresses = [tensor.buffer_address() for tensor in (*inputs, output)]
    for y in range(gy):
        row_start, row_count = y * row_base + min(y, row_extra), row_base + (y < row_extra)
        for x in range(gx):
            column_start = x * column_base + min(x, column_extra)
            column_count = column_base + (x < column_extra)
            dataflow_runtime[x][y] = addresses + [row_start, row_count, row_slots,
                                                 column_start, column_count, column_slots, x, y]
            compute_runtime[x][y] = [row_count, column_count, row_slots, column_slots]
    defines = [("OPTIMIZED_GEMM_NOSCHED", "1")]
    kernels = [ttnn.KernelDescriptor(
        kernel_source=str(directory / "dmvk.cpp"),
        core_ranges=cores, compile_time_args=dataflow_args, runtime_args=dataflow_runtime, defines=defines,
        config=ttnn.DataMovementConfigDescriptor(
            processor=processor, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC),
    ) for processor, noc in (
        (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
        (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
    )]
    kernels.append(ttnn.KernelDescriptor(
        kernel_source=str(directory / "compute.cpp"), core_ranges=cores,
        compile_time_args=[bm, bn, bk, sm, sn, kt // bk],
        runtime_args=compute_runtime, config=ttnn.ComputeConfigDescriptor(
            math_fidelity=math_fidelity, math_approx_mode=True,
            fp32_dest_acc_en=False, dst_full_sync_en=False, bfp8_pack_precise=False),
    ))
    buffers = _nosched_buffers(inputs[0].dtype, inputs[1].dtype, output.dtype, program, execution["input_cb_blocks"])
    cbs = [ttnn.CBDescriptor(
        total_size=pages * page_bytes, core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(index, dtype, page_bytes)],
    ) for index, dtype, page_bytes, pages in buffers]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[
        ttnn.SemaphoreDescriptor(id=index, core_ranges=cores, initial_value=0) for index in range(4)])


class PrefillGemm:
    # Retain one prepared weight and select scheduled or ordinary interleaved DRAM I/O.
    def __init__(self, weight, *, fp32_dest_acc_en=False, nosched=False,
                 math_fidelity=ttnn.MathFidelity.HiFi2,
                 store_on_host=False, cache_file_name=None, mesh_device=None):
        if weight.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            raise ValueError("PrefillGemm weights must be BF16 or BFP8")
        zero_weight = isinstance(weight, ZeroWeight)
        self.mesh_device = mesh_device
        if self.mesh_device is None and not zero_weight and weight.storage_type() != ttnn.StorageType.HOST:
            self.mesh_device = weight.device()
        self.weight_shape = tuple(weight.shape)
        self.weight_dtype = weight.dtype
        self.original_topology = weight.topology if zero_weight else weight.tensor_topology()
        self.weight_cache_file = None
        self.weight = weight
        if store_on_host and not zero_weight:
            if cache_file_name is not None:
                self.weight_cache_file = Path(
                    f"{cache_file_name}_dtype_{weight.dtype.name}_layout_{weight.layout.name}.tensorbin"
                )
                self.weight = None
            elif weight.storage_type() != ttnn.StorageType.HOST:
                self.weight = ttnn.from_device(weight)
        self.fp32_dest_acc_en = fp32_dest_acc_en
        self.nosched = nosched
        self.math_fidelity = math_fidelity
        self.packed_b = None
        self.interleaved_b = None
        self.input_shape = None
        self.input_dtype = None
        self.program_config = None
        self.execution_config = None
        self.tuning_db_source = None
        self._packing_key = None

    # Release prepared state without forcibly deallocating borrowed ordinary weights.
    def release_packed(self):
        ttnn.synchronize_device(self.mesh_device)
        if self.packed_b is not None:
            ttnn.deallocate(self.packed_b.tensor)
        self.packed_b = None
        self.interleaved_b = None
        self.input_shape = self.input_dtype = self.program_config = self.tuning_db_source = None
        self.execution_config = None
        self._packing_key = None

    # Restore ordinary tile bytes and clear the active prefill preparation.
    def take_device_weight(self):
        if self.interleaved_b is not None:
            source = self.interleaved_b
        elif self.packed_b is not None:
            source = unpack_weight(self.packed_b, self.weight_shape, self.weight_dtype)
        else:
            return None
        source.update_tensor_topology(self.original_topology)
        self.release_packed()
        return source

    # Select the layout before packing and reuse B when only execution settings change.
    def prepare(self, input_shape, input_dtype, source=None, *, decode_weight=None, program_config=None,
                execution_config=None, require_full_grid=False, ac_memory="packed_dram"):
        if input_dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            raise ValueError("PrefillGemm activations must be BF16 or BFP8")
        input_shape = tuple(input_shape)
        flat_shape = (1, 1, prod(input_shape[:-1]), input_shape[-1])
        if self.mesh_device is None:
            raise ValueError("PrefillGemm preparation requires the target mesh_device")
        if decode_weight is not None:
            if source is not None:
                raise ValueError("Provide either an ordinary or a decode weight")
            if self.nosched or isinstance(decode_weight, PrefillGemmL1):
                source = decode_weight.take_device_weight()
                decode_weight = None
            elif decode_weight.weight is None:
                decode_weight = None
            elif (decode_weight.mesh_device != self.mesh_device or decode_weight.original_shape != self.weight_shape
                  or decode_weight.dtype != self.weight_dtype):
                raise ValueError("Prefill and decode weights must share a mesh, local shape and dtype")
        require_full_grid = require_full_grid or self.nosched
        arch = self.mesh_device.arch()
        available_grid = self.mesh_device.compute_with_storage_grid_size()
        harvest_masks = (
            device_harvest_masks(tuple(self.mesh_device.get_device_ids()))
            if flat_shape[-2] == 32
            and (program_config is None or arch == ttnn.device.Arch.WORMHOLE_B0) else ()
        )
        program_config, execution_config, tuning_db_source = select_program_config(
            arch=arch.name.lower(), harvest_masks=harvest_masks,
            available_grid=(available_grid.x, available_grid.y), require_full_grid=require_full_grid,
            program_config=program_config, execution_config=execution_config, ac_memory=ac_memory,
            m=flat_shape[-2], k=flat_shape[-1], n=self.weight_shape[-1],
            dtype_a=input_dtype.name.lower(), dtype_b=self.weight_dtype.name.lower(),
            dtype_c=self.weight_dtype.name.lower(), fp32_dest_acc_en=self.fp32_dest_acc_en,
            math_fidelity=self.math_fidelity.name,
        )
        if self.nosched:
            self._validate_nosched(flat_shape, input_dtype, program_config, execution_config)
        packing_key = (flat_shape, input_dtype, self.fp32_dest_acc_en, program_config)
        prepared_b = self.interleaved_b if self.nosched else self.packed_b
        if source is None and decode_weight is None and prepared_b is not None and packing_key == self._packing_key:
            self.program_config = program_config
            self.execution_config = execution_config
            self.tuning_db_source = tuning_db_source
            return prepared_b
        if prepared_b is not None:
            if source is None and decode_weight is None:
                source = self.take_device_weight()
            else:
                self.release_packed()
        if decode_weight is not None:
            packed_b = ttnn.experimental.optimized_gemm_allocate_b(
                flat_shape, input_dtype, self.weight_shape, decode_weight.weight, output_dtype=self.weight_dtype,
                program_config=program_config_from_settings(program_config), fp32_dest_acc_en=self.fp32_dest_acc_en,
            )
            decode_weight.write_prefill_weight(packed_b)
            self.packed_b = packed_b
        else:
            self._prepare_ordinary_weight(flat_shape, input_dtype, source, program_config)
        self.input_shape = flat_shape
        self.input_dtype = input_dtype
        self.program_config = program_config
        self.execution_config = execution_config
        self.tuning_db_source = tuning_db_source
        self._packing_key = (flat_shape, input_dtype, self.fp32_dest_acc_en, deepcopy(program_config))
        return self.interleaved_b if self.nosched else self.packed_b

    def _prepare_ordinary_weight(self, flat_shape, input_dtype, source, program_config):
        release_source = source is not None
        if source is None:
            source = ttnn.load_tensor(self.weight_cache_file) if self.weight_cache_file is not None else self.weight
        if tuple(source.shape) != self.weight_shape or source.dtype != self.weight_dtype:
            raise ValueError("Reloaded PrefillGemm weight must preserve its original shape and dtype")
        if isinstance(source, ZeroWeight):
            if not self.nosched:
                # The packed layout needs only the mesh and dtype to allocate its final zero bytes.
                reference = ttnn.empty((32, 32), device=self.mesh_device, dtype=source.dtype,
                                       layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                packed_b = ttnn.experimental.optimized_gemm_allocate_b(
                    flat_shape, input_dtype, self.weight_shape, reference, output_dtype=self.weight_dtype,
                    program_config=program_config_from_settings(program_config),
                    fp32_dest_acc_en=self.fp32_dest_acc_en,
                )
                storage = packed_b.tensor
                ttnn.full(storage.shape, 0, optional_tensor=storage)
                ttnn.synchronize_device(self.mesh_device)
                self.packed_b = packed_b
                return
            source = source.create_tensor(self.mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            release_source = True
        source_on_host = source.storage_type() == ttnn.StorageType.HOST
        interleaved_weight = (
            source.to(self.mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            if source_on_host
            else ttnn.to_memory_config(source, ttnn.DRAM_MEMORY_CONFIG)
        )
        if self.nosched:
            self._validate_interleaved(interleaved_weight, self.weight_shape, self.weight_dtype)
            self.interleaved_b = interleaved_weight
        else:
            self.packed_b = ttnn.experimental.optimized_gemm_prepare_b(
                flat_shape, input_dtype, interleaved_weight, output_dtype=self.weight_dtype,
                program_config=program_config_from_settings(program_config),
                fp32_dest_acc_en=self.fp32_dest_acc_en,
            )
        ttnn.synchronize_device(self.mesh_device)
        if source_on_host and not self.nosched:
            ttnn.deallocate(interleaved_weight)
        elif release_source and not self.nosched:
            ttnn.deallocate(source)

    # Validate the full-grid ordinary-DRAM geometry before retaining weights or constructing a program.
    def _validate_nosched(self, shape, dtype, program, execution):
        arch = self.mesh_device.arch().name.lower()
        grid = FULL_GRID.get(arch)
        m, k, n = shape[-2], shape[-1], self.weight_shape[-1]
        if (grid is None or len(self.mesh_device.get_device_ids()) != 1 or self.fp32_dest_acc_en
                or tuple(program["compute_with_storage_grid_size"]) != grid
                or program.get("allowed_worker_cores") is not None
                or program.get("transpose_mcast", False) or program.get("fuse_batch", False)
                or program.get("fused_activation") is not None
                or not 2 <= len(self.weight_shape) <= 4 or any(size != 1 for size in self.weight_shape[:-2])
                or self.weight_shape[-2] != k or any(size < 32 or size % 32 for size in (m, k, n))):
            raise ValueError("NoSched requires single-device full-grid tile-aligned GEMM with BF16 accumulation")
        bm, bn, bk, sm, sn = (program[key] for key in (
            "out_block_h", "out_block_w", "in0_block_w", "out_subblock_h", "out_subblock_w"))
        if (any(type(value) is not int or value < 1 for value in (bm, bn, bk, sm, sn))
                or k // 32 % bk or bm % sm or bn % sn or sm * sn > 8):
            raise ValueError("NoSched requires dividing blocks and at most eight Dst tiles per subblock")
        if (execution.keys() != {"input_cb_blocks", "enable_input_read_lookahead"}
                or type(execution["input_cb_blocks"]) is not int or execution["input_cb_blocks"] not in (2, 3, 4)
                or type(execution["enable_input_read_lookahead"]) is not bool
                or execution["enable_input_read_lookahead"] and (dtype != ttnn.bfloat16 or self.weight_dtype != ttnn.bfloat16)):
            raise ValueError("NoSched requires two to four input CB blocks and BF16-only read lookahead")
        buffers = _nosched_buffers(dtype, self.weight_dtype, self.weight_dtype, program, execution["input_cb_blocks"])
        cb_bytes = sum(page_bytes * pages for _, _, page_bytes, pages in buffers)
        if cb_bytes > ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1).total_bytes_per_bank:
            raise ValueError("NoSched circular buffers exceed worker L1 capacity")
        if (program["per_core_M"] != (m // 32 + grid[1] * bm - 1) // (grid[1] * bm) * bm
                or program["per_core_N"] != (n // 32 + grid[0] * bn - 1) // (grid[0] * bn) * bn):
            raise ValueError("NoSched per-core allocation must match optimized GEMM")
        available = self.mesh_device.compute_with_storage_grid_size()
        if available.x < grid[0] or available.y < grid[1]:
            raise ValueError("NoSched full grid exceeds available workers")

    # Require ordinary device TILE storage with exactly the prepared logical and padded shape.
    def _validate_interleaved(self, tensor, shape, dtype):
        if (tensor.storage_type() != ttnn.StorageType.DEVICE or not tensor.is_allocated()
                or tuple(tensor.shape) != tuple(shape)
                or tuple(tensor.padded_shape) != tuple(shape) or tensor.dtype != dtype
                or tensor.layout != ttnn.TILE_LAYOUT or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or tuple(tensor.tile.tile_shape) != (32, 32)
                or tensor.tile.transpose_within_face or tensor.tile.transpose_of_faces
                or tensor.device() != self.mesh_device):
            raise ValueError("NoSched tensors must match the prepared shape and dtype in interleaved DRAM TILE layout")

    # Report the prepared geometry and requested compute settings.
    def metadata(self):
        return dict(
            input_shape=list(self.input_shape), weight_shape=list(self.weight_shape),
            input_dtype=str(self.input_dtype), output_dtype=str(self.weight_dtype),
            fp32_dest_acc_en=self.fp32_dest_acc_en, math_approx_mode=True, bfp8_pack_precise=False,
            nosched=self.nosched, math_fidelity=self.math_fidelity.name,
            program_config=dict(self.program_config), execution_config=dict(self.execution_config),
            packer_l1_acc=self.input_shape[-1] // 32 // self.program_config["in0_block_w"] > 2,
            tuning_db_source=self.tuning_db_source,
        )

    # Return packed C so a neighboring operation can consume its original GEMM layout.
    def compute_packed(self, packed_a, packed_b):
        if self.packed_b is None or packed_b is not self.packed_b:
            raise ValueError("PrefillGemm requires its explicitly prepared packed weight")
        return ttnn.experimental.optimized_gemm(
            packed_a, packed_b, math_fidelity=self.math_fidelity, **self.execution_config)

    # Run the original GEMM and unpack its result into the input's token axes.
    def compute(self, packed_a, packed_b, input_shape):
        packed_c = self.compute_packed(packed_a, packed_b)
        output = ttnn.experimental.optimized_gemm_unpack_output(packed_c)
        return ttnn.reshape(output, (*tuple(input_shape)[:-1], self.weight_shape[-1]))

    # Run ordinary DRAM I/O when requested, otherwise pack and unpack the scheduled GEMM.
    def __call__(self, x, *, output_tensor=None):
        flat_shape = (1, 1, prod(tuple(x.shape)[:-1]), x.shape[-1])
        prepared_b = self.interleaved_b if self.nosched else self.packed_b
        if prepared_b is None or flat_shape != self.input_shape or x.dtype != self.input_dtype:
            raise ValueError("PrefillGemm requires prepare() for the current input shape and dtype")
        if self.nosched:
            self._validate_interleaved(x, x.shape, self.input_dtype)
            shape = (*tuple(x.shape)[:-1], self.weight_shape[-1])
            if output_tensor is None:
                output_tensor = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(shape), self.weight_dtype, ttnn.TILE_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            self._validate_interleaved(output_tensor, shape, self.weight_dtype)
            if output_tensor.buffer_address() in (x.buffer_address(), prepared_b.buffer_address()):
                raise ValueError("NoSched output must not alias either input")
            descriptor = _nosched_program(self.program_config, self.execution_config, [x, prepared_b],
                                          output_tensor, self.math_fidelity)
            ttnn.generic_op([x, prepared_b, output_tensor], descriptor)
            return output_tensor
        if output_tensor is not None:
            raise ValueError("Preallocated ordinary output is supported only with nosched=True")
        packed_a = pack_a(x, self.packed_b)
        return self.compute(packed_a, self.packed_b, x.shape)


class PrefillGemmL1:
    # Select the resident M32 configuration and retain the ordinary source until first use.
    def __init__(self, weight, *, mesh_device, topologies=None, cache_file_name=None,
                 math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False,
                 math_approx_mode=True):
        devices = mesh_device.get_num_devices()
        arch = mesh_device.arch().name.lower()
        if (arch not in ("blackhole", "wormhole_b0")
                or tuple(mesh_device.shape) != (1, devices)):
            raise ValueError("PrefillGemmL1 requires Blackhole or Wormhole B0 on a [1, TP] mesh")
        if not math_approx_mode:
            raise ValueError("PrefillGemmL1 requires math_approx_mode=True")
        self.dtype = weight.dtype
        self.k, self.n = tuple(weight.shape)[-2:]
        if min(self.k, self.n) <= 0 or self.k % 32 or self.n % 32:
            raise ValueError("PrefillGemmL1 requires positive tile-aligned K and N")
        grid = mesh_device.compute_with_storage_grid_size()
        self.bank_count = mesh_device.dram_grid_size().x
        self.a_memory, self.c_memory = activation_output_memory_configs(self.k, self.n, grid)
        self.program_config, self.execution_config, self.tuning_db_source = select_program_config(
            arch=arch, harvest_masks=device_harvest_masks(tuple(mesh_device.get_device_ids())),
            available_grid=(grid.x, grid.y), ac_memory="l1_width_sharded",
            m=32, k=self.k, n=self.n, math_fidelity=math_fidelity.name,
            dtype_a=self.dtype.name.lower(), dtype_b=self.dtype.name.lower(), dtype_c=self.dtype.name.lower(),
            fp32_dest_acc_en=fp32_dest_acc_en,
        )
        self.packed_gemm = PrefillGemm(
            weight, fp32_dest_acc_en=fp32_dest_acc_en,
            math_fidelity=math_fidelity, cache_file_name=cache_file_name, mesh_device=mesh_device,
            store_on_host=not isinstance(weight, ZeroWeight) and weight.storage_type() == ttnn.StorageType.HOST,
        )

    # Prepare B from retained or transferred ordinary weights before warmup and capture.
    def load_device_weights(self, source=None):
        self.packed_gemm.prepare(
            (1, 1, 32, self.k), self.dtype, source,
            program_config=self.program_config, execution_config=self.execution_config,
            ac_memory="l1_width_sharded",
        )
        self.packed_gemm.tuning_db_source = self.tuning_db_source
        if source is not None and source is self.packed_gemm.weight:
            self.packed_gemm.weight = None

    # Restore ordinary tile weights when the model transfers ownership to another phase.
    def take_device_weight(self):
        return self.packed_gemm.take_device_weight()

    # Report resident geometry, numerical mode, and the selected DB or fallback source.
    def metadata(self):
        return dict(
            **self.packed_gemm.metadata(), backend="l1-sharded", ac_memory="l1_width_sharded",
            m=32, k=self.k, n=self.n, dtype=str(self.dtype), bank_count=self.bank_count,
            schedule=self.tuning_db_source["schedule"], manifest=self.tuning_db_source["manifest"],
            configuration_policy=self.tuning_db_source["selection"],
        )

    # Preserve compatible producer shards or reshard in L1 before the native resident GEMM.
    def compute(self, x):
        if self.packed_gemm.packed_b is None:
            raise ValueError("PrefillGemmL1 requires load_device_weights() before execution")
        memory = x.memory_config()
        if x.storage_type() != ttnn.StorageType.DEVICE or memory.buffer_type != ttnn.BufferType.L1:
            raise ValueError("PrefillGemmL1 requires a device activation already resident in L1")
        shard = memory.shard_spec
        compatible = (
            memory.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and shard is not None
            and shard.orientation == ttnn.ShardOrientation.ROW_MAJOR
            and shard.shape[0] == 32 and shard.shape[1] > 0 and shard.shape[1] % 32 == 0
            and shard.grid.num_cores() * shard.shape[1] == self.k
        )
        if not compatible:
            x = ttnn.to_memory_config(x, self.a_memory)
        return ttnn.experimental.optimized_gemm(
            x, self.packed_gemm.packed_b, output_memory_config=self.c_memory,
            math_fidelity=self.packed_gemm.math_fidelity, **self.execution_config,
        )
