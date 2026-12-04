"""Shared NPU topology, routes, and validation against an opened device."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import lru_cache
from pathlib import Path
from typing import Mapping

Coord = tuple[int, int]
Edge = tuple[int, int, int, int, int]
TOPOLOGY_SCHEMA_VERSION = 1


class Noc(IntEnum):
    NOC_0 = 0
    NOC_1 = 1


class RoutingProfile(str, Enum):
    WORMHOLE_TORUS_V1 = "wormhole_torus_v1"
    BLACKHOLE_TORUS_V1 = "blackhole_torus_v1"
    MESH_X_FIRST_V1 = "mesh_x_first_v1"


@dataclass(frozen=True)
class WorkerCoreTopology:
    logical_core: Coord
    physical_noc0_core: Coord

    # Serializes one worker mapping to a JSON-compatible object.
    def to_dict(self) -> dict[str, object]:
        return {
            "logical_core": list(self.logical_core),
            "physical_noc0_core": list(self.physical_noc0_core),
        }

    # Constructs one worker mapping from a JSON-compatible object.
    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "WorkerCoreTopology":
        return cls(tuple(payload["logical_core"]), tuple(payload["physical_noc0_core"]))


@dataclass(frozen=True)
class DramBankTopology:
    physical_noc0_endpoints: tuple[Coord, ...]

    # Serializes one DRAM bank to a JSON-compatible object.
    def to_dict(self) -> dict[str, object]:
        return {"physical_noc0_endpoints": [list(endpoint) for endpoint in self.physical_noc0_endpoints]}

    # Constructs one DRAM bank from a JSON-compatible object.
    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DramBankTopology":
        return cls(tuple(tuple(endpoint) for endpoint in payload["physical_noc0_endpoints"]))


@dataclass(frozen=True)
class NpuTopology:
    name: str
    arch: str
    device_signature: str
    physical_grid_size: Coord
    logical_grid_size: Coord
    routing_profile: RoutingProfile
    nocs: tuple[Noc, ...]
    worker_cores: tuple[WorkerCoreTopology, ...]
    dram_banks: tuple[DramBankTopology, ...]

    # Serializes the topology using a stable JSON-compatible schema.
    def to_dict(self) -> dict[str, object]:
        physical_w, physical_h = self.physical_grid_size
        logical_w, logical_h = self.logical_grid_size
        workers = sorted(self.worker_cores, key=lambda worker: worker.logical_core[::-1])
        return {
            "schema_version": TOPOLOGY_SCHEMA_VERSION,
            "name": self.name,
            "arch": self.arch,
            "device_signature": self.device_signature,
            "physical_h": physical_h,
            "physical_w": physical_w,
            "logical_h": logical_h,
            "logical_w": logical_w,
            "routing_profile": self.routing_profile.value,
            "nocs": [int(noc) for noc in self.nocs],
            "worker_cores": [worker.to_dict() for worker in workers],
            "dram_banks": [bank.to_dict() for bank in self.dram_banks],
        }

    # Constructs a topology from the canonical or GEMM-compatible JSON schema.
    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "NpuTopology":
        profile = RoutingProfile(payload["routing_profile"])
        default_nocs = (Noc.NOC_0,) if profile == RoutingProfile.MESH_X_FIRST_V1 else (Noc.NOC_0, Noc.NOC_1)
        nocs = tuple(Noc(noc) for noc in payload.get("nocs", default_nocs))
        workers_payload = payload.get("worker_cores")
        if workers_payload is None:
            workers = tuple(
                WorkerCoreTopology((x, y), tuple(map(int, physical)))
                for y, row in enumerate(payload["logical_to_physical_map"])
                for x, physical in enumerate(row)
            )
        else:
            workers = tuple(WorkerCoreTopology.from_dict(worker) for worker in workers_payload)
        banks_payload = payload.get("dram_banks")
        if banks_payload is None:
            banks = tuple(DramBankTopology((tuple(map(int, coord)),) * len(nocs)) for coord in payload["dram_bank_coords"])
        else:
            banks = tuple(DramBankTopology.from_dict(bank) for bank in banks_payload)
        return cls(
            name=str(payload["name"]),
            arch=str(payload["arch"]),
            device_signature=str(payload["device_signature"]),
            physical_grid_size=(int(payload["physical_w"]), int(payload["physical_h"])),
            logical_grid_size=(int(payload["logical_w"]), int(payload["logical_h"])),
            routing_profile=profile,
            nocs=nocs,
            worker_cores=workers,
            dram_banks=banks,
        )

    # Returns a stable digest of the canonical topology representation.
    @lru_cache(maxsize=4)
    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    # Loads one topology JSON file.
    @classmethod
    def load_json(cls, path: str | Path) -> "NpuTopology":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# Returns every directed edge on one deterministic physical NoC route.
def route_edges(topology: NpuTopology, source: Coord, destination: Coord, noc: Noc) -> tuple[Edge, ...]:
    return route_edges_for_grid(topology.physical_grid_size, topology.routing_profile, source, destination, noc)


# Routes torus hardware and synthetic mesh coordinates without constructing a topology.
@lru_cache(maxsize=4096)
def route_edges_for_grid(
    physical_grid_size: Coord, routing_profile: RoutingProfile | str,
    source: Coord, destination: Coord, noc: Noc | int,
) -> tuple[Edge, ...]:
    mesh = routing_profile == RoutingProfile.MESH_X_FIRST_V1
    if mesh:
        if noc != 0:
            raise ValueError(f"mesh_x_first_v1 has only NoC 0, got noc={noc}")
        width, height = physical_grid_size
        for coord_name, (x, y) in (("src", source), ("dst", destination)):
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"{coord_name} coordinate {(x, y)} out of bounds for PW={width}, PH={height}")
    elif routing_profile not in (RoutingProfile.WORMHOLE_TORUS_V1, RoutingProfile.BLACKHOLE_TORUS_V1):
        raise ValueError(f"unsupported routing profile: {routing_profile}")
    elif noc not in (0, 1):
        raise ValueError(f"noc must be 0 or 1, got {noc}")
    position = list(source)
    axes, direction = ((0, 1), 1) if noc == Noc.NOC_0 else ((1, 0), -1)
    edges = []
    for axis in axes:
        delta = destination[axis] - position[axis]
        step = -1 if mesh and delta < 0 else direction
        size = physical_grid_size[axis]
        # On the mesh, both endpoints are in bounds and the step points toward the destination.
        distance = (delta * step) % size
        for _ in range(distance):
            previous = tuple(position)
            position[axis] = (position[axis] + step) % size
            edges.append((*previous, *position, int(noc)))
    return tuple(edges)


# Load the immutable unharvested Blackhole reference shared by operators.
@lru_cache(maxsize=1)
def registered_blackhole_topology():
    return NpuTopology.load_json(Path(__file__).with_name("topologies") / "blackhole_13x10_topology.json")


# Require the worker grid and DRAM bank views described by a topology.
def validate_topology_grid(topology, worker_grid, dram_grid):
    if topology.logical_grid_size != (worker_grid.x, worker_grid.y) or (len(topology.dram_banks), 1) != (dram_grid.x, dram_grid.y):
        raise ValueError("Worker grid or DRAM bank count differs from topology")


# Validate the unharvested registered Blackhole routes against the pinned descriptor and every chip.
def validate_registered_blackhole_topology(device, topology):
    import ttnn
    import yaml

    if device.arch() != ttnn.device.Arch.BLACKHOLE or topology.arch != "blackhole":
        raise ValueError("Registered Blackhole topology requires Blackhole devices")
    _validate_hardware_routing(topology)
    descriptor = yaml.safe_load(Path(ttnn.cluster.serialize_cluster_descriptor()).read_text())
    for device_id in device.get_device_ids():
        masks = descriptor["harvesting"][device_id]
        if masks["harvest_mask"] or masks["dram_harvesting_mask"]:
            raise ValueError(f"Blackhole device {device_id} is harvested; use a fresh per-device topology export")
    grid = device.compute_with_storage_grid_size()
    dram_grid = device.dram_grid_size()
    validate_topology_grid(topology, grid, dram_grid)
    runtime_root = os.environ.get("TT_METAL_RUNTIME_ROOT")
    if not runtime_root:
        raise RuntimeError("Set TT_METAL_RUNTIME_ROOT to the pinned TT-Metal checkout")
    descriptor_path = Path(runtime_root) / "tt_metal/soc_descriptors/blackhole_140_arch.yaml"
    soc = yaml.safe_load(descriptor_path.read_text())
    physical = [tuple(map(int, coord.split("-"))) for coord in soc["functional_workers"]]
    columns = sorted({x for x, _ in physical})
    rows = sorted({y for _, y in physical})
    expected_workers = {(x, y): (columns[x], rows[y]) for y in range(grid.y) for x in range(grid.x)}
    expected_banks = [tuple(tuple(map(int, soc["dram"][view["channel"]][port].split("-")))
                            for port in view["worker_endpoint"]) for view in soc["dram_views"]]
    if (topology.physical_grid_size != (soc["grid"]["x_size"], soc["grid"]["y_size"])
            or len(topology.worker_cores) != len(expected_workers)
            or {worker.logical_core: worker.physical_noc0_core for worker in topology.worker_cores} != expected_workers
            or [bank.physical_noc0_endpoints for bank in topology.dram_banks] != expected_banks):
        raise ValueError("Registered Blackhole physical routes differ from the pinned SoC descriptor")
    for worker in topology.worker_cores:
        actual = device.worker_core_from_logical_core(ttnn.CoreCoord(*worker.logical_core))
        if (actual.x, actual.y) != worker.physical_noc0_core:
            raise ValueError("Registered Blackhole virtual worker mapping differs; use a fresh topology export")


# Match export identity and physical-route harvesting to the live chip descriptor.
def validate_export_harvesting(payload, live_masks, device_id, arch):
    required = ("physical_device_id", "tensix_harvest_mask", "logical_to_virtual_noc0_map")
    if arch == "blackhole":
        required += ("dram_harvest_mask", "dram_banks")
    if any(key not in payload for key in required):
        raise ValueError(f"Device {device_id} requires a fresh topology export with harvest and virtual mapping")
    if payload["physical_device_id"] != device_id:
        raise ValueError(f"Export topology from physical device {device_id}")
    if payload["tensix_harvest_mask"] != live_masks["harvest_mask"]:
        raise ValueError(f"Re-export topology for device {device_id}: Tensix harvest mask differs")
    if arch == "blackhole":
        if payload["dram_harvest_mask"] != live_masks["dram_harvesting_mask"]:
            raise ValueError(f"Re-export topology for device {device_id}: DRAM harvest mask differs")
        if any(len(bank["physical_noc0_endpoints"]) != 2 for bank in payload["dram_banks"]):
            raise ValueError("Blackhole topology exports must include both physical per-NoC DRAM endpoints")


# Keep synthetic routing and reduced NoC sets out of live hardware plans.
def _validate_hardware_routing(topology):
    profile = RoutingProfile.BLACKHOLE_TORUS_V1 if topology.arch == "blackhole" else RoutingProfile.WORMHOLE_TORUS_V1
    if topology.routing_profile != profile or topology.nocs != (Noc.NOC_0, Noc.NOC_1):
        raise ValueError("Hardware topology requires its architecture's torus routing and both NoCs")


# Reject stale device exports before their physical routes are used to build a plan.
def validate_topology(device, topology, payload, device_id=None):
    device_ids = device.get_device_ids()
    if len(device_ids) != 1 or (device_id is not None and device_id != device_ids[0]):
        raise ValueError("Topology validation requires the selected single physical device")
    _validate_topologies(device, [(device_ids[0], topology, payload)])


# Load one topology export and validate it against the selected physical device.
def load_validated_topology(device, path, device_id=None):
    payload = json.loads(Path(path).read_text())
    topology = NpuTopology.from_dict(payload)
    validate_topology(device, topology, payload, device_id)
    return topology


# Return each physical chip's validated topology in mesh device order.
def load_mesh_topologies(device, path=None):
    if path is None:
        path = os.getenv("TT_RESEARCH_TOPOLOGY")
    if not path:
        import ttnn

        if device.arch() == ttnn.device.Arch.WORMHOLE_B0:
            raise ValueError("Set TT_RESEARCH_TOPOLOGY to fresh per-device topology exports for Wormhole")
        topology = registered_blackhole_topology()
        validate_registered_blackhole_topology(device, topology)
        return {device_id: topology for device_id in device.get_device_ids()}
    device_ids = device.get_device_ids()
    path = str(path)
    if "{device_id}" not in path:
        if Path(path).is_dir():
            path = str(Path(path) / "device-{device_id}.json")
        elif len(device_ids) != 1:
            raise ValueError("Mesh topology requires a directory of device-<id>.json files or a {device_id} path template")
    exports = []
    for device_id in device_ids:
        payload = json.loads(Path(path.replace("{device_id}", str(device_id))).read_text())
        exports.append((device_id, NpuTopology.from_dict(payload), payload))
    return _validate_topologies(device, exports)


# Validate topology records against one live snapshot and return them in mesh order.
def _validate_topologies(device, exports):
    import ttnn
    import yaml

    device_id, reference, payload = exports[0]
    if len(exports) == 1 and reference.arch == "blackhole" and "physical_device_id" not in payload:
        validate_registered_blackhole_topology(device, reference)
        return {device_id: reference}
    arch = device.arch().name.lower()
    if arch not in ("wormhole_b0", "blackhole"):
        raise ValueError("Exported mesh topology validation supports Wormhole B0 and Blackhole")
    grid = device.compute_with_storage_grid_size()
    dram_grid = device.dram_grid_size()
    descriptor = yaml.safe_load(Path(ttnn.cluster.serialize_cluster_descriptor()).read_text())
    logical_workers = {(x, y) for y in range(grid.y) for x in range(grid.x)}
    # MeshDevice validates that each logical worker has the same virtual mapping on all chips.
    virtual_map = []
    for y in range(grid.y):
        row = []
        for x in range(grid.x):
            actual = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            row.append([actual.x, actual.y])
        virtual_map.append(row)
    topologies = {}
    for device_id, topology, payload in exports:
        validate_export_harvesting(payload, descriptor["harvesting"][device_id], device_id, arch)
        if topology.arch != arch:
            raise ValueError(f"Re-export topology for device {device_id}: architecture mismatch")
        validate_topology_grid(topology, grid, dram_grid)
        _validate_hardware_routing(topology)
        if len(topology.worker_cores) != len(logical_workers) or {
            worker.logical_core for worker in topology.worker_cores
        } != logical_workers:
            raise ValueError(f"Device {device_id} topology must cover every active logical worker exactly once")
        if payload["logical_to_virtual_noc0_map"] != virtual_map:
            raise ValueError(f"Re-export topology for device {device_id}: virtual worker mapping mismatch")
        if topology.physical_grid_size != reference.physical_grid_size:
            raise ValueError("Mesh topology exports must share physical grid geometry")
        topologies[device_id] = topology
    return topologies
