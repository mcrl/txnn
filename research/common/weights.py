"""Convert mesh-local weights and defer device-zero initialization for benchmarks."""

import torch
import ttnn


class ZeroWeight:
    # Retain local tensor metadata without allocating a weight payload.
    def __init__(self, shape, dtype, layout, topology):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self.topology = topology

    # Allocate and initialize device storage without uploading host tensor data.
    def create_tensor(self, mesh, memory_config):
        output = ttnn.empty(
            self.shape, device=mesh, dtype=self.dtype, layout=self.layout,
            memory_config=memory_config,
        )
        ttnn.fill(output, 0, output_tensor=output)
        output.update_tensor_topology(self.topology)
        return output


# Use the existing mapper on a small probe to resolve uniform local shapes and topology.
def local_weight_metadata(shape, mesh, mapper):
    raw_mapper = mapper.unwrap() if isinstance(mapper, ttnn.ReplicateTensorToMeshWrapper) else mapper
    probe_shape = [1] * len(shape)
    for placement in raw_mapper.config().placements:
        if isinstance(placement, ttnn.PlacementShard):
            probe_shape[placement.dim] = mesh.get_num_devices()
    probe = ttnn.from_torch(torch.zeros(probe_shape, dtype=torch.bfloat16), mesh_mapper=mapper)
    topology = probe.tensor_topology()
    topology = ttnn.TensorTopology(topology.distribution_shape(), topology.placements(), topology.mesh_coords())
    shard_factors = [global_dim // local_dim for global_dim, local_dim in zip(probe_shape, probe.shape)]
    if len(topology.mesh_coords()) != mesh.get_num_devices() or any(dim % factor for dim, factor in zip(shape, shard_factors)):
        raise ValueError("Dummy weights require uniform tensor shards covering the full mesh")
    return [dim // factor for dim, factor in zip(shape, shard_factors)], topology


# Create device-local zeros, or defer their allocation until optimized GEMM preparation.
def as_weight_tensor(tensor, *, mesh_device=None, **kwargs):
    if not tensor.is_meta:
        return ttnn.as_tensor(tensor, **kwargs)
    device = kwargs.get("device")
    mesh = mesh_device if mesh_device is not None else device
    shape, topology = local_weight_metadata(tensor.shape, mesh, kwargs["mesh_mapper"])
    weight = ZeroWeight(shape, kwargs["dtype"], kwargs["layout"], topology)
    return weight.create_tensor(device, kwargs["memory_config"]) if device is not None else weight
