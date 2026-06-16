# Topologies

## Export topologies

Export the physical chip used by the benchmark after the [checkout build](../../README.md#environment).

```bash
source research/env.sh
with_npu_lock research/run_npu_job.sh build_Release/research/common/research_topology_export 0
```

- The default destination is `research/common/results/topologies/device-0.json`.
  Pass a JSON file or directory after the device ID to change it.
- For a mesh, export each participating chip and set `TT_RESEARCH_TOPOLOGY` to their directory or a path containing `{device_id}`.
  A single-chip run also accepts one JSON file.
- For a four-chip Vulcanus mesh, export all chips under one lock and reset.
  Use `{0..7}` for a full Nauvis mesh.

```bash
with_npu_lock research/run_npu_job.sh bash -ec '
  for chip in "$@"; do
    build_Release/research/common/research_topology_export "$chip"
  done
' bash {0..3} && export TT_RESEARCH_TOPOLOGY="$PWD/research/common/results/topologies"
```

## Reference fixtures

| Hardware | Fixture and use |
| --- | --- |
| Blackhole 13×10, 8 banks | The [decode reference](blackhole_13x10_topology.json) can be validated against an unharvested chip without a live export. |
| Blackhole GEMM | The [schedule fixture](blackhole_13x10_0x0_topology.json) includes per-NoC ports for routes and canonical bank coordinates for schedule metadata. |
| Wormhole B0, 12 banks | [8×10 reference](wormhole_b0_8x10_topology.json) for offline planning and 8×8 fixtures keyed by Tensix harvest mask. |

Endpoints in `physical_noc0_endpoints` follow NoC order and use physical NoC0 coordinates.
Blackhole uses distinct ports per NoC.
Wormhole's ports coincide, so its fixtures can use `dram_bank_coords`.
Live Wormhole and harvested Blackhole meshes require per-chip exports.
