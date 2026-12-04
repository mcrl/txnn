# TXNN

Thunder Research Group's Neural Network Library for xPU

TXNN provides four optimized TTNN operators for Wormhole B0 and Blackhole.

| Operator | Python entry point | Purpose |
| --- | --- | --- |
| Prefill GEMM | `txnn.PrefillGemm` | Pack weights and execute tiled matrix multiplication |
| Decode GEMM | `txnn.DecodeGemm` | Execute small-M matrix multiplication with bank-local weights |
| Prefill Attention | `txnn.PrefillOptimizedAttention` | Run causal grouped-query attention with topology-specific K/V placement |
| Decode Attention | `txnn.DecodeOptimizedAttention` | Allocate, update and attend over a packed KV cache |

## TT-Metal requirement

The four operators require the [mcrl/tt-metal build based on TT-Metal v0.76.0](https://github.com/mcrl/tt-metal/commit/843127cb45b5a96a30e83bd7395b3c3642a0ded7)
(build version `0.76.0+180.843127cb45`). The setup script checks out this build
for the native runtime and TTNN bindings.

## Build

Set up the TT-Metal toolchain and Python environment described in the fork's
`INSTALLING.md`. From this repository, create a separate build checkout.
The setup script accepts a local TT-Metal clone or a Git URL.

```bash
TXNN_ROOT="$PWD"
./scripts/prepare-metal.sh ../tt-metal ../txnn-metal-build
cd ../txnn-metal-build
git submodule update --init --recursive
./build_metal.sh
python -m pip install -r "$TXNN_ROOT/requirements.txt"

export TT_METAL_RUNTIME_ROOT="$PWD"
export TT_METAL_HOME="$PWD"
export PYTHONPATH="$TXNN_ROOT:$PWD/ttnn${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import txnn; print(txnn.__all__)'
```

Keep the TXNN checkout at its original path while using this build. TT-Metal
loads the C++ sources and JIT kernels through the build checkout's `research`
symlink.

## Device topology

Export the participating physical device IDs when using topology-aware
operators. The example exports chip 0 to a directory outside the source tree.

```bash
mkdir -p /tmp/txnn-topologies
build_Release/research/common/research_topology_export 0 /tmp/txnn-topologies
export TT_RESEARCH_TOPOLOGY=/tmp/txnn-topologies
```

Use `research.common.topology.load_mesh_topologies(mesh_device)` to load and
validate per-chip exports for a decode GEMM or decode Attention plan. Prefill
Attention uses `TT_RESEARCH_TOPOLOGY` when no topology is supplied. It
requires a measured placement for the exact topology, tensor shape and
numerical settings.

The repository includes the [TXNN license](LICENSE) and
[TT-Metal licensing files](LICENSES/).
