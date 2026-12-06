# NeutronSparseLite Interface Guide

See the [README](../README.MD) for the build and quick start. Run the examples from the project root.

## Hardware

| Setting | Default or example | When to change it |
| --- | --- | --- |
| CANN installation | Paths below | Use your local environment script and matching toolkit directory. |
| NPU device | `--device-id 0` | Set the logical ID visible to your process. Use one device per process. |
| Build target | `--soc ascend910B3` | Set the model when building for another compatible 910B device and validate the result. |

The operator queries the available core counts automatically. The build and operator registration target the 910B family. Other families require reviewing `ASCEND_COMPUTE_UNIT` in `ascendc/build.py` and `AddConfig` in `ascendc/host/neu_row_spmm.cpp`, then rebuilding and testing.

Keep the default build directory, `build-ascend/`. The direct backend loads its shared library from there. Source the CANN environment and then `build-ascend/env.sh` in each shell that uses Ascend C.

## Preparing the graph

Use a square sparse matrix in Matrix Market coordinate format. Only the adjacency structure is used. See the [preprocessing guide](../prepare/README.MD) for node reordering. Previously generated reorder files take priority. Use a fresh dataset name to return to the original order.

## Command Line Interface

Set `GRAPH` to your prepared dataset name in each new shell, including when you skip preprocessing. With no arguments, the runner uses Reddit, 256 features and the original MindSpore backend.

```bash
GRAPH=${GRAPH:-reddit}  # set GRAPH to your dataset name if different
python3 NeutronSparseLiteRun.py --dataset "$GRAPH"
```

For Ascend C, load the operator after CANN in each shell. Run the optimized backend or compare it against MindSpore on the same input.

```bash
source build-ascend/env.sh
python3 NeutronSparseLiteRun.py --dataset "$GRAPH" --backend direct
python3 NeutronSparseLiteRun.py --dataset "$GRAPH" --backend compare-direct
```

For example, to run a prepared graph on logical device 1 with 128 features per node, use

```bash
python3 NeutronSparseLiteRun.py --backend direct --dataset cora --data-root /data/cora \
    --device-id 1 --feature-dim 128 --warmup 10 --repeat 50
```

| CLI option | Python keyword | Default | Usage |
| --- | --- | --- | --- |
| `--dataset` | `dataset` | `reddit` | Graph name used to locate prepared files. |
| `--data-root` | `data_root` | `data_save/<dataset>/` | Override the graph directory containing `A11/`, `A12/` and `A2/`. MindSpore also reads `origin/`. |
| `--device-id` | `device_id` | `0` | Select the logical NPU before creating tensors. |
| `--feature-dim` | `feature_dim` | `256` | Number of columns in the feature matrix. The direct backend specializes at 256. |
| `--block-height`, `--block-width` | `block_height`, `block_width` | `2048`, `32` | Match the preprocessing settings for the baseline. |
| `--backend` | `backend` | `mindspore` | Choose `mindspore`, `ascendc` (MindSpore wrapper) or `direct` (optimized Ascend C). |
| `--warmup`, `--repeat` | CLI only | `5`, `15` | Untimed and timed forward calls. |
| `--rtol`, `--atol` | CLI only | `0.02`, `0.02` | Relative and absolute tolerances for output comparison. |

The CLI generates FP16 features and reports mean and median forward latency in milliseconds, excluding setup. Two additional CLI modes check the full output before timing and report the ratio of median latencies. A ratio above one means the selected Ascend C path was faster.

- `compare-direct` compares MindSpore with `direct`.
- `compare` retains the original comparison with `ascendc`.

## Python Interface

Use `create_spmm()` to load a prepared graph once. It accepts the Python keywords above and returns an engine. Only `dataset` can be positional. With no arguments it uses the same defaults as the CLI.

```python
import numpy as np
import mindspore as ms
from NeutronSparseLiteRun import create_spmm

features = np.load("features.npy")
engine = create_spmm("reddit", backend="direct", device_id=0,
                     feature_dim=features.shape[1])
x = ms.Tensor(features, ms.float16)
y = engine.forward(x)
print(y.shape, y.dtype)
```

**Input.** `forward(x)` takes a MindSpore FP16 tensor of shape `[N, D]`. Use one row per node in the prepared graph and `D = feature_dim`. If you reordered nodes, apply the same permutation to the feature rows.

**Output.** The returned FP16 tensor has shape `[N, D]` in the same node order. Row `i` is the sum of the feature rows indexed by row `i` of the prepared adjacency matrix. Empty rows produce zeros.

Reuse the engine when only feature values change. Create another engine for a different graph or width. Changing width alone requires no graph preprocessing. This interface covers forward SpMM with unit edge weights.

## Existing Python Calls

Existing constructors remain available. With the same features and input tensor as above, these calls select the direct backend.

```python
from NeutronSparseLiteRun import SpMMConfig, AscendCSpMMEngine

cfg = SpMMConfig("reddit", blk_h=2048, blk_w=32, embed_dim=features.shape[1])
engine = AscendCSpMMEngine(cfg, direct=True)
y = engine.forward(x)
```

Use `HybridSpMMEngine(cfg)` for the baseline or `AscendCSpMMEngine(cfg)` for the wrapper. The legacy `SpMMConfig` keeps its original height default of 8192. Pass the actual preprocessing height explicitly for the baseline.

Device selection now occurs when creating the configuration. Code that previously relied on importing the module to select Ascend should create the engine or configuration before allocating device tensors. Pass `device_id` to either `create_spmm` or `SpMMConfig`.
