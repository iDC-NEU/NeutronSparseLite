# NeutronSparseLite

NeutronSparseLite computes SpMM on Ascend NPUs for graphs with unit edge weights. The default MindSpore backend uses compiled NPU operators. The optional Ascend-native kernel distributes work across Cube and Vector cores.

## 0. Environment Setup

The example uses Ascend 910B3, CANN 9.0.0, Python 3.11, MindSpore with Ascend support and NumPy. Run all commands from the project root. Adjust the CANN paths for your installation.

```bash
source /usr/local/Ascend/cann/set_env.sh
```

## 1. Compiling

For new graphs, build the preprocessing extension with PyTorch, SciPy, setuptools and an OpenMP compiler installed.

```bash
(cd prepare/sgt_cpp && python3 setup.py build_ext --inplace)
```

For Ascend C, also build the operator using CMake, C++17 and CANN's `msopgen`.

```bash
python3 ascendc/build.py --toolkit /usr/local/Ascend/cann-9.0.0 --soc ascend910B3
bash ascendc/build_direct.sh
```

## 2. Get Dataset

Place a square Matrix Market adjacency matrix at `origin_data/data_mtx/reddit.mtx`. Replace `reddit` throughout for another graph. Skip to Section 4 if you already have prepared NEU data.

## 3. Preprocess Data

```bash
(cd prepare && python3 generate_csr.py --dataset reddit &&
    python3 NeutronSparsePrepare.py --dataset reddit)
```

This writes `data_save/reddit/`. For optional node reordering, see the [preprocessing guide](prepare/README.MD) before running these commands.

## 4. Run NeutronSparse

```bash
# MindSpore baseline
python3 NeutronSparseLiteRun.py --dataset reddit

# Ascend C (load the operator in each new shell)
source build-ascend/env.sh
python3 NeutronSparseLiteRun.py --dataset reddit --backend direct
```

Use `--backend compare-direct` to check both outputs and report the median forward speedup.

## 5. Configuration

| Option | Default | When to change |
| --- | --- | --- |
| `--soc` (build) | `ascend910B3` | Rebuild for another compatible 910B model. |
| `--device-id` | `0` | Select the assigned logical NPU. |
| `--dataset` | `reddit` | Use the graph filename without `.mtx`. |
| `--data-root` | `data_save/<dataset>/` | Provide a different prepared graph directory. |
| `--feature-dim` | `256` | Match the number of feature columns. |
| `--block-height`, `--block-width` | `2048`, `32` | If changed, regenerate partitions and use matching values for the baseline. |

Core counts and graph partition thresholds are determined automatically.

## 6. Python API

```python
import numpy as np
import mindspore as ms
from NeutronSparseLiteRun import create_spmm

x = np.load("features.npy")
engine = create_spmm("reddit", backend="direct", device_id=0, feature_dim=x.shape[1])
y = engine.forward(ms.Tensor(x, ms.float16))
```

Input and output are FP16 tensors of shape `[nodes, features]` in prepared graph order. Reuse the engine for new features of the same shape.

See the [interface guide](docs/api.md) for all options and legacy calls.

Based on [NeutronSparseLite](https://github.com/iDC-NEU/NeutronSparseLite), with kernel design ideas from [Ascend-SpMM](https://github.com/IDMG-Lab/Ascend-SpMM/tree/ca0abfeccf957d938ac8946a987f05aa6e9ec36c).
