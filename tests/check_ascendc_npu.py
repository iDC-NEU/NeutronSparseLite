"""On Ascend, compare both public NEU engines with direct CSR aggregation.

Run after installing the custom operator: python tests/check_ascendc_npu.py
The script creates its own input files and exits on any mismatched element.
"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


BLOCK_HEIGHT = 16
BLOCK_WIDTH = 16


def make_graph(case):
    """Build original graph rows first. Source IDs below high_limit form A1."""
    if case == "mixed":
        n, high_limit = 67, 37
        dense_rows = [r for r in range(n) if r % 3 != 0]
        rows = []
        for r in range(n):
            if r % 3:
                high = [(r + 5*j) % high_limit for j in range(18 + r % 5)]
            else:
                high = [r % high_limit] * (r % 4)
            low = [] if r % 7 == 0 else [high_limit + r % (n - high_limit)] * 2
            rows.append(low + high)
    elif case == "cube_only":
        n = high_limit = 19
        dense_rows = list(range(n))
        rows = [[(5*r + 7*j) % n for j in range(9 + r % 4)] for r in range(n)]
    elif case == "vector_only":
        n, high_limit = 23, 9
        dense_rows = []
        rows = [[] if r % 5 == 0 else [r % high_limit, 18, 18, 20] for r in range(n)]
    elif case == "no_edges":
        high_limit, dense_rows, rows = 0, [], [[], [], [], [], []]
    else:
        raise ValueError(case)
    return rows, high_limit, dense_rows


def write_fixture(root, case):
    rows, high_limit, dense_rows = make_graph(case)

    def save(folder, name, values):
        output = root / folder
        output.mkdir(parents=True, exist_ok=True)
        np.asarray(values, np.int32).tofile(output / (name + ".bin"))

    def save_csr(folder, prefix, entries):
        sizes = [len(row) for row in entries]
        save(folder, prefix + "_nodePointer_tensor", [0, *np.cumsum(sizes)])
        save(folder, prefix + "_edgeList_tensor", [c for row in entries for c in row])

    save_csr("origin", "A", rows)
    high = [[c for c in row if c < high_limit] for row in rows]
    dense_set = set(dense_rows)
    sparse_rows = [r for r in range(len(rows)) if r not in dense_set]
    dense = [high[r] for r in dense_rows]
    save_csr("A11", "A11", dense)
    save("A11", "A11_origin_row_index", dense_rows)
    save_csr("A12", "A12", [high[r] for r in sparse_rows])
    save("A12", "A12_origin_row_index", sparse_rows)
    save_csr("A2", "A2", [[c for c in row if c >= high_limit] for row in rows])

    if dense:
        blocks, col_map, row_map = [], [], []
        for start in range(0, len(dense), BLOCK_HEIGHT):
            window = dense[start:start + BLOCK_HEIGHT]
            sources = sorted({src for row in window for src in row})
            local = {src: column for column, src in enumerate(sources)}
            blocks.append((len(sources) + BLOCK_WIDTH - 1) // BLOCK_WIDTH)
            for row, edges in enumerate(window, start):
                col_map.extend(local[src] for src in edges)
                row_map.extend([row] * len(edges))
        save("A11", "A11_block_partition", blocks)
        save("A11", "A11_edge_to_column", col_map)
        save("A11", "A11_edge_to_row", row_map)


def reference(root, features):
    """Read only the original, unpartitioned CSR; preserve repeated edges."""
    ptr = np.fromfile(root / "origin/A_nodePointer_tensor.bin", np.int32)
    cols = np.fromfile(root / "origin/A_edgeList_tensor.bin", np.int32)
    output = np.zeros((len(ptr) - 1, features.shape[1]), np.float32)
    for row, (first, last) in enumerate(zip(ptr, ptr[1:])):
        output[row] = features[cols[first:last]].sum(axis=0, dtype=np.float32)
    return output.astype(np.float16)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mindspore as ms
    from NeutronSparseLiteRun import AscendCSpMMEngine, HybridSpMMEngine, SpMMConfig

    rng = np.random.default_rng(2026)
    checks = 0
    with TemporaryDirectory(prefix="neu-spmm-board-") as tmp:
        for case in ("mixed", "cube_only", "vector_only", "no_edges"):
            root = Path(tmp) / case
            write_fixture(root, case)
            n = (root / "origin/A_nodePointer_tensor.bin").stat().st_size // 4 - 1
            for width in (16, 32, 256, 273):
                config = SpMMConfig(case, blk_h=BLOCK_HEIGHT, blk_w=BLOCK_WIDTH, embed_dim=width)
                config.data_root = str(root)
                engines = [("mindspore", HybridSpMMEngine(config))]
                # A fixture's original A11/A12 split no longer determines which
                # cores own rows. Exercise both forced schedules as well as auto.
                for strategy in ("auto", "cube", "vector"):
                    engines.append((strategy, AscendCSpMMEngine(config, strategy=strategy)))
                engines.append(("direct", AscendCSpMMEngine(config, direct=True)))
                # Small integers keep both the true sum and every intermediate
                # exactly representable in FP16, so a tolerance is unnecessary.
                for trial in range(3):
                    if trial < 2:
                        features = rng.integers(-4, 5, size=(n, width)).astype(np.float16)
                    else:
                        features = rng.uniform(-1, 1, size=(n, width)).astype(np.float16)
                    expected = reference(root, features)
                    device_input = ms.Tensor(features, ms.float16)
                    for name, engine in engines:
                        actual = engine.forward(device_input).asnumpy()
                        label = f"{name} {case} width={width} trial={trial}"
                        if actual.shape != expected.shape or actual.dtype != expected.dtype:
                            raise AssertionError(f"{label}: expected FP16 {expected.shape}, "
                                                 f"got {actual.dtype} {actual.shape}")
                        if trial < 2:
                            np.testing.assert_array_equal(actual, expected, err_msg=label)
                        else:
                            np.testing.assert_allclose(actual, expected, rtol=0.01, atol=0.02,
                                                       equal_nan=False, err_msg=label)
                        checks += 1
                print(f"PASS {case} width={width} (MindSpore, auto, cube, vector; three inputs)")
    print(f"PASS {checks} device outputs against original CSR")


if __name__ == "__main__":
    main()
