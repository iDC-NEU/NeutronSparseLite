"""Time both NEU engines on a deterministic mixed graph using the shipped CLI."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def prepare(root):
    n = 4096
    half = n // 2
    compact = np.arange(half)
    dense_rows = 2 * compact
    sparse_rows = dense_rows + 1
    # Even rows have 32 high-partition neighbors. Odd rows have four.
    dense = (3 * compact[:, None] + 7 * np.arange(32)) % half
    sparse = (11 * compact[:, None] + 17 * np.arange(4)) % half
    # Every row also receives four neighbors from the low partition.
    low = half + (13 * np.arange(n)[:, None] + 19 * np.arange(4)) % half

    def save(folder, name, values):
        target = root / folder
        target.mkdir(exist_ok=True)
        np.asarray(values, dtype=np.int32).tofile(target / (name + ".bin"))

    def csr(folder, name, ptr, cols):
        save(folder, name + "_nodePointer_tensor", ptr)
        save(folder, name + "_edgeList_tensor", cols)

    def regular(folder, edges):
        csr(folder, folder, np.arange(len(edges) + 1) * edges.shape[1], edges)

    regular("A11", dense)
    regular("A12", sparse)
    regular("A2", low)
    save("A11", "A11_origin_row_index", dense_rows)
    save("A12", "A12_origin_row_index", sparse_rows)
    # The 2048 compact A11 rows are a single upstream SGT window, width 32.
    sources, col_map = np.unique(dense.ravel(), return_inverse=True)
    save("A11", "A11_block_partition", [(len(sources) + 31) // 32])
    save("A11", "A11_edge_to_column", col_map)
    save("A11", "A11_edge_to_row", np.repeat(compact, dense.shape[1]))
    # Each pair of original rows has 36 edges followed by eight.
    pairs = np.concatenate([dense, low[::2], sparse, low[1::2]], axis=1)
    degrees = np.tile([dense.shape[1] + low.shape[1], sparse.shape[1] + low.shape[1]], half)
    csr("origin", "A", np.r_[0, np.cumsum(degrees)], pairs)
    print(f"Synthetic mixed graph: nodes={n} edges={pairs.size} "
          f"A11={dense.size} A12={sparse.size} A2={low.size}", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="neu-spmm-benchmark-") as directory:
        prepare(Path(directory))
        subprocess.run([sys.executable, "-u", "NeutronSparseLiteRun.py",
                        "--backend", "compare", "--dataset", "synthetic-mixed",
                        "--data-root", directory, "--feature-dim", "256",
                        "--block-height", "2048", "--block-width", "32",
                        "--warmup", "5", "--repeat", "15"], check=True)
