import unittest

import numpy as np

from neu_tile_plan import TILE, build_tile_plan


def csr(rows):
    lengths = np.array([len(row) for row in rows], dtype=np.int64)
    return np.r_[0, lengths.cumsum()], np.array(
        [column for row in rows for column in row], dtype=np.int32
    )


class TilePlanTests(unittest.TestCase):
    def check_plan(self, a11, rows11, a12, rows12, a2, widths=(16, 32, 80), strategy="auto"):
        plan = build_tile_plan(*csr(a11), rows11, *csr(a12), rows12, *csr(a2), strategy=strategy)
        self.assertEqual(plan.group_ptr.dtype, np.int32)
        self.assertEqual(plan.tile_weights.dtype, np.float16)
        self.assertEqual(plan.tile_weights.shape[1:], (TILE, TILE))
        self.assertEqual(plan.inverse.dtype, np.int32)
        self.assertEqual(np.unique(plan.inverse).size, len(a2))
        self.assertEqual(plan.cube_nnz + plan.vector_nnz, sum(map(len, a11+a12+a2)))
        rng = np.random.default_rng(816)
        for width in widths:
            x = rng.integers(-3, 4, size=(len(a2), width)).astype(np.float32)
            expected = np.zeros_like(x)
            for part, ids in [(a2, range(len(a2))), (a11, rows11), (a12, rows12)]:
                for columns, dest in zip(part, ids):
                    for src in columns:
                        expected[dest] += x[src]
            # Emulate the physical device ABI, including padded rows and columns.
            cube = np.zeros(((len(plan.group_ptr) - 1) * TILE, width), np.float32)
            for group, (first, last) in enumerate(zip(plan.group_ptr, plan.group_ptr[1:])):
                for tile in range(first, last):
                    rhs = x[plan.tile_cols[tile]]
                    cube[group*TILE:(group+1)*TILE] += plan.tile_weights[tile] @ rhs
            result = np.zeros((len(plan.vec_ptr)-1, width), np.float32)
            for row, (first, last) in enumerate(zip(plan.vec_ptr, plan.vec_ptr[1:])):
                result[row] = x[plan.vec_cols[first:last]].sum(axis=0)
            result = np.concatenate((cube, result))[plan.inverse]
            np.testing.assert_array_equal(result, expected)
        return plan

    def test_irregular_groups_nonmonotone_maps_and_duplicate_edges(self):
        rng = np.random.default_rng(1234)
        for nodes in [1, 15, 16, 17, 35, 65]:
            ids = rng.permutation(nodes)
            rows11, rows12 = ids[:3*nodes//4], ids[3*nodes//4:]
            def random_rows(size):
                return [rng.integers(0, nodes, size=rng.integers(nodes + 1)).tolist()
                        for _ in range(size)]
            parts = random_rows(len(rows11)), rows11, random_rows(len(rows12)), rows12, random_rows(nodes)
            for strategy in ("auto", "cube", "vector"):
                with self.subTest(nodes=nodes, strategy=strategy):
                    self.check_plan(*parts, strategy=strategy)

    def test_dense_only_and_padded_vector_input(self):
        a11 = [list(range(19))] + [[] for _ in range(16)] + [[2, 2, 2]]
        plan = self.check_plan(a11, list(range(18)), [], [], [[] for _ in range(19)], strategy="cube")
        self.assertEqual(plan.group_ptr.tolist(), [0, 2])
        self.assertEqual(plan.vec_cols.tolist(), [0])
        self.assertEqual(plan.vec_ptr[-1], 0)
        self.assertEqual(plan.tile_weights.max(), 3)

    def test_empty_cube_and_vector_row_permutation(self):
        plan = self.check_plan([], [], [[2, 1], [1]], [2, 0], [[2], [], [2, 0]], strategy="vector")
        self.assertEqual(plan.group_ptr.tolist(), [0, 0])
        self.assertEqual(plan.tile_cols.shape, (1, TILE))
        self.assertEqual(plan.vec_ptr.tolist(), [0, 4, 6, 6])
        self.assertEqual(plan.vec_cols.tolist(), [2, 0, 2, 1, 2, 1])
        self.assertFalse(np.any(plan.tile_weights))

    def test_no_edges_in_any_partition(self):
        self.check_plan([[]], [2], [[], []], [1, 0], [[], [], []])
        self.check_plan([], [], [], [], [])

    def test_invalid_plan_rejected(self):
        valid = ([0, 1], [0], [0], [0], [], [], [0, 0], [])
        for item, replacement in [(0, [1, 1]), (0, [0, 2]), (1, [-1]),
                                  (1, [1]), (1, [0.5]), (2, [1]), (2, [])]:
            args = list(valid)
            args[item] = replacement
            with self.subTest(change=(item, replacement)), self.assertRaises(ValueError):
                build_tile_plan(*args)
        with self.assertRaisesRegex(ValueError, "at most once"):
            build_tile_plan([0, 0], [], [0], [0, 0], [], [0], [0, 0], [])
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            build_tile_plan([0], [], [], [0], [], [], [0, 2, 1], [0])

    def test_duplicate_counts_that_fp16_cannot_encode(self):
        with self.assertRaisesRegex(ValueError, "exactly representable"):
            build_tile_plan([0, 2049], [0] * 2049, [0], [0], [], [], [0, 0], [], strategy="cube")
        plan = build_tile_plan([0, 2050], [0] * 2050, [0], [0], [], [], [0, 0], [], strategy="cube")
        self.assertEqual(plan.tile_weights[0, 0, 0], 2050)


if __name__ == "__main__":
    unittest.main()
