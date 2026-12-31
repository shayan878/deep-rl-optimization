import unittest
from itertools import combinations
import numpy as np
from rlopt.envs import PROBLEMS, Knapsack


class EnvironmentTests(unittest.TestCase):
    def test_seeded_masks_and_objective(self):
        for name, factory in PROBLEMS.items():
            for seed in range(10):
                with self.subTest(problem=name, seed=seed):
                    e = factory(5)
                    x, mask = e.reset(seed)
                    x2, mask2 = e.reset(seed)
                    np.testing.assert_array_equal(x, x2)
                    np.testing.assert_array_equal(mask, mask2)
                    total, steps = 0, 0
                    rng = np.random.default_rng(seed)
                    while not e.done:
                        _, valid = e.observe()
                        self.assertTrue(valid.any())
                        _, r, done = e.step(int(rng.choice(np.flatnonzero(valid))))
                        total += r
                        steps += 1
                        self.assertLessEqual(steps, 2 * e.size**2 + 1)
                    self.assertTrue(done)
                    objective = e.result()
                    expected = objective / 100 if name == "knapsack" else -objective / (19 * e.size) if name == "jobshop" else -objective
                    self.assertAlmostEqual(total, expected)
                    if name == "tsp":
                        self.assertEqual(e.route[0], e.route[-1])
                        self.assertEqual(sorted(e.route[:-1]), list(range(e.size)))
                    if name == "cvrp":
                        self.assertEqual(sorted(a for a in e.route if a), list(range(1, e.size + 1)))
                        load = 0
                        for a in e.route:
                            load = load + e.demand[a] if a else 0
                            self.assertLessEqual(load, e.capacity)
                    if name == "knapsack":
                        self.assertLessEqual(e.weights[e.selected].sum(), e.capacity)
                        self.assertLessEqual(objective, e.exact())
                    if name == "jobshop":
                        for j in range(e.size):
                            ops = sorted([s for s in e.schedule if s[0] == j], key=lambda s: s[1])
                            self.assertEqual(len(ops), e.size)
                            self.assertTrue(all(a[-1] <= b[-2] for a, b in zip(ops, ops[1:])))
                        for m in range(e.size):
                            ops = sorted([s for s in e.schedule if s[2] == m], key=lambda s: s[-2])
                            self.assertTrue(all(a[-1] <= b[-2] for a, b in zip(ops, ops[1:])))

    def test_illegal_action(self):
        for factory in PROBLEMS.values():
            e = factory(5)
            e.reset(1)
            with self.assertRaises(ValueError):
                e.step(-1)

    def test_knapsack_oracle(self):
        e = Knapsack(8)
        e.reset(17)
        brute = 0
        for k in range(e.size + 1):
            for ids in combinations(range(e.size), k):
                if e.weights[list(ids)].sum() <= e.capacity:
                    brute = max(brute, e.values[list(ids)].sum())
        self.assertEqual(e.exact(), brute)


if __name__ == "__main__":
    unittest.main()
