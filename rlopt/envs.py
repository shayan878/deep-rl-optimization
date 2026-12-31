"""Finite-horizon, deterministic optimization MDPs with exact feasibility masks.

Each observation is (tokens, mask); every token describes a candidate action.
The full MDP state also includes instance data and the partial solution.
"""
from __future__ import annotations

import numpy as np

FEATURES = 12


class OptimizationMDP:
    def __init__(self, size: int):
        if size < 2:
            raise ValueError("size must be at least 2")
        self.size = size
        self.done = True

    def reset(self, seed: int | None = None):
        raise NotImplementedError

    def observe(self):
        raise NotImplementedError

    def step(self, action: int):
        raise NotImplementedError

    def validate(self, action: int):
        if self.done:
            raise RuntimeError("episode is complete; call reset")
        _, mask = self.observe()
        if not isinstance(action, (int, np.integer)) or not 0 <= action < len(mask) or not mask[action]:
            raise ValueError(f"infeasible action {action}")

    def result(self):
        """Raw objective in natural units; minimization except knapsack."""
        raise NotImplementedError

    def greedy_action(self):
        raise NotImplementedError


class TSP(OptimizationMDP):
    """Euclidean traveling salesman: visit each city, return to city zero."""
    def reset(self, seed=None):
        self.xy = np.random.default_rng(seed).random((self.size, 2))
        self.visited = np.zeros(self.size, dtype=bool)
        self.visited[0] = True
        self.route = [0]
        self.distance = 0.0
        self.done = False
        return self.observe()

    def observe(self):
        x = np.zeros((self.size, FEATURES), np.float32)
        current = self.route[-1]
        x[:, :2] = self.xy
        x[:, 2:4] = self.xy[current]
        x[:, 4] = np.linalg.norm(self.xy - self.xy[current], axis=1)
        x[:, 5] = np.linalg.norm(self.xy - self.xy[0], axis=1)
        x[:, 6] = self.visited
        x[:, 7] = len(self.route) / self.size
        x[:, 8:10] = self.xy[0]
        return x, ~self.visited

    def step(self, action):
        self.validate(action)
        cost = float(np.linalg.norm(self.xy[action] - self.xy[self.route[-1]]))
        self.route.append(int(action))
        self.visited[action] = True
        self.done = bool(self.visited.all())
        if self.done:
            cost += float(np.linalg.norm(self.xy[action] - self.xy[0]))
            self.route.append(0)
        self.distance += cost
        return self.observe(), -cost, self.done

    def greedy_action(self):
        x, mask = self.observe()
        return int(np.argmin(np.where(mask, x[:, 4], np.inf)))

    def result(self):
        return self.distance


class CVRP(OptimizationMDP):
    """Capacitated vehicle routing with unlimited identical depot trips.

    Customer demands are indivisible. Visiting depot replenishes capacity;
    an empty depot-to-depot action is disallowed.
    """
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.xy = rng.random((self.size + 1, 2))
        self.capacity = 30
        self.demand = np.r_[0, rng.integers(1, 10, self.size)]
        self.visited = np.zeros(self.size + 1, dtype=bool)
        self.visited[0] = True
        self.remaining = self.capacity
        self.route = [0]
        self.distance = 0.0
        self.done = False
        return self.observe()

    def observe(self):
        x = np.zeros((self.size + 1, FEATURES), np.float32)
        current = self.route[-1]
        x[:, :2] = self.xy
        x[:, 2:4] = self.xy[current]
        x[:, 4] = np.linalg.norm(self.xy - self.xy[current], axis=1)
        x[:, 5] = np.linalg.norm(self.xy - self.xy[0], axis=1)
        x[:, 6] = self.demand / self.capacity
        x[:, 7] = self.visited
        x[:, 8] = self.remaining / self.capacity
        x[0, 9] = 1
        x[:, 10:12] = self.xy[0]
        mask = (~self.visited) & (self.demand <= self.remaining)
        mask[0] = current != 0
        if self.done:
            mask[:] = False
        return x, mask

    def step(self, action):
        self.validate(action)
        cost = float(np.linalg.norm(self.xy[action] - self.xy[self.route[-1]]))
        self.route.append(int(action))
        if action == 0:
            self.remaining = self.capacity
        else:
            self.visited[action] = True
            self.remaining -= int(self.demand[action])
        self.done = bool(self.visited.all())
        if self.done:
            cost += float(np.linalg.norm(self.xy[action] - self.xy[0]))
            self.route.append(0)
            self.remaining = self.capacity
        self.distance += cost
        return self.observe(), -cost, self.done

    def greedy_action(self):
        x, mask = self.observe()
        mask[0] = False
        return int(np.argmin(np.where(mask, x[:, 4], np.inf))) if mask.any() else 0

    def result(self):
        return self.distance


class Knapsack(OptimizationMDP):
    """0/1 knapsack: select feasible items or stop; maximize integer value."""
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.weights = rng.integers(1, 31, self.size)
        self.values = rng.integers(1, 101, self.size)
        self.capacity = max(1, int(self.weights.sum() * 0.4))
        self.remaining = self.capacity
        self.selected = np.zeros(self.size, dtype=bool)
        self.value = 0
        self.done = False
        return self.observe()

    def observe(self):
        x = np.zeros((self.size + 1, FEATURES), np.float32)
        x[:-1, 0] = self.weights / 30
        x[:-1, 1] = self.values / 100
        x[:-1, 2] = self.selected
        x[:-1, 3] = self.weights / self.capacity
        x[:, 4] = self.remaining / self.capacity
        x[-1, 5] = 1  # stop token
        mask = np.r_[(~self.selected) & (self.weights <= self.remaining), True]
        if self.done:
            mask[:] = False
        return x, mask

    def step(self, action):
        self.validate(action)
        if action == self.size:
            self.done = True
            value = 0
        else:
            self.selected[action] = True
            self.remaining -= int(self.weights[action])
            value = int(self.values[action])
            self.value += value
            self.done = not bool(((~self.selected) & (self.weights <= self.remaining)).any())
        return self.observe(), value / 100, self.done

    def greedy_action(self):
        _, mask = self.observe()
        ratio = np.r_[self.values / self.weights, 0]
        return int(np.argmax(np.where(mask, ratio, -np.inf)))

    def result(self):
        return self.value

    def exact(self):
        """Pseudo-polynomial capacity DP, a true oracle for these instances."""
        dp = np.zeros(self.capacity + 1, dtype=int)
        for w, v in zip(self.weights, self.values):
            for c in range(self.capacity, int(w) - 1, -1):
                dp[c] = max(dp[c], dp[c - w] + v)
        return int(dp[-1])


class JobShop(OptimizationMDP):
    """Square job-shop scheduling; non-preemptive operation dispatch.

    One operation per machine in each job, with a random machine order.
    Scheduling appends to machine timelines; the policy selects available
    next operations, preserving all precedence and resource constraints.
    """
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        n = self.size
        self.machines = np.stack([rng.permutation(n) for _ in range(n)])
        self.duration = rng.integers(1, 20, (n, n))
        self.next_op = np.zeros(n, dtype=int)
        self.job_ready = np.zeros(n, dtype=int)
        self.machine_ready = np.zeros(n, dtype=int)
        self.schedule = []
        self.makespan = 0
        self.done = False
        return self.observe()

    def observe(self):
        n = self.size
        jobs, ops = np.indices((n, n))
        machines = self.machines
        x = np.zeros((n, n, FEATURES), np.float32)
        norm = 19 * n * n
        x[..., 0] = jobs / (n - 1)
        x[..., 1] = ops / (n - 1)
        x[..., 2] = machines / (n - 1)
        x[..., 3] = self.duration / 19
        x[..., 4] = ops < self.next_op[:, None]
        x[..., 5] = self.job_ready[:, None] / norm
        x[..., 6] = self.machine_ready[machines] / norm
        x[..., 7] = np.maximum(self.job_ready[:, None], self.machine_ready[machines]) / norm
        x[..., 8] = self.next_op[:, None] / n
        x[..., 9] = self.makespan / norm
        x[..., 10] = np.flip(np.cumsum(np.flip(self.duration, axis=1), axis=1), axis=1) / (19 * n)
        mask = ops == self.next_op[:, None]
        return x.reshape(-1, FEATURES), mask.ravel()

    def step(self, action):
        self.validate(action)
        job, op = divmod(int(action), self.size)
        machine = int(self.machines[job, op])
        start = int(max(self.job_ready[job], self.machine_ready[machine]))
        end = start + int(self.duration[job, op])
        previous = self.makespan
        self.job_ready[job] = self.machine_ready[machine] = end
        self.makespan = max(previous, end)
        self.next_op[job] += 1
        self.schedule.append((job, op, machine, start, end))
        self.done = bool((self.next_op == self.size).all())
        return self.observe(), -(self.makespan - previous) / (19 * self.size), self.done

    def greedy_action(self):
        x, mask = self.observe()
        # Earliest completion time, deterministic tie-breaking.
        score = x[:, 7] * (19 * self.size * self.size) + x[:, 3] * 19
        return int(np.argmin(np.where(mask, score, np.inf)))

    def result(self):
        return self.makespan


PROBLEMS = {"tsp": TSP, "cvrp": CVRP, "knapsack": Knapsack, "jobshop": JobShop}
