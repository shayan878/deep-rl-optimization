# Deep RL for Combinatorial Optimization

Research-oriented, reproducible implementations of reinforcement learning for routing, resource selection, and scheduling.

Four classical optimization problems are formulated as finite-horizon Markov decision processes. A permutation-equivariant Transformer actor-critic constructs feasible solutions using masked action probabilities and is optimized with Proximal Policy Optimization (PPO) and generalized advantage estimation (GAE). Each problem has an independent training run and policy checkpoint.

## Problem suite

| Problem | Objective | Decision | Baseline |
|---|---|---|---|
| Traveling Salesman (TSP) | Minimize closed-tour distance | Next unvisited city | Nearest neighbor |
| Capacitated Vehicle Routing (CVRP) | Minimize aggregate route distance | Feasible customer or depot | Capacity-aware nearest neighbor |
| 0/1 Knapsack | Maximize packed item value | Feasible unselected item or stop | Value-to-weight ratio; exact dynamic programming |
| Job-Shop Scheduling (JSSP) | Minimize makespan | Dispatch next eligible operation | Earliest completion time |

## Architecture

```mermaid
flowchart LR
  I["Seeded problem instance"] --> S["MDP: partial solution"]
  S --> T["Action tokens"]
  S --> M["Feasibility mask"]
  T --> E["Transformer encoder"]
  E --> A["Pointer-style actor"]
  E --> V["Value critic"]
  M --> A
  A --> D["Sample feasible action"]
  D --> S
  D --> R["Reward and trajectory"]
  V --> P["PPO + GAE"]
  R --> P
  P -. "Update shared network" .-> E
```

- **Encoder:** multi-head self-attention contextualizes every action token against the rest of the instance.
- **Actor:** query/key scores over candidates; illegal actions receive zero probability.
- **Critic:** pooled instance embedding predicts remaining return.
- **Training:** clipped PPO objective, GAE, entropy regularization, Huber value loss, gradient clipping, AdamW.
- **Evaluation:** identical seeded instances for each method, raw objectives, relative difference, and per-instance JSON.

See [MDP and policy formulation](docs/mdp.md) for states, actions, transitions, rewards and the optimization equations.

## Quick start

Python 3.10+ and PyTorch 2.2+.

```bash
git clone https://github.com/shayan878/deep-rl-optimization.git
cd deep-rl-optimization
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

Run a short experiment (CPU):

```bash
python -m rlopt.train --problem tsp --size 20 --updates 20 --output runs/tsp
python -m rlopt.evaluate --problem tsp --size 20 --instances 100 \
  --checkpoint runs/tsp/policy.pt --output runs/tsp/evaluation.json
```

Train distinct policies:

```bash
python -m rlopt.train --problem cvrp --size 20 --output runs/cvrp
python -m rlopt.train --problem knapsack --size 30 --output runs/knapsack
python -m rlopt.train --problem jobshop --size 6 --output runs/jobshop
```

For JSSP, size means both the number of jobs and number of machines (size² operation tokens); keep the size modest for attention memory. Add `--device cuda` if a compatible PyTorch GPU build is installed. Use `--help` to see hyperparameters.

Without a checkpoint, evaluation runs random and heuristic baselines (and the exact DP oracle for knapsack), requiring only NumPy. Evaluation uses a different seed by default from training. Report results across multiple training seeds for serious comparisons. A checkpoint is local and is not included in this repository.

## Repository layout

```text
rlopt/
  envs.py        Four MDPs and feasible-action masks
  policy.py      Attention actor-critic
  train.py       PPO, GAE, rollout and checkpointing
  evaluate.py    Paired baseline and learned-policy evaluation
docs/mdp.md      Mathematical formulations and limitations
tests/           Feasibility, objective, oracle and neural-policy tests
.github/         Automated tests and per-problem training smoke checks
```

## Validation and scope

The NumPy environment tests check deterministic instances, legal actions, complete tours, vehicle capacity, packing feasibility, operation precedence, non-overlapping machine schedules, and agreement between cumulative rewards and objectives. Tests also compare the knapsack oracle with brute-force enumeration on a small instance. The CI workflow is configured to exercise one short PyTorch training run and checkpoint evaluation for every problem.

This is a research baseline, not a claim of state-of-the-art performance. Instances are synthetic Euclidean/integer benchmarks, not TSPLIB, CVRPLIB or OR-Library. There are no pretrained weights or claimed learned-policy benchmark results. Run the tests and train/evaluate independently before drawing conclusions.

### References

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd edition, 2018.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017 ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)).
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2015 ([arXiv:1506.02438](https://arxiv.org/abs/1506.02438)).
- Kool, van Hoof and Welling, *Attention, Learn to Solve Routing Problems!*, 2019 ([arXiv:1803.08475](https://arxiv.org/abs/1803.08475)).
