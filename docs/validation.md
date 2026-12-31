# Validation

The initial implementation was verified using the CPU build of PyTorch 2.16.0 and Python 3.12.

- Five unit tests passed (including 40 seeded environment episodes).
- All four problems completed a CPU training smoke test: size 4, two episodes, one PPO update, one optimization epoch, width 32, one Transformer layer.
- Each smoke-test checkpoint was loaded to evaluate three independently seeded instances.
- Baseline-only evaluation also completed on ten seeded instances per problem, size 5.

These checks validate implementation and execution, not convergence, optimality, or competitive performance. Larger experiments and independently seeded comparisons are future work.

Reproduce the smoke test:

```bash
python -m unittest discover -s tests -v
for problem in tsp cvrp knapsack jobshop; do
  python -m rlopt.train --problem "$problem" --size 4 --updates 1 --episodes 2 --epochs 1 --width 32 --layers 1 --output "runs/$problem"
  python -m rlopt.evaluate --problem "$problem" --size 4 --instances 3 --checkpoint "runs/$problem/policy.pt"
done
```
