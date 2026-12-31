"""Paired held-out evaluation against random, heuristic and exact (knapsack)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .envs import PROBLEMS


def episode(env, seed, strategy):
    obs = env.reset(seed)
    steps = 0
    while not env.done:
        obs, _, _ = env.step(strategy(env, obs))
        steps += 1
        if steps > 2 * env.size**2 + 1:
            raise RuntimeError("episode failed to terminate")
    return float(env.result())


def evaluate(problem, size, count, seed, checkpoint=None):
    if count < 1:
        raise ValueError("instances must be positive")
    env = PROBLEMS[problem](size)
    rng = np.random.default_rng(seed)
    instance_seeds = rng.integers(2**31, size=count)
    strategies = {
        "random": lambda e, obs: int(rng.choice(np.flatnonzero(obs[1]))),
        "heuristic": lambda e, obs: e.greedy_action(),
    }
    if checkpoint:
        import torch
        from .policy import AttentionActorCritic
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = ckpt["config"]
        if config["problem"] != problem:
            raise ValueError("checkpoint belongs to a different problem")
        model = AttentionActorCritic(config["width"], config["heads"], config["layers"])
        model.load_state_dict(ckpt["model"])
        model.eval()

        def policy(e, obs):
            x, mask = obs
            with torch.no_grad():
                d, _ = model(torch.from_numpy(x)[None], torch.from_numpy(mask)[None])
            return int(d.probs.argmax(dim=-1).item())
        strategies["ppo"] = policy
    scores = {name: [episode(env, int(s), strategy) for s in instance_seeds]
              for name, strategy in strategies.items()}
    if problem == "knapsack":
        exact = []
        for s in instance_seeds:
            env.reset(int(s))
            exact.append(float(env.exact()))
        scores["exact"] = exact
    reference = np.asarray(scores.get("exact", scores["heuristic"]))
    summary = {}
    for name, values in scores.items():
        v = np.asarray(values)
        # Positive difference means worse than the reference for either direction.
        difference = reference - v if problem == "knapsack" else v - reference
        relative = 100 * difference / np.maximum(np.abs(reference), 1e-9)
        summary[name] = {"mean": float(v.mean()), "std": float(v.std()),
                         "mean_percent_difference_vs_reference": float(relative.mean())}
    return {"problem": problem, "size": size, "seed": seed, "instances": count,
            "reference": "exact" if problem == "knapsack" else "heuristic",
            "summary": summary, "instance_seeds": instance_seeds.tolist(), "scores": scores}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--instances", type=int, default=100)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = evaluate(a.problem, a.size, a.instances, a.seed, a.checkpoint)
    report = json.dumps(result, indent=2)
    print(report)
    if a.output:
        a.output.parent.mkdir(exist_ok=True, parents=True)
        a.output.write_text(report + "\n")
