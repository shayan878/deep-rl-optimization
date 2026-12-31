"""Episodic PPO with generalized advantage estimation and checkpointing."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .envs import PROBLEMS
from .policy import AttentionActorCritic


def gae(rewards, values, gamma=1.0, lam=0.95):
    """Terminal bootstrap is zero. gamma=1 preserves the optimization objective."""
    advantage = np.zeros(len(rewards), dtype=np.float32)
    carry = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        carry = delta + gamma * lam * carry
        advantage[t] = carry
    return advantage, advantage + np.asarray(values, dtype=np.float32)


def rollout(model, env, seed, device, gamma=1.0, lam=0.95):
    obs = env.reset(seed)
    xs, masks, actions, logs, vals, rewards = [], [], [], [], [], []
    while not env.done:
        x, mask = obs
        with torch.no_grad():
            dist, value = model(torch.as_tensor(x, device=device).unsqueeze(0),
                                torch.as_tensor(mask, device=device).unsqueeze(0))
            action = dist.sample()
        xs.append(x.copy())
        masks.append(mask.copy())
        actions.append(action.item())
        logs.append(dist.log_prob(action).item())
        vals.append(value.item())
        obs, reward, _ = env.step(action.item())
        rewards.append(reward)
    adv, returns = gae(rewards, vals, gamma, lam)
    return (np.stack(xs), np.stack(masks), np.asarray(actions), np.asarray(logs, np.float32),
            adv, returns), float(env.result())


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = AttentionActorCritic(args.width, args.heads, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    env = PROBLEMS[args.problem](args.size)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for update in range(args.updates):
        samples, scores = [], []
        model.train()
        for _ in range(args.episodes):
            trajectory, score = rollout(model, env, int(rng.integers(2**31)), device,
                                        args.gamma, args.lam)
            samples.append(trajectory)
            scores.append(score)
        x, mask, action, old_log, adv, target = [
            torch.as_tensor(np.concatenate(a, axis=0), device=device) for a in zip(*samples)
        ]
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        losses, kls = [], []
        for _ in range(args.epochs):
            for indices in torch.randperm(len(action), device=device).split(args.minibatch):
                dist, value = model(x[indices], mask[indices])
                log = dist.log_prob(action[indices].long())
                logratio = log - old_log[indices]
                ratio = logratio.exp()
                unclipped = ratio * adv[indices]
                clipped = ratio.clamp(1 - args.clip, 1 + args.clip) * adv[indices]
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                critic_loss = F.smooth_l1_loss(value, target[indices])
                loss = actor_loss + args.value_coef * critic_loss - args.entropy_coef * dist.entropy().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
                kls.append(((ratio - 1) - logratio).mean().item())
        record = {"update": update + 1, "mean_objective": float(np.mean(scores)),
                  "loss": float(np.mean(losses)), "approx_kl": float(np.mean(kls))}
        records.append(record)
        print(json.dumps(record), flush=True)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    torch.save({"model": model.state_dict(), "config": metadata}, args.output / "policy.pt")
    (args.output / "training.json").write_text(json.dumps(records, indent=2) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=PROBLEMS, required=True)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs"))
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if min(args.updates, args.episodes, args.epochs, args.minibatch, args.threads) < 1:
        raise ValueError("training counts must be positive")
    train(args)
