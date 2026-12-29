"""Train a DQN agent.  Example:  python train.py --name dueling_double"""
import argparse
import csv
import json
import time
from collections import deque

import numpy as np
import torch

from agent import DQNAgent, ReplayBuffer
from utils.common import (ROOT, dqn_policy, load_config, make_env, mean_metrics,
                          run_episodes, set_seed)

VAL_SEED = 500_000  # validation rooms, never the same as the test rooms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="dueling_double")
    p.add_argument("--config", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--no-dueling", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    if args.steps:
        t["total_steps"] = args.steps
    cfg["agent"]["double"] = cfg["agent"]["double"] and not args.no_double
    cfg["agent"]["dueling"] = cfg["agent"]["dueling"] and not args.no_dueling
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    envs = [make_env(cfg) for _ in range(t["num_envs"])]
    obs = [env.reset(seed=args.seed * 1000 + i)[0] for i, env in enumerate(envs)]
    view = envs[0].view
    agent = DQNAgent(view, lr=t["lr"], device=args.device, **cfg["agent"])
    buffer = ReplayBuffer(t["buffer_size"], view)
    pending = [deque() for _ in envs]  # for n-step returns
    recent = deque(maxlen=200)
    ep_return = np.zeros(len(envs))
    gamma, n = t["gamma"], t["n_step"]

    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_return", "train_cleaned", "val_cleaned", "val_success",
                     "val_steps", "val_collisions", "val_revisit_rate", "loss"])

    def flush(i, next_obs, terminal):
        """Turn the oldest pending step of env i into an n-step transition."""
        ret = sum((gamma ** k) * item[2] for k, item in enumerate(pending[i]))
        first_obs, action, _ = pending[i][0]
        discount = 0.0 if terminal else gamma ** len(pending[i])
        buffer.push(first_obs, action, ret, next_obs, discount)
        pending[i].popleft()

    step, updates, loss, best = 0, 0, 0.0, -np.inf
    next_eval, start = t["eval_every"], time.time()
    while step < t["total_steps"]:
        frac = min(1.0, step / (t["eps_fraction"] * t["total_steps"]))
        eps = t["eps_start"] + frac * (t["eps_end"] - t["eps_start"])
        actions = agent.act(np.stack([o["map"] for o in obs]),
                            np.stack([o["vector"] for o in obs]), eps, rng)
        for i, env in enumerate(envs):
            next_obs, reward, terminated, truncated, info = env.step(actions[i])
            pending[i].append((obs[i], actions[i], reward))
            ep_return[i] += reward
            if terminated or truncated:
                while pending[i]:
                    flush(i, next_obs, terminated)
                recent.append((ep_return[i], info["cleaned"]))
                ep_return[i] = 0.0
                next_obs = env.reset()[0]
            elif len(pending[i]) == n:
                flush(i, next_obs, False)
            obs[i] = next_obs

        previous, step = step, step + len(envs)
        if buffer.size >= t["learn_start"]:
            # keep the ratio of updates to environment steps constant
            for _ in range(step // t["train_freq"] - previous // t["train_freq"]):
                loss = agent.learn(buffer.sample(t["batch_size"], rng))
                updates += 1
                if updates % t["target_update"] == 0:
                    agent.sync_target()

        if step >= next_eval or step >= t["total_steps"]:
            next_eval += t["eval_every"]
            val = mean_metrics(run_episodes(
                dqn_policy(agent), cfg, range(VAL_SEED, VAL_SEED + t["eval_episodes"])))
            ret, cleaned = np.mean(recent, axis=0) if recent else (0.0, 0.0)
            writer.writerow([step, ret, cleaned, val["cleaned"], val["success"], val["steps"],
                             val["collisions"], val["revisit_rate"], loss])
            log.flush()
            score = val["cleaned"] + val["success"] - 0.001 * val["steps"]
            if score > best:
                best = score
                agent.save(out / "best.pt")
            agent.save(out / "last.pt")
            print(f"[{args.name}] step {step:>8}  eps {eps:.2f}  return {ret:6.2f}  "
                  f"val cleaned {val['cleaned']:.1%}  success {val['success']:.1%}  "
                  f"steps {val['steps']:.0f}  {step / (time.time() - start):.0f} sps",
                  flush=True)
    log.close()


if __name__ == "__main__":
    main()
