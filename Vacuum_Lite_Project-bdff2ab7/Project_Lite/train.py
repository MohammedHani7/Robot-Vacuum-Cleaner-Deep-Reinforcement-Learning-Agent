"""Train one model.  python train.py --name dqn --no-double"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from agent import DQN, ReplayBuffer
from utils import ROOT, dqn_policy, load_config, make_env, mean_metrics, run_episodes

VAL_SEED = 900_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="double")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    cfg = load_config()
    t = cfg["train"]
    if args.steps:
        t["total_steps"] = args.steps
    cfg["agent"]["double"] = cfg["agent"]["double"] and not args.no_double

    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    envs = [make_env(cfg, seed=args.seed * 1000 + i) for i in range(t["num_envs"])]
    obs = [env.reset() for env in envs]
    agent = DQN(envs[0].view, lr=t["lr"], gamma=t["gamma"],
                double=cfg["agent"]["double"], device=args.device)
    buffer = ReplayBuffer(t["buffer_size"], envs[0].view)
    ep_return = np.zeros(len(envs))
    recent = []

    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_return", "train_cleaned", "val_cleaned", "val_success",
                     "val_steps", "val_collisions", "val_revisit_rate", "loss"])

    step, updates, loss, best = 0, 0, 0.0, -np.inf
    next_eval, start = t["eval_every"], time.time()
    while step < t["total_steps"]:
        frac = min(1.0, step / (t["eps_fraction"] * t["total_steps"]))
        eps = t["eps_start"] + frac * (t["eps_end"] - t["eps_start"])
        actions = agent.act(np.stack([o["map"] for o in obs]),
                            np.stack([o["vector"] for o in obs]), eps, rng)
        for i, env in enumerate(envs):
            next_obs, reward, done, info = env.step(actions[i])
            buffer.push(obs[i], actions[i], reward, next_obs, done)
            ep_return[i] += reward
            if done:
                recent.append((ep_return[i], info["cleaned"]))
                recent = recent[-200:]
                ep_return[i] = 0.0
                next_obs = env.reset()
            obs[i] = next_obs

        previous, step = step, step + len(envs)
        if buffer.size >= t["learn_start"]:
            # keep the ratio of gradient steps to environment steps constant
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
            print(f"[{args.name}] step {step:>7}  eps {eps:.2f}  return {ret:6.2f}  "
                  f"val cleaned {val['cleaned']:.1%}  success {val['success']:.1%}  "
                  f"steps {val['steps']:.0f}  {step / (time.time() - start):.0f} sps", flush=True)
    log.close()


if __name__ == "__main__":
    main()
