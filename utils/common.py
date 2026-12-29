"""Config loading, seeding and episode running shared by all scripts."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from env import VacuumEnv

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(cfg):
    return VacuumEnv(cfg["env"], cfg["reward"])


def run_episodes(policy, cfg, seeds):
    """Play one episode per seed, all rooms in parallel. Returns a list of info dicts.

    `policy(envs, observations)` returns one action per environment.
    """
    envs = [make_env(cfg) for _ in seeds]
    obs = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
    results = [None] * len(envs)
    alive = list(range(len(envs)))
    while alive:
        actions = policy([envs[i] for i in alive], [obs[i] for i in alive])
        still = []
        for i, a in zip(alive, actions):
            obs[i], _, terminated, truncated, info = envs[i].step(a)
            if terminated or truncated:
                results[i] = info
            else:
                still.append(i)
        alive = still
    return results


def dqn_policy(agent, sensors=True):
    def policy(envs, obs):
        maps = np.stack([o["map"] for o in obs])
        vectors = np.stack([o["vector"] for o in obs])
        masks = np.stack([e.action_mask() for e in envs]) if sensors else None
        return agent.act(maps, vectors, masks=masks)
    return policy


def mean_metrics(results):
    return {k: float(np.mean([r[k] for r in results])) for k in results[0]}
