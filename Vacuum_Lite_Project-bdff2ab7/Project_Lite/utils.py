"""Small helpers shared by train, evaluate and visualize."""
import pathlib

import numpy as np
import yaml

from env.room import Room

ROOT = pathlib.Path(__file__).resolve().parent


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_env(cfg, seed=None):
    return Room(cfg["env"], cfg["reward"], seed=seed)


def run_episodes(policy, cfg, seeds):
    """Play one episode per seed, all rooms in parallel. Returns a list of info dicts."""
    envs = [make_env(cfg, seed) for seed in seeds]
    obs = [env.reset() for env in envs]
    results = [None] * len(envs)
    alive = list(range(len(envs)))
    while alive:
        actions = policy([envs[i] for i in alive], [obs[i] for i in alive])
        still = []
        for i, action in zip(alive, actions):
            obs[i], _, done, info = envs[i].step(action)
            if done:
                results[i] = info
            else:
                still.append(i)
        alive = still
    return results


def dqn_policy(agent, sensors=True):
    """Turn an agent into a batch policy; `sensors=False` hides the proximity mask."""
    def policy(envs, obs):
        maps = np.stack([o["map"] for o in obs])
        vectors = np.stack([o["vector"] for o in obs])
        masks = np.stack([e.action_mask() for e in envs]) if sensors else None
        return agent.act(maps, vectors, masks=masks)
    return policy


def baseline_policy(agent):
    def policy(envs, obs):
        return [agent.act(env) for env in envs]
    return policy


def mean_metrics(results):
    keys = results[0].keys()
    return {k: float(np.mean([r[k] for r in results])) for k in keys}
