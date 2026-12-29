"""Watch an agent clean a room.

python visualize.py --live                         # interactive window with every trained model
python visualize.py --agent dqn --gif demo.gif     # record a GIF
python visualize.py --agent dqn --compare zigzag --gif compare.gif
"""
import argparse
import itertools
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--agent", default="dqn", choices=["dqn", "double", "dueling", "greedy", "zigzag", "random"])
p.add_argument("--compare", choices=["greedy", "zigzag", "random"])
p.add_argument("--seed", type=int, default=1_000_000)
p.add_argument("--live", action="store_true")
p.add_argument("--gif")
p.add_argument("--png", help="save a picture of the middle of the episode")
args = p.parse_args()
if not args.live:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from baselines import GreedyAgent, RandomAgent, ZigZagAgent  # noqa: E402
from render import episode_frames  # noqa: E402
from utils.common import ROOT, load_config, make_env  # noqa: E402

cfg = load_config()
MODELS = {k: ROOT / "results" / v / "best.pt"
          for k, v in (("dqn", "dqn"), ("double", "double"), ("dueling", "dueling_double"))}


def make_policy(name):
    if name in MODELS:
        from agent import DQNAgent
        agent = DQNAgent.load(MODELS[name])

        def dqn(env, obs):
            q = agent.q_values(obs["map"][None], obs["vector"][None])[0]
            return int(np.where(env.action_mask(), q, -np.inf).argmax()), q
        return dqn
    agent = {"greedy": GreedyAgent, "zigzag": ZigZagAgent, "random": RandomAgent}[name]()
    return lambda env, obs: agent.act(env)


TITLES = {"dqn": "DQN", "double": "Double DQN", "dueling": "Dueling DQN", "greedy": "Greedy", "zigzag": "Zig-zag", "random": "Random"}
policy = make_policy(args.agent)
other = make_policy(args.compare) if args.compare else None


def frames(seed):
    main = episode_frames(make_env(cfg), policy, seed, TITLES[args.agent])
    if other is None:
        yield from main
        return
    second = episode_frames(make_env(cfg), other, seed, TITLES[args.compare])
    last = [None, None]
    for pair in itertools.zip_longest(main, second):
        last = [new if new is not None else old for new, old in zip(pair, last)]
        yield np.vstack(last)


if args.live:
    from render.app import run_app
    run_app(cfg, make_policy, TITLES, args.agent, args.seed, MODELS)
else:
    images = list(frames(args.seed))
    if args.png:
        Image.fromarray(images[len(images) // 3]).save(args.png)
        print("saved", args.png)
    if args.gif:
        small = [Image.fromarray(f) for f in images]
        small = [im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS) for im in small]
        small[0].save(args.gif, save_all=True, append_images=small[1:] + [small[-1]] * 20,
                      duration=60, loop=0)
        print("saved", args.gif)
