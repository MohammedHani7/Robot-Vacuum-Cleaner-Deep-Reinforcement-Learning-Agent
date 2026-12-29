"""Watch the trained robot clean one room.

python visualize.py --gif demo.gif      # animated GIF
python visualize.py --png frame.png     # one frame, with the numbers on the side
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap

from agent import DQN
from utils import ROOT, dqn_policy, load_config, make_env

INK_ACCENT = LinearSegmentedColormap.from_list("ink", ["#131A2C", "#5AB8F0"])
INK, CARD, DIRT, ROBOT, MUTED, GRID, ACCENT = ("#0E1320", "#1A2236", "#8A6A3F", "#5AB8F0",
                                                 "#93A0B8", "#2A3550", "#5AB8F0")


def draw(env, ax, trail, title):
    ax.clear()
    ax.set_facecolor(INK)
    ax.set_xlim(-.5, env.size - .5)
    ax.set_ylim(env.size - .5, -.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
    for i in range(env.size + 1):
        ax.axhline(i - .5, color=GRID, lw=.5, alpha=.5, zorder=0)
        ax.axvline(i - .5, color=GRID, lw=.5, alpha=.5, zorder=0)
    for r in range(env.size):
        for c in range(env.size):
            if env.blocked[r, c]:
                ax.add_patch(patches.Rectangle((c - .5, r - .5), 1, 1, color=CARD, zorder=2))
            elif env.dirt[r, c]:
                ax.add_patch(patches.Circle((c, r), .26, color=DIRT, zorder=3))
    if len(trail) > 1:
        ys, xs = zip(*trail)
        ax.plot(xs, ys, color=ROBOT, alpha=.25, lw=2, zorder=1)
    ax.add_patch(patches.Circle((env.pos[1], env.pos[0]), .34, color=ROBOT, zorder=4))
    ax.set_title(title, color="#F2F5FA", fontsize=9.5, loc="left")


def hud(info, cfg, steps):
    cleaned = info["cleaned"] * 100
    battery = 100 * (1 - info["energy"] / cfg["env"]["battery"])
    return f"step {steps:3d}    dirt {cleaned:5.1f}%    battery {battery:5.1f}%"


def inside(env, obs, agent, path):
    """One wide figure: the room, the three maps the network sees, and its four Q-values."""
    q = agent.q_values(obs["map"][None], obs["vector"][None])[0]
    fig = plt.figure(figsize=(11.6, 5.2), facecolor=INK)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, .8, .8, .8], hspace=.28, wspace=.28)

    ax = fig.add_subplot(gs[:, 0])
    draw(env, ax, [], "the room")

    names = ["walls", "dirt", "visited"]
    r, c = env.pos
    room = slice(5 - r, 11 - r), slice(5 - c, 11 - c)   # the room inside the robot-centred window
    for i, name in enumerate(names):
        a = fig.add_subplot(gs[0, i + 1])
        a.imshow(obs["map"][i][room], cmap=INK_ACCENT, vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([])
        a.set_aspect("equal")
        a.set_facecolor(INK)
        a.set_title(name, color="#F2F5FA", fontsize=10, loc="left")
        for sp in a.spines.values():
            sp.set_color(GRID)

    ax2 = fig.add_subplot(gs[1, 1:])
    labels = ["up", "down", "left", "right"]
    colours = [ACCENT if v == q.max() else "#4C6FB3" for v in q]
    bars = ax2.bar(labels, q, color=colours, width=.55)
    for bar, value in zip(bars, q):
        ax2.text(bar.get_x() + bar.get_width() / 2, value, f"{value:+.2f}",
                 ha="center", va="bottom", color="#F2F5FA", fontsize=10)
    ax2.set_facecolor(INK)
    ax2.set_title("what the network thinks each move is worth", color="#F2F5FA", fontsize=10, loc="left")
    ax2.tick_params(colors=MUTED, labelsize=9)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color(GRID)
    ax2.axhline(0, color=GRID, lw=.8)

    fig.savefig(path, dpi=150, facecolor=INK, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="double")
    p.add_argument("--seed", type=int, default=1_000_000)
    p.add_argument("--gif")
    p.add_argument("--png")
    p.add_argument("--inside")
    args = p.parse_args()

    cfg = load_config()
    agent = DQN.load(ROOT / "results" / args.model / "best.pt")
    policy = dqn_policy(agent)
    env = make_env(cfg, args.seed)
    obs = env.reset()
    trail, frames, done, steps = [], [], False, 0

    if args.inside:
        inside(env, obs, agent, args.inside)
        return

    fig, ax = plt.subplots(figsize=(4.6, 4.9), facecolor=INK)
    fig.subplots_adjust(left=.03, right=.97, top=.9, bottom=.12)
    while not done and steps < cfg["env"]["max_steps"]:
        trail.append(env.pos)
        draw(env, ax, trail, hud(env._info(), cfg, steps))
        if args.gif:
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        action = policy([env], [obs])[0]
        obs, _, done, info = env.step(action)
        steps += 1
    trail.append(env.pos)
    draw(env, ax, trail, hud(env._info(), cfg, steps))
    if args.gif:
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    if args.png:
        fig.savefig(args.png, dpi=150, facecolor=INK)
        print("saved", args.png)
    if args.gif:
        from PIL import Image
        images = [Image.fromarray(f) for f in frames]
        images[0].save(args.gif, save_all=True, append_images=images[1:] + [images[-1]] * 12,
                       duration=90, loop=0)
        print("saved", args.gif, len(images), "frames")
    print("episode:", {k: round(v, 3) for k, v in env._info().items()})
    plt.close(fig)


if __name__ == "__main__":
    main()
