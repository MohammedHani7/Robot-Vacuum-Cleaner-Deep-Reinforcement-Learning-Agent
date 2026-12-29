"""Compare the trained models with three simple policies on rooms they never saw.

python evaluate.py            # 200 rooms, writes results/table.csv and three figures
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from agent import DQN
from baselines import GreedyAgent, RandomAgent, SnakeAgent
from utils import (ROOT, baseline_policy, dqn_policy, load_config, make_env, mean_metrics,
                   run_episodes)

NAMES = {"double": "Double DQN", "dqn": "DQN"}
TEST_SEED = 800_000
COLUMNS = [
    ("cleaned", "Dirt cleaned", "{:.1%}"),
    ("success", "Rooms fully cleaned", "{:.1%}"),
    ("steps", "Steps", "{:.1f}"),
    ("energy", "Energy", "{:.1f}"),
    ("turns", "Turns", "{:.1f}"),
    ("collisions", "Collisions", "{:.2f}"),
    ("revisit_rate", "Revisit rate", "{:.1%}"),
]
INK, MUTED, ACCENT, GRID = "#0E1320", "#93A0B8", "#5AB8F0", "#2A3550"
HEAT = LinearSegmentedColormap.from_list("heat", [INK, "#2C5A8A", ACCENT])
BLOCK = LinearSegmentedColormap.from_list("block", [INK, "#33405E"])


def dark(ax, title):
    ax.set_facecolor(INK)
    ax.set_title(title, color="#F2F5FA", fontsize=12, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_learning(results_dir, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=INK)
    for name, label, colour in (("double", "Double DQN", ACCENT), ("dqn", "DQN", "#6ED67A")):
        path = results_dir / name / "log.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path)))
        steps = [float(r["step"]) / 1000 for r in rows]
        axes[0].plot(steps, [float(r["val_success"]) * 100 for r in rows], color=colour,
                     marker="o", ms=3, label=label)
        axes[1].plot(steps, [float(r["val_steps"]) for r in rows], color=colour,
                     marker="o", ms=3, label=label)
    dark(axes[0], "Rooms finished  (%)")
    dark(axes[1], "Steps per room")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("training steps (thousands)", color=MUTED, fontsize=9)
        ax.grid(color=GRID, alpha=.45, lw=.6)
        leg = ax.legend(frameon=False, fontsize=9)
        for text in leg.get_texts():
            text.set_color("#F2F5FA")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=170, facecolor=INK)
    plt.close(fig)


def plot_comparison(table, out):
    labels = list(table)
    steps = [table[k]["steps"] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=INK)
    colours = [ACCENT if "DQN" in k else "#4C6FB3" for k in labels]
    bars = ax.barh(labels[::-1], steps[::-1], color=colours[::-1], height=.55)
    for bar, value in zip(bars, steps[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{value:.0f}",
                va="center", color="#F2F5FA", fontsize=9)
    dark(ax, "Steps per room  (lower is better)")
    ax.grid(color=GRID, axis="x", alpha=.45, lw=.6)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=170, facecolor=INK)
    plt.close(fig)


def plot_heatmaps(policies, cfg, out, rooms=12):
    """Where the robot spends its time, summed over a few rooms."""
    fig, axes = plt.subplots(2, 6, figsize=(11, 3.9), facecolor=INK)
    seeds = range(TEST_SEED + 500, TEST_SEED + 500 + rooms)
    for ax, seed in zip(axes.ravel(), seeds):
        env = make_env(cfg, seed)
        obs = env.reset()
        heat = np.zeros((env.size, env.size))
        done, steps = False, 0
        policy = policies["Double DQN"]
        while not done and steps < cfg["env"]["max_steps"]:
            action = policy([env], [obs])[0]
            heat[env.pos] += 1
            obs, _, done, _ = env.step(action)
            steps += 1
        ax.imshow(np.kron(heat, np.ones((2, 2))), cmap=HEAT, vmin=0, vmax=max(heat.max(), 1))
        block = np.kron(env.blocked.astype(float), np.ones((2, 2)))
        ax.imshow(block, cmap=BLOCK, vmin=0, vmax=1, alpha=block)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{steps} steps", color=MUTED, fontsize=8)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    fig.suptitle("Where the trained robot drives", color="#F2F5FA", fontsize=12, x=.02, ha="left")
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=170, facecolor=INK)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--episodes", type=int, default=200)
    args = p.parse_args()
    results_dir = Path(args.results)
    cfg = load_config()

    policies = {}
    for name, label in NAMES.items():
        path = results_dir / name / "best.pt"
        if path.exists():
            policies[label] = dqn_policy(DQN.load(path))
    policies["Greedy (nearest dirt)"] = baseline_policy(GreedyAgent())
    policies["Snake sweep"] = baseline_policy(SnakeAgent())
    policies["Random"] = baseline_policy(RandomAgent())

    seeds = range(TEST_SEED, TEST_SEED + args.episodes)
    table = {label: mean_metrics(run_episodes(policy, cfg, seeds))
             for label, policy in policies.items()}

    header = ["Agent"] + [title for _, title, _ in COLUMNS]
    rows = [[label] + [fmt.format(m[key]) for key, _, fmt in COLUMNS] for label, m in table.items()]
    with open(results_dir / "table.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (results_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot_learning(results_dir, results_dir)
    plot_comparison(table, results_dir)
    plot_heatmaps(policies, cfg, results_dir)


if __name__ == "__main__":
    main()
