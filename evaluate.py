"""Compare every trained DQN with the baselines on the same 500 unseen rooms."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines import GreedyAgent, RandomAgent, ZigZagAgent
from utils.common import ROOT, dqn_policy, load_config, make_env, mean_metrics, run_episodes

TEST_SEED = 1_000_000
NAMES = {"dueling_double": "Dueling Double DQN", "double": "Double DQN", "dqn": "DQN"}
MAIN, GRAY = "#257de0", "#b4b2aa"
SERIES = {"dueling_double": "#257de0", "double": "#f47230", "dqn": "#00b894"}
COLUMNS = [("cleaned", "Dirt cleaned", "{:.1%}"), ("success", "Rooms fully cleaned", "{:.1%}"),
           ("steps", "Steps", "{:.1f}"), ("energy", "Energy", "{:.1f}"),
           ("turns", "Turns", "{:.1f}"), ("collisions", "Collisions", "{:.2f}"),
           ("revisit_rate", "Revisit rate", "{:.1%}")]


def baseline(agent):
    return lambda envs, obs: [agent.act(e) for e in envs]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)


def plot_learning(results_dir, out):
    logs = {}
    for name in SERIES:
        path = results_dir / name / "log.csv"
        if path.exists():
            rows = list(csv.DictReader(open(path)))
            if rows:
                logs[name] = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    if not logs:
        return
    panels = [("train_return", "Training return"), ("val_cleaned", "Dirt cleaned (validation)"),
              ("val_steps", "Steps per room (validation)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, title) in zip(axes, panels):
        for name, log in logs.items():
            ax.plot(log["step"], log[key], color=SERIES[name], lw=2, label=NAMES[name])
        style(ax, title)
        ax.set_xlabel("environment steps", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#e8e8e4", lw=.8)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)


def plot_comparison(table, out):
    panels = [("cleaned", "Dirt cleaned (%)", 100), ("steps", "Steps per room", 1),
              ("energy", "Energy used", 1), ("revisit_rate", "Revisit rate (%)", 100)]
    labels = list(table)
    fig, axes = plt.subplots(1, 4, figsize=(15, .45 * len(labels) + 1.6), sharey=True)
    for ax, (key, title, scale) in zip(axes, panels):
        values = [table[k][key] * scale for k in labels]
        colors = [MAIN if "DQN" in k else GRAY for k in labels]
        bars = ax.barh(labels, values, color=colors, height=.66)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, color="#191919")
        ax.set_xlim(0, max(values) * 1.18 + 1e-9)
        ax.set_xticks([])
        style(ax, title)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def plot_heatmaps(policies, cfg, out):
    """How often each agent visits every cell of one test room."""
    fig, axes = plt.subplots(1, len(policies), figsize=(3.6 * len(policies), 3.8), squeeze=False)
    for ax, (label, policy) in zip(axes[0], policies.items()):
        env = make_env(cfg)
        obs, _ = env.reset(seed=TEST_SEED)
        visits = np.zeros((env.size, env.size))
        visits[env.pos] += 1
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy([env], [obs])[0])
            visits[env.pos] += 1
            done = terminated or truncated
        shown = np.ma.masked_where(env.obstacles, visits)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "blue", ["#f4f8fd", "#84b9f3", "#257de0", "#0e3d7e"])
        cmap.set_bad("#6b5a4a")
        image = ax.imshow(shown, cmap=cmap, vmin=0, vmax=5)
        ax.set_title(f"{label}: {env.steps} steps", loc="left", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes[0].tolist(), shrink=.8, label="visits (brown = furniture)")
    fig.savefig(out / "heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=None)
    p.add_argument("--episodes", type=int, default=500)
    args = p.parse_args()
    results_dir = Path(args.results)
    out = Path(args.out or args.results)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    policies = {}
    for name in NAMES:
        path = results_dir / name / "best.pt"
        if path.exists():
            from agent import DQNAgent
            agent = DQNAgent.load(path, device=device)
            policies[NAMES[name]] = dqn_policy(agent)
            if name == "dueling_double":
                policies["Dueling Double DQN, no sensors"] = dqn_policy(agent, sensors=False)
    policies["Greedy (nearest dirt)"] = baseline(GreedyAgent())
    policies["Zig-zag coverage"] = baseline(ZigZagAgent())
    policies["Random"] = baseline(RandomAgent())

    seeds = range(TEST_SEED, TEST_SEED + args.episodes)
    table = {label: mean_metrics(run_episodes(policy, cfg, seeds))
             for label, policy in policies.items()}

    header = ["Agent"] + [title for _, title, _ in COLUMNS]
    rows = [[label] + [fmt.format(m[key]) for key, _, fmt in COLUMNS] for label, m in table.items()]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "table.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print("\n".join(lines))

    plot_learning(results_dir, out)
    plot_comparison(table, out)
    short = {"Dueling Double DQN": "DQN", "Greedy (nearest dirt)": "Greedy", "Zig-zag coverage": "Zig-zag"}
    plot_heatmaps({short[k]: v for k, v in policies.items() if k in short}, cfg, out)


if __name__ == "__main__":
    main()
