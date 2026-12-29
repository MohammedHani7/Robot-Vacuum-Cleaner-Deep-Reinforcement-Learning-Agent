"""The report shown when a room is finished: which model did best?"""
import csv

import numpy as np
import pygame

from utils.common import ROOT, make_env
from utils.rooms import load_room


def play(cfg, policy, layout):
    """Run one episode without drawing and return its info dictionary."""
    env = make_env(cfg)
    obs, info = env.reset(seed=0, options={"layout": layout})
    done = False
    while not done:
        choice = policy(env, obs)
        obs, _, terminated, truncated, info = env.step(choice[0] if isinstance(choice, tuple) else choice)
        done = terminated or truncated
    return info


def ranking(results):
    """Names of the best: most dirt cleaned, then fewest steps, then least energy."""
    score = {name: (-round(r["cleaned"], 3), round(r["steps"], 1), round(r["energy"], 1)) for name, r in results.items()}
    best = min(score.values())
    return [name for name, s in score.items() if s == best]


def overall():
    """One line from the big evaluation on 500 rooms (results/table.csv), which decides between close scores."""
    path = ROOT / "results" / "table.csv"
    if not path.exists():
        return ""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Agent"] in ("DQN", "Double DQN", "Dueling Double DQN")]
    best = max(rows, key=lambda r: (float(r["Dirt cleaned"].rstrip("%")), -float(r["Steps"])))
    return f"Best on 500 test rooms: {best['Agent']} ({best['Dirt cleaned']}, {best['Steps']} steps)"


def build(cfg, policies, rooms, number, you=None):
    """Sections of the report: this room, and the average over all saved rooms."""
    layouts = [load_room(path) for path in rooms]
    runs = {name: [play(cfg, policy, layout) for layout in layouts] for name, policy in policies.items()}
    this = {name: r[number - 1] for name, r in runs.items()}
    if you:
        this = {"You": you, **this}
    average = {name: {k: float(np.mean([x[k] for x in r])) for k in ("cleaned", "steps", "energy")}
               for name, r in runs.items()}
    return [(f"This room ({number})", this), (f"All {len(rooms)} rooms (average)", average)]


def draw(screen, sections, titles):
    white, grey, blue, green = (240, 244, 250), (146, 156, 172), (90, 184, 240), (110, 214, 110)
    big, mid, small = (pygame.font.Font(None, s) for s in (44, 30, 24))
    card = pygame.Rect(48, 70, 620, 576)
    pygame.draw.rect(screen, (22, 28, 42), card, border_radius=18)
    pygame.draw.rect(screen, blue, card, 3, border_radius=18)

    def text(value, font, color, x, y):
        screen.blit(font.render(value, True, color), (x, y))

    name_of = lambda n: titles.get(n, n)
    text("Report: which is best?", big, white, card.x + 30, card.y + 24)
    y = card.y + 84
    for heading, results in sections:
        text(heading, mid, blue, card.x + 30, y)
        for x, label in ((250, "Cleaned"), (380, "Steps"), (490, "Energy")):
            text(label, small, grey, card.x + x, y + 4)
        y += 36
        best = ranking(results)
        for name, r in results.items():
            color = green if name in best else white
            if name in best:
                pygame.draw.rect(screen, (34, 52, 48), (card.x + 18, y - 6, card.w - 36, 30), border_radius=8)
            text(name_of(name), mid, color, card.x + 30, y)
            text(f"{r['cleaned']:.0%}", mid, color, card.x + 250, y)
            text(f"{r['steps']:.0f}", mid, color, card.x + 380, y)
            text(f"{r['energy']:.0f}", mid, color, card.x + 490, y)
            y += 34
        text("Best: " + " and ".join(name_of(n) for n in best), mid, green, card.x + 30, y + 4)
        y += 56
    text(overall(), mid, white, card.x + 30, card.bottom - 76)
    text("Click anywhere to close", small, grey, card.x + 30, card.bottom - 34)
