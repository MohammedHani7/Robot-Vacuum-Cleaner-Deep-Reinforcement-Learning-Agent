"""Three simple policies to measure the learned one against."""
from collections import deque

import numpy as np

from env.room import MOVES


def bfs_first_move(env, is_goal):
    """Breadth-first search from the robot; return the first cell on the way to a goal."""
    start = env.pos
    seen = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell != start and is_goal(cell):
            path = [cell]
            while seen[path[-1]] is not None:
                path.append(seen[path[-1]])
            return path[-2]
        for dr, dc in MOVES:
            nxt = (cell[0] + dr, cell[1] + dc)
            if (0 <= nxt[0] < env.size and 0 <= nxt[1] < env.size
                    and not env.blocked[nxt] and nxt not in seen):
                seen[nxt] = cell
                queue.append(nxt)
    return None


def action_towards(env, cell):
    for action, (dr, dc) in enumerate(MOVES):
        if (env.pos[0] + dr, env.pos[1] + dc) == cell:
            return action
    return 0


class RandomAgent:
    """Picks any free move at random."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        free = [a for a in range(4) if not env.blocked_at(a)]
        return int(self.rng.choice(free)) if free else 0


class SnakeAgent:
    """A fixed coverage plan: walk every cell in a snake order, wherever the dirt is."""

    def act(self, env):
        order = [(r, c if r % 2 == 0 else env.size - 1 - c)
                 for r in range(env.size) for c in range(env.size)]
        target = next((cell for cell in order
                       if not env.blocked[cell] and not env.visited[cell]), None)
        if target is None:
            return 0
        step = bfs_first_move(env, lambda cell: cell == target)
        return action_towards(env, step) if step else 0


class GreedyAgent:
    """Walks to the nearest dirty cell, found with breadth-first search."""

    def act(self, env):
        step = bfs_first_move(env, lambda cell: env.dirt[cell])
        return action_towards(env, step) if step else 0
