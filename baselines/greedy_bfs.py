"""Shortest-path baselines. They use the full map and a hand-written planner."""
from collections import deque

from env.vacuum_env import MOVES


def first_move(env, is_goal):
    """Breadth-first search: first action of a shortest path to a goal cell."""
    queue = deque([(env.pos, None)])
    seen = {env.pos}
    while queue:
        (r, c), first = queue.popleft()
        if first is not None and is_goal((r, c)):
            return first
        for a, (dr, dc) in enumerate(MOVES):
            nr, nc = r + dr, c + dc
            if (0 <= nr < env.size and 0 <= nc < env.size
                    and not env.obstacles[nr, nc] and (nr, nc) not in seen):
                seen.add((nr, nc))
                queue.append(((nr, nc), a if first is None else first))
    return 0


class GreedyAgent:
    """Always drives to the nearest dirty cell."""

    def act(self, env):
        return first_move(env, lambda cell: env.dirt[cell] > 0)
