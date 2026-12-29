"""Classic coverage pattern: sweep row by row, ignoring where the dirt is."""
from .greedy_bfs import first_move


class ZigZagAgent:
    def act(self, env):
        for r in range(env.size):
            cols = range(env.size) if r % 2 == 0 else range(env.size - 1, -1, -1)
            for c in cols:
                if not env.obstacles[r, c] and not env.visited[r, c]:
                    return first_move(env, lambda cell: cell == (r, c))
        return 0
