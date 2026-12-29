"""A small room the robot has to clean.

Observation, centred on the robot:
    map    : 3 x (2N-1) x (2N-1) uint8  -> walls, dirt, already visited
    vector : 5 floats                   -> battery, dirt left, steps left, heading dx, dy
"""
from collections import deque

import numpy as np

UP, DOWN, LEFT, RIGHT = range(4)
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def reachable_cells(free, start):
    """Breadth-first search over the cells the robot can stand on."""
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES:
            cell = (r + dr, c + dc)
            if cell in free and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return seen


def make_layout(rng, size, dirt_range, furniture):
    """A random room: furniture, dirt, and a start cell that can reach every dirty cell."""
    cells = [(r, c) for r in range(size) for c in range(size)]
    while True:
        blocked = np.zeros((size, size), dtype=bool)
        for r, c in cells:
            if rng.random() < furniture:
                blocked[r, c] = True
        free = {cell for cell in cells if not blocked[cell]}
        if len(free) < size * size * 0.6:
            continue
        start = sorted(free)[0]
        reachable = reachable_cells(free, start)
        floor = sorted(reachable - {start})
        if len(floor) < 6:
            continue
        n_dirt = int(rng.integers(dirt_range[0], dirt_range[1] + 1))
        n_dirt = min(n_dirt, len(floor))
        picks = rng.choice(len(floor), size=n_dirt, replace=False)
        dirt = np.zeros((size, size), dtype=bool)
        for i in picks:
            dirt[floor[i]] = True
        return blocked, dirt, start


class Room:
    """Minimal gym-style environment: reset() and step(action)."""

    def __init__(self, env_cfg, reward_cfg, seed=None):
        self.size = env_cfg["size"]
        self.max_steps = env_cfg["max_steps"]
        self.battery_max = env_cfg["battery"]
        self.move_cost = env_cfg["move_cost"]
        self.turn_cost = env_cfg["turn_cost"]
        self.dirt_range = env_cfg["dirt_range"]
        self.furniture = env_cfg["furniture"]
        self.rw = reward_cfg
        self.view = 2 * self.size - 1
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.blocked, self.dirt, self.pos = make_layout(
            self.rng, self.size, self.dirt_range, self.furniture)
        self.visited = np.zeros((self.size, self.size), dtype=bool)
        self.visited[self.pos] = True
        self.heading = UP
        self.battery = self.battery_max
        self.steps = 0
        self.total_dirt = int(self.dirt.sum())
        self.dirt_left = self.total_dirt
        self.collisions = 0
        self.revisits = 0
        self.turns = 0
        big = self.size * 3 - 2      # padded maps: the crop is always the same size
        off = self.size - 1
        self._maps = np.zeros((3, big, big), dtype=np.uint8)
        self._maps[0] = 1            # outside the room is a wall
        self._maps[0, off:off + self.size, off:off + self.size] = self.blocked
        self._maps[1, off:off + self.size, off:off + self.size] = self.dirt
        self._maps[2, off:off + self.size, off:off + self.size] = self.visited
        return self._obs()

    def blocked_at(self, action):
        r = self.pos[0] + MOVES[action][0]
        c = self.pos[1] + MOVES[action][1]
        return not (0 <= r < self.size and 0 <= c < self.size) or bool(self.blocked[r, c])

    def action_mask(self):
        """What the robot's proximity sensors report: the moves that are free."""
        return np.array([not self.blocked_at(a) for a in range(4)])

    def step(self, action):
        action = int(action)
        self.steps += 1
        reward = self.rw["step"]
        energy = self.move_cost
        if action != self.heading:
            energy += self.turn_cost
            reward += self.rw["turn"]
            self.turns += 1
        self.heading = action
        self.battery = max(0.0, self.battery - energy)

        if self.blocked_at(action):
            self.collisions += 1
            reward += self.rw["collision"]
        else:
            self.pos = (self.pos[0] + MOVES[action][0], self.pos[1] + MOVES[action][1])
            if self.dirt[self.pos]:
                self.dirt[self.pos] = False
                self.dirt_left -= 1
                reward += self.rw["clean"]
            if self.visited[self.pos]:
                self.revisits += 1
                reward += self.rw["revisit"]
            else:
                reward += self.rw["new_cell"]
            self.visited[self.pos] = True
            off = self.size - 1
            self._maps[1, off + self.pos[0], off + self.pos[1]] = 0
            self._maps[2, off + self.pos[0], off + self.pos[1]] = 1

        done = self.dirt_left == 0 or self.battery <= 0 or self.steps >= self.max_steps
        if self.dirt_left == 0:
            reward += self.rw["finish"]
        return self._obs(), float(reward), done, self._info()

    def _obs(self):
        r, c = self.pos
        dr, dc = MOVES[self.heading]
        vector = np.array([
            self.battery / self.battery_max,
            self.dirt_left / max(self.total_dirt, 1),
            1.0 - self.steps / self.max_steps,
            float(dr),
            float(dc),
        ], dtype=np.float32)
        window = self._maps[:, r:r + self.view, c:c + self.view]
        return {"map": window.copy(), "vector": vector}

    def _info(self):
        free = int((~self.blocked).sum())
        return {
            "cleaned": 1.0 - self.dirt_left / max(self.total_dirt, 1),
            "success": float(self.dirt_left == 0),
            "coverage": float(self.visited.sum()) / free,
            "steps": self.steps,
            "energy": self.battery_max - self.battery,
            "turns": self.turns,
            "collisions": self.collisions,
            "revisit_rate": self.revisits / max(self.steps, 1),
        }
