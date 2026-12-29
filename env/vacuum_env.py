"""Gymnasium environment of the robot vacuum cleaner."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .layout_generator import generate_layout

UP, DOWN, LEFT, RIGHT = range(4)
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


class VacuumEnv(gym.Env):
    """The observation is centred on the robot.

    map    : 3 x (2N-1) x (2N-1)  -> obstacles/walls, dirt, already visited cells
    vector : battery left, dirt left, time left, heading (one-hot)
    """

    metadata = {"render_modes": []}

    def __init__(self, env_cfg, reward_cfg):
        self.size = env_cfg["size"]
        self.max_steps = env_cfg["max_steps"]
        self.battery_max = env_cfg["battery"]
        self.move_cost = env_cfg["move_cost"]
        self.turn_cost = env_cfg["turn_cost"]
        self.dirt_range = env_cfg["dirt_range"]
        self.rw = reward_cfg
        self.view = 2 * self.size - 1
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0, 1, (3, self.view, self.view), dtype=np.uint8),
            "vector": spaces.Box(0, 1, (7,), dtype=np.float32),
        })

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "layout" in options:  # a room drawn by hand
            obstacles, dirt, furniture, start = options["layout"]
            self.obstacles, self.dirt = obstacles.copy(), dirt.copy()
            self.furniture, self.pos = list(furniture), tuple(start)
        else:
            self.obstacles, self.dirt, self.furniture, self.pos = generate_layout(
                self.np_random, self.size, self.dirt_range)
        self.visited = np.zeros((self.size, self.size), dtype=bool)
        self.visited[self.pos] = True
        self.heading = UP
        self.battery = self.battery_max
        self.steps = 0
        self.total_dirt = int((self.dirt > 0).sum())
        self.dirt_left = self.total_dirt
        self.collisions = 0
        self.revisits = 0
        self.turns = 0

        # padded maps make the robot-centred crop a simple slice
        big = self.size * 3 - 2
        off = self.size - 1
        self._maps = np.zeros((3, big, big), dtype=np.uint8)
        self._maps[0] = 1  # outside the room is a wall
        self._maps[0, off:off + self.size, off:off + self.size] = self.obstacles
        self._maps[1, off:off + self.size, off:off + self.size] = self.dirt > 0
        self._maps[2, off:off + self.size, off:off + self.size] = self.visited
        return self._obs(), self._info()

    def blocked(self, action):
        r, c = self.pos[0] + MOVES[action][0], self.pos[1] + MOVES[action][1]
        return not (0 <= r < self.size and 0 <= c < self.size) or bool(self.obstacles[r, c])

    def action_mask(self):
        """What the proximity sensors of the robot report: which moves are free."""
        return np.array([not self.blocked(a) for a in range(4)])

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

        if self.blocked(action):
            self.collisions += 1
            reward += self.rw["collision"]
        else:
            self.pos = (self.pos[0] + MOVES[action][0], self.pos[1] + MOVES[action][1])
            if self.dirt[self.pos]:
                self.dirt[self.pos] = 0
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

        terminated = False
        if self.dirt_left == 0:
            reward += self.rw["finish"]
            terminated = True
        elif self.battery <= 0:
            terminated = True
        truncated = not terminated and self.steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, self._info()

    def _obs(self):
        r, c = self.pos
        heading = [0.0] * 4
        heading[self.heading] = 1.0
        vector = np.array([
            self.battery / self.battery_max,
            self.dirt_left / max(self.total_dirt, 1),
            1.0 - self.steps / self.max_steps,
            *heading,
        ], dtype=np.float32)
        return {"map": self._maps[:, r:r + self.view, c:c + self.view].copy(), "vector": vector}

    def _info(self):
        free = int((~self.obstacles).sum())
        return {
            "cleaned": 1.0 - self.dirt_left / max(self.total_dirt, 1),
            "success": float(self.dirt_left == 0),
            "floor_coverage": float(self.visited.sum()) / free,
            "steps": self.steps,
            "energy": self.battery_max - self.battery,
            "collisions": self.collisions,
            "revisit_rate": self.revisits / max(self.steps, 1),
            "turns": self.turns,
        }
