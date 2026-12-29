import numpy as np


class RandomAgent:
    """Picks a random free direction."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        return int(self.rng.choice(np.flatnonzero(env.action_mask())))
