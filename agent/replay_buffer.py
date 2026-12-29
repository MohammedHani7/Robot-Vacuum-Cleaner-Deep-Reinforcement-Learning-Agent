"""Ring buffer of n-step transitions stored in NumPy arrays."""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, view, n_scalars=7):
        self.capacity = capacity
        self.maps = np.zeros((capacity, 3, view, view), dtype=np.uint8)
        self.next_maps = np.zeros_like(self.maps)
        self.vectors = np.zeros((capacity, n_scalars), dtype=np.float32)
        self.next_vectors = np.zeros_like(self.vectors)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)  # gamma^n, 0 if terminal
        self.pos = 0
        self.size = 0

    def push(self, obs, action, ret, next_obs, discount):
        i = self.pos
        self.maps[i], self.vectors[i] = obs["map"], obs["vector"]
        self.next_maps[i], self.next_vectors[i] = next_obs["map"], next_obs["vector"]
        self.actions[i], self.returns[i], self.discounts[i] = action, ret, discount
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        i = rng.integers(0, self.size, batch_size)
        return (self.maps[i], self.vectors[i], self.actions[i], self.returns[i],
                self.next_maps[i], self.next_vectors[i], self.discounts[i])
