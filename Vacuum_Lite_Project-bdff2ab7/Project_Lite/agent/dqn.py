"""The agent: epsilon-greedy actions and one gradient step of DQN (or Double DQN)."""
import numpy as np
import torch
from torch import nn

from .network import QNetwork


class ReplayBuffer:
    """Fixed-size memory of transitions, sampled uniformly."""

    def __init__(self, capacity, view, n_scalars=5):
        self.capacity = capacity
        self.maps = np.zeros((capacity, 3, view, view), dtype=np.uint8)
        self.vectors = np.zeros((capacity, n_scalars), dtype=np.float32)
        self.next_maps = np.zeros((capacity, 3, view, view), dtype=np.uint8)
        self.next_vectors = np.zeros((capacity, n_scalars), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.head = 0

    def push(self, obs, action, reward, next_obs, done):
        i = self.head
        self.maps[i] = obs["map"]
        self.vectors[i] = obs["vector"]
        self.next_maps[i] = next_obs["map"]
        self.next_vectors[i] = next_obs["vector"]
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.head = (self.head + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (self.maps[idx], self.vectors[idx], self.actions[idx], self.rewards[idx],
                self.next_maps[idx], self.next_vectors[idx], self.dones[idx])


class DQN:
    def __init__(self, view, lr=5e-4, gamma=0.99, double=True, device="cpu"):
        self.view = view
        self.gamma = gamma
        self.double = double
        self.device = torch.device(device)
        self.online = QNetwork(view).to(self.device)
        self.target = QNetwork(view).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

    def _t(self, x):
        return torch.as_tensor(x, device=self.device)

    @torch.no_grad()
    def q_values(self, maps, vectors):
        return self.online(self._t(maps), self._t(vectors)).cpu().numpy()

    def act(self, maps, vectors, epsilon=0.0, rng=None, masks=None):
        """epsilon-greedy over a batch; `masks` forbids the blocked moves."""
        q = self.q_values(maps, vectors)
        if masks is not None:
            q = np.where(masks, q, -np.inf)
        actions = q.argmax(axis=1)
        if epsilon > 0:
            explore = rng.random(len(actions)) < epsilon
            actions[explore] = rng.integers(0, q.shape[1], explore.sum())
        return actions

    def learn(self, batch):
        maps, vectors, actions, rewards, next_maps, next_vectors, dones = map(self._t, batch)
        q = self.online(maps, vectors).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_target = self.target(next_maps, next_vectors)
            if self.double:            # the online net chooses, the target net scores
                best = self.online(next_maps, next_vectors).argmax(1, keepdim=True)
                next_q = next_target.gather(1, best).squeeze(1)
            else:
                next_q = next_target.max(1).values
            y = rewards + self.gamma * (1.0 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save({"model": self.online.state_dict(), "view": self.view, "double": self.double}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(ckpt["view"], double=ckpt["double"], device=device)
        agent.online.load_state_dict(ckpt["model"])
        agent.online.eval()
        return agent
