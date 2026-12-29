"""DQN with optional Double and Dueling extensions."""
import numpy as np
import torch
from torch import nn

from .q_network import QNetwork


class DQNAgent:
    def __init__(self, view, lr=5e-4, double=True, dueling=True, device="cpu"):
        self.view, self.double, self.dueling = view, double, dueling
        self.device = torch.device(device)
        self.online = QNetwork(view, dueling=dueling).to(self.device)
        self.target = QNetwork(view, dueling=dueling).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

    def _t(self, x):
        return torch.as_tensor(x, device=self.device)

    @torch.no_grad()
    def q_values(self, maps, vectors):
        return self.online(self._t(maps), self._t(vectors)).cpu().numpy()

    def act(self, maps, vectors, epsilon=0.0, rng=None, masks=None):
        """Epsilon-greedy actions for a batch. `masks` forbids blocked moves."""
        q = self.q_values(maps, vectors)
        if masks is not None:
            q = np.where(masks, q, -np.inf)
        actions = q.argmax(axis=1)
        if epsilon > 0:
            explore = rng.random(len(actions)) < epsilon
            actions[explore] = rng.integers(0, q.shape[1], explore.sum())
        return actions

    def learn(self, batch):
        maps, vectors, actions, returns, next_maps, next_vectors, discounts = map(self._t, batch)
        q = self.online(maps, vectors).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_target = self.target(next_maps, next_vectors)
            if self.double:  # online net chooses, target net evaluates
                best = self.online(next_maps, next_vectors).argmax(1, keepdim=True)
                next_q = next_target.gather(1, best).squeeze(1)
            else:
                next_q = next_target.max(1).values
            y = returns + discounts * next_q
        loss = nn.functional.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save({"model": self.online.state_dict(), "view": self.view,
                    "double": self.double, "dueling": self.dueling}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=True)
        agent = cls(ckpt["view"], double=ckpt["double"], dueling=ckpt["dueling"], device=device)
        agent.online.load_state_dict(ckpt["model"])
        agent.online.eval()
        return agent
