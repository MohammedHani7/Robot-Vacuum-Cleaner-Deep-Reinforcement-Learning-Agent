"""CNN Q-network, optionally with a dueling head."""
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, view, n_scalars=7, n_actions=4, dueling=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.conv(torch.zeros(1, 3, view, view)).shape[1]
        self.body = nn.Sequential(nn.Linear(features + n_scalars, 256), nn.ReLU())
        self.dueling = dueling
        self.advantage = nn.Linear(256, n_actions)
        if dueling:
            self.value = nn.Linear(256, 1)

    def forward(self, maps, vector):
        h = self.body(torch.cat([self.conv(maps.float()), vector], dim=1))
        adv = self.advantage(h)
        if not self.dueling:
            return adv
        return self.value(h) + adv - adv.mean(dim=1, keepdim=True)
