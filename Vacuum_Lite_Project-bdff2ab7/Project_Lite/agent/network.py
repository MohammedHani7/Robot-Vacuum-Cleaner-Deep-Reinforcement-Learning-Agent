"""The Q-network: two small convolution layers, then a short dense head."""
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, view, n_scalars=5, n_actions=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.conv(torch.zeros(1, 3, view, view)).shape[1]
        self.head = nn.Sequential(
            nn.Linear(features + n_scalars, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, maps, vector):
        return self.head(torch.cat([self.conv(maps.float()), vector], dim=1))
