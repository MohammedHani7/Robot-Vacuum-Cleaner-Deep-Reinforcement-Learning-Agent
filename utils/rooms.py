"""Saved test rooms: furniture, dirt and start position in small JSON files."""
import json

import numpy as np

from .common import ROOT

FOLDER = ROOT / "test_rooms"


def load_room(path):
    """Return (obstacles, dirt, furniture, start), the layout format of the environment."""
    data = json.loads(path.read_text(encoding="utf-8"))
    obstacles = np.zeros((data["size"], data["size"]), dtype=bool)
    dirt = np.zeros((data["size"], data["size"]), dtype=np.int8)
    for _, r, c, w, h in data["furniture"]:
        obstacles[r:r + h, c:c + w] = True
    for r, c, kind in data["dirt"]:
        dirt[r, c] = kind
    return obstacles, dirt, [tuple(f) for f in data["furniture"]], tuple(data["start"])


def room_files():
    return sorted(FOLDER.glob("room_*.json"))
