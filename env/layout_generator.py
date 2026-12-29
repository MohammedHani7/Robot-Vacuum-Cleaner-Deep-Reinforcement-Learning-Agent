"""Random rooms: furniture (obstacles) and patches of dirt."""
from collections import deque

import numpy as np

# name: (width, height) in cells. Every piece may also be rotated.
FURNITURE = {
    "bed": (2, 3),
    "table": (2, 2),
    "sofa": (3, 1),
    "wardrobe": (2, 1),
    "chair": (1, 1),
    "plant": (1, 1),
}
BIG = ["bed", "table", "sofa"]
SMALL = ["wardrobe", "chair", "plant"]
DIRT_KINDS = ("dust", "crumbs", "stain")
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def reachable_cells(blocked, start):
    """Flood fill over free cells."""
    n = blocked.shape[0]
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and not blocked[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return seen


def generate_layout(rng, size, dirt_range):
    """Return obstacles, dirt (0 = clean, 1..3 = kind), furniture list and start cell.

    Every free cell is reachable from the start, so every room can be fully cleaned.
    """
    obstacles = np.zeros((size, size), dtype=bool)
    furniture = []
    wanted = list(rng.choice(BIG, size=2, replace=False)) + list(rng.choice(SMALL, size=3))
    for name in wanted:
        for _ in range(40):
            w, h = FURNITURE[str(name)]
            if rng.random() < 0.5:
                w, h = h, w
            r = int(rng.integers(0, size - h + 1))
            c = int(rng.integers(0, size - w + 1))
            if obstacles[r:r + h, c:c + w].any():
                continue
            trial = obstacles.copy()
            trial[r:r + h, c:c + w] = True
            free = np.argwhere(~trial)
            if len(reachable_cells(trial, tuple(int(x) for x in free[0]))) != len(free):
                continue  # this piece would split the room
            obstacles = trial
            furniture.append((str(name), r, c, w, h))
            break

    free = [tuple(int(x) for x in cell) for cell in np.argwhere(~obstacles)]
    start = free[int(rng.integers(len(free)))]

    # dirt grows in small patches
    dirt = np.zeros((size, size), dtype=np.int8)
    target = min(int(rng.integers(dirt_range[0], dirt_range[1] + 1)), len(free) - 1)
    count = 0
    while count < target:
        kind = int(rng.integers(1, len(DIRT_KINDS) + 1))
        r, c = free[int(rng.integers(len(free)))]
        for _ in range(int(rng.integers(2, 6))):
            if count >= target:
                break
            if not obstacles[r, c] and dirt[r, c] == 0 and (r, c) != start:
                dirt[r, c] = kind
                count += 1
            dr, dc = NEIGHBOURS[int(rng.integers(4))]
            r = min(max(r + dr, 0), size - 1)
            c = min(max(c + dc, 0), size - 1)
    return obstacles, dirt, furniture, start
