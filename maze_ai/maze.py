"""Maze representation and generators (sizes, loops, obstacles, terrain costs)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right
DIR_NAMES = ("Up", "Down", "Left", "Right")

DIFFICULTY = {
    "Easy":   dict(size=15, kind="maze", braid=0.30, terrain=0.10),
    "Medium": dict(size=31, kind="maze", braid=0.12, terrain=0.20),
    "Hard":   dict(size=51, kind="maze", braid=0.06, terrain=0.30),
}


@dataclass
class Maze:
    """grid[r, c] == 0 -> wall, otherwise the cost of ENTERING that cell (>=1)."""
    grid: np.ndarray
    start: tuple
    goal: tuple

    @property
    def shape(self):
        return self.grid.shape

    def is_open(self, r, c):
        h, w = self.grid.shape
        return 0 <= r < h and 0 <= c < w and self.grid[r, c] > 0

    def neighbors(self, r, c):
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if self.is_open(nr, nc):
                yield nr, nc


def _carve_perfect_maze(n, rng):
    grid = np.zeros((n, n), dtype=np.int32)
    grid[1, 1] = 1
    stack = [(1, 1)]
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 0 < nr < n - 1 and 0 < nc < n - 1 and grid[nr, nc] == 0:
                options.append((nr, nc, dr, dc))
        if options:
            nr, nc, dr, dc = options[rng.integers(len(options))]
            grid[r + dr // 2, c + dc // 2] = 1
            grid[nr, nc] = 1
            stack.append((nr, nc))
        else:
            stack.pop()
    return grid


def _braid(grid, prob, rng):
    """Knock down some walls to create loops (several alternative paths)."""
    n = grid.shape[0]
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            if grid[r, c] != 0:
                continue
            horiz = r % 2 == 1 and c % 2 == 0 and grid[r, c - 1] and grid[r, c + 1]
            vert = r % 2 == 0 and c % 2 == 1 and grid[r - 1, c] and grid[r + 1, c]
            if (horiz or vert) and rng.random() < prob:
                grid[r, c] = 1


def _reachable(grid, start, goal):
    h, w = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    seen[start] = True
    stack = [start]
    while stack:
        r, c = stack.pop()
        if (r, c) == goal:
            return True
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] > 0 and not seen[nr, nc]:
                seen[nr, nc] = True
                stack.append((nr, nc))
    return False


def generate_maze(size=31, kind="maze", braid=0.1, terrain=0.15,
                  obstacle_density=0.25, seed=None) -> Maze:
    """kind = 'maze'      : perfect maze + loops (braid)
       kind = 'obstacles' : open field with random obstacles
       terrain            : probability that an open cell is costly (mud/water)."""
    rng = np.random.default_rng(seed)
    n = max(int(size) | 1, 7)  # force odd
    start, goal = (1, 1), (n - 2, n - 2)

    if kind == "obstacles":
        density = obstacle_density
        grid = None
        for _ in range(60):
            grid = np.ones((n, n), dtype=np.int32)
            grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 0
            grid[rng.random((n, n)) < density] = 0
            grid[start] = grid[goal] = 1
            if _reachable(grid, start, goal):
                break
            density *= 0.95
        else:  # fallback: guaranteed solvable open field
            grid = np.ones((n, n), dtype=np.int32)
            grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 0
    else:
        grid = _carve_perfect_maze(n, rng)
        _braid(grid, braid, rng)

    if terrain > 0:
        costs = rng.choice([2, 3, 5], size=grid.shape, p=[0.5, 0.3, 0.2])
        mask = (grid > 0) & (rng.random(grid.shape) < terrain)
        grid[mask] = costs[mask]
    grid[start] = grid[goal] = 1
    return Maze(grid=grid, start=start, goal=goal)
