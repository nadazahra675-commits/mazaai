"""Matplotlib drawing helpers (used by the Streamlit app and the experiment script)."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from .maze import Maze, DIRS

TERRAIN_COLORS = {1: "#ffffff", 2: "#f3e3b5", 3: "#d9b97a", 5: "#7fb6e0"}


def _base_image(maze: Maze):
    H, W = maze.shape
    img = np.ones((H, W, 3))
    from matplotlib.colors import to_rgb
    for r in range(H):
        for c in range(W):
            v = maze.grid[r, c]
            img[r, c] = (0.12, 0.12, 0.15) if v == 0 else to_rgb(TERRAIN_COLORS.get(int(v), "#ffffff"))
    return img


def draw_maze(maze: Maze, result=None, ax=None, title=None, explored_upto=None,
              agent_idx=None, heat=None, arrows=None, show_legend=False):
    """result: SearchResult.  explored_upto: show only first k expansions.
    agent_idx: index along result.path where the agent currently is.
    heat: optional 2-D array drawn as an overlay (e.g. predicted cost).
    arrows: optional grid of predicted move indices (-1 = none)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6.5))
    H, W = maze.shape
    img = _base_image(maze)
    if heat is not None:
        h = np.where(maze.grid > 0, heat, np.nan)
        ax.imshow(img, interpolation="nearest")
        ax.imshow(h, cmap="viridis", alpha=0.55, interpolation="nearest")
    else:
        ax.imshow(img, interpolation="nearest")

    if result is not None and result.explored:
        k = len(result.explored) if explored_upto is None else int(explored_upto)
        seq = list(dict.fromkeys(result.explored[:k]))  # unique, keep order
        if seq:
            rr, cc = zip(*seq)
            order = np.arange(len(seq))
            ax.scatter(cc, rr, c=order, cmap="autumn_r", s=max(4, 900 / max(H, W)),
                       marker="s", alpha=0.75, linewidths=0)
    if result is not None and result.success and result.path:
        pr, pc = zip(*result.path)
        ax.plot(pc, pr, "-", color="#d62728", lw=max(1.2, 40 / max(H, W)), solid_capstyle="round")
    if arrows is not None:
        step = max(1, H // 25)
        for r in range(0, H, step):
            for c in range(0, W, step):
                a = arrows[r, c]
                if a >= 0 and maze.grid[r, c] > 0:
                    dr, dc = DIRS[a]
                    ax.arrow(c, r, dc * 0.35, dr * 0.35, head_width=0.25, color="#1f4e79", length_includes_head=True)
    if agent_idx is not None and result is not None and result.path:
        ar, ac = result.path[min(agent_idx, len(result.path) - 1)]
        ax.scatter([ac], [ar], s=max(60, 1500 / max(H, W)), c="#1f77b4", edgecolors="white", zorder=5, marker="o")
    ax.scatter([maze.start[1]], [maze.start[0]], s=max(50, 1200 / max(H, W)), c="#2ca02c", marker="s", zorder=4, edgecolors="k")
    ax.scatter([maze.goal[1]], [maze.goal[0]], s=max(80, 1800 / max(H, W)), c="#ffd700", marker="*", zorder=4, edgecolors="k")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)
    return ax
