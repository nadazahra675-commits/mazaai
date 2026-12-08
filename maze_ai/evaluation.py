"""Benchmark: traditional search vs learning-guided vs learning-guided + optimized."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from .maze import Maze, generate_maze, DIFFICULTY
from .search import bfs, ucs, astar, best_first, manhattan_grid
from .optimization import mix_heuristic

ALGORITHMS = ["BFS", "UCS", "A* (Manhattan)", "A* (Learned)", "A* (Learned + Optimized)"]


def run_all(maze: Maze, models=None, params=None, include=ALGORITHMS):
    """Run every algorithm on one maze. Returns {name: SearchResult} and the ML overhead (ms)."""
    out, overhead = {}, 0.0
    h_m = manhattan_grid(maze)
    if "BFS" in include:
        out["BFS"] = bfs(maze)
    if "UCS" in include:
        out["UCS"] = ucs(maze)
    if "A* (Manhattan)" in include:
        out["A* (Manhattan)"] = astar(maze, h_m, 1.0, "A* (Manhattan)")
    if models is not None and ("A* (Learned)" in include or "A* (Learned + Optimized)" in include):
        t0 = time.perf_counter()
        h_ml = models.predict_cost_grid(maze)
        overhead = (time.perf_counter() - t0) * 1e3
        if "A* (Learned)" in include:
            out["A* (Learned)"] = best_first(maze, h_ml, 1.0, "A* (Learned)")
        if "A* (Learned + Optimized)" in include and params is not None:
            w, alpha = params
            out["A* (Learned + Optimized)"] = best_first(
                maze, mix_heuristic(h_m, h_ml, alpha), w, "A* (Learned + Optimized)")
    return out, overhead


def benchmark(models, params, n_per_level=15, seed0=2_000_000, levels=None):
    """Per-maze rows for every difficulty level (unseen mazes)."""
    rows = []
    levels = levels or DIFFICULTY
    for li, (level, cfg) in enumerate(levels.items()):
        for i in range(n_per_level):
            maze = generate_maze(seed=seed0 + li * 1000 + i, **cfg)
            results, overhead = run_all(maze, models, params)
            opt = results["UCS"].cost
            for name, r in results.items():
                is_ml = "Learned" in name
                rows.append(dict(
                    level=level, size=maze.shape[0], maze_id=i, algorithm=name,
                    success=bool(r.success), cost=r.cost, optimal_cost=opt,
                    cost_ratio=r.cost / opt if r.success else np.nan,
                    expanded=r.expanded, steps=r.steps,
                    search_time_ms=r.time_ms,
                    total_time_ms=r.time_ms + (overhead if is_ml else 0.0),
                ))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["level", "algorithm"], sort=False)
    s = g.agg(success_rate=("success", "mean"),
              avg_cost=("cost", "mean"),
              cost_vs_optimal=("cost_ratio", "mean"),
              optimal_found=("cost_ratio", lambda x: float(np.mean(np.isclose(x, 1.0)))),
              nodes_expanded=("expanded", "mean"),
              search_ms=("search_time_ms", "mean"),
              total_ms=("total_time_ms", "mean")).reset_index()
    return s
