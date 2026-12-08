"""Classical search: BFS, UCS and (weighted) A*."""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
import heapq
import time
import numpy as np
from .maze import Maze


@dataclass
class SearchResult:
    name: str
    success: bool
    path: list = field(default_factory=list)
    cost: float = float("inf")
    expanded: int = 0
    explored: list = field(default_factory=list)  # expansion order (for visualisation)
    time_ms: float = 0.0
    max_frontier: int = 0

    @property
    def steps(self):
        return max(len(self.path) - 1, 0)


def path_cost(maze: Maze, path) -> float:
    return float(sum(maze.grid[r, c] for r, c in path[1:]))


def _reconstruct(parent, goal):
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path[::-1]


def bfs(maze: Maze) -> SearchResult:
    """Breadth-first search: fewest steps, ignores terrain cost."""
    t0 = time.perf_counter()
    parent = {maze.start: None}
    queue = deque([maze.start])
    explored, max_f = [], 1
    while queue:
        max_f = max(max_f, len(queue))
        cur = queue.popleft()
        explored.append(cur)
        if cur == maze.goal:
            path = _reconstruct(parent, cur)
            return SearchResult("BFS", True, path, path_cost(maze, path), len(explored),
                                explored, (time.perf_counter() - t0) * 1e3, max_f)
        for nb in maze.neighbors(*cur):
            if nb not in parent:
                parent[nb] = cur
                queue.append(nb)
    return SearchResult("BFS", False, expanded=len(explored), explored=explored,
                        time_ms=(time.perf_counter() - t0) * 1e3, max_frontier=max_f)


def best_first(maze: Maze, h: np.ndarray | None = None, w: float = 1.0,
               name: str | None = None) -> SearchResult:
    """f(n) = g(n) + w*h(n).  h=None -> UCS (Dijkstra).  h=Manhattan, w=1 -> A*.
    Nodes are re-opened if a cheaper path is found, so inconsistent (learned)
    heuristics are handled correctly."""
    name = name or ("UCS" if h is None else "A*")
    t0 = time.perf_counter()
    g = {maze.start: 0.0}
    parent = {maze.start: None}
    counter = 0
    start_h = 0.0 if h is None else w * h[maze.start]
    heap = [(start_h, counter, maze.start)]
    closed_g = {}
    explored, max_f = [], 1
    while heap:
        max_f = max(max_f, len(heap))
        f, _, cur = heapq.heappop(heap)
        gc = g[cur]
        if cur in closed_g and closed_g[cur] <= gc:
            continue  # stale entry
        closed_g[cur] = gc
        explored.append(cur)
        if cur == maze.goal:
            path = _reconstruct(parent, cur)
            return SearchResult(name, True, path, path_cost(maze, path), len(explored),
                                explored, (time.perf_counter() - t0) * 1e3, max_f)
        for nb in maze.neighbors(*cur):
            ng = gc + maze.grid[nb]
            if ng < g.get(nb, float("inf")):
                g[nb] = ng
                parent[nb] = cur
                counter += 1
                hv = 0.0 if h is None else w * h[nb]
                heapq.heappush(heap, (ng + hv, counter, nb))
    return SearchResult(name, False, expanded=len(explored), explored=explored,
                        time_ms=(time.perf_counter() - t0) * 1e3, max_frontier=max_f)


def manhattan_grid(maze: Maze) -> np.ndarray:
    """Admissible heuristic (every move costs >= 1)."""
    h, w = maze.shape
    rr, cc = np.indices((h, w))
    return (np.abs(rr - maze.goal[0]) + np.abs(cc - maze.goal[1])).astype(float)


def ucs(maze):
    return best_first(maze, None, 1.0, "UCS")


def astar(maze, heuristic=None, w=1.0, name="A* (Manhattan)"):
    return best_first(maze, manhattan_grid(maze) if heuristic is None else heuristic, w, name)
