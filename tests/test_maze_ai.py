import numpy as np
from maze_ai.maze import generate_maze, DIFFICULTY
from maze_ai.search import bfs, ucs, astar, best_first, manhattan_grid, path_cost
from maze_ai.learning import cost_to_goal


def mazes():
    for k, cfg in DIFFICULTY.items():
        yield generate_maze(seed=5, **cfg)
    yield generate_maze(size=31, kind="obstacles", obstacle_density=0.3, seed=9)


def test_all_mazes_solvable_and_valid_paths():
    for m in mazes():
        for r in (bfs(m), ucs(m), astar(m)):
            assert r.success
            assert r.path[0] == m.start and r.path[-1] == m.goal
            assert all(m.grid[p] > 0 for p in r.path)
            assert all(abs(a[0]-b[0]) + abs(a[1]-b[1]) == 1 for a, b in zip(r.path, r.path[1:]))
            assert np.isclose(r.cost, path_cost(m, r.path))


def test_ucs_and_astar_are_optimal_and_astar_expands_less():
    for m in mazes():
        u, a = ucs(m), astar(m)
        assert np.isclose(u.cost, a.cost)
        assert np.isclose(u.cost, cost_to_goal(m)[m.start])
        assert a.expanded <= u.expanded
        assert bfs(m).cost >= u.cost - 1e-9


def test_manhattan_is_admissible():
    for m in mazes():
        d = cost_to_goal(m)
        ok = np.isfinite(d) & (m.grid > 0)
        assert np.all(manhattan_grid(m)[ok] <= d[ok] + 1e-9)


def test_weighted_astar_still_finds_a_path():
    for m in mazes():
        r = best_first(m, manhattan_grid(m), 3.0)
        assert r.success and r.cost >= ucs(m).cost - 1e-9
