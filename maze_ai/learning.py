"""Machine-learning layer.

1. RandomForestRegressor  -> estimates the remaining cost-to-goal of every cell
   (a *learned heuristic*), trained on previously solved mazes.
2. DecisionTreeClassifier -> predicts the most promising next move.

Both are evaluated on UNSEEN mazes (different seeds and sizes).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import heapq
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

from .maze import Maze, generate_maze, DIRS, DIR_NAMES
from .search import manhattan_grid


# --------------------------------------------------------------------------- #
# Ground truth ("previously solved mazes")
# --------------------------------------------------------------------------- #
def cost_to_goal(maze: Maze) -> np.ndarray:
    """Exact remaining cost from every cell (Dijkstra from the goal). inf if unreachable."""
    h, w = maze.shape
    d = np.full((h, w), np.inf)
    d[maze.goal] = 0.0
    heap = [(0.0, maze.goal)]
    while heap:
        dv, v = heapq.heappop(heap)
        if dv > d[v]:
            continue
        for u in maze.neighbors(*v):
            nd = dv + maze.grid[v]  # moving u -> v costs grid[v]
            if nd < d[u]:
                d[u] = nd
                heapq.heappush(heap, (nd, u))
    return d


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def _integral(a):
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _box_sum(ii, r0, r1, c0, c1):
    """Inclusive box sums using an integral image (vectorised)."""
    return ii[r1 + 1, c1 + 1] - ii[r0, c1 + 1] - ii[r1 + 1, c0] + ii[r0, c0]


def cell_features(maze: Maze) -> np.ndarray:
    """Feature tensor [H, W, F] (computed for every cell, walls included)."""
    H, W = maze.shape
    g = maze.grid
    gr, gc = maze.goal
    rr, cc = np.indices((H, W))
    manh = manhattan_grid(maze)
    wall = (g == 0).astype(float)
    ii_wall = _integral(wall)
    ii_cost = _integral(np.where(g > 0, g, 0).astype(float))

    # wall density of the rectangle between the cell and the goal
    r0, r1 = np.minimum(rr, gr), np.maximum(rr, gr)
    c0, c1 = np.minimum(cc, gc), np.maximum(cc, gc)
    area = (r1 - r0 + 1) * (c1 - c0 + 1)
    rect_wall = _box_sum(ii_wall, r0, r1, c0, c1) / area
    rect_cost = _box_sum(ii_cost, r0, r1, c0, c1) / np.maximum(area - _box_sum(ii_wall, r0, r1, c0, c1), 1)

    # local 5x5 wall density
    r0l, r1l = np.clip(rr - 2, 0, H - 1), np.clip(rr + 2, 0, H - 1)
    c0l, c1l = np.clip(cc - 2, 0, W - 1), np.clip(cc + 2, 0, W - 1)
    local_wall = _box_sum(ii_wall, r0l, r1l, c0l, c1l) / ((r1l - r0l + 1) * (c1l - c0l + 1))

    # open neighbours / neighbour costs
    padded = np.pad(g, 1)
    n_open = sum((padded[1 + dr:1 + dr + H, 1 + dc:1 + dc + W] > 0).astype(float) for dr, dc in DIRS)

    feats = [
        manh,
        np.abs(rr - gr), np.abs(cc - gc),
        np.hypot(rr - gr, cc - gc),
        g.astype(float),
        n_open,
        local_wall,
        rect_wall,
        rect_cost,
        np.full((H, W), H, dtype=float),            # maze size
        rr / H, cc / W,
    ]
    return np.stack(feats, axis=-1)


FEATURE_NAMES = ["manhattan", "|dr|", "|dc|", "euclid", "cell_cost", "open_neighbors",
                 "local_wall_density", "rect_wall_density", "rect_avg_cost", "maze_size",
                 "row_frac", "col_frac"]


PER_DIR = 7  # open, cost, d_manh, nb_open, nb_wall, score, rel_score


def move_features(maze: Maze, base: np.ndarray, pred: np.ndarray, r: int, c: int) -> np.ndarray:
    """Per-direction info appended to the cell features (for next-move prediction).
    `pred` is the learned cost-to-goal grid (Random Forest), so the tree learns a
    policy on top of the learned value estimate (stacking)."""
    manh = base[..., 0]
    scores = []
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        scores.append(maze.grid[nr, nc] + pred[nr, nc] if maze.is_open(nr, nc) else 1e3)
    best = min(scores)
    out = []
    for i, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if maze.is_open(nr, nc):
            out += [1.0, maze.grid[nr, nc], manh[nr, nc] - manh[r, c], base[nr, nc, 5],
                    base[nr, nc, 6], scores[i], scores[i] - best]
        else:
            out += [0.0, 0.0, 0.0, 0.0, 0.0, 1e3, 1e3]
    return np.concatenate([base[r, c], out])


MOVE_FEATURE_NAMES = FEATURE_NAMES + [f"{d}_{n}" for d in DIR_NAMES
                                      for n in ("open", "cost", "d_manh", "nb_open", "nb_wall",
                                                "score", "rel_score")]


def best_moves(maze: Maze, d: np.ndarray, r: int, c: int):
    """Set of optimal directions (indices) from cell (r, c)."""
    vals = []
    for i, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        vals.append(maze.grid[nr, nc] + d[nr, nc] if maze.is_open(nr, nc) else np.inf)
    best = min(vals)
    return {i for i, v in enumerate(vals) if np.isclose(v, best)}, int(np.argmin(vals))


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
def random_config(rng: np.random.Generator, sizes=(15, 21, 31, 41)):
    kind = "maze" if rng.random() < 0.7 else "obstacles"
    return dict(size=int(rng.choice(sizes)), kind=kind,
                braid=float(rng.uniform(0.0, 0.35)), terrain=float(rng.uniform(0.0, 0.35)),
                obstacle_density=float(rng.uniform(0.15, 0.35)))


def make_mazes(n, seed0, sizes=(15, 21, 31, 41)):
    rng = np.random.default_rng(seed0)
    return [generate_maze(seed=seed0 + 1 + i, **random_config(rng, sizes)) for i in range(n)]


def regression_dataset(mazes):
    X, y = [], []
    for m in mazes:
        d = cost_to_goal(m)
        F = cell_features(m)
        mask = np.isfinite(d) & (m.grid > 0)
        X.append(F[mask])
        y.append(d[mask])
    return np.vstack(X), np.concatenate(y)


def move_dataset(mazes, reg, max_per_maze=400, seed=0):
    rng = np.random.default_rng(seed)
    X, y, ties = [], [], []
    for m in mazes:
        d = cost_to_goal(m)
        F = cell_features(m)
        pred = _predict_grid(reg, m, F)
        cells = [(r, c) for r, c in zip(*np.nonzero((m.grid > 0) & np.isfinite(d)))
                 if (r, c) != m.goal]
        if len(cells) > max_per_maze:
            idx = rng.choice(len(cells), max_per_maze, replace=False)
            cells = [cells[i] for i in idx]
        for r, c in cells:
            opt, arg = best_moves(m, d, r, c)
            X.append(move_features(m, F, pred, r, c))
            y.append(arg)
            ties.append(opt)
    return np.array(X), np.array(y), ties


def _predict_grid(reg, maze, F=None, raw=False):
    F = cell_features(maze) if F is None else F
    H, W, nf = F.shape
    pred = np.zeros((H, W))
    mask = maze.grid > 0                       # walls are never visited: skip them
    pred[mask] = reg.predict(F[mask])
    if not raw:
        pred[mask] = np.maximum(pred[mask], F[..., 0][mask])
    return pred


# --------------------------------------------------------------------------- #
# Model bundle
# --------------------------------------------------------------------------- #
@dataclass
class LearnedModels:
    regressor: RandomForestRegressor
    classifier: DecisionTreeClassifier
    metrics: dict = field(default_factory=dict)

    # -- learned heuristic ---------------------------------------------------
    def predict_cost_grid(self, maze: Maze, raw=False) -> np.ndarray:
        """Predicted remaining cost for every cell. Because the true cost can never be
        smaller than the Manhattan distance, predictions are clipped from below by it."""
        return _predict_grid(self.regressor, maze, raw=raw)

    # -- learned move policy ---------------------------------------------------
    def predict_move(self, maze: Maze, r: int, c: int) -> int:
        F = cell_features(maze)
        pred = _predict_grid(self.regressor, maze, F)
        return int(self.classifier.predict(move_features(maze, F, pred, r, c)[None])[0])

    def predict_move_grid(self, maze: Maze) -> np.ndarray:
        F = cell_features(maze)
        pred = _predict_grid(self.regressor, maze, F)
        out = -np.ones(maze.shape, dtype=int)
        cells = list(zip(*np.nonzero(maze.grid > 0)))
        X = np.array([move_features(maze, F, pred, r, c) for r, c in cells])
        pred = self.classifier.predict(X)
        for (r, c), p in zip(cells, pred):
            out[r, c] = p
        return out

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def train_models(n_train=60, n_test=20, seed=7, verbose=True) -> LearnedModels:
    train = make_mazes(n_train, seed)
    # unseen mazes: other seeds AND larger sizes than were used in training
    test = make_mazes(n_test, 900_000, sizes=(15, 31, 41, 51))

    Xr, yr = regression_dataset(train)
    Xt, yt = regression_dataset(test)
    reg = RandomForestRegressor(n_estimators=80, max_depth=18, min_samples_leaf=3,
                                n_jobs=-1, random_state=seed).fit(Xr, yr)
    pred = reg.predict(Xt)
    pred_clip = np.maximum(pred, Xt[:, 0])
    manh_mae = mean_absolute_error(yt, Xt[:, 0])
    rel = lambda p: float(np.mean(np.abs(p - yt) / np.maximum(yt, 1)))
    reg_metrics = dict(
        mae=float(mean_absolute_error(yt, pred)),
        mae_clipped=float(mean_absolute_error(yt, pred_clip)),
        mae_manhattan=float(manh_mae),
        r2=float(r2_score(yt, pred)),
        r2_manhattan=float(r2_score(yt, Xt[:, 0])),
        mape=rel(pred), mape_manhattan=rel(Xt[:, 0]),
        overestimate_rate=float(np.mean(pred_clip > yt + 1e-9)),
        n_train_cells=int(len(yr)), n_test_cells=int(len(yt)),
        importances=dict(zip(FEATURE_NAMES, map(float, reg.feature_importances_))),
    )

    # the move classifier is trained on separate mazes so that the Random Forest
    # predictions it consumes are genuinely out-of-sample
    train2 = make_mazes(max(n_train // 2, 10), seed + 5000)
    Xm, ym, _ = move_dataset(train2, reg, seed=seed)
    Xmt, ymt, ties_t = move_dataset(test, reg, seed=seed + 1)
    # depth is chosen on a separate validation set (never on the unseen test mazes)
    val = make_mazes(15, 777_000)
    Xv, yv, ties_v = move_dataset(val, reg, seed=seed + 2)
    best_depth, best_val, clf = None, -1.0, None
    for depth in (3, 4, 5, 6, 8, 10):
        cand = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5,
                                      random_state=seed).fit(Xm, ym)
        va = float(np.mean([p in t for p, t in zip(cand.predict(Xv), ties_v)]))
        if va > best_val:
            best_depth, best_val, clf = depth, va, cand
    pm = clf.predict(Xmt)
    acc = float(np.mean([p in t for p, t in zip(pm, ties_t)]))
    # baseline: greedy "move that reduces Manhattan distance the most among open cells"
    base = []
    for x, t in zip(Xmt, ties_t):
        nf = len(FEATURE_NAMES)
        best, bi = np.inf, 0
        for i in range(4):
            o, cst, dm = x[nf + PER_DIR * i: nf + PER_DIR * i + 3]
            v = dm if o else np.inf
            if v < best:
                best, bi = v, i
        base.append(bi in t)
    clf_metrics = dict(accuracy=acc, max_depth=best_depth, val_accuracy=best_val, baseline_accuracy=float(np.mean(base)),
                       n_train=int(len(ym)), n_test=int(len(ymt)))

    models = LearnedModels(reg, clf, dict(regression=reg_metrics, move=clf_metrics,
                                          n_train_mazes=n_train, n_test_mazes=n_test))
    if verbose:
        print(f"[RF]  MAE={reg_metrics['mae']:.2f} (Manhattan {manh_mae:.2f})  "
              f"R2={reg_metrics['r2']:.3f} (Manhattan {reg_metrics['r2_manhattan']:.3f})")
        print(f"[DT]  depth={best_depth} next-move accuracy={acc:.3f} (greedy baseline {clf_metrics['baseline_accuracy']:.3f})")
    return models
