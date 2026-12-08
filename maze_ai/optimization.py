"""Optimization layer: tune the parameters of a weighted A* search.

    h_mix(n) = alpha * h_manhattan(n) + (1 - alpha) * h_learned(n)
    f(n)     = g(n) + w * h_mix(n)

Genes: w in [1, 5]  (greediness)   and   alpha in [0, 1]  (trust in Manhattan vs ML).
Fitness (lower is better) balances computational effort and path quality:

    fitness = mean(expanded / expanded_UCS)  +  lam * mean(cost / optimal_cost - 1)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .maze import Maze
from .search import best_first, manhattan_grid, ucs

BOUNDS = {"w": (1.0, 5.0), "alpha": (0.0, 1.0)}


@dataclass
class Instance:
    maze: Maze
    h_manh: np.ndarray
    h_ml: np.ndarray
    opt_cost: float
    ucs_expanded: int


def build_instances(mazes, models):
    out = []
    for m in mazes:
        base = ucs(m)
        if not base.success:
            continue
        out.append(Instance(m, manhattan_grid(m), models.predict_cost_grid(m), base.cost, base.expanded))
    return out


def mix_heuristic(h_manh, h_ml, alpha):
    return alpha * h_manh + (1.0 - alpha) * h_ml


def evaluate_params(params, instances, lam=3.0, return_details=False):
    w, alpha = params
    ratios, excess = [], []
    for inst in instances:
        res = best_first(inst.maze, mix_heuristic(inst.h_manh, inst.h_ml, alpha), w, "WA*")
        ratios.append(res.expanded / inst.ucs_expanded)
        excess.append(res.cost / inst.opt_cost - 1.0 if res.success else 10.0)
    fit = float(np.mean(ratios) + lam * np.mean(excess))
    if return_details:
        return fit, float(np.mean(ratios)), float(np.mean(excess))
    return fit


def _clip(p):
    return np.array([np.clip(p[0], *BOUNDS["w"]), np.clip(p[1], *BOUNDS["alpha"])])


def genetic_algorithm(instances, lam=3.0, pop_size=16, generations=12, mutation=0.25,
                      elite=2, seed=0, callback=None):
    """Real-coded GA: tournament selection, blend crossover, Gaussian mutation, elitism."""
    rng = np.random.default_rng(seed)
    lo = np.array([BOUNDS["w"][0], BOUNDS["alpha"][0]])
    hi = np.array([BOUNDS["w"][1], BOUNDS["alpha"][1]])
    pop = lo + rng.random((pop_size, 2)) * (hi - lo)
    pop[0] = [1.0, 1.0]  # seed with plain A* (Manhattan) so the GA can never do worse
    cache = {}

    def fit(p):
        key = tuple(np.round(p, 4))
        if key not in cache:
            cache[key] = evaluate_params(p, instances, lam)
        return cache[key]

    history = []
    for gen in range(generations):
        scores = np.array([fit(p) for p in pop])
        order = np.argsort(scores)
        pop, scores = pop[order], scores[order]
        history.append(dict(generation=gen, best=float(scores[0]), mean=float(scores.mean()),
                            w=float(pop[0][0]), alpha=float(pop[0][1])))
        if callback:
            callback(history[-1])
        nxt = [p.copy() for p in pop[:elite]]
        while len(nxt) < pop_size:
            def pick():
                i = rng.choice(pop_size, 3, replace=False)
                return pop[i[np.argmin(scores[i])]]
            a, b = pick(), pick()
            mix = rng.random(2) * 1.5 - 0.25          # BLX-0.25 blend crossover
            child = a + mix * (b - a)
            if rng.random() < mutation:
                child = child + rng.normal(0, 0.15, 2) * (hi - lo)
            nxt.append(_clip(child))
        pop = np.array(nxt)
    scores = np.array([fit(p) for p in pop])
    best = pop[int(np.argmin(scores))]
    return dict(w=float(best[0]), alpha=float(best[1]), fitness=float(scores.min()),
                history=history, evaluations=len(cache))


def hill_climbing(instances, lam=3.0, restarts=3, iters=25, seed=0):
    """Stochastic hill climbing with random restarts and a shrinking step size."""
    rng = np.random.default_rng(seed)
    best_p, best_f, history, evals = None, np.inf, [], 0
    for r in range(restarts):
        p = np.array([1.0, 1.0]) if r == 0 else _clip([rng.uniform(*BOUNDS["w"]), rng.uniform(*BOUNDS["alpha"])])
        f = evaluate_params(p, instances, lam); evals += 1
        step = np.array([0.8, 0.3])
        for it in range(iters):
            cand = _clip(p + rng.normal(0, 1, 2) * step)
            fc = evaluate_params(cand, instances, lam); evals += 1
            if fc < f:
                p, f = cand, fc
            else:
                step *= 0.92
            history.append(dict(generation=len(history), best=float(min(f, best_f)), mean=float(f),
                                w=float(p[0]), alpha=float(p[1])))
        if f < best_f:
            best_p, best_f = p.copy(), f
    return dict(w=float(best_p[0]), alpha=float(best_p[1]), fitness=float(best_f),
                history=history, evaluations=evals)
