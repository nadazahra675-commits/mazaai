
# AI Maze Solver

Intelligent agent that solves mazes of different layouts, obstacles and movement costs, combining
**Search + Machine Learning + Optimization**, exactly as required in the project brief.

| Requirement (from the brief) | Where it is implemented |
|---|---|
| **Search**: BFS, UCS, A* + efficiency comparison | `maze_ai/search.py`, `maze_ai/evaluation.py` |
| **Learning**: Decision Tree / Random Forest trained on previously solved mazes to predict promising moves / remaining distance | `maze_ai/learning.py` (Random Forest = cost-to-goal, Decision Tree = next move) |
| **Optimization**: Genetic Algorithm or Hill Climbing tuning a weighted A* | `maze_ai/optimization.py` (both implemented) |
| Interactive maze generator + solver, different sizes & obstacle configurations | `app.py` (sidebar) + `maze_ai/maze.py` |
| Visualize explored nodes, selected paths, agent movements | `app.py` tab 1, `maze_ai/visualize.py` |
| Show model prediction accuracy on unseen mazes | `app.py` tab 3 |
| Compare traditional vs learning-guided vs optimized search | `app.py` tab 2, `run_experiments.py` |

## Run

```bash
pip install -r requirements.txt
streamlit run app.py          # interactive app (trains the models automatically on first run)
python run_experiments.py     # full pipeline: train -> optimize -> benchmark -> outputs/
python -m pytest tests        # unit tests
```

## How it works

**Maze model.** Grid; `0` = wall, other values = cost of *entering* the cell (1 normal, 2 / 3 mud, 5 water).
Generators: (a) perfect maze (recursive backtracker) + `braid` loops → several alternative paths,
(b) open field with random obstacles (always solvable). Presets: Easy 15×15, Medium 31×31, Hard 51×51.

**Search.** BFS (fewest steps, ignores terrain cost), UCS (optimal), A* with Manhattan distance (admissible, optimal).
Nodes are re-opened when a cheaper path is found, so inconsistent (learned) heuristics are handled correctly.

**Learning.**
* *Random Forest regressor* predicts the true remaining cost to the goal for every cell
  (features: Manhattan/Euclid distance, wall density of the rectangle between cell and goal,
  local density, terrain cost, ...). Labels come from solved mazes (Dijkstra from the goal).
  It is used as a **learned heuristic**, clipped from below by Manhattan distance (true cost can never be lower).
* *Decision Tree classifier* predicts the most promising next move; it consumes the Random Forest
  estimates of the neighbours (stacking), trained on separate mazes; depth chosen on a validation set.
* Everything is evaluated on **unseen mazes** (different seeds, sizes up to 51×51; training used ≤ 41×41).

**Optimization.** Weighted A*:  `f = g + w · (α·h_manhattan + (1−α)·h_learned)`.
A Genetic Algorithm (tournament selection, blend crossover, Gaussian mutation, elitism) or Hill Climbing
(random restarts, shrinking step) tunes `w` and `α` to minimise
`mean(nodes / nodes_UCS) + λ · mean(cost / optimal − 1)`  → balances path quality and computational effort.

## Results (unseen mazes, 15 per level – see `outputs/`)

Learning on unseen mazes: Random Forest MAE **8.76** vs Manhattan **16.79**, R² **0.81** vs **0.36**;
Decision-Tree next-move accuracy **77.0 %** vs greedy baseline **73.0 %**.

GA result: `w = 1.39`, `α = 0.89`.

| Level | Algorithm | Cost / optimal | Optimal found | Nodes expanded |
|---|---|---|---|---|
| Medium | UCS | 1.000 | 100 % | 448 |
| Medium | A* (Manhattan) | 1.000 | 100 % | 364 |
| Medium | A* (Learned) | 1.065 | 27 % | 230 |
| Medium | **A* (Learned + GA-optimized)** | **1.005** | 80 % | **242** |
| Hard | A* (Manhattan) | 1.000 | 100 % | 1035 |
| Hard | A* (Learned) | 1.011 | 60 % | 799 |
| Hard | **A* (Learned + GA-optimized)** | **1.000** | 93 % | **955** |

(Full tables: `outputs/benchmark_summary.csv`; charts: `outputs/comparison.png`, `ga_convergence.png`,
`prediction_scatter.png`, `search_visualization.png`.)

### Honest observations
* The learned heuristic cuts expanded nodes by ~35 % (Medium) and ~8–23 % (Hard) versus A*-Manhattan, but it is
  **not admissible** → plain learned A* may return slightly sub-optimal paths (up to +6.5 % cost).
  The GA-tuned version recovers almost all of the quality (≤ 0.5 % above optimal on average) while keeping most of the savings.
* **Wall-clock time:** Random-Forest inference (~8–15 ms per maze) costs more than the search itself on these grid sizes,
  so in raw time the classical A* wins here. The benefit of learning is fewer expanded states; it would pay off
  when node expansion is expensive (large state spaces, costly simulators). Both search time and total time
  (incl. inference) are reported.
* Results are averages over 15 mazes per level, so differences of a few percent are within noise.
=======
# mazaai
......
>>>>>>> e151f246a54ffdac722283d5029ed678271a7046
