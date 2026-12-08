"""Train the models, tune weighted A* with a GA, run the benchmark, save tables + charts.

    python run_experiments.py
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from maze_ai.learning import LearnedModels, train_models, make_mazes
from maze_ai.optimization import build_instances, genetic_algorithm, hill_climbing, evaluate_params
from maze_ai.evaluation import benchmark, summarize, ALGORITHMS
from maze_ai.maze import generate_maze, DIFFICULTY
from maze_ai.visualize import draw_maze

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/maze_models.joblib"


def main():
    print("== 1) Learning ==")
    models = train_models()
    models.save(MODEL_PATH)

    print("== 2) Optimization (GA / Hill Climbing on training mazes) ==")
    tune_mazes = make_mazes(15, 321_000, sizes=(15, 31, 41, 51))
    inst = build_instances(tune_mazes, models)
    ga = genetic_algorithm(inst, lam=3.0, seed=0)
    hc = hill_climbing(inst, lam=3.0, seed=0)
    print(f"GA: w={ga['w']:.3f} alpha={ga['alpha']:.3f} fitness={ga['fitness']:.4f}")
    print(f"HC: w={hc['w']:.3f} alpha={hc['alpha']:.3f} fitness={hc['fitness']:.4f}")
    params = (ga["w"], ga["alpha"])

    print("== 3) Benchmark on UNSEEN mazes ==")
    df = benchmark(models, params, n_per_level=15)
    df.to_csv(f"{OUT}/benchmark_raw.csv", index=False)
    summ = summarize(df)
    summ.to_csv(f"{OUT}/benchmark_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    with open(f"{OUT}/results.json", "w") as f:
        json.dump(dict(learning=models.metrics,
                       ga=dict(w=ga["w"], alpha=ga["alpha"], fitness=ga["fitness"], evaluations=ga["evaluations"]),
                       hill_climbing=dict(w=hc["w"], alpha=hc["alpha"], fitness=hc["fitness"], evaluations=hc["evaluations"])),
                  f, indent=2)

    # ---- charts -----------------------------------------------------------
    levels = list(DIFFICULTY)
    colors = ["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3", "#a6d854"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, title) in zip(axes, [("nodes_expanded", "Nodes expanded (lower = better)"),
                                       ("cost_vs_optimal", "Path cost / optimal cost"),
                                       ("total_ms", "Total time incl. ML inference (ms)")]):
        width = 0.16
        for k, alg in enumerate(ALGORITHMS):
            vals = [summ[(summ.level == l) & (summ.algorithm == alg)][col].values[0] for l in levels]
            ax.bar(np.arange(3) + (k - 2) * width, vals, width, label=alg, color=colors[k])
        ax.set_xticks(range(3)); ax.set_xticklabels(levels); ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_ylim(0.95, None)
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/comparison.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([h["generation"] for h in ga["history"]], [h["best"] for h in ga["history"]], "o-", label="GA best")
    ax.plot([h["generation"] for h in ga["history"]], [h["mean"] for h in ga["history"]], "s--", label="GA population mean")
    ax.set_xlabel("generation"); ax.set_ylabel("fitness (lower = better)")
    ax.set_title("Genetic Algorithm convergence"); ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/ga_convergence.png", dpi=130); plt.close()

    # predicted vs true cost-to-goal on one unseen maze
    from maze_ai.learning import cost_to_goal
    m = generate_maze(seed=424242, **DIFFICULTY["Medium"])
    d = cost_to_goal(m); p = models.predict_cost_grid(m)
    mask = m.grid > 0
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d[mask], p[mask], s=6, alpha=.5); lim = d[mask].max()
    ax.plot([0, lim], [0, lim], "r--", label="perfect"); ax.set_xlabel("true cost-to-goal")
    ax.set_ylabel("Random Forest prediction"); ax.set_title("Unseen maze: predicted vs true"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/prediction_scatter.png", dpi=130); plt.close()

    # side-by-side search visualisation on one maze
    from maze_ai.evaluation import run_all
    res, _ = run_all(m, models, params)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.4))
    for ax, name in zip(axes, ["BFS", "A* (Manhattan)", "A* (Learned)", "A* (Learned + Optimized)"]):
        draw_maze(m, res[name], ax=ax, title=f"{name}\nexpanded={res[name].expanded}  cost={res[name].cost:.0f}")
    plt.tight_layout(pad=2.0); plt.savefig(f"{OUT}/search_visualization.png", dpi=110); plt.close()
    print("Saved outputs/ ...")


if __name__ == "__main__":
    sys.exit(main())
