"""AI Maze Solver - interactive app.     Run:  streamlit run app.py"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from maze_ai.maze import generate_maze, DIFFICULTY
from maze_ai.search import path_cost
from maze_ai.learning import (LearnedModels, train_models, make_mazes, cost_to_goal,
                              FEATURE_NAMES)
from maze_ai.optimization import (build_instances, genetic_algorithm, hill_climbing,
                                  mix_heuristic)
from maze_ai.evaluation import run_all, benchmark, summarize, ALGORITHMS
from maze_ai.visualize import draw_maze

MODEL_PATH = "models/maze_models.joblib"
st.set_page_config(page_title="AI Maze Solver", page_icon="🧭", layout="wide")


# ----------------------------------------------------------------- cached resources

@st.cache_resource(show_spinner="Loading or training the learning models ...")
def get_models(force=False):
    if os.path.exists(MODEL_PATH) and not force:
        try:
            return LearnedModels.load(MODEL_PATH)
        except Exception as e:
            print(f"Could not load saved models: {e}")
            st.warning("Saved models are incompatible. Training new models...")

    m = train_models(verbose=False)
    os.makedirs("models", exist_ok=True)
    m.save(MODEL_PATH)
    return m



models = get_models()
if "params" not in st.session_state:
    st.session_state.params = (1.39, 0.89)   # default GA result, can be re-tuned in tab 4
    st.session_state.ga_history = None

# ----------------------------------------------------------------- sidebar: maze generator
st.sidebar.title("🧭 Maze generator")
preset = st.sidebar.selectbox("Difficulty preset", ["Custom"] + list(DIFFICULTY), index=2)
cfg = DIFFICULTY.get(preset, dict(size=31, kind="maze", braid=0.1, terrain=0.2))
kind = st.sidebar.radio("Layout", ["maze", "obstacles"],
                        index=0 if cfg["kind"] == "maze" else 1,
                        format_func=lambda k: "Maze (corridors + loops)" if k == "maze" else "Open field with obstacles",
                        disabled=preset != "Custom")
size = st.sidebar.slider("Size (cells)", 11, 71, cfg["size"], 2, disabled=preset != "Custom")
if kind == "maze":
    braid = st.sidebar.slider("Extra loops (alternative paths)", 0.0, 0.5, float(cfg.get("braid", 0.1)), 0.01,
                              disabled=preset != "Custom")
    density = 0.25
else:
    density = st.sidebar.slider("Obstacle density", 0.05, 0.40, 0.25, 0.01, disabled=preset != "Custom")
    braid = 0.0
terrain = st.sidebar.slider("Costly terrain (mud / water)", 0.0, 0.5, float(cfg["terrain"]), 0.01,
                            disabled=preset != "Custom")
seed = st.sidebar.number_input("Seed", 0, 10_000_000, 42)
if preset != "Custom":
    kind, size, braid = cfg["kind"], cfg["size"], cfg.get("braid", 0.1)
maze = generate_maze(size=size, kind=kind, braid=braid, terrain=terrain,
                     obstacle_density=density, seed=int(seed))
st.sidebar.caption("Cell colours: white = cost 1, sand = 2, brown = 3, blue = 5, black = wall. "
                   "🟩 start, ⭐ goal.")
st.sidebar.markdown(f"**Tuned A\\* parameters** (GA)  \nw = `{st.session_state.params[0]:.2f}`, "
                    f"α = `{st.session_state.params[1]:.2f}`")

st.title("🧭 AI Maze Solver")
st.caption("Search (BFS · UCS · A*)  +  Learning (Random Forest / Decision Tree)  +  "
           "Optimization (Genetic Algorithm / Hill Climbing)")

tab1, tab2, tab3, tab4 = st.tabs(["▶ Solve & animate", "⚖ Compare strategies",
                                  "🧠 Learning model", "🧬 Optimization"])

# ----------------------------------------------------------------- tab 1
with tab1:
    left, right = st.columns([2, 1])
    with right:
        algo = st.selectbox("Algorithm", ALGORITHMS, index=2)
        overlay = st.selectbox("Overlay", ["None", "Learned cost-to-goal (heat-map)",
                                           "Learned next-move arrows (Decision Tree)"])
    results, overhead = run_all(maze, models, st.session_state.params)
    res = results[algo]
    with right:
        c1, c2 = st.columns(2)
        c1.metric("Path cost", f"{res.cost:.0f}")
        c2.metric("Nodes expanded", res.expanded)
        c1.metric("Steps", res.steps)
        c2.metric("Search time", f"{res.time_ms:.2f} ms")
        opt = results["UCS"].cost
        st.caption(f"Optimal cost = {opt:.0f}  →  this path is "
                   f"{(res.cost / opt - 1) * 100:.1f}% above optimal.")
        n_exp = len(dict.fromkeys(res.explored))
        explored_k = st.slider("Explored nodes shown", 0, n_exp, n_exp)
        agent_i = st.slider("Agent position along the path", 0, max(res.steps, 0), res.steps)
        play = st.button("🎬 Play agent movement")
    heat = arrows = None
    if overlay.startswith("Learned cost"):
        heat = models.predict_cost_grid(maze)
    elif overlay.startswith("Learned next"):
        arrows = models.predict_move_grid(maze)
    with left:
        slot = st.empty()

        def render(k, a):
            fig, ax = plt.subplots(figsize=(7, 7))
            draw_maze(maze, res, ax=ax, explored_upto=k, agent_idx=a, heat=heat, arrows=arrows,
                      title=f"{algo}: expanded {res.expanded}, cost {res.cost:.0f}")
            slot.pyplot(fig, clear_figure=True)
            plt.close(fig)

        if play and res.success:
            for a in range(0, res.steps + 1, max(1, res.steps // 60)):
                render(res.expanded, a)
                time.sleep(0.003)
            render(res.expanded, res.steps)
        else:
            render(explored_k if explored_k < n_exp else res.expanded, agent_i)

# ----------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Traditional search vs learning-guided vs learning-guided + optimized")
    rows = [dict(Algorithm=n, Success=r.success, Cost=r.cost,
                 **{"Cost / optimal": r.cost / results["UCS"].cost},
                 **{"Nodes expanded": r.expanded}, **{"Search ms": round(r.time_ms, 2)},
                 **{"Total ms (incl. ML inference)": round(r.time_ms + (overhead if "Learned" in n else 0), 2)})
            for n, r in results.items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    cols = st.columns(4)
    for col, name in zip(cols, ["BFS", "A* (Manhattan)", "A* (Learned)", "A* (Learned + Optimized)"]):
        fig, ax = plt.subplots(figsize=(4.2, 4.4))
        draw_maze(maze, results[name], ax=ax, title=f"{name}\nexpanded {results[name].expanded} · cost {results[name].cost:.0f}")
        col.pyplot(fig); plt.close(fig)
    st.divider()
    st.subheader("Batch benchmark on unseen mazes (Easy / Medium / Hard)")
    n_b = st.slider("Mazes per difficulty level", 3, 30, 8)
    if st.button("Run benchmark"):
        with st.spinner("Running ..."):
            df = benchmark(models, st.session_state.params, n_per_level=n_b)
        summ = summarize(df)
        st.dataframe(summ.round(3), hide_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        for ax, col, t in zip(axes, ["nodes_expanded", "cost_vs_optimal"], ["Nodes expanded", "Cost / optimal"]):
            piv = summ.pivot(index="level", columns="algorithm", values=col)[ALGORITHMS].loc[list(DIFFICULTY)]
            piv.plot.bar(ax=ax, rot=0); ax.set_title(t); ax.legend(fontsize=7)
        st.pyplot(fig); plt.close(fig)

# ----------------------------------------------------------------- tab 3
with tab3:
    met = models.metrics
    r, mv = met["regression"], met["move"]
    st.subheader("Prediction quality on UNSEEN mazes")
    st.caption(f"Trained on {met['n_train_mazes']} mazes; evaluated on {met['n_test_mazes']} other mazes "
               f"(different seeds, sizes up to 51×51).")
    a, b, c, d = st.columns(4)
    a.metric("RF  MAE (cost units)", f"{r['mae']:.2f}", f"Manhattan: {r['mae_manhattan']:.2f}", delta_color="off")
    b.metric("RF  R²", f"{r['r2']:.3f}", f"Manhattan: {r['r2_manhattan']:.3f}", delta_color="off")
    c.metric("Next-move accuracy (DT)", f"{mv['accuracy'] * 100:.1f}%",
             f"greedy baseline: {mv['baseline_accuracy'] * 100:.1f}%", delta_color="off")
    d.metric("Learned h overestimates", f"{r['overestimate_rate'] * 100:.1f}%")
    st.caption("A learned heuristic can overestimate the true cost (not admissible) → paths may be slightly "
               "sub-optimal. That is the quality/effort trade-off the optimizer tunes.")
    col1, col2 = st.columns(2)
    with col1:
        imp = pd.Series(r["importances"]).sort_values()
        fig, ax = plt.subplots(figsize=(5, 4)); imp.plot.barh(ax=ax); ax.set_title("Feature importance (Random Forest)")
        st.pyplot(fig); plt.close(fig)
    with col2:
        d_true = cost_to_goal(maze); p = models.predict_cost_grid(maze); m_ = maze.grid > 0
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(d_true[m_], p[m_], s=5, alpha=.5); lim = np.nanmax(d_true[m_ & np.isfinite(d_true)])
        ax.plot([0, lim], [0, lim], "r--"); ax.set_xlabel("true cost-to-goal"); ax.set_ylabel("predicted")
        ax.set_title("Current maze (unseen): predicted vs true"); st.pyplot(fig); plt.close(fig)
    if st.button("🔄 Retrain models from scratch"):
        with st.spinner("Training ..."):
            get_models.clear()
            get_models(force=True)
        st.rerun()

# ----------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Tune weighted A* :  f = g + w · (α·h_manhattan + (1−α)·h_learned)")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Optimizer", ["Genetic Algorithm", "Hill Climbing"])
    lam = c2.slider("Penalty on sub-optimal paths (λ)", 0.0, 20.0, 3.0, 0.5,
                    help="High λ → prefers optimal paths; low λ → prefers fewer explored nodes.")
    n_tune = c3.slider("Training mazes for tuning", 5, 25, 12)
    if st.button("🚀 Run optimization"):
        with st.spinner("Optimizing ..."):
            tune = make_mazes(n_tune, 321_000, sizes=(15, 31, 41, 51))
            inst = build_instances(tune, models)
            out = (genetic_algorithm(inst, lam=lam) if method == "Genetic Algorithm"
                   else hill_climbing(inst, lam=lam))
        st.session_state.params = (out["w"], out["alpha"])
        st.session_state.ga_history = out["history"]
        st.success(f"Best  w = {out['w']:.3f},  α = {out['alpha']:.3f},  fitness = {out['fitness']:.4f}  "
                   f"({out['evaluations']} evaluations)")
    hist = st.session_state.ga_history
    if hist:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot([h["best"] for h in hist], "o-", label="best"); ax.plot([h["mean"] for h in hist], "s--", label="current / mean")
        ax.set_xlabel("generation / iteration"); ax.set_ylabel("fitness (lower = better)"); ax.legend(); ax.grid(alpha=.3)
        st.pyplot(fig); plt.close(fig)
    st.caption("Fitness = mean(nodes expanded / nodes expanded by UCS) + λ · mean(cost / optimal − 1). "
               "Go back to the other tabs: the new parameters are used immediately.")
