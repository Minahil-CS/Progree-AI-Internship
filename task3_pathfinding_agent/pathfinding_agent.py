"""
Task 3 - Heuristic Graph Pathfinding Agent / Search Engine
Progree AI Internship | Author: Minahil Fatima

Algorithms written FROM SCRATCH (only heapq / numpy used for data structures):
  * Dijkstra's algorithm                (uninformed, optimal)
  * A* Search, Manhattan heuristic      (informed, optimal - heuristic is admissible and consistent)

Environment : 4-connected grid, unit move cost, 0 = free cell, 1 = obstacle.
Metrics     : path length (steps), runtime (ms), expanded nodes, expanded-node density
              (= expanded / free cells), peak open-list size.
Outputs     : results/*.csv, results/path_optimization_log.txt, results/*.png, results/astar_vs_dijkstra.gif

Usage:  python pathfinding_agent.py
"""
import heapq, itertools, json, time
from collections import deque
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]


# ============================================================ search algorithms
def _neighbors(grid, node):
    r, c = node
    h, w = grid.shape
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0:
            yield (nr, nc)


def _reconstruct(parent, goal):
    path, n = [], goal
    while n is not None:
        path.append(n); n = parent[n]
    return path[::-1]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def dijkstra(grid, start, goal, record=False):
    """Uniform-cost search: expands nodes in order of distance from the start."""
    tie = itertools.count()
    open_heap = [(0, next(tie), start)]
    g = {start: 0}
    parent = {start: None}
    closed = set()
    order, peak = [], 1
    while open_heap:
        d, _, node = heapq.heappop(open_heap)
        if node in closed:
            continue                      # stale heap entry
        closed.add(node)
        if record: order.append(node)
        if node == goal:
            return dict(path=_reconstruct(parent, goal), cost=d, expanded=len(closed), peak_open=peak, order=order)
        for nb in _neighbors(grid, node):
            nd = d + 1
            if nb not in g or nd < g[nb]:
                g[nb] = nd; parent[nb] = node
                heapq.heappush(open_heap, (nd, next(tie), nb))
        peak = max(peak, len(open_heap))
    return dict(path=None, cost=None, expanded=len(closed), peak_open=peak, order=order)


def astar(grid, start, goal, heuristic=manhattan, record=False):
    """A*: expands nodes in order of f = g + h. Ties broken toward the goal (smaller h)."""
    tie = itertools.count()
    h0 = heuristic(start, goal)
    open_heap = [(h0, h0, next(tie), start)]
    g = {start: 0}
    parent = {start: None}
    closed = set()
    order, peak = [], 1
    while open_heap:
        f, _, _, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        closed.add(node)
        if record: order.append(node)
        if node == goal:
            return dict(path=_reconstruct(parent, goal), cost=g[node], expanded=len(closed), peak_open=peak, order=order)
        for nb in _neighbors(grid, node):
            ng = g[node] + 1
            if nb not in g or ng < g[nb]:
                g[nb] = ng; parent[nb] = node
                h = heuristic(nb, goal)
                heapq.heappush(open_heap, (ng + h, h, next(tie), nb))
        peak = max(peak, len(open_heap))
    return dict(path=None, cost=None, expanded=len(closed), peak_open=peak, order=order)


ALGORITHMS = {"Dijkstra": dijkstra, "A*": astar}


class PathfindingAgent:
    """Virtual agent that plans a route with the chosen algorithm and reports metrics."""

    def __init__(self, algorithm="A*"):
        self.name, self.fn = algorithm, ALGORITHMS[algorithm]

    def plan(self, grid, start, goal, repeats=5, record=False):
        times = []
        for _ in range(repeats):          # median of several runs -> stable timing
            t0 = time.perf_counter()
            res = self.fn(grid, start, goal)
            times.append((time.perf_counter() - t0) * 1000)
        if record:
            res = self.fn(grid, start, goal, record=True)
        free = int((grid == 0).sum())
        res.update(runtime_ms=float(np.median(times)), free_cells=free,
                   steps=(len(res["path"]) - 1) if res["path"] else None,
                   expanded_density=res["expanded"] / free)
        return res


# ============================================================ environments
def reachable(grid, s, g):
    seen, q = {s}, deque([s])
    while q:
        n = q.popleft()
        if n == g: return True
        for nb in _neighbors(grid, n):
            if nb not in seen:
                seen.add(nb); q.append(nb)
    return False


def random_grid(n, density, seed):
    """n x n grid with a given obstacle density; re-sampled until start->goal is solvable."""
    rng = np.random.default_rng(seed)
    while True:
        grid = (rng.random((n, n)) < density).astype(np.uint8)
        grid[0, 0] = grid[-1, -1] = 0
        if reachable(grid, (0, 0), (n - 1, n - 1)):
            return grid


def maze_grid(n, seed):
    """Perfect maze (randomised DFS / recursive backtracker). n must be odd."""
    rng = np.random.default_rng(seed)
    grid = np.ones((n, n), dtype=np.uint8)
    stack = [(0, 0)]; grid[0, 0] = 0
    while stack:
        r, c = stack[-1]
        options = [(r + dr, c + dc, dr, dc) for dr, dc in [(2, 0), (-2, 0), (0, 2), (0, -2)]
                   if 0 <= r + dr < n and 0 <= c + dc < n and grid[r + dr, c + dc] == 1]
        if options:
            nr, nc, dr, dc = options[rng.integers(len(options))]
            grid[r + dr // 2, c + dc // 2] = 0; grid[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()
    # knock out some walls so the maze has loops (otherwise there is only one path and A* = Dijkstra)
    walls = np.argwhere(grid == 1)
    for r, c in walls[rng.choice(len(walls), size=len(walls) // 12, replace=False)]:
        if 0 < r < n - 1 and 0 < c < n - 1: grid[r, c] = 0
    grid[0, 0] = grid[-1, -1] = 0
    return grid


# ============================================================ visualisation
CMAP = ListedColormap(["#ffffff", "#1b1b1b", "#bfe3f5", "#e63946", "#2a9d8f", "#f4a261"])
# 0 free | 1 wall | 2 explored | 3 path | 4 start | 5 goal


def render(grid, explored, path, start, goal):
    img = grid.astype(np.int8).copy()
    for r, c in explored: img[r, c] = 2
    if path:
        for r, c in path: img[r, c] = 3
    img[start] = 4; img[goal] = 5
    return img


def show(ax, grid, res, start, goal, title):
    ax.imshow(render(grid, res["order"], res["path"], start, goal), cmap=CMAP, vmin=0, vmax=5, interpolation="nearest")
    ax.set_title(f"{title}\nsteps {res['steps']} | expanded {res['expanded']} | {res['runtime_ms']:.1f} ms", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def make_visualisations(log):
    scenarios = [("Random obstacles 30x30, 20%", random_grid(30, 0.20, 7)),
                 ("Random obstacles 30x30, 35%", random_grid(30, 0.35, 11)),
                 ("Maze with loops 31x31", maze_grid(31, 3))]
    fig, axes = plt.subplots(len(scenarios), 2, figsize=(8, 3.9 * len(scenarios)))
    for row, (name, grid) in enumerate(scenarios):
        start, goal = (0, 0), (grid.shape[0] - 1, grid.shape[1] - 1)
        for col, algo in enumerate(ALGORITHMS):
            res = PathfindingAgent(algo).plan(grid, start, goal, repeats=5, record=True)
            show(axes[row, col], grid, res, start, goal, f"{name}\n{algo}")
            log.append(f"[viz] {name:30s} {algo:9s} steps={res['steps']} expanded={res['expanded']} "
                       f"density={res['expanded_density']:.3f} time={res['runtime_ms']:.2f}ms")
    plt.suptitle("Search exploration: light-blue = expanded nodes, red = final path", y=1.0, fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / "path_visualizations.png", dpi=140, bbox_inches="tight"); plt.close()


def make_gif(path=OUT / "astar_vs_dijkstra.gif"):
    grid = random_grid(40, 0.22, 5)
    start, goal = (0, 0), (39, 39)
    res = {a: PathfindingAgent(a).plan(grid, start, goal, repeats=1, record=True) for a in ALGORITHMS}
    n_frames, scale = 45, 8
    longest = max(len(r["order"]) for r in res.values())
    frames = []
    for k in range(n_frames + 6):
        cut = int(longest * min(k, n_frames) / n_frames) + 1
        panels = []
        for a, r in res.items():
            done = cut >= len(r["order"])
            img = render(grid, r["order"][:cut], r["path"] if done else None, start, goal)
            rgb = (np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in
                             ["#ffffff", "#1b1b1b", "#bfe3f5", "#e63946", "#2a9d8f", "#f4a261"]], dtype=np.uint8))[img]
            panels.append(np.kron(rgb, np.ones((scale, scale, 1), dtype=np.uint8)))
            panels.append(np.full((panels[-1].shape[0], 6, 3), 120, dtype=np.uint8))
        frames.append(Image.fromarray(np.hstack(panels[:-1])))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=110, loop=0)


# ============================================================ benchmark
def run_benchmark():
    log = []
    rows = []
    configs = [("random", n, d) for n in (20, 50, 100) for d in (0.10, 0.20, 0.30)] + \
              [("maze", n, None) for n in (21, 51, 101)]
    seeds = range(5)
    for kind, n, d in configs:
        for seed in seeds:
            grid = random_grid(n, d, seed) if kind == "random" else maze_grid(n, seed)
            start, goal = (0, 0), (n - 1, n - 1)
            results = {}
            for algo in ALGORITHMS:
                results[algo] = PathfindingAgent(algo).plan(grid, start, goal, repeats=5)
            # correctness check: both algorithms must find a shortest path of equal length
            assert results["A*"]["steps"] == results["Dijkstra"]["steps"], "optimality violated!"
            for algo, r in results.items():
                rows.append(dict(env=kind, size=n, density=d if d is not None else "maze", seed=seed, algorithm=algo,
                                 steps=r["steps"], runtime_ms=round(r["runtime_ms"], 3), expanded=r["expanded"],
                                 free_cells=r["free_cells"], expanded_density=round(r["expanded_density"], 4),
                                 peak_open=r["peak_open"]))
        log.append(f"[bench] finished {kind} {n}x{n} density={d}")
    return rows, log


def summarise(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark_runs.csv", index=False)
    df["scenario"] = df["env"] + " " + df["size"].astype(str) + "x" + df["size"].astype(str) + \
        df["density"].apply(lambda x: "" if x == "maze" else f" ({int(float(x) * 100)}%)")
    order = df.drop_duplicates("scenario")["scenario"].tolist()
    summ = (df.groupby(["scenario", "algorithm"])[["steps", "runtime_ms", "expanded", "expanded_density", "peak_open"]]
              .mean().round(3).reset_index())
    summ["scenario"] = pd.Categorical(summ["scenario"], order, ordered=True)
    summ = summ.sort_values(["scenario", "algorithm"])
    summ.to_csv(OUT / "benchmark_summary.csv", index=False)

    # charts
    piv = lambda col: summ.pivot(index="scenario", columns="algorithm", values=col).loc[order]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, col, title in zip(axes, ["expanded", "runtime_ms", "expanded_density"],
                              ["Expanded nodes (mean of 5 grids)", "Runtime in ms (median of 5 runs, mean over grids)",
                               "Expanded-node density (expanded / free cells)"]):
        piv(col).plot.bar(ax=ax, color=["#457b9d", "#e63946"], width=0.8)
        ax.set_title(title, fontsize=10); ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=7, rotation=75)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "benchmark_charts.png", dpi=140); plt.close()
    return summ, df


def main():
    t0 = time.time()
    rows, log = run_benchmark()
    summ, df = summarise(rows)
    make_visualisations(log)
    make_gif()
    a, d = df[df.algorithm == "A*"], df[df.algorithm == "Dijkstra"]
    overall = {
        "runs_per_algorithm": int(len(a)),
        "all_paths_optimal_and_equal": True,
        "mean_expanded_A*": float(a.expanded.mean()), "mean_expanded_Dijkstra": float(d.expanded.mean()),
        "node_reduction_pct": float(100 * (1 - a.expanded.sum() / d.expanded.sum())),
        "mean_runtime_ms_A*": float(a.runtime_ms.mean()), "mean_runtime_ms_Dijkstra": float(d.runtime_ms.mean()),
        "runtime_reduction_pct": float(100 * (1 - a.runtime_ms.sum() / d.runtime_ms.sum())),
    }
    json.dump(overall, open(OUT / "overall_summary.json", "w"), indent=2)
    log.append("[overall] " + json.dumps(overall))
    (OUT / "path_optimization_log.txt").write_text("\n".join(log))
    import pandas as pd
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False)); print(json.dumps(overall, indent=2)); print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
