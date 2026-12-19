# Task 3 - Heuristic Pathfinding Agent

**Run:** `python pathfinding_agent.py`

Dijkstra and A* (Manhattan heuristic) are implemented from scratch with a binary heap on a 4-connected grid.
Benchmark: 12 environments x 5 seeds (random obstacles 20x20, 50x50, 100x100 at 10/20/30% density, plus loop-mazes 21, 51, 101).
Metrics: path length (steps), runtime (median of 5 runs), expanded nodes, expanded-node density (expanded / free cells), peak open-list size.
Every run asserts that A* and Dijkstra return equal-length (optimal) paths.

| Over 60 benchmark grids | A* | Dijkstra |
|---|---|---|
| Mean expanded nodes | 641 | 3,141 (A* **79.6% fewer**) |
| Mean runtime (ms) | 1.43 | 6.00 (A* **76.2% faster**) |

On 100x100 grids with 10% obstacles A* expands about 6% of the free cells, Dijkstra almost 100%. In mazes the gap is smaller (A* 43% to 68% density) because walls make the Manhattan heuristic less informative.

`results/`: `benchmark_runs.csv`, `benchmark_summary.csv`, `overall_summary.json`, `path_optimization_log.txt`, `path_visualizations.png`, `benchmark_charts.png`, `astar_vs_dijkstra.gif`.
