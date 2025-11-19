# CI2025_lab3

## Repository structure

- `algorithms.py`  
  Contains all the implementation code:
  - `create_problem(...)` – problem generator provided by the teacher (slightly wrapped)
  - `matrix_to_graph(...)` – convert matrix to a NetworkX directed graph
  - `nx_shortest_path(...)` – baseline using NetworkX Bellman–Ford
  - `matrix_to_adj(...)` – adjacency list representation
  - `dijkstra(...)` – Dijkstra / uniform–cost search (non-negative weights only)
  - `astar(...)` – A* search (here with a trivial `h = 0`, i.e. same as Dijkstra)
  - `path_is_valid(...)`, `path_cost(...)` – utilities to work with paths
  - `random_valid_path(...)`, `random_neighbor(...)` – helpers for hill climbing
  - `hill_climbing(...)` – simple local search in the space of paths

- `lab3_main.ipynb`  
  Main notebook with:
  - The **experimental loop** over a representative subset of parameters
  - Construction of a `pandas` DataFrame with all results
  - Basic aggregated statistics and comments

---

## Implemented algorithms

### Baseline: Bellman–Ford (NetworkX)

`nx_shortest_path(problem, s, d)`

Uses `networkx`’s implementation of **Bellman–Ford** on the graph defined by the cost matrix:

- Returns the exact shortest path and cost when it exists.
- Detects **no path** and **negative cycles**:
  - No path → `(path=None, cost=+inf)`
  - Negative cycle → `(path=None, cost=-inf)`

This serves as the **ground truth** for all experiments.

---

### Dijkstra (Uniform–Cost Search)

`dijkstra(problem, s, d)`

- Classic priority–queue implementation of **Dijkstra**.
- Works only when all edge weights are **non-negative**.
- Returns the optimal path and matches the baseline when `negative_values=False`.

---

### A\* Search

`astar(problem, s, d, heuristic=None)`

- Same structure as Dijkstra, but using `f(n) = g(n) + h(n)`.
- In this lab I use a **trivial heuristic** `h(n) = 0`, so A\* behaves like Dijkstra but keeps the general A\* framework.
- Also restricted to `negative_values=False`.

---

### Hill Climbing on Paths

`hill_climbing(problem, s, d, max_iters, neighbors_per_iter)`

- Representation: a path is a sequence of nodes `[s, v1, ..., d]`.
- Fitness: sum of edge costs (invalid paths receive a large penalty).
- Neighborhood operators (randomly chosen):
  - Insert a node between two nodes if edges exist
  - Delete an intermediate node if skipping it keeps the path valid
  - Swap two internal nodes (if the resulting path is still valid)
- Algorithm:
  1. Build an initial random valid path by random walks from `s` to `d`.
  2. At each iteration, sample several random neighbors.
  3. Move to the best neighbor if it improves the cost.
  4. Stop at a local minimum or after a maximum number of iterations.

Hill Climbing works for both `negative_values=False` and `True`, but is not guaranteed to find the optimal path.

---

## Experimental setup

To keep runtime reasonable while still exploring different behaviours, I used a **representative subset** of the parameter grid:

- `size ∈ {20, 100, 500}`
- `density ∈ {0.2, 0.8}`
- `noise_level ∈ {0.0, 0.5}`
- `negative_values ∈ {False, True}`

For each configuration:

1. A problem matrix is generated with `create_problem(...)`.
2. A few random `(s, d)` pairs are sampled.
3. The baseline (Bellman–Ford) is run to obtain the exact cost.
4. For `negative_values=False`, I run **Dijkstra**, **A\*** and **Hill Climbing**.  
   For `negative_values=True`, only **Hill Climbing** is used (Dijkstra/A\* are not applicable).
5. For every run I store:
   - Cost of the path
   - Runtime
   - **Relative error** = (algorithm cost − baseline cost)

---

## Results and comparison

The experiments produced a table of results (stored in a `pandas` DataFrame) where each row corresponds to one run of one algorithm on one `(size, density, noise_level, negative_values, s, d)` configuration. From this table I computed the **average relative error** and **average runtime** per algorithm and problem size.

### Accuracy

- For `negative_values = False`:
  - **Bellman–Ford**, **Dijkstra**, and **A\*** always obtain the **same cost**, with  
    `relative_error = 0.0` for all tested sizes (`20, 100, 500`).  
    This confirms that the implementations of Dijkstra and A\* are correct and match the exact baseline.
- **Hill Climbing** always finds **valid paths**, but they are **much more expensive** than the optimal paths:
  - size 20 → average error ≈ **10³**  
  - size 100 → average error ≈ **2·10⁴**  
  - size 500 → average error ≈ **8·10⁴ – 10⁵**  
- When `negative_values = True`, only Bellman–Ford and Hill Climbing are used.  
  Bellman–Ford still gives the reference cost, while Hill Climbing’s error remains large and increases with size (up to ~10⁵ for size 500).

### Runtime

- For non-negative graphs (`negative_values = False`):
  - On small instances (size 20) all algorithms run in **fractions of a millisecond**, and the differences are negligible.
  - On larger instances (size 500) the trend is clearer:
    - **Bellman–Ford** ≈ **0.27 s**
    - **Dijkstra** ≈ **0.18 s**
    - **A\*** with `h=0` ≈ **0.18 s**
  - As expected, Dijkstra/A\* are **faster** than Bellman–Ford on large graphs, because they have better asymptotic complexity.
- **Hill Climbing** is noticeably slower for large graphs:
  - size 20 → a few milliseconds  
  - size 100 → around **0.1 s**  
  - size 500 → between **2.5 s and 3 s**  
  The runtime grows with the number of iterations and neighbors evaluated, and it is higher than the exact algorithms for large instances.

### Summary

- **Bellman–Ford** is used as a robust baseline that also handles negative edges and detects negative cycles.
- **Dijkstra** and **A\*** (with `h = 0`) are **exact and faster** than Bellman–Ford on non-negative graphs, especially on larger sizes.
- **Hill Climbing** is able to produce feasible paths in all scenarios, including with negative edges, but:
  - it is **not optimal**, and the cost gap with respect to the baseline increases with problem size;
  - on large graphs it is also **slower** than the classical shortest-path algorithms.


### Acknowledgements / Ethical Note
I used AI models to help me reason about design decisions, code structure, documentation formatting and to optimize some parts of my implementation. Some ideas were mine, some AI suggested improvements, but the final design choices and implementation were decided by me.
