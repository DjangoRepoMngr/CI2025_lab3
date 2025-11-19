from itertools import product
import numpy as np
import networkx as nx
import heapq
import random  


def create_problem(
    size: int,
    *,
    density: float = 1.0,
    negative_values: bool = False,
    noise_level: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Problem generator for CI2025 Lab 3.

    Returns a (size x size) matrix 'problem' where:
      - problem[i, j] is the cost of going from city i to city j
      - np.inf means no direct edge
      - diagonal entries are 0
    """
    rng = np.random.default_rng(seed)

    # random coordinates of 'size' cities in 2D
    city_coords = rng.random(size=(size, 2))

    # random noise matrix
    problem = rng.random((size, size))

    # optionally allow negative noise values
    if negative_values:
        # [0, 1] -> [-1, 1]
        problem = problem * 2 - 1

    # scale noise
    problem *= noise_level

    # add geometric distance or set no-edge depending on density
    for a, b in product(range(size), repeat=2):
        if rng.random() < density:
            dx = city_coords[a, 0] - city_coords[b, 0]
            dy = city_coords[a, 1] - city_coords[b, 1]
            dist = np.sqrt(dx * dx + dy * dy)
            problem[a, b] += dist
        else:
            problem[a, b] = np.inf

    # zero cost on the diagonal
    np.fill_diagonal(problem, 0.0)

    # scale and round to integers (as in prof's code)
    return (problem * 1_000).round()


def matrix_to_graph(problem: np.ndarray) -> nx.DiGraph:
    """
    Convert a problem matrix to a directed NetworkX graph.

    Nodes: 0 .. n-1
    Edge (i -> j) exists iff problem[i, j] is finite.
    Edge weight = problem[i, j]
    """
    # mask out np.inf entries (no edge)
    masked = np.ma.masked_array(problem, mask=np.isinf(problem))
    # create directed graph with 'weight' attribute on edges
    G = nx.from_numpy_array(masked, create_using=nx.DiGraph)
    return G



def nx_shortest_path(problem: np.ndarray, s: int, d: int):
    """
    Baseline shortest path using NetworkX Bellman-Ford.

    Returns:
        (path, cost)
        - path: list of nodes [s, ..., d] or None
        - cost: float
            * finite value  -> shortest path cost
            * np.inf        -> no path exists
            * -np.inf       -> negative cycle detected
    """
    G = matrix_to_graph(problem)

    try:
        path = nx.bellman_ford_path(G, s, d, weight="weight")
        cost = nx.path_weight(G, path, weight="weight")
    except nx.NetworkXNoPath:
        # Nodes are not connected
        path = None
        cost = np.inf
    except nx.NetworkXUnbounded:
        # Negative cycle detected
        path = None
        cost = -np.inf

    return path, cost



def matrix_to_adj(problem: np.ndarray):
    """
    Convert a problem matrix to adjacency lists.

    Returns:
        adj: list of lists, where adj[u] = [(v, weight), ...]
             for all v such that problem[u, v] is finite.
    """
    n = problem.shape[0]
    adj = [[] for _ in range(n)]
    for u in range(n):
        for v in range(n):
            w = problem[u, v]
            if np.isfinite(w) and u != v:
                adj[u].append((v, float(w)))
    return adj


def dijkstra(problem: np.ndarray, s: int, d: int):
    """
    Dijkstra's algorithm (uniform-cost search) on the problem matrix.

    Assumes:
        - All edge weights are NON-NEGATIVE.
    Returns:
        (path, cost)
        - path: list of nodes [s, ..., d] or None if no path
        - cost: total cost (np.inf if no path)
    """
    # Optional safety check (can be removed for speed if you want)
    if (problem < 0).any():
        raise ValueError("Dijkstra requires non-negative edge weights.")

    n = problem.shape[0]
    adj = matrix_to_adj(problem)

    dist = [np.inf] * n
    parent = [-1] * n
    dist[s] = 0.0

    # heap items: (distance so far, node)
    heap = [(0.0, s)]

    while heap:
        cur_dist, u = heapq.heappop(heap)

        # If this entry is outdated, skip
        if cur_dist > dist[u]:
            continue

        # Goal test
        if u == d:
            break

        for v, w in adj[u]:
            nd = cur_dist + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    if not np.isfinite(dist[d]):
        # no path
        return None, np.inf

    # Reconstruct path from parent[]
    path = []
    cur = d
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    return path, dist[d]


def astar(problem: np.ndarray, s: int, d: int, heuristic=None):
    """
    A* search on the problem matrix.

    Assumes:
        - All edge weights are NON-NEGATIVE (for optimality guarantees).
        - heuristic(u) estimates cost from u to d and is admissible.
        If heuristic is None, h(u) = 0 and A* = Dijkstra.

    Returns:
        (path, cost)
        - path: list of nodes [s, ..., d] or None if no path
        - cost: total cost (np.inf if no path)
    """
    if (problem < 0).any():
        raise ValueError("A* requires non-negative edge weights for correctness.")

    n = problem.shape[0]
    adj = matrix_to_adj(problem)

    if heuristic is None:
        def heuristic(u: int) -> float:
            return 0.0

    # g[n] = cost from start to n
    g = [np.inf] * n
    g[s] = 0.0

    parent = [-1] * n

    # heap items: (f = g + h, node)
    heap = [(heuristic(s), s)]

    while heap:
        f_u, u = heapq.heappop(heap)

        # If this node is the goal, we can stop
        if u == d:
            break

        # If this entry is outdated, skip
        if f_u > g[u] + heuristic(u):
            continue

        for v, w in adj[u]:
            tentative_g = g[u] + w
            if tentative_g < g[v]:
                g[v] = tentative_g
                parent[v] = u
                f_v = tentative_g + heuristic(v)
                heapq.heappush(heap, (f_v, v))

    if not np.isfinite(g[d]):
        # no path
        return None, np.inf

    # Reconstruct path
    path = []
    cur = d
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    return path, g[d]


def path_is_valid(problem: np.ndarray, path) -> bool:
    """
    Check if a path is valid on the given problem matrix.

    A path is valid if:
      - length >= 2
      - every consecutive edge has finite weight.
    (We allow revisiting nodes; no 'simple path' constraint here.)
    """
    if path is None or len(path) < 2:
        return False

    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if not np.isfinite(problem[u, v]):
            return False

    return True


def path_cost(problem: np.ndarray, path, penalty: float = 1e12) -> float:
    """
    Return total cost of the path if valid, else a large penalty.
    """
    if not path_is_valid(problem, path):
        return penalty

    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        total += float(problem[u, v])
    return total


def random_valid_path(problem: np.ndarray, s: int, d: int, max_tries: int = 1000):
    """
    Build a random valid path from s to d using random walks.

    Tries up to `max_tries` times.
    Returns:
        path: [s, ..., d] if found, else None
    """
    n = problem.shape[0]
    adj = matrix_to_adj(problem)

    for _ in range(max_tries):
        current = s
        path = [s]
        steps = 0

        # simple random walk, allow revisits but limit length
        while current != d and steps < n * 2:
            neighbors = adj[current]
            if not neighbors:
                break  # dead end

            # pick a random neighbor
            v, _ = random.choice(neighbors)
            path.append(v)
            current = v
            steps += 1

        if current == d and path_is_valid(problem, path):
            return path

    # failed to find a valid path
    return None


def _neighbor_insert(problem: np.ndarray, path):
    if len(path) < 2:
        return path

    n = problem.shape[0]
    # pick random edge (u -> v) inside the path
    i = random.randint(0, len(path) - 2)
    u, v = path[i], path[i + 1]

    # try to insert a random node w between u and v
    candidates = []
    for w in range(n):
        if np.isfinite(problem[u, w]) and np.isfinite(problem[w, v]):
            candidates.append(w)

    if not candidates:
        return path

    w = random.choice(candidates)
    new_path = path[:i + 1] + [w] + path[i + 1:]
    return new_path


def _neighbor_delete(problem: np.ndarray, path):
    if len(path) <= 2:
        return path

    # pick a random internal node to delete
    i = random.randint(1, len(path) - 2)
    u = path[i - 1]
    v = path[i + 1]

    # only delete if skipping keeps edge valid
    if np.isfinite(problem[u, v]):
        new_path = path[:i] + path[i + 1:]
        return new_path
    else:
        return path


def _neighbor_swap(problem: np.ndarray, path):
    if len(path) <= 3:
        return path

    # pick two internal positions to swap
    i = random.randint(1, len(path) - 2)
    j = random.randint(1, len(path) - 2)
    if i == j:
        return path
    if i > j:
        i, j = j, i

    new_path = path[:]
    new_path[i], new_path[j] = new_path[j], new_path[i]

    # accept only if still valid
    if path_is_valid(problem, new_path):
        return new_path
    else:
        return path


def random_neighbor(problem: np.ndarray, path, max_tries: int = 10):
    """
    Generate a random neighbor of the given path using
    insert / delete / swap moves.

    Returns a (possibly identical) path.
    """
    if path is None:
        return None

    moves = [_neighbor_insert, _neighbor_delete, _neighbor_swap]

    current = path
    for _ in range(max_tries):
        move = random.choice(moves)
        candidate = move(problem, current)
        if candidate is not None and candidate != current and path_is_valid(problem, candidate):
            return candidate

    # if we can't find anything better, just return original
    return current


def hill_climbing(
    problem: np.ndarray,
    s: int,
    d: int,
    max_iters: int = 1000,
    neighbors_per_iter: int = 20,
):
    """
    Simple hill climbing on paths from s to d.

    Steps:
      1. Build an initial random valid path from s to d.
      2. At each iteration:
         - sample `neighbors_per_iter` random neighbors
         - move to the best neighbor if it improves cost
      3. Stop when no better neighbor is found or max_iters reached.

    Returns:
        (best_path, best_cost)
        If no initial path could be found, returns (None, np.inf).
    """
    current = random_valid_path(problem, s, d)
    if current is None:
        return None, np.inf

    current_cost = path_cost(problem, current)

    for _ in range(max_iters):
        best_neighbor = current
        best_neighbor_cost = current_cost

        for _ in range(neighbors_per_iter):
            candidate = random_neighbor(problem, current)
            c_cost = path_cost(problem, candidate)
            if c_cost < best_neighbor_cost:
                best_neighbor = candidate
                best_neighbor_cost = c_cost

        if best_neighbor_cost < current_cost:
            current, current_cost = best_neighbor, best_neighbor_cost
        else:
            # local optimum
            break

    return current, current_cost
