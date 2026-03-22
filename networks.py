"""
Network definitions for traffic simulation.

Each network is a dict with:
  - name: identifier
  - edges: list of (from_node, to_node)
  - junctions: dict mapping node -> list of incoming edge indices
    (only nodes with >1 incoming edge AND at least 1 outgoing edge)
  - od_pair: (origin, destination)
  - paths: list of paths, each path is a list of edge indices
"""


def _compute_junctions(nodes, edges):
    """Return junctions: nodes with >1 incoming edge and >=1 outgoing edge."""
    junctions = {}
    for node in nodes:
        incoming = [i for i, (u, v) in enumerate(edges) if v == node]
        outgoing = [i for i, (u, v) in enumerate(edges) if u == node]
        if len(incoming) > 1 and len(outgoing) > 0:
            junctions[node] = incoming
    return junctions


def _compute_zero_freeflow_edges(edges, junctions):
    """Find edges that are the sole outgoing edge from a junction node.

    If a junction has exactly 1 outgoing edge, that edge's free travel time
    should be 0 (it acts purely as a continuation after the traffic light).
    """
    zero_ff = set()
    for node in junctions:
        outgoing = [i for i, (u, v) in enumerate(edges) if u == node]
        if len(outgoing) == 1:
            zero_ff.add(outgoing[0])
    return zero_ff


# ---------------------------------------------------------------------------
# Path enumeration (for large networks)
# ---------------------------------------------------------------------------

def _enumerate_simple_paths(edges, origin, dest, max_paths=None,
                            max_length=None, verbose=True):
    """Enumerate simple (loop-free) paths from origin to dest via DFS.

    Returns list of paths (each a list of edge indices), sorted by hop count.
    Parameters:
        max_paths:  return at most this many (shortest first). None = all.
        max_length: ignore paths longer than this many edges. None = no limit.
        verbose:    print progress during enumeration.
    """
    # Build adjacency: node -> [(neighbor, edge_index), ...]
    adj = {}
    for i, (u, v) in enumerate(edges):
        adj.setdefault(u, []).append((v, i))

    if verbose:
        limit_str = []
        if max_paths is not None:
            limit_str.append(f"max_paths={max_paths}")
        if max_length is not None:
            limit_str.append(f"max_length={max_length}")
        constraint = f" ({', '.join(limit_str)})" if limit_str else " (no limits)"
        print(f"  Enumerating paths {origin}->{dest}{constraint} ...",
              end='', flush=True)

    all_paths = []
    # DFS stack: (current_node, path_so_far, visited_nodes)
    stack = [(origin, [], {origin})]
    while stack:
        node, path, visited = stack.pop()
        if max_length is not None and len(path) > max_length:
            continue
        if node == dest and len(path) > 0:
            all_paths.append(path[:])
            if verbose and len(all_paths) % 1000 == 0:
                print(f"\r  Enumerating paths {origin}->{dest}{constraint} "
                      f"... {len(all_paths):,} found",
                      end='', flush=True)
            continue
        for neighbor, edge_idx in adj.get(node, []):
            if neighbor not in visited:
                stack.append((neighbor, path + [edge_idx],
                              visited | {neighbor}))

    if verbose:
        print(f"\r  Enumerating paths {origin}->{dest}{constraint} "
              f"... {len(all_paths):,} found")

    all_paths.sort(key=len)
    if max_paths is not None:
        all_paths = all_paths[:max_paths]
    return all_paths


def _load_sioux_falls_real_params():
    """Load real Sioux Falls BPR parameters and OD demand table."""
    from sioux_falls_network import (EDGES, FREE_FLOW_TIMES, CAPACITIES,
                                     ALPHA, BETA, OD_DEMAND)
    return {
        'edges': list(EDGES),
        'free_flow_times': FREE_FLOW_TIMES,
        'capacities': CAPACITIES,
        'alpha': ALPHA,
        'beta': BETA,
        'od_demand': OD_DEMAND,
    }


def _path_junctions(edges, paths):
    """Compute junctions restricted to edges that appear on at least one path.

    Returns (junctions, path_edges, path_nodes).
    """
    path_edges = set()
    path_nodes = set()
    for p in paths:
        path_edges.update(p)
        for e_idx in p:
            u, v = edges[e_idx]
            path_nodes.add(u)
            path_nodes.add(v)

    junctions = {}
    for node in path_nodes:
        incoming = [i for i in range(len(edges))
                    if edges[i][1] == node and i in path_edges]
        outgoing = [i for i in range(len(edges))
                    if edges[i][0] == node and i in path_edges]
        if len(incoming) > 1 and len(outgoing) > 0:
            junctions[node] = incoming

    return junctions, path_edges, path_nodes


def sioux_falls_network(od_pair, max_paths=20, max_path_length=10):
    """Build a network dict for Sioux Falls with a specific OD pair."""
    from sioux_falls_network import EDGES

    edges = list(EDGES)
    nodes = list(range(1, 25))

    paths = _enumerate_simple_paths(edges, od_pair[0], od_pair[1],
                                    max_paths=max_paths,
                                    max_length=max_path_length)
    if not paths:
        raise ValueError(f"No paths found for OD pair {od_pair} with "
                         f"max_paths={max_paths}, max_length={max_path_length}")

    junctions, path_edges, _ = _path_junctions(edges, paths)
    name = f'sioux_falls_{od_pair[0]}to{od_pair[1]}'
    print(f'{name}: {len(paths)} paths, {len(junctions)} junctions, '
          f'{len(path_edges)} active edges')

    return {
        'name': name,
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': od_pair,
        'paths': paths,
        'real_params': _load_sioux_falls_real_params(),
    }


def sioux_falls_multi_od(od_pairs, max_paths=20, max_path_length=10):
    """Build a multi-OD Sioux Falls network.

    All OD pairs share the same edges and junctions. Each OD pair gets its
    own set of paths with separate flow conservation.
    """
    from sioux_falls_network import EDGES

    edges = list(EDGES)
    nodes = list(range(1, 25))

    all_paths = []
    od_path_ranges = []
    for od in od_pairs:
        paths = _enumerate_simple_paths(edges, od[0], od[1],
                                        max_paths=max_paths,
                                        max_length=max_path_length)
        if not paths:
            raise ValueError(f"No paths found for OD pair {od}")
        start = len(all_paths)
        all_paths.extend(paths)
        od_path_ranges.append((start, len(all_paths)))

    junctions, path_edges, _ = _path_junctions(edges, all_paths)
    od_str = '+'.join(f'{o}to{d}' for o, d in od_pairs)
    name = f'sioux_falls_multi_{od_str}'
    print(f'{name}: {len(od_pairs)} OD pairs, {len(all_paths)} total paths, '
          f'{len(junctions)} junctions, {len(path_edges)} active edges')

    return {
        'name': name,
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pairs': od_pairs,
        'od_path_ranges': od_path_ranges,
        'paths': all_paths,
        'real_params': _load_sioux_falls_real_params(),
    }


def sioux_falls_full_network():
    """Build full Sioux Falls network (528 OD pairs) for Frank-Wolfe solver.

    No path enumeration — uses Dijkstra-based shortest paths at solve time.
    """
    from sioux_falls_network import EDGES, OD_DEMAND

    edges = list(EDGES)
    nodes = list(range(1, 25))
    junctions = _compute_junctions(nodes, edges)
    od_pairs = list(OD_DEMAND.keys())

    print(f'sioux_falls_full: {len(od_pairs)} OD pairs, '
          f'{len(junctions)} junctions, {len(edges)} edges')

    return {
        'name': 'sioux_falls_full',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pairs': od_pairs,
        'real_params': _load_sioux_falls_real_params(),
    }


def get_network(name, **kwargs):
    builders = {
        'pigou': pigou_network,
        'braess': braess_network,
        'double_junction_braess': double_junction_braess,
        'triple_junction': triple_junction,
        'sioux_falls': sioux_falls_network,
        'sioux_falls_full': sioux_falls_full_network,
    }
    if name not in builders:
        raise ValueError(f"Unknown network: {name}. Available: {list(builders)}")
    return builders[name](**kwargs)


def pigou_network():
    """Two parallel edges from s to t."""
    nodes = ['s', 't']
    edges = [('s', 't'), ('s', 't')]
    junctions = _compute_junctions(nodes, edges)
    return {
        'name': 'pigou',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [[0], [1]],
    }


def braess_network():
    """
    Classic Braess network:
      s -> v (edge 0)
      s -> w (edge 1)
      v -> w (edge 2)
      v -> t (edge 3)
      w -> t (edge 4)
    """
    nodes = ['s', 'v', 'w', 't']
    edges = [('s', 'v'), ('s', 'w'), ('v', 'w'), ('v', 't'), ('w', 't')]
    junctions = _compute_junctions(nodes, edges)
    return {
        'name': 'braess',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [
            [0, 3],     # s -> v -> t
            [1, 4],     # s -> w -> t
            [0, 2, 4],  # s -> v -> w -> t
        ],
    }

# 2junction braess
def double_junction_braess():
    """
      s -> v (edge 0)
      s -> w (edge 1)
      v -> w (edge 2)
      v -> t (edge 3)
      w -> t (edge 4)
    #   additional edge
      w -> v (edge 5)
    """
    nodes = ['s', 'v', 'w', 't']
    edges = [('s', 'v'), ('s', 'w'), ('v', 'w'), ('v', 't'), ('w', 't'), ('w', 'v')]
    junctions = _compute_junctions(nodes, edges)
    print(f'network has {len(junctions)} junctions')
    return {
        'name': 'double_junction_braess',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [
            [0, 3],     # s -> v -> t
            [1, 4],     # s -> w -> t
            [0, 2, 4],  # s -> v -> w -> t
            [1, 5, 3],  # s -> w -> v -> t
        ],
    }

# three junction
def triple_junction():
    """
       s -> v (edge 0)
      s -> w (edge 1)
      v -> w (edge 2)
      v -> u (edge 3)
      w -> u (edge 4)
    #   additional edge
      w -> v (edge 5)
    #   additional edges
        v -> t (edge 6)
        u -> t (edge 7)
        w -> t (edge 8)
        
    """
    nodes = ['s', 'v', 'w', 'u', 't']
    edges = [('s', 'v'), ('s', 'w'), ('v', 'w'), ('v', 'u'), ('w', 'u'), ('w', 'v'), ('v', 't'), ('u', 't'), ('w', 't')]
    junctions = _compute_junctions(nodes, edges)
    print(f'network has {len(junctions)} junctions')
    return {
        'name': 'triple_junction',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [
            [0, 6],     # s -> v -> t
            [1, 8],     # s -> w -> t
            [0, 2, 8],  # s -> v -> w -> t
            [0, 3, 7],  # s -> v -> u -> t
            [1, 4, 7],  # s -> w -> u -> t
            [1, 5, 6],  # s -> w -> v -> t
            [0, 2, 4, 7],  # s -> v -> w -> u -> t
            [1, 5, 3, 6],  # s -> w -> v -> u -> t
        ],
    }