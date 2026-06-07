"""
Network definitions for traffic simulation.

Each network is a dict with:
  - name: identifier
  - edges: list of (from_node, to_node)
  - junctions: dict mapping node -> list of incoming edge indices
    (only nodes with >1 incoming edge AND at least 1 outgoing edge)
  - movements: dict mapping junction node -> list of (in_edge, out_edge) pairs
  - movement_offsets: dict mapping junction node -> start index in flat delay vector
  - num_movements: total number of movements across all junctions
  - path_movement_indices: for each path, list of flat indices into movement vector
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


def _compute_movements(edges, paths, junctions):
    """Derive (in_edge, out_edge) movement pairs at each junction from topology.

    Movements are defined by network topology, not by which routes exist:
    every (in_edge, out_edge) pair where in_edge ends at the junction and
    out_edge starts from it is included. This ensures the delay allocation
    vector is scenario-independent.

    Returns (movements, offsets, num_movements, path_movement_indices).
      movements:  {node: [(in_e, out_e), ...]}
      offsets:    {node: start_index} in the flat movement-delay vector
      num_movements: total dimension of the flat vector
      path_movement_indices: list-of-lists, path_movement_indices[p] = [flat_idx, ...]
    """
    movements = {}
    for j, incoming in junctions.items():
        outgoing = [i for i, (u, v) in enumerate(edges) if u == j]
        movements[j] = [(in_e, out_e) for in_e in incoming for out_e in outgoing]

    # Deterministic ordering by string representation of junction key
    junction_order = sorted(movements.keys(), key=str)
    offsets = {}
    pos = 0
    for j in junction_order:
        offsets[j] = pos
        pos += len(movements[j])
    num_movements = pos

    # Reverse lookup: (node, in_e, out_e) -> flat index
    mov_to_idx = {}
    for j in junction_order:
        for i, (in_e, out_e) in enumerate(movements[j]):
            mov_to_idx[(j, in_e, out_e)] = offsets[j] + i

    # For each path, list of flat indices of movements it traverses
    path_movement_indices = []
    for path in paths:
        indices = []
        for idx in range(len(path) - 1):
            in_e = path[idx]
            out_e = path[idx + 1]
            node = edges[in_e][1]
            if node in junctions:
                indices.append(mov_to_idx[(node, in_e, out_e)])
        path_movement_indices.append(indices)

    return movements, offsets, num_movements, path_movement_indices


def _add_movements(net):
    """Compute and store movement data in a network dict (in-place). Returns net."""
    movs, offsets, num_mov, pmi = _compute_movements(
        net['edges'], net['paths'], net['junctions'])
    net['movements'] = movs
    net['movement_offsets'] = offsets
    net['num_movements'] = num_mov
    net['path_movement_indices'] = pmi
    return net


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


def get_network(name, **kwargs):
    builders = {
        'pof': POF_network,
        'pigou': pigou_network,
        'braess': braess_network,
        'double_junction_braess': double_junction_braess,
        'triple_junction': triple_junction,
    }
    if name not in builders:
        raise ValueError(f"Unknown network: {name}. Available: {list(builders)}")
    return builders[name](**kwargs)


def pigou_network():
    """Two parallel edges from s to t."""
    nodes = ['s', 't']
    edges = [('s', 't'), ('s', 't')]
    junctions = _compute_junctions(nodes, edges)
    return _add_movements({
        'name': 'pigou',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [[0], [1]],
    })

def POF_network():
    """
    nodes: origin, junction, destination. 2 parallel edges from origin to junction, 2 parallel edges from junction to destination.
     s -> v (edge 0)
     s -> v (edge 1)
     v -> t (edge 2)
     v -> t (edge 3)
    """
    nodes = ['s', 'v', 't']
    edges = [('s', 'v'), ('s', 'v'), ('v', 't'), ('v', 't')]
    junctions = _compute_junctions(nodes, edges)
    return _add_movements({
        'name': 'pof',
        'nodes': nodes,
        'edges': edges,
        'junctions': junctions,
        'zero_freeflow_edges': _compute_zero_freeflow_edges(edges, junctions),
        'od_pair': ('s', 't'),
        'paths': [[0, 2], [0, 3], [1, 2], [1, 3]],
    })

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
    return _add_movements({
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
    })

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
    return _add_movements({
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
    })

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
    return _add_movements({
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
            [1, 5, 3, 7],  # s -> w -> v -> u -> t
        ],
    })