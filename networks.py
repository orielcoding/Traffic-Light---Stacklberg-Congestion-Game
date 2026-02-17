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


def get_network(name):
    builders = {
        'pigou': pigou_network,
        'braess': braess_network,
        'double_junction_braess': double_junction_braess,
        'triple_junction': triple_junction,
    }
    if name not in builders:
        raise ValueError(f"Unknown network: {name}. Available: {list(builders)}")
    return builders[name]()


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