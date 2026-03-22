"""Social Optimum and Wardrop Equilibrium solvers.

Path-flow formulation (default):
  - Fast vectorized BPR solver with analytical Jacobian (default when all
    cost functions are BPRCost).
  - Generic fallback using per-edge Python calls (PolynomialCost, etc.).

Edge-flow formulation (alternative SO solver):
  - Optimizes directly in edge-flow space with node-based flow conservation.
  - Eliminates path-flow degeneracy (rank-deficient incidence matrix).
  - See so_solver_formulation.md for mathematical details.
"""

import numpy as np
from scipy.optimize import minimize

from cost_functions import BPRCost


def _build_incidence_matrix(network):
    """Path-edge incidence matrix A where A[e, p] = 1 if edge e is on path p."""
    num_edges = len(network['edges'])
    num_paths = len(network['paths'])
    A = np.zeros((num_edges, num_paths))
    for p, path in enumerate(network['paths']):
        for e in path:
            A[e, p] = 1.0
    return A


def _get_incidence(network):
    """Return cached incidence matrix (computed once per network)."""
    if '_incidence' not in network:
        network['_incidence'] = _build_incidence_matrix(network)
    return network['_incidence']


def _is_multi_od(network):
    return 'od_pairs' in network


def _build_constraints_and_f0(network, demand, num_paths):
    """Build SLSQP constraints and initial point for single- or multi-OD.

    For multi-OD, demand is a list/array with one entry per OD pair.
    Returns (constraints, f0).
    """
    if _is_multi_od(network):
        od_ranges = network['od_path_ranges']
        constraints = []
        f0 = np.zeros(num_paths)
        for k, (start, end) in enumerate(od_ranges):
            dk = demand[k]
            n_k = end - start
            f0[start:end] = dk / n_k
            jac_k = np.zeros(num_paths)
            jac_k[start:end] = 1.0
            constraints.append({
                'type': 'eq',
                'fun': _make_od_eq(start, end, dk),
                'jac': _make_od_jac(jac_k),
            })
        return constraints, f0
    else:
        eq_jac = np.ones(num_paths)
        constraints = [{'type': 'eq',
                        'fun': lambda f: np.sum(f) - demand,
                        'jac': lambda f: eq_jac}]
        f0 = np.full(num_paths, demand / num_paths)
        return constraints, f0


def _make_od_eq(start, end, dk):
    """Factory to avoid closure-over-loop-variable bug."""
    return lambda f: np.sum(f[start:end]) - dk


def _make_od_jac(jac_k):
    return lambda f: jac_k


# ---------------------------------------------------------------------------
# Fast BPR solver (vectorized objective + analytical gradient)
# ---------------------------------------------------------------------------

def _solve_bpr(network, cost_functions, delays, demand, mode):
    """Vectorized solver for BPR cost functions with analytical Jacobian.

    mode: 'wardrop' (Beckmann integral) or 'social' (x * c(x)).
    """
    A = _get_incidence(network)
    num_paths = A.shape[1]

    ff    = np.array([cf.free_flow for cf in cost_functions])
    cap   = np.array([cf.capacity for cf in cost_functions])
    alpha = cost_functions[0].alpha
    beta  = cost_functions[0].beta
    d     = np.asarray(delays, dtype=float)

    def _xcap_beta(x):
        return np.power(x / cap, beta)

    if mode == 'wardrop':
        coeff = ff * alpha / (beta + 1)

        def objective(f):
            x = A @ f
            return float(np.sum(ff * x + coeff * np.power(x / cap, beta) * x + d * x))

        def gradient(f):
            x = A @ f
            c = ff * (1.0 + alpha * _xcap_beta(x)) + d
            return A.T @ c

    else:  # social optimum
        def objective(f):
            x = A @ f
            c = ff * (1.0 + alpha * _xcap_beta(x)) + d
            return float(np.sum(x * c))

        def gradient(f):
            x = A @ f
            mc = ff * (1.0 + alpha * (1.0 + beta) * _xcap_beta(x)) + d
            return A.T @ mc

    constraints, f0 = _build_constraints_and_f0(network, demand, num_paths)
    bounds = [(0, None)] * num_paths

    result = minimize(objective, f0, jac=gradient, method='SLSQP',
                      bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 1000})

    x = A @ result.x
    c = ff * (1.0 + alpha * _xcap_beta(x)) + d
    social_cost = float(np.sum(x * c))
    return result.x, x, social_cost


# ---------------------------------------------------------------------------
# Generic solver (fallback for non-BPR cost functions)
# ---------------------------------------------------------------------------

def _solve_generic(network, cost_functions, delays, demand, objective_fn):
    """Generic solver using per-edge Python calls."""
    A = _get_incidence(network)
    num_paths = A.shape[1]

    def objective(f):
        x = A @ f
        return sum(objective_fn(cf, x[e], delays[e])
                   for e, cf in enumerate(cost_functions))

    constraints, f0 = _build_constraints_and_f0(network, demand, num_paths)
    bounds = [(0, None)] * num_paths

    result = minimize(objective, f0, method='SLSQP', bounds=bounds,
                      constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 1000})

    x = A @ result.x
    social_cost = sum(cf.social_cost_term(x[e], delays[e])
                      for e, cf in enumerate(cost_functions))
    return result.x, x, social_cost


# ---------------------------------------------------------------------------
# Edge-flow SO solver (alternative — no path degeneracy)
# ---------------------------------------------------------------------------

def _build_node_edge_incidence(network):
    """Node-edge incidence matrix B and node list.

    B[n_idx, e] = -1 if edge e leaves node n, +1 if edge e enters node n.
    Returns (B, node_list) where node_list maps row index to node ID.
    """
    edges = network['edges']
    nodes = network.get('nodes')
    if nodes is None:
        node_set = set()
        for u, v in edges:
            node_set.add(u)
            node_set.add(v)
        nodes = sorted(node_set)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    B = np.zeros((len(nodes), len(edges)))
    for e, (u, v) in enumerate(edges):
        B[node_to_idx[u], e] = -1.0  # leaves u
        B[node_to_idx[v], e] = +1.0  # enters v
    return B, nodes, node_to_idx


def _build_edge_flow_constraints(B, nodes, node_to_idx, network,
                                  demand, num_edges):
    """Build LinearConstraint and initial point for edge-flow SO.

    Returns (A_eq, b_eq, x0) where A_eq @ x = b_eq encodes flow conservation.
    """
    from scipy.sparse import lil_matrix, vstack as sp_vstack

    multi_od = _is_multi_od(network)

    if multi_od:
        od_pairs = network['od_pairs']
        K = len(od_pairs)
        demands = np.asarray(demand)
        n_vars = num_edges * K

        # Build block-diagonal constraint matrix: K blocks of B_red
        B_red = B[1:, :]  # drop first node (redundant)
        n_con_per_od = B_red.shape[0]
        A_eq = lil_matrix((n_con_per_od * K, n_vars))
        b_eq = np.zeros(n_con_per_od * K)

        for k in range(K):
            row_start = k * n_con_per_od
            col_start = k * num_edges
            A_eq[row_start:row_start + n_con_per_od,
                 col_start:col_start + num_edges] = B_red

            b_vec = np.zeros(len(nodes))
            s_k, t_k = od_pairs[k]
            b_vec[node_to_idx[s_k]] = -demands[k]
            b_vec[node_to_idx[t_k]] = +demands[k]
            b_eq[row_start:row_start + n_con_per_od] = b_vec[1:]

        A_eq = A_eq.tocsr()

        # Initial point from uniform path flows
        x0 = np.zeros(n_vars)
        A_path = _get_incidence(network)
        for k in range(K):
            start, end = network['od_path_ranges'][k]
            n_k = end - start
            f_k = np.full(n_k, demands[k] / n_k)
            x0[k*num_edges:(k+1)*num_edges] = A_path[:, start:end] @ f_k

    else:
        od = network['od_pair']
        n_vars = num_edges

        B_red = B[1:, :]
        A_eq = B_red

        b_vec = np.zeros(len(nodes))
        b_vec[node_to_idx[od[0]]] = -demand
        b_vec[node_to_idx[od[1]]] = +demand
        b_eq = b_vec[1:]

        # Initial point from uniform path flows
        A_path = _get_incidence(network)
        num_paths = A_path.shape[1]
        f0 = np.full(num_paths, demand / num_paths)
        x0 = A_path @ f0

    return A_eq, b_eq, x0, n_vars


def _solve_edge_flow_bpr(network, cost_functions, delays, demand, mode):
    """Edge-flow solver for BPR costs using trust-constr with analytical Hessian.

    mode: 'social' (x * c(x)) or 'wardrop' (Beckmann integral).
    Hessian diagonals are clipped to 1e15 to prevent overflow when flows >> capacity.
    """
    from scipy.optimize import LinearConstraint, Bounds

    edges = network['edges']
    num_edges = len(edges)
    B, nodes, node_to_idx = _build_node_edge_incidence(network)

    ff    = np.array([cf.free_flow for cf in cost_functions])
    cap   = np.array([cf.capacity for cf in cost_functions])
    alpha = cost_functions[0].alpha
    beta  = cost_functions[0].beta
    d     = np.asarray(delays, dtype=float)

    _HESS_CLIP = 1e15

    def _xcap_beta(x):
        return np.power(x / cap, beta)

    multi_od = _is_multi_od(network)
    K = len(network['od_pairs']) if multi_od else 1

    A_eq, b_eq, x0, n_vars = _build_edge_flow_constraints(
        B, nodes, node_to_idx, network, demand, num_edges)

    # --- Build objective, gradient, and Hessian per mode ---
    if mode == 'wardrop':
        coeff = ff * alpha / (beta + 1)

        if multi_od:
            def objective(x_flat):
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                xcb = _xcap_beta(x_total)
                return float(np.sum(ff * x_total + coeff * xcb * x_total + d * x_total))

            def gradient(x_flat):
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                c = ff * (1.0 + alpha * _xcap_beta(x_total)) + d
                return np.tile(c, K)

            def hessian(x_flat):
                from scipy.sparse import diags, block_diag
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                r = np.maximum(x_total, 1e-30) / cap
                h_diag = ff * alpha * beta * np.power(r, beta - 1) / cap
                np.clip(h_diag, 0, _HESS_CLIP, out=h_diag)
                H_block = diags(h_diag)
                return block_diag([H_block] * K)
        else:
            def objective(x):
                xcb = _xcap_beta(x)
                return float(np.sum(ff * x + coeff * xcb * x + d * x))

            def gradient(x):
                return ff * (1.0 + alpha * _xcap_beta(x)) + d

            def hessian(x):
                from scipy.sparse import diags
                r = np.maximum(x, 1e-30) / cap
                h_diag = ff * alpha * beta * np.power(r, beta - 1) / cap
                np.clip(h_diag, 0, _HESS_CLIP, out=h_diag)
                return diags(h_diag)

    else:  # social optimum
        if multi_od:
            def objective(x_flat):
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                c = ff * (1.0 + alpha * _xcap_beta(x_total)) + d
                return float(np.sum(x_total * c))

            def gradient(x_flat):
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                mc = ff * (1.0 + alpha * (1.0 + beta) * _xcap_beta(x_total)) + d
                return np.tile(mc, K)

            def hessian(x_flat):
                from scipy.sparse import diags, block_diag
                x_total = np.zeros(num_edges)
                for k in range(K):
                    x_total += x_flat[k*num_edges:(k+1)*num_edges]
                r = np.maximum(x_total, 1e-30) / cap
                h_diag = ff * alpha * beta * (1.0 + beta) * np.power(r, beta - 1) / cap
                np.clip(h_diag, 0, _HESS_CLIP, out=h_diag)
                H_block = diags(h_diag)
                return block_diag([H_block] * K)
        else:
            def objective(x):
                c = ff * (1.0 + alpha * _xcap_beta(x)) + d
                return float(np.sum(x * c))

            def gradient(x):
                return ff * (1.0 + alpha * (1.0 + beta) * _xcap_beta(x)) + d

            def hessian(x):
                from scipy.sparse import diags
                r = np.maximum(x, 1e-30) / cap
                h_diag = ff * alpha * beta * (1.0 + beta) * np.power(r, beta - 1) / cap
                np.clip(h_diag, 0, _HESS_CLIP, out=h_diag)
                return diags(h_diag)

    lc = LinearConstraint(A_eq, b_eq, b_eq)
    bds = Bounds(lb=0, ub=np.inf)

    result = minimize(objective, x0, jac=gradient, hess=hessian,
                      method='trust-constr',
                      bounds=bds, constraints=[lc],
                      options={'gtol': 1e-12, 'maxiter': 1000})

    if multi_od:
        x_total = np.zeros(num_edges)
        for k in range(K):
            x_total += result.x[k*num_edges:(k+1)*num_edges]
    else:
        x_total = result.x

    c = ff * (1.0 + alpha * _xcap_beta(x_total)) + d
    social_cost = float(np.sum(x_total * c))
    return None, x_total, social_cost


def _solve_edge_flow_generic(network, cost_functions, delays, demand, mode):
    """Edge-flow solver for generic cost functions, using trust-constr.

    mode: 'social' (x * c(x)) or 'wardrop' (integral of c).
    """
    from scipy.optimize import LinearConstraint, Bounds

    edges = network['edges']
    num_edges = len(edges)
    B, nodes, node_to_idx = _build_node_edge_incidence(network)

    multi_od = _is_multi_od(network)
    K = len(network['od_pairs']) if multi_od else 1

    A_eq, b_eq, x0, n_vars = _build_edge_flow_constraints(
        B, nodes, node_to_idx, network, demand, num_edges)

    if mode == 'wardrop':
        obj_fn = lambda cf, x, d: cf.integral(x, d)
    else:
        obj_fn = lambda cf, x, d: cf.social_cost_term(x, d)

    if multi_od:
        def objective(x_flat):
            x_total = np.zeros(num_edges)
            for k in range(K):
                x_total += x_flat[k*num_edges:(k+1)*num_edges]
            return sum(obj_fn(cf, x_total[e], delays[e])
                       for e, cf in enumerate(cost_functions))
    else:
        def objective(x):
            return sum(obj_fn(cf, x[e], delays[e])
                       for e, cf in enumerate(cost_functions))

    lc = LinearConstraint(A_eq, b_eq, b_eq)
    bds = Bounds(lb=0, ub=np.inf)
    result = minimize(objective, x0, method='trust-constr',
                      bounds=bds, constraints=[lc],
                      options={'gtol': 1e-12, 'maxiter': 1000})

    if multi_od:
        x_total = np.zeros(num_edges)
        for k in range(K):
            x_total += result.x[k*num_edges:(k+1)*num_edges]
    else:
        x_total = result.x

    social_cost = sum(cf.social_cost_term(x_total[e], delays[e])
                      for e, cf in enumerate(cost_functions))
    return None, x_total, social_cost


# ---------------------------------------------------------------------------
# Frank-Wolfe solver (scalable — no path enumeration)
# ---------------------------------------------------------------------------

def _build_adjacency(network):
    """Build adjacency list {node -> [(neighbor, edge_index)]}. Cached."""
    if '_adjacency' in network:
        return network['_adjacency']
    adj = {}
    for e, (u, v) in enumerate(network['edges']):
        adj.setdefault(u, []).append((v, e))
    network['_adjacency'] = adj
    return adj


def _dijkstra_aon(adj, edges, origin, dest_demands, edge_weights):
    """Dijkstra from origin; assign demand along shortest paths to each dest.

    dest_demands: list of (destination, demand_value).
    Returns edge flow contributions (dense array, shape num_edges).
    """
    import heapq

    num_edges = len(edges)
    dist = {origin: 0.0}
    pred_edge = {}  # node -> edge index used to reach it
    pq = [(0.0, origin)]

    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist.get(u, float('inf')):
            continue
        for v, e_idx in adj.get(u, []):
            d_v = d_u + edge_weights[e_idx]
            if d_v < dist.get(v, float('inf')):
                dist[v] = d_v
                pred_edge[v] = e_idx
                heapq.heappush(pq, (d_v, v))

    # Trace back shortest paths and assign demand
    flows = np.zeros(num_edges)
    for dest, dem in dest_demands:
        if dest not in pred_edge and dest != origin:
            continue
        node = dest
        while node != origin:
            e_idx = pred_edge[node]
            flows[e_idx] += dem
            node = edges[e_idx][0]  # predecessor node
    return flows


def _all_or_nothing(adj, edges, origin_groups, edge_weights):
    """All-or-nothing assignment: Dijkstra per origin, return aggregate edge flows.

    origin_groups: {origin -> [(dest, demand), ...]}.
    """
    num_edges = len(edges)
    total_flows = np.zeros(num_edges)
    for origin, dest_demands in origin_groups.items():
        total_flows += _dijkstra_aon(adj, edges, origin, dest_demands,
                                     edge_weights)
    return total_flows


def _solve_frank_wolfe(network, cost_functions, delays, demand, mode,
                       tol=1e-8, max_iter=5000):
    """Frank-Wolfe solver for SO or WE. Scales to any number of OD pairs.

    mode: 'social' (marginal costs) or 'wardrop' (edge costs).
    Returns (None, edge_flows, social_cost).
    """
    from scipy.optimize import minimize_scalar
    from collections import defaultdict

    edges = network['edges']
    num_edges = len(edges)
    adj = _build_adjacency(network)

    # Extract BPR parameters
    ff = np.array([cf.free_flow for cf in cost_functions])
    cap = np.array([cf.capacity for cf in cost_functions])
    alpha = cost_functions[0].alpha
    beta = cost_functions[0].beta
    d = np.asarray(delays, dtype=float)

    # Build origin groups
    origin_groups = defaultdict(list)
    if _is_multi_od(network):
        od_pairs = network['od_pairs']
        demands = np.asarray(demand)
        for k, (o, t) in enumerate(od_pairs):
            origin_groups[o].append((t, demands[k]))
    else:
        od = network['od_pair']
        origin_groups[od[0]].append((od[1], float(demand)))

    def _costs(x):
        """Edge costs c_e(x_e)."""
        return ff * (1.0 + alpha * np.power(x / cap, beta)) + d

    def _marginal_costs(x):
        """Marginal costs mc_e(x_e) = c_e + x_e * c_e'."""
        return ff * (1.0 + alpha * (1.0 + beta) * np.power(x / cap, beta)) + d

    def _weights(x):
        return _marginal_costs(x) if mode == 'social' else _costs(x)

    def _beckmann(x):
        """Beckmann objective for line search (WE mode)."""
        xcb = np.power(x / cap, beta)
        return float(np.sum(ff * x + ff * alpha / (beta + 1) * xcb * x + d * x))

    def _social_cost(x):
        return float(np.sum(x * _costs(x)))

    # Initialize: all-or-nothing at free-flow costs
    w0 = ff + d  # free-flow + delay
    x = _all_or_nothing(adj, edges, origin_groups, w0)

    for _ in range(max_iter):
        w = _weights(x)
        y = _all_or_nothing(adj, edges, origin_groups, w)

        # Relative gap
        gap_num = float(np.dot(w, x - y))
        gap_den = max(float(np.dot(w, x)), 1e-30)
        if gap_num / gap_den < tol:
            break

        # Line search
        if mode == 'social':
            def phi(a):
                z = (1.0 - a) * x + a * y
                return _social_cost(z)
        else:
            def phi(a):
                z = (1.0 - a) * x + a * y
                return _beckmann(z)

        res = minimize_scalar(phi, bounds=(0.0, 1.0), method='bounded')
        step = res.x

        x = (1.0 - step) * x + step * y

    social_cost = _social_cost(x)
    return None, x, social_cost


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _is_all_bpr(cost_functions):
    return all(isinstance(cf, BPRCost) for cf in cost_functions)


def solve_social_optimum(network, cost_functions, delays, demand,
                         method='path', fw_tol=1e-8, fw_max_iter=5000):
    """Minimize total social cost: sum_e x_e * c_e(x_e).

    method: 'path' (path-flow SLSQP), 'edge' (edge-flow trust-constr),
            or 'frank_wolfe' (Dijkstra-based, scales to any OD count).
    fw_tol, fw_max_iter: Frank-Wolfe convergence parameters (only used
        when method='frank_wolfe').
    """
    if method == 'frank_wolfe':
        return _solve_frank_wolfe(network, cost_functions, delays, demand,
                                  'social', tol=fw_tol, max_iter=fw_max_iter)
    if method == 'edge':
        if _is_all_bpr(cost_functions):
            return _solve_edge_flow_bpr(
                network, cost_functions, delays, demand, 'social')
        return _solve_edge_flow_generic(
            network, cost_functions, delays, demand, 'social')
    # Default: path-flow formulation
    if _is_all_bpr(cost_functions):
        return _solve_bpr(network, cost_functions, delays, demand, 'social')
    return _solve_generic(network, cost_functions, delays, demand,
                          lambda cf, x, d: cf.social_cost_term(x, d))


def solve_wardrop_equilibrium(network, cost_functions, delays, demand,
                              method='path', fw_tol=1e-8, fw_max_iter=5000):
    """Wardrop equilibrium via Beckmann formulation.

    method: 'path' (path-flow SLSQP), 'edge' (edge-flow trust-constr),
            or 'frank_wolfe' (Dijkstra-based).
    fw_tol, fw_max_iter: Frank-Wolfe convergence parameters (only used
        when method='frank_wolfe').
    """
    if method == 'frank_wolfe':
        return _solve_frank_wolfe(network, cost_functions, delays, demand,
                                  'wardrop', tol=fw_tol, max_iter=fw_max_iter)
    if method == 'edge':
        if _is_all_bpr(cost_functions):
            return _solve_edge_flow_bpr(
                network, cost_functions, delays, demand, 'wardrop')
        return _solve_edge_flow_generic(
            network, cost_functions, delays, demand, 'wardrop')
    # Default: path-flow formulation
    if _is_all_bpr(cost_functions):
        return _solve_bpr(network, cost_functions, delays, demand, 'wardrop')
    return _solve_generic(network, cost_functions, delays, demand,
                          lambda cf, x, d: cf.integral(x, d))
