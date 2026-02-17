"""Social Optimum and Wardrop Equilibrium solvers (path-based formulation)."""

import numpy as np
from scipy.optimize import minimize


def build_incidence_matrix(network):
    """Path-edge incidence matrix A where A[e, p] = 1 if edge e is on path p."""
    num_edges = len(network['edges'])
    num_paths = len(network['paths'])
    A = np.zeros((num_edges, num_paths))
    for p, path in enumerate(network['paths']):
        for e in path:
            A[e, p] = 1.0
    return A


def _solve(network, cost_functions, delays, demand, objective_fn):
    """Generic solver: minimize objective_fn(edge_flows, cost_functions, delays)
    subject to flow conservation and non-negativity."""
    A = build_incidence_matrix(network)
    num_paths = len(network['paths'])

    def objective(f):
        x = A @ f
        return sum(objective_fn(cf, x[e], delays[e])
                   for e, cf in enumerate(cost_functions))

    constraints = [{'type': 'eq', 'fun': lambda f: np.sum(f) - demand}]
    bounds = [(0, None)] * num_paths
    f0 = np.full(num_paths, demand / num_paths)

    result = minimize(objective, f0, method='SLSQP', bounds=bounds,
                      constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 1000})

    x = A @ result.x
    social_cost = sum(cf.marginal_social_cost(x[e], delays[e])
                      for e, cf in enumerate(cost_functions))
    return result.x, x, social_cost


def solve_social_optimum(network, cost_functions, delays, demand):
    """Minimize total social cost: sum_e x_e * c_e(x_e)."""
    return _solve(network, cost_functions, delays, demand,
                  lambda cf, x, d: cf.marginal_social_cost(x, d))


def solve_wardrop_equilibrium(network, cost_functions, delays, demand):
    """Wardrop equilibrium via Beckmann formulation: min sum_e integral_0^{x_e} c_e(t) dt."""
    return _solve(network, cost_functions, delays, demand,
                  lambda cf, x, d: cf.integral(x, d))
