"""TLC policy search and scenario sampling."""

import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from cost_functions import BPRCost, PolynomialCost
from solvers import solve_social_optimum, solve_wardrop_equilibrium, _is_multi_od


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def sample_cost_functions(num_edges, config, zero_freeflow_edges=None):
    """Sample random BPR or polynomial cost functions for each edge."""
    if zero_freeflow_edges is None:
        zero_freeflow_edges = set()
    cost_type = config['cost_function_type']

    if cost_type == 'bpr':
        ff_lo, ff_hi = config['bpr_free_flow_range']
        cap_lo, cap_hi = config['bpr_capacity_range']
        alpha, beta = config['bpr_alpha'], config['bpr_beta']
        return [
            BPRCost(np.random.uniform(ff_lo, ff_hi / 2 if e in zero_freeflow_edges else ff_hi),
                    np.random.uniform(cap_lo, cap_hi), alpha, beta)
            for e in range(num_edges)
        ]

    if cost_type == 'polynomial':
        lo, hi = config['poly_coeff_range']
        max_rank = config['poly_max_rank']
        funcs = []
        for e in range(num_edges):
            coeffs = [np.random.uniform(lo, hi) for _ in range(max_rank + 1)]
            if e in zero_freeflow_edges:
                coeffs[0] = 0.0
            funcs.append(PolynomialCost(coeffs))
        return funcs

    raise ValueError(f"Unknown cost function type: {cost_type}")


def sample_junction_delays(network, config):
    """Sample a delay budget for each junction from uniform range."""
    lo, hi = config['delay_budget_range']
    return {j: np.random.uniform(lo, hi) for j in network['junctions']}


def sample_demand(network, config):
    """Sample demand: scalar for single-OD, array for multi-OD."""
    lo, hi = config['demand_range']
    if _is_multi_od(network):
        return np.array([np.random.uniform(lo, hi)
                         for _ in network['od_pairs']])
    return np.random.uniform(lo, hi)


def _lognormal_perturb(values, noise_sigma):
    """Log-normal perturbation with floor at 30% of the original values.

    For each value v, sample from LogNormal(ln(v), noise_sigma) so the
    median equals v and the distribution stays positive.  Results are
    floored at 0.3 * v to prevent degenerate near-zero draws.
    """
    values = np.asarray(values, dtype=float)
    mu = np.log(np.maximum(values, 1e-30))
    samples = np.exp(np.random.normal(mu, noise_sigma))
    return np.maximum(samples, 0.7 * values)


def real_cost_functions(network, noise_sigma=0.0):
    """Build BPR cost functions from real Sioux Falls parameters.

    noise_sigma: relative std-dev for log-normal noise (0 = deterministic).
    """
    rp = network['real_params']
    num_edges = len(network['edges'])
    ffs  = np.array(rp['free_flow_times'], dtype=float)
    caps = np.array(rp['capacities'], dtype=float)
    if noise_sigma > 0:
        ffs  = _lognormal_perturb(ffs, noise_sigma)
        caps = _lognormal_perturb(caps, noise_sigma)
    return [BPRCost(ffs[e], caps[e], rp['alpha'], rp['beta'])
            for e in range(num_edges)]


def real_demand(network, noise_sigma=0.0):
    """Look up real OD demand from the Sioux Falls data.

    noise_sigma: relative std-dev for log-normal noise (0 = deterministic).
    """
    od_demand = network['real_params']['od_demand']
    if _is_multi_od(network):
        means = np.array([od_demand.get(tuple(od), 0.0)
                          for od in network['od_pairs']])
        if noise_sigma > 0:
            means = _lognormal_perturb(means, noise_sigma)
        return means
    mean = od_demand.get(tuple(network['od_pair']), 0.0)
    if noise_sigma > 0:
        mean = float(_lognormal_perturb(np.array([mean]), noise_sigma)[0])
    return mean


# ---------------------------------------------------------------------------
# Delay vector construction
# ---------------------------------------------------------------------------

def _build_delay_vector(num_edges, junctions, splits):
    """Turn per-junction splits into a flat delay vector indexed by edge."""
    delays = np.zeros(num_edges)
    for j, edges in junctions.items():
        for i, e in enumerate(edges):
            delays[e] = splits[j][i]
    return delays


def naive_delay_vector(num_edges, junctions, junction_totals):
    """Randomly split each junction's budget (Dirichlet) among its incoming edges."""
    splits = {}
    for j, edges in junctions.items():
        k = len(edges)
        if k == 1:
            splits[j] = [junction_totals[j]]
        else:
            props = np.random.dirichlet(np.ones(k))
            splits[j] = (props * junction_totals[j]).tolist()
    return _build_delay_vector(num_edges, junctions, splits)


# ---------------------------------------------------------------------------
# Simplex projection
# ---------------------------------------------------------------------------

def _project_to_simplex(v, total):
    """Project vector v onto {x >= 0, sum(x) = total} (Duchi et al. 2008)."""
    n = len(v)
    if n == 1:
        return np.array([total])
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u > (cssv - total) / np.arange(1, n + 1))[0][-1]
    theta = (cssv[rho] - total) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def _project_delays(delays, junction_totals, junctions, num_edges):
    """Project delay vector onto the product simplex (one per junction)."""
    projected = np.zeros(num_edges)
    for j, edge_indices in junctions.items():
        projected[edge_indices] = _project_to_simplex(
            delays[edge_indices], junction_totals[j])
    return projected


# ---------------------------------------------------------------------------
# TLC grid search (brute force)
# ---------------------------------------------------------------------------

def _integer_compositions(total, parts):
    """Yield all tuples of `parts` non-negative integers summing to `total`."""
    if parts == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for rest in _integer_compositions(total - i, parts - 1):
            yield (i,) + rest


def _junction_split_options(total, num_edges, step):
    """All grid-aligned splits of `total` among `num_edges` edges."""
    if num_edges == 1:
        return [[total]]
    num_steps = max(int(round(total / step)), 0)
    return [[c * step for c in combo]
            for combo in _integer_compositions(num_steps, num_edges)]


def tlc_grid_search(network, cost_functions, junction_totals, demand, config):
    """Brute-force grid search over delay splits to minimise Wardrop SC.

    Grid points are evaluated in parallel using threads (GIL released by
    numpy/scipy).
    """
    junctions = network['junctions']
    num_edges = len(network['edges'])
    junction_names = list(junctions.keys())
    we_method = config.get('we_solver', 'path')
    fw_tol = config.get('fw_tol', 1e-8)
    fw_max_iter = config.get('fw_max_iter', 5000)

    n_steps = config.get('brute_force_n_steps')
    if n_steps is not None:
        option_lists = [
            _junction_split_options(junction_totals[j], len(junctions[j]),
                                    junction_totals[j] / n_steps)
            for j in junction_names
        ]
    else:
        step = config['tlc_grid_step']
        option_lists = [
            _junction_split_options(junction_totals[j], len(junctions[j]), step)
            for j in junction_names
        ]

    combos = list(itertools.product(*option_lists))
    if not combos:
        return float('inf')

    def _eval(combo):
        splits = dict(zip(junction_names, combo))
        delays = _build_delay_vector(num_edges, junctions, splits)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions,
                                             delays, demand,
                                             method=we_method,
                                             fw_tol=fw_tol,
                                             fw_max_iter=fw_max_iter)
        return sc

    if len(combos) == 1:
        return _eval(combos[0])

    n_workers = config.get('brute_force_n_jobs', -1)
    if n_workers == -1:
        n_workers = os.cpu_count() or 4
    n_workers = min(n_workers, len(combos))

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_eval, combos))
    return min(results)


# ---------------------------------------------------------------------------
# FKM bandit policy search
# ---------------------------------------------------------------------------

def tlc_fkm_search(network, cost_functions, junction_totals, demand, config):
    """FKM one-point bandit policy search over the delay simplex.

    Samples a random direction in the tangent space, evaluates SC at the
    perturbed point, and uses a one-point gradient estimate. Only 2 WE
    solves per iteration.
    """
    junctions = network['junctions']
    num_edges = len(network['edges'])
    max_iter   = config['policy_search_max_iter']
    n_restarts = config['policy_search_n_restarts']
    eta        = config['policy_search_step_size']
    delta      = config['fkm_delta']
    we_method  = config.get('we_solver', 'path')
    fw_tol     = config.get('fw_tol', 1e-8)
    fw_max_iter_cfg = config.get('fw_max_iter', 5000)

    _fw = dict(fw_tol=fw_tol, fw_max_iter=fw_max_iter_cfg)

    dim = sum(len(edges) - 1 for edges in junctions.values())
    if dim == 0:
        d = naive_delay_vector(num_edges, junctions, junction_totals)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions,
                                             d, demand, method=we_method,
                                             **_fw)
        return sc

    best_sc = float('inf')
    for _ in range(n_restarts):
        d = naive_delay_vector(num_edges, junctions, junction_totals)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions,
                                             d, demand, method=we_method,
                                             **_fw)
        best_sc = min(best_sc, sc)

        for _ in range(max_iter):
            u = _sample_tangent_direction(junctions, num_edges)
            if u is None:
                continue

            d_perturbed = _project_delays(d + delta * u, junction_totals,
                                          junctions, num_edges)
            _, _, sc_perturbed = solve_wardrop_equilibrium(
                network, cost_functions, d_perturbed, demand,
                method=we_method, **_fw)

            g_hat = (dim / delta) * sc_perturbed * u
            d = _project_delays(d - eta * g_hat, junction_totals,
                                junctions, num_edges)
            _, _, sc = solve_wardrop_equilibrium(network, cost_functions,
                                                 d, demand,
                                                 method=we_method, **_fw)
            best_sc = min(best_sc, sc)

    return best_sc


def _sample_tangent_direction(junctions, num_edges):
    """Sample a unit vector from the tangent space of the product simplex."""
    u = np.zeros(num_edges)
    for j, edge_indices in junctions.items():
        raw = np.random.randn(len(edge_indices))
        raw -= raw.mean()
        u[edge_indices] = raw
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return None
    u /= norm
    return u


# ---------------------------------------------------------------------------
# Scenario pre-sampling
# ---------------------------------------------------------------------------

def _sample_one_scenario(network, config, zero_freeflow_edges):
    """Draw one scenario (costs, demand, delays, SO, WE). Returns dict or None."""
    junctions = network['junctions']
    num_edges = len(network['edges'])
    so_method = config.get('so_solver', 'path')

    use_real_costs  = config.get('use_real_costs', False)
    use_real_demand = config.get('use_real_demand', False)
    real_noise      = config.get('real_noise_sigma', 0.0)

    cost_functions = (real_cost_functions(network, real_noise) if use_real_costs
                      else sample_cost_functions(num_edges, config,
                                                  zero_freeflow_edges))
    demand = (real_demand(network, real_noise) if use_real_demand
              else sample_demand(network, config))
    demand = demand * config.get('demand_multiplier', 1.0)
    junction_totals = sample_junction_delays(network, config)
    naive_delays = naive_delay_vector(num_edges, junctions, junction_totals)

    we_method = config.get('we_solver', 'path')
    fw_tol = config.get('fw_tol', 1e-8)
    fw_max_iter = config.get('fw_max_iter', 5000)

    zero_delays = np.zeros(num_edges)
    _, _, so = solve_social_optimum(network, cost_functions, zero_delays,
                                     demand, method=so_method,
                                     fw_tol=fw_tol, fw_max_iter=fw_max_iter)
    _, _, sc_wardrop_naive = solve_wardrop_equilibrium(
        network, cost_functions, naive_delays, demand, method=we_method,
        fw_tol=fw_tol, fw_max_iter=fw_max_iter)

    if (so < 1e-12 or not np.isfinite(so)
            or not np.isfinite(sc_wardrop_naive)):
        return None

    return {
        'cost_functions':   cost_functions,
        'demand':           demand,
        'junction_totals':  junction_totals,
        'naive_delays':     naive_delays,
        'so':               so,
        'sc_wardrop_naive': sc_wardrop_naive,
    }


def sample_scenarios(network, config, N, seed):
    """Draw N independent scenarios with a fixed seed.

    Returns list of dicts (valid) or None (degenerate).
    """
    np.random.seed(seed)
    zero_freeflow_edges = network.get('zero_freeflow_edges', set())
    scenarios = []
    for i in range(N):
        if N >= 10 and (i + 1) % max(1, N // 10) == 0:
            print(f"    scenario {i+1}/{N}", flush=True)
        scenarios.append(_sample_one_scenario(network, config,
                                              zero_freeflow_edges))
    return scenarios


def run_method_on_scenario(scenario, network, config, method_seed):
    """Run configured policy search on one pre-sampled scenario.

    Returns ratio = SC_min_TLC / SO, or None if scenario is None.
    """
    if scenario is None:
        return None

    np.random.seed(method_seed)
    method = config.get('policy_search_method', 'brute_force')

    if method == 'brute_force':
        sc_min = tlc_grid_search(network, scenario['cost_functions'],
                                 scenario['junction_totals'],
                                 scenario['demand'], config)
    elif method == 'fkm':
        sc_min = tlc_fkm_search(network, scenario['cost_functions'],
                                scenario['junction_totals'],
                                scenario['demand'], config)
    else:
        raise ValueError(f"Unknown policy_search_method: {method!r}. "
                         f"Choose 'brute_force' or 'fkm'.")

    return sc_min / scenario['so']
