"""TLC policy search and main simulation loop."""

import itertools
import math

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from networks import get_network
from cost_functions import BPRCost, PolynomialCost
from solvers import solve_social_optimum, solve_wardrop_equilibrium


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def sample_cost_functions(num_edges, config, zero_freeflow_edges=None):
    if zero_freeflow_edges is None:
        zero_freeflow_edges = set()
    cost_type = config['cost_function_type']
    if cost_type == 'bpr':
        ff_lo, ff_hi = config['bpr_free_flow_range']
        cap_lo, cap_hi = config['bpr_capacity_range']
        alpha, beta = config['bpr_alpha'], config['bpr_beta']
        funcs = []
        for e in range(num_edges):
            ff = np.random.uniform(ff_lo, ff_hi / 2) if e in zero_freeflow_edges else np.random.uniform(ff_lo, ff_hi)
            cap = np.random.uniform(cap_lo, cap_hi)
            funcs.append(BPRCost(ff, cap, alpha, beta))
        return funcs
    elif cost_type == 'polynomial':
        lo, hi = config['poly_coeff_range']
        max_rank = config['poly_max_rank']
        funcs = []
        for e in range(num_edges):
            coeffs = [np.random.uniform(lo, hi) for _ in range(max_rank + 1)]
            if e in zero_freeflow_edges:
                coeffs[0] = 0.0  # zero bias / constant term
            funcs.append(PolynomialCost(coeffs))
        return funcs
    else:
        raise ValueError(f"Unknown cost function type: {cost_type}")


def sample_junction_delays(network, config):
    junctions = network['junctions']
    lo, hi = config['delay_budget_range']
    return {j: np.random.uniform(lo, hi) for j in junctions}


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
# Continuous simplex projection helpers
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
            delays[edge_indices], junction_totals[j]
        )
    return projected


# ---------------------------------------------------------------------------
# TLC grid search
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
    """Search over all valid delay splits to minimise Wardrop social cost."""
    junctions = network['junctions']
    num_edges = len(network['edges'])
    step = config['tlc_grid_step']

    junction_names = list(junctions.keys())
    option_lists = [_junction_split_options(junction_totals[j], len(junctions[j]), step)
                    for j in junction_names]

    min_sc = float('inf')
    for combo in itertools.product(*option_lists):
        splits = dict(zip(junction_names, combo))
        delays = _build_delay_vector(num_edges, junctions, splits)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions, delays, demand)
        if sc < min_sc:
            min_sc = sc

    return min_sc


# ---------------------------------------------------------------------------
# Gradient projection policy search
# ---------------------------------------------------------------------------

def _compute_numerical_gradient(network, cost_functions, junctions,
                                 delays, demand, sc0, config):
    """Forward finite-difference gradient of SC(WE(d)) at junction edges.

    sc0 is the pre-computed SC at the current delays, reused as the base
    value to save one solver call.
    """
    eps = config['policy_search_fd_eps']
    grad = np.zeros(len(delays))
    for j, edge_indices in junctions.items():
        for e in edge_indices:
            d_plus = delays.copy()
            d_plus[e] += eps
            _, _, sc_plus = solve_wardrop_equilibrium(
                network, cost_functions, d_plus, demand
            )
            grad[e] = (sc_plus - sc0) / eps
    return grad


def tlc_gradient_search(network, cost_functions, junction_totals, demand, config):
    """Gradient projection policy search over the continuous delay simplex.

    Runs n_restarts independent runs from random starting points (each a
    fresh Dirichlet split of the junction budgets). Within each run, takes
    up to max_iter gradient-projection steps. Returns the lowest Wardrop
    social cost found across all restarts and iterations.

    Cost per restart: 1 + max_iter * (|junction_edges| + 1) WE solves.
    """
    junctions = network['junctions']
    num_edges = len(network['edges'])
    max_iter   = config['policy_search_max_iter']
    n_restarts = config['policy_search_n_restarts']
    eta        = config['policy_search_step_size']

    best_sc = float('inf')

    for _ in range(n_restarts):
        d = naive_delay_vector(num_edges, junctions, junction_totals)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions, d, demand)
        if sc < best_sc:
            best_sc = sc

        for _t in range(max_iter):
            grad = _compute_numerical_gradient(
                network, cost_functions, junctions, d, demand, sc, config
            )
            d_new = _project_delays(d - eta * grad, junction_totals, junctions, num_edges)
            _, _, sc_new = solve_wardrop_equilibrium(
                network, cost_functions, d_new, demand
            )
            d = d_new
            sc = sc_new
            if sc < best_sc:
                best_sc = sc

    return best_sc


# ---------------------------------------------------------------------------
# FKM (Flaxman-Kalai-McMahan) bandit policy search
# ---------------------------------------------------------------------------

def tlc_fkm_search(network, cost_functions, junction_totals, demand, config):
    """FKM one-point bandit policy search over the continuous delay simplex.

    At each iteration a single random direction u is sampled from the unit
    sphere in the tangent space of the product simplex (zero-sum per
    junction), the objective is evaluated at the perturbed point d + delta*u,
    and the one-point gradient estimate (dim/delta) * SC * u is used for the
    gradient step. Only 2 WE solves are needed per iteration (one for the
    perturbed point, one for the updated point).

    Cost per restart: 1 + max_iter * 2 WE solves.
    """
    junctions = network['junctions']
    num_edges = len(network['edges'])
    max_iter   = config['policy_search_max_iter']
    n_restarts = config['policy_search_n_restarts']
    eta        = config['policy_search_step_size']
    delta      = config['fkm_delta']

    # Degrees of freedom = sum_j (|I(j)| - 1)
    dim = sum(len(edges) - 1 for edges in junctions.values())
    if dim == 0:
        # No degrees of freedom: single-edge junctions only, return naive cost
        d = naive_delay_vector(num_edges, junctions, junction_totals)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions, d, demand)
        return sc

    best_sc = float('inf')

    for _ in range(n_restarts):
        d = naive_delay_vector(num_edges, junctions, junction_totals)
        _, _, sc = solve_wardrop_equilibrium(network, cost_functions, d, demand)
        if sc < best_sc:
            best_sc = sc

        for _t in range(max_iter):
            # Sample u from the unit sphere in the tangent space of D:
            # normal noise, then subtract per-junction mean (preserves budget sums)
            u = np.zeros(num_edges)
            for j, edge_indices in junctions.items():
                raw = np.random.randn(len(edge_indices))
                raw -= raw.mean()
                u[edge_indices] = raw
            norm = np.linalg.norm(u)
            if norm < 1e-12:
                continue
            u /= norm

            # Perturb and project onto continuous feasible set
            d_perturbed = _project_delays(
                d + delta * u, junction_totals, junctions, num_edges
            )

            # One-point gradient estimate (single WE solve)
            _, _, sc_perturbed = solve_wardrop_equilibrium(
                network, cost_functions, d_perturbed, demand
            )
            g_hat = (dim / delta) * sc_perturbed * u

            # Gradient step and project back onto D
            d = _project_delays(
                d - eta * g_hat, junction_totals, junctions, num_edges
            )
            _, _, sc = solve_wardrop_equilibrium(network, cost_functions, d, demand)
            if sc < best_sc:
                best_sc = sc

    return best_sc


# ---------------------------------------------------------------------------
# Single sample with filtering
# ---------------------------------------------------------------------------

def _single_sample(network, config):
    """Process one sample. Returns (ratio, passed_filter) or None if degenerate.

    Each sample draws fresh cost functions, demand, and junction delays
    so that the full parameter space is explored.
    """
    junctions = network['junctions']
    num_edges = len(network['edges'])
    threshold = config['filter_threshold']
    zero_freeflow_edges = network.get('zero_freeflow_edges', set())

    # Fresh draw of cost functions and demand for this sample
    cost_functions = sample_cost_functions(num_edges, config, zero_freeflow_edges)
    demand = np.random.uniform(*config['demand_range'])

    # Sample junction delay budgets and build naive delay vector
    junction_totals = sample_junction_delays(network, config)
    naive_delays = naive_delay_vector(num_edges, junctions, junction_totals)

    # Compute SO baseline and Wardrop equilibrium
    so_mode = config.get('so_baseline', 'no_delay')
    if so_mode == 'no_delay':
        zero_delays = np.zeros(num_edges)
        _, _, so = solve_social_optimum(network, cost_functions, zero_delays, demand)
    else:  # 'naive'
        _, _, so = solve_social_optimum(network, cost_functions, naive_delays, demand)
    _, _, sc_wardrop_naive = solve_wardrop_equilibrium(network, cost_functions, naive_delays, demand)

    if so < 1e-12:
        return None

    if so_mode == 'no_delay':
        passed = True  # no filtering when SO uses zero delays
    else:
        passed = so <= (1 - threshold) * sc_wardrop_naive

    # TLC policy search for best Wardrop social cost
    method = config.get('policy_search_method', 'brute_force')
    if method == 'brute_force':
        sc_min_tlc = tlc_grid_search(network, cost_functions, junction_totals, demand, config)
    elif method == 'gradient':
        sc_min_tlc = tlc_gradient_search(network, cost_functions, junction_totals, demand, config)
    elif method == 'fkm':
        sc_min_tlc = tlc_fkm_search(network, cost_functions, junction_totals, demand, config)
    else:
        raise ValueError(f"Unknown policy_search_method: {method!r}. "
                         f"Choose 'brute_force', 'gradient', or 'fkm'.")

    return sc_min_tlc / so, passed


def _process_chunk(network, config, chunk_size, seed):
    """Process a chunk of samples. Returns (filtered_ratios, all_ratios)."""
    np.random.seed(seed)
    filtered = []
    all_ratios = []
    for _ in range(chunk_size):
        r = _single_sample(network, config)
        if r is not None:
            ratio, passed = r
            all_ratios.append(ratio)
            if passed:
                filtered.append(ratio)
    return filtered, all_ratios


# ---------------------------------------------------------------------------
# Scenario pre-sampling (for fair cross-method comparison)
# ---------------------------------------------------------------------------

def sample_scenarios(network, config, N, seed):
    """Draw N independent scenarios with a fixed seed (no policy search).

    Each entry in the returned list is either a dict (valid scenario) or
    None (degenerate -- so < 1e-12).  Storing scenarios separately
    lets every method configuration run on identical problem instances.

    Dict keys: cost_functions, demand, junction_totals, naive_delays,
               so, sc_wardrop_naive, passed.
    """
    np.random.seed(seed)
    junctions           = network['junctions']
    num_edges           = len(network['edges'])
    threshold           = config['filter_threshold']
    zero_freeflow_edges = network.get('zero_freeflow_edges', set())

    scenarios = []
    for _ in range(N):
        cost_functions  = sample_cost_functions(num_edges, config, zero_freeflow_edges)
        demand          = np.random.uniform(*config['demand_range'])
        junction_totals = sample_junction_delays(network, config)
        naive_delays    = naive_delay_vector(num_edges, junctions, junction_totals)

        so_mode = config.get('so_baseline', 'no_delay')
        if so_mode == 'no_delay':
            zero_delays = np.zeros(num_edges)
            _, _, so = solve_social_optimum(
                network, cost_functions, zero_delays, demand)
        else:  # 'naive'
            _, _, so = solve_social_optimum(
                network, cost_functions, naive_delays, demand)
        _, _, sc_wardrop_naive = solve_wardrop_equilibrium(
            network, cost_functions, naive_delays, demand)

        if so < 1e-12:
            scenarios.append(None)
            continue

        if so_mode == 'no_delay':
            passed = True
        else:
            passed = so <= (1 - threshold) * sc_wardrop_naive
        scenarios.append({
            'cost_functions':   cost_functions,
            'demand':           demand,
            'junction_totals':  junction_totals,
            'naive_delays':     naive_delays,
            'so':               so,
            'sc_wardrop_naive': sc_wardrop_naive,
            'passed':           passed,
        })
    return scenarios


def run_method_on_scenario(scenario, network, config, method_seed):
    """Run the configured policy search on one pre-sampled scenario.

    method_seed seeds all method-specific randomness (restart Dirichlet
    draws, FKM random directions) independently of scenario sampling.
    Returns (ratio, passed) where ratio = SC_min_TLC / SO,
    or None for degenerate scenarios.
    """
    if scenario is None:
        return None

    np.random.seed(method_seed)

    cost_functions  = scenario['cost_functions']
    demand          = scenario['demand']
    junction_totals = scenario['junction_totals']
    so              = scenario['so']
    passed          = scenario['passed']

    method = config.get('policy_search_method', 'brute_force')
    if method == 'brute_force':
        sc_min = tlc_grid_search(network, cost_functions, junction_totals, demand, config)
    elif method == 'gradient':
        sc_min = tlc_gradient_search(network, cost_functions, junction_totals, demand, config)
    elif method == 'fkm':
        sc_min = tlc_fkm_search(network, cost_functions, junction_totals, demand, config)
    else:
        raise ValueError(f"Unknown policy_search_method: {method!r}")

    return sc_min / so, passed


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

CHUNK_SIZE = 1000


def _print_stats(label, ratios, n_total):
    n = len(ratios)
    print(f"\n  {label}: {n:,} / {n_total:,} ({100*n/n_total:.1f}%)")
    if n > 0:
        print(f"    Mean:   {np.nanmean(ratios):.4f}")
        print(f"    Median: {np.nanmedian(ratios):.4f}")
        print(f"    Std:    {np.nanstd(ratios):.4f}")
        print(f"    Min:    {np.nanmin(ratios):.4f}")
        print(f"    Max:    {np.nanmax(ratios):.4f}")


def run_simulation(config):
    """Returns {net_name: {'filtered': array, 'all': array}} for each network."""
    results = {}

    for net_name in config['networks']:
        network = get_network(net_name)

        N = config['N']
        n_chunks = math.ceil(N / CHUNK_SIZE)
        base_rng = np.random.default_rng()
        seeds = base_rng.integers(0, 2**31, size=n_chunks).tolist()
        chunk_sizes = [min(CHUNK_SIZE, N - i * CHUNK_SIZE) for i in range(n_chunks)]

        print(f"\n{'='*55}")
        print(f"Network: {net_name}")
        print(f"Cost fn: {config['cost_function_type']}")
        print(f"Samples: {N:,}  (chunks: {n_chunks})")
        so_mode = config.get('so_baseline', 'no_delay')
        if so_mode == 'no_delay':
            print(f"SO base: no delays (filter disabled)")
        else:
            print(f"Filter:  SO_naive >= {config['filter_threshold']:.0%} better than WE_naive")
        print(f"{'='*55}")

        filtered_ratios = []
        all_ratios = []
        gen = Parallel(n_jobs=-1, return_as='generator')(
            delayed(_process_chunk)(network, config, cs, s)
            for cs, s in zip(chunk_sizes, seeds)
        )
        for chunk_filtered, chunk_all in tqdm(gen, total=n_chunks,
                                              desc=f"  {net_name}", unit="chunk"):
            filtered_ratios.extend(chunk_filtered)
            all_ratios.extend(chunk_all)

        filtered_ratios = np.array(filtered_ratios)
        all_ratios = np.array(all_ratios)
        results[net_name] = {'filtered': filtered_ratios, 'all': all_ratios}

        _print_stats('Filtered', filtered_ratios, N)
        _print_stats('All', all_ratios, N)

    return results
