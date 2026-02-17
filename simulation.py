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

    # Compute SO and Wardrop equilibrium for naive delays
    _, _, so_naive = solve_social_optimum(network, cost_functions, naive_delays, demand)
    _, _, sc_wardrop_naive = solve_wardrop_equilibrium(network, cost_functions, naive_delays, demand)

    if so_naive < 1e-12:
        return None

    passed = so_naive <= (1 - threshold) * sc_wardrop_naive

    # TLC grid search for best Wardrop social cost
    sc_min_tlc = tlc_grid_search(network, cost_functions, junction_totals, demand, config)

    return sc_min_tlc / so_naive, passed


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
