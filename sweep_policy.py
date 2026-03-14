"""Policy sweep: FKM vs brute-force on identical scenarios.

For each (network, OD pair), N_SCENARIOS scenarios are drawn once with a
fixed seed.  Every method configuration is evaluated on the same scenarios,
giving a fair comparison that isolates the effect of hyperparameters.

Config generation uses Latin Hypercube Sampling (LHS) so all parameters
vary simultaneously across their full ranges.

Output structure (one CSV + plots per method):
  sweep_results/{network}/{od_label}/{method}/results.csv
  sweep_results/{network}/{od_label}/{method}/histograms.pdf
  sweep_results/{network}/{od_label}/config.json

Usage:
    python sweep_policy.py
"""

import os
import time

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from networks import get_network, sioux_falls_network, sioux_falls_multi_od
from simulation import sample_scenarios, run_method_on_scenario
from output import (save_od_csv, save_scenario_csv, save_od_config,
                    plot_method_histograms)
from sioux_falls_network import OD_DEMAND


# ===================================================================
# EASY CONTROLS — edit these to configure the sweep
# ===================================================================

# --- Small networks (single built-in OD) ---
SMALL_NETWORKS = []  # ['braess', 'double_junction_braess', 'triple_junction']

# --- Sioux Falls single-OD pairs (each run independently) ---
SIOUX_FALLS_OD_PAIRS = []  # [(8, 13), (1, 20)]
SIOUX_FALLS_MAX_PATHS = 20
SIOUX_FALLS_MAX_PATH_LENGTH = 10

# --- Sioux Falls multi-OD ---
SIOUX_FALLS_MULTI_OD = [(4, 20), (16, 13), (11, 20)]
SIOUX_FALLS_MULTI_MAX_PATHS = 3
SIOUX_FALLS_MULTI_MAX_PATH_LENGTH = 7

# --- Scenario sampling ---
N_SCENARIOS   = 30
SCENARIO_SEED = 1
N_CONFIGS     = 1
LHS_SEED      = 42
N_JOBS        = -1

# --- Real Sioux Falls parameters ---
USE_REAL_COSTS   = False
USE_REAL_DEMAND  = False
REAL_NOISE_SIGMA = 0.2

# --- Output root ---
OUTPUT_DIR = 'sweep_results'

# ===================================================================
# Base configuration
# ===================================================================

_BASE_CFG = {
    'cost_function_type':   'bpr',
    'bpr_alpha':            0.15,
    'bpr_beta':             4,
    'bpr_free_flow_range':  (0.0, 200.0),
    'bpr_capacity_range':   (10, 50.0),
    'delay_budget_range':   (20.0, 400.0),
    'demand_range':         (5, 50),
    'so_solver':            'edge',
    'brute_force_n_jobs':   -1,
}

_META_KEYS = {'label', 'config_id'}

# ===================================================================
# Hyperparameter ranges per network scale
# ===================================================================

_FKM_RANGES = {
    'small': {
        'fkm_eta_over_delta':       ('log',  1e-4,  0.1),
        'policy_search_max_iter':   ('int',  50,    450),
        'policy_search_n_restarts': ('int',  1,     10),
        'fkm_delta':                ('log',  0.1,   20.0),
    },
    'sioux': {
        'fkm_eta_over_delta':       ('log',  1e-3,  0.1),
        'policy_search_max_iter':   ('int',  50,    200),
        'policy_search_n_restarts': ('int',  1,     2),
        'fkm_delta':                ('log',  0.01,  1.0),
    },
}

_BRUTE_FORCE = {
    'small': {'grid_step': 5,  'n_steps': None},
    'sioux': {'grid_step': 20, 'n_steps': 2},
}


# ===================================================================
# LHS config generation
# ===================================================================

def _lhs(n, d, seed=LHS_SEED):
    """Latin Hypercube Sampling: (n, d) array in [0, 1]."""
    rng = np.random.default_rng(seed)
    result = np.zeros((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        result[:, j] = (perm + rng.uniform(size=n)) / n
    return result


def _apply_range(u, range_spec):
    """Map unit-interval value u to parameter range."""
    kind, lo, hi = range_spec
    if kind == 'log':
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    elif kind == 'int':
        return int(np.floor(lo + u * (hi - lo + 1 - 1e-9)))
    else:
        return float(lo + u * (hi - lo))


def _make_config_label(method, index, params):
    """Build a human-readable label from method params."""
    parts = [f"{method}_cfg{index+1:02d}"]
    parts.append(f"eta{params.get('policy_search_step_size', 0):.1e}")
    parts.append(f"iter{params.get('policy_search_max_iter', 0)}")
    parts.append(f"r{params.get('policy_search_n_restarts', 1)}")
    if 'fkm_delta' in params:
        eta_od = params['policy_search_step_size'] / params['fkm_delta']
        parts.append(f"delta{params['fkm_delta']:.2f}")
        parts.append(f"eod{eta_od:.1e}")
    return '_'.join(parts)


def _build_fkm_configs(param_ranges, n_configs=N_CONFIGS, seed=LHS_SEED):
    """Generate n_configs FKM parameter dicts via LHS."""
    keys = list(param_ranges.keys())
    unit_cube = _lhs(n_configs, len(keys), seed)
    configs = []
    for i, row in enumerate(unit_cube):
        params = {k: _apply_range(row[j], param_ranges[k])
                  for j, k in enumerate(keys)}

        # Derive eta = eta_over_delta * delta
        eta_over_delta = params.pop('fkm_eta_over_delta')
        params['policy_search_step_size'] = eta_over_delta * params['fkm_delta']

        configs.append({
            'policy_search_method': 'fkm',
            'label':     _make_config_label('fkm', i, params),
            'config_id': i + 1,
            **params,
        })
    return configs


def _build_brute_force_config(scale):
    """Build the single brute-force config for a given scale."""
    bf = _BRUTE_FORCE[scale]
    if bf['n_steps'] is not None:
        return {'label': f"brute_nsteps{bf['n_steps']}", 'config_id': 1,
                'policy_search_method': 'brute_force',
                'brute_force_n_steps': bf['n_steps']}
    return {'label': f"brute_step{bf['grid_step']}", 'config_id': 1,
            'policy_search_method': 'brute_force',
            'tlc_grid_step': bf['grid_step']}


def _make_method_configs(scale):
    """Build all method configs for the given scale ('small' or 'sioux')."""
    fkm_configs = _build_fkm_configs(_FKM_RANGES[scale])
    # bf_configs = [_build_brute_force_config(scale)]
    return {
        # 'brute_force': bf_configs,
        'fkm': fkm_configs,
    }


# ===================================================================
# Task and config helpers
# ===================================================================

def _task_cfg(scale):
    """Base config with real-cost/demand flags set per network scale."""
    cfg = dict(_BASE_CFG)
    is_sioux = (scale == 'sioux')
    cfg['use_real_costs']   = USE_REAL_COSTS if is_sioux else False
    cfg['use_real_demand']  = USE_REAL_DEMAND if is_sioux else False
    cfg['real_noise_sigma'] = REAL_NOISE_SIGMA if is_sioux else 0.0
    return cfg


def _solver_cfg(method_cfg, base_cfg=None):
    """Strip metadata keys and merge with base config for the solvers."""
    base = base_cfg if base_cfg is not None else _BASE_CFG
    return {**base, **{k: v for k, v in method_cfg.items()
                        if k not in _META_KEYS}}


def _stats(ratios, n_total):
    """Compute summary statistics for a list of ratios."""
    n = len(ratios)
    if n == 0:
        return dict(n_total=n_total, n_valid=0,
                    mean=None, median=None, std=None,
                    min=None, max=None, p5=None, p95=None)
    a = np.array(ratios)
    return dict(
        n_total=n_total, n_valid=n,
        mean=float(np.nanmean(a)), median=float(np.nanmedian(a)),
        std=float(np.nanstd(a)), min=float(np.nanmin(a)),
        max=float(np.nanmax(a)), p5=float(np.percentile(a, 5)),
        p95=float(np.percentile(a, 95)),
    )


# ===================================================================
# Task building
# ===================================================================

def _build_sweep_tasks():
    """Return list of (network_obj, network_name, od_label, scale)."""
    tasks = []
    for name in SMALL_NETWORKS:
        net = get_network(name)
        o, d = net['od_pair']
        tasks.append((net, name, f'{o}_to_{d}', 'small'))

    for od in SIOUX_FALLS_OD_PAIRS:
        net = sioux_falls_network(od, max_paths=SIOUX_FALLS_MAX_PATHS,
                                  max_path_length=SIOUX_FALLS_MAX_PATH_LENGTH)
        tasks.append((net, 'sioux_falls', f'{od[0]}to{od[1]}', 'sioux'))

    if SIOUX_FALLS_MULTI_OD:
        net = sioux_falls_multi_od(
            SIOUX_FALLS_MULTI_OD, max_paths=SIOUX_FALLS_MULTI_MAX_PATHS,
            max_path_length=SIOUX_FALLS_MULTI_MAX_PATH_LENGTH)
        od_label = '+'.join(f'{o}to{d}' for o, d in SIOUX_FALLS_MULTI_OD)
        tasks.append((net, 'sioux_falls_multi', od_label, 'sioux'))

    return tasks


# ===================================================================
# Per-method execution
# ===================================================================

def _run_method(method, configs, scenarios, network, scale):
    """Run all configs for one method on all scenarios. Returns (per_cfg, ratio_grid)."""
    base = _task_cfg(scale)
    solver_cfgs = [_solver_cfg(mcfg, base) for mcfg in configs]
    n_cfgs = len(configs)

    def _run_one(ci, si, scenario, scfg):
        r = run_method_on_scenario(scenario, network, scfg, si)
        return ci, si, r

    outer_jobs = 1 if method == 'brute_force' else N_JOBS
    jobs = [delayed(_run_one)(ci, si, s, scfg)
            for ci, scfg in enumerate(solver_cfgs)
            for si, s in enumerate(scenarios)]

    gen = Parallel(n_jobs=outer_jobs, return_as='generator')(jobs)

    per_cfg = [[] for _ in configs]
    ratio_grid = np.full((len(scenarios), n_cfgs), np.nan)

    for ci, si, r in tqdm(gen, total=len(jobs),
                          desc=f"    {method}", unit="sc"):
        if r is not None:
            ratio_grid[si, ci] = r
            per_cfg[ci].append(r)

    return per_cfg, ratio_grid


def _collect_od_rows(method, configs, per_cfg, elapsed_s):
    """Build CSV rows and plot entries from per-config results."""
    od_rows = []
    plot_entries = []

    for ci, mcfg in enumerate(configs):
        ratios = np.array(per_cfg[ci])
        mean_str = f"{np.nanmean(ratios):.4f}" if len(ratios) else "N/A"
        print(f"    {mcfg['label']:45s}  n={len(ratios):3d}  mean={mean_str}")

        od_rows.append({
            'method':        method,
            'config_id':     mcfg['config_id'],
            'label':         mcfg['label'],
            'step_size':     mcfg.get('policy_search_step_size'),
            'max_iter':      mcfg.get('policy_search_max_iter'),
            'n_restarts':    mcfg.get('policy_search_n_restarts'),
            'fkm_delta':     mcfg.get('fkm_delta'),
            'tlc_grid_step': mcfg.get('tlc_grid_step'),
            **_stats(ratios.tolist(), N_SCENARIOS),
            'elapsed_s':     elapsed_s,
        })
        plot_entries.append((mcfg, ratios))

    return od_rows, plot_entries


# ===================================================================
# Main sweep
# ===================================================================

def run_policy_sweep():
    tasks = _build_sweep_tasks()
    if not tasks:
        print("Nothing to run. Set SMALL_NETWORKS or SIOUX_FALLS_OD_PAIRS.")
        return

    total_csvs = 0
    for network, net_name, od_label, scale in tasks:
        method_configs = _make_method_configs(scale)
        n_total_cfgs = sum(len(c) for c in method_configs.values())

        print(f"\n{'='*65}")
        print(f"Network : {net_name}  |  OD: {od_label}")
        print(f"Paths   : {len(network['paths'])}  |  "
              f"Junctions: {len(network['junctions'])}  |  Scale: {scale}")
        print(f"Configs : {n_total_cfgs}  |  Scenarios: {N_SCENARIOS}")
        print(f"{'='*65}")

        # Pre-sample scenarios
        print(f"  Sampling {N_SCENARIOS} scenarios (seed={SCENARIO_SEED}) ...",
              flush=True)
        t_s = time.time()
        scenarios = sample_scenarios(network, _task_cfg(scale),
                                     N_SCENARIOS, SCENARIO_SEED)
        n_valid  = sum(1 for s in scenarios if s is not None)
        print(f"  {n_valid}/{N_SCENARIOS} valid  ({time.time()-t_s:.1f}s)\n")

        # Save config
        od_dir = os.path.join(OUTPUT_DIR, net_name, od_label)
        os.makedirs(od_dir, exist_ok=True)
        save_od_config(od_dir, net_name, od_label, network,
                       method_configs, scale, _BASE_CFG, _FKM_RANGES[scale],
                       N_SCENARIOS, SCENARIO_SEED, N_CONFIGS, LHS_SEED,
                       sioux_max_paths=SIOUX_FALLS_MAX_PATHS,
                       sioux_max_path_length=SIOUX_FALLS_MAX_PATH_LENGTH)

        # Run each method
        all_od_rows = []
        for method, configs in method_configs.items():
            method_dir = os.path.join(od_dir, method)
            os.makedirs(method_dir, exist_ok=True)
            print(f"  Running {method} ({len(configs)} configs x "
                  f"{N_SCENARIOS} scenarios) ...", flush=True)

            t_method = time.time()
            per_cfg, ratio_grid = _run_method(method, configs, scenarios,
                                              network, scale)
            elapsed = round(time.time() - t_method, 1)

            od_rows, plot_entries = _collect_od_rows(method, configs,
                                                     per_cfg, elapsed)
            all_od_rows.extend(od_rows)

            save_scenario_csv(scenarios, configs, ratio_grid,
                              method, method_dir)
            net_display = net_name.replace('_', ' ').title()
            plot_method_histograms(plot_entries, method, net_display,
                                   od_label, method_dir, _BASE_CFG)
            print(f"    {method} done ({elapsed}s)")

        csv_path = save_od_csv(all_od_rows, od_dir)
        total_csvs += 1
        print(f"  -> {csv_path}  ({len(all_od_rows)} rows)")

    print(f"\nDone. {total_csvs} result files written to {OUTPUT_DIR}/")


if __name__ == '__main__':
    run_policy_sweep()
