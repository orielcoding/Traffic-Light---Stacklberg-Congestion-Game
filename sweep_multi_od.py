"""Multi-OD sweep: vary number of OD pairs, sample random ODs from Sioux Falls.

For each n_ods in [10, 30, 50, 100, 200], randomly sample OD pairs from the
Sioux Falls demand table, build a multi-OD network, and run FKM policy search.
Results are grouped by n_ods (not specific OD combination).

Same infrastructure as sweep_policy.py — reads the same JSON config for
hyperparameter ranges, real-data flags, and solver settings.  Only the task
building differs: OD pairs are randomly sampled instead of listed.

Output structure:
  sweep_results/multi_od_sweep/{n_ods}_OD/fkm/scenarios.csv
  sweep_results/multi_od_sweep/{n_ods}_OD/fkm/histograms.pdf
  sweep_results/multi_od_sweep/{n_ods}_OD/results.csv

Usage:
    python sweep_multi_od.py
    python sweep_multi_od.py path/to/config.json   # custom config file
"""

import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from networks import sioux_falls_multi_od
from simulation import sample_scenarios, run_method_on_scenario
from output import (save_od_csv, save_scenario_csv, plot_method_histograms)
from sioux_falls_network import OD_DEMAND


# ===================================================================
# Load configuration from JSON (same as sweep_policy.py)
# ===================================================================

_DEFAULT_CONFIG_FILE = os.path.join(os.path.dirname(__file__),
                                    'sweep_policy_baseline.json')

def _load_sweep_config(path=None):
    path = path or _DEFAULT_CONFIG_FILE
    with open(path) as f:
        return json.load(f)

_C = _load_sweep_config(sys.argv[1] if len(sys.argv) > 1 else None)

# --- Scenario sampling ---
_ss           = _C['scenario_sampling']
N_CONFIGS     = _ss['n_configs']
LHS_SEED      = _ss['lhs_seed']
SCENARIO_SEED = _ss['scenario_seed']

# --- Parallelism ---
N_JOBS = _C['n_jobs']

# --- Real Sioux Falls parameters ---
_rd              = _C['real_data']
USE_REAL_COSTS   = _rd['use_real_costs']
USE_REAL_DEMAND  = _rd['use_real_demand']
REAL_NOISE_SIGMA = _rd['real_noise_sigma']

# --- Base solver config ---
_BASE_CFG  = _C['base_config']
_META_KEYS = {'label', 'config_id'}

# --- Hyperparameter ranges ---
_FKM_RANGES = _C['fkm_ranges']['sioux']

# --- Network building ---
_nets = _C['networks']
MAX_PATHS       = _nets['sioux_falls_multi_max_paths']
MAX_PATH_LENGTH = _nets['sioux_falls_multi_max_path_length']

# ===================================================================
# Multi-OD specific configuration
# ===================================================================

OD_GROUPS = [
    # (n_ods, n_scenarios)
    (30, 60)
]

OUTPUT_DIR = 'sweep_results/multi_od_sweep'

ALL_OD_PAIRS = list(OD_DEMAND.keys())


# ===================================================================
# LHS config generation (same as sweep_policy.py)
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


def _build_fkm_configs():
    """Generate N_CONFIGS FKM parameter dicts via LHS."""
    keys = list(_FKM_RANGES.keys())
    unit_cube = _lhs(N_CONFIGS, len(keys))
    configs = []
    for i, row in enumerate(unit_cube):
        params = {k: _apply_range(row[j], _FKM_RANGES[k])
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


# ===================================================================
# Helpers (same as sweep_policy.py)
# ===================================================================

def _task_cfg():
    """Base config with real-cost/demand flags for Sioux Falls."""
    cfg = dict(_BASE_CFG)
    cfg['use_real_costs']   = USE_REAL_COSTS
    cfg['use_real_demand']  = USE_REAL_DEMAND
    cfg['real_noise_sigma'] = REAL_NOISE_SIGMA
    return cfg


def _solver_cfg(method_cfg):
    """Strip metadata keys and merge with base config for the solvers."""
    base = _task_cfg()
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


def _sample_od_pairs(n_ods, rng):
    """Sample n_ods unique OD pairs from Sioux Falls demand table."""
    indices = rng.choice(len(ALL_OD_PAIRS), size=n_ods, replace=False)
    return [ALL_OD_PAIRS[i] for i in indices]


# ===================================================================
# Per-method execution (same pattern as sweep_policy._run_method)
# ===================================================================

def _run_method(method, configs, scenarios, network):
    """Run all configs for one method on all scenarios. Returns (per_cfg, ratio_grid)."""
    solver_cfgs = [_solver_cfg(mcfg) for mcfg in configs]
    n_cfgs = len(configs)

    def _run_one(ci, si, scenario, scfg):
        r = run_method_on_scenario(scenario, network, scfg, si)
        return ci, si, r

    jobs = [delayed(_run_one)(ci, si, s, scfg)
            for ci, scfg in enumerate(solver_cfgs)
            for si, s in enumerate(scenarios)]

    gen = Parallel(n_jobs=N_JOBS, return_as='generator')(jobs)

    per_cfg = [[] for _ in configs]
    ratio_grid = np.full((len(scenarios), n_cfgs), np.nan)

    for ci, si, r in tqdm(gen, total=len(jobs),
                          desc=f"    {method}", unit="sc"):
        if r is not None:
            ratio_grid[si, ci] = r
            per_cfg[ci].append(r)

    return per_cfg, ratio_grid


def _collect_od_rows(method, configs, per_cfg, n_scenarios, elapsed_s):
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
            **_stats(ratios.tolist(), n_scenarios),
            'elapsed_s':     elapsed_s,
        })
        plot_entries.append((mcfg, ratios))

    return od_rows, plot_entries


# ===================================================================
# Main sweep
# ===================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(123)

    fkm_configs = _build_fkm_configs()
    method = 'fkm'

    total_csvs = 0
    for n_ods, n_scenarios in OD_GROUPS:
        print(f"\n{'='*65}")
        print(f"  n_ods = {n_ods}  |  n_scenarios = {n_scenarios}")
        print(f"{'='*65}")

        # Sample random OD pairs
        od_pairs = _sample_od_pairs(n_ods, rng)
        print(f"  Sampled {len(od_pairs)} OD pairs from Sioux Falls")

        # Build multi-OD network
        print(f"  Building network (max_paths={MAX_PATHS}, "
              f"max_length={MAX_PATH_LENGTH}) ...")
        t0 = time.time()
        network = sioux_falls_multi_od(
            od_pairs,
            max_paths=MAX_PATHS,
            max_path_length=MAX_PATH_LENGTH,
        )
        n_paths = len(network.get('paths', []))
        print(f"  Network built in {time.time()-t0:.1f}s  |  "
              f"Paths: {n_paths}  |  "
              f"Junctions: {len(network['junctions'])}")

        # Sample scenarios
        print(f"  Sampling {n_scenarios} scenarios "
              f"(seed={SCENARIO_SEED}) ...", flush=True)
        t0 = time.time()
        scenarios = sample_scenarios(network, _task_cfg(),
                                     n_scenarios, SCENARIO_SEED)
        n_valid = sum(1 for s in scenarios if s is not None)
        print(f"  {n_valid}/{n_scenarios} valid ({time.time()-t0:.1f}s)\n")

        # Output dirs
        od_label = f'{n_ods}_OD'
        od_dir = os.path.join(OUTPUT_DIR, od_label)
        method_dir = os.path.join(od_dir, method)
        os.makedirs(method_dir, exist_ok=True)

        # Run FKM
        print(f"  Running {method} ({len(fkm_configs)} configs x "
              f"{n_scenarios} scenarios) ...", flush=True)

        t_method = time.time()
        per_cfg, ratio_grid = _run_method(method, fkm_configs,
                                           scenarios, network)
        elapsed = round(time.time() - t_method, 1)

        od_rows, plot_entries = _collect_od_rows(method, fkm_configs,
                                                  per_cfg, n_scenarios,
                                                  elapsed)

        # Save CSV and plots
        save_scenario_csv(scenarios, fkm_configs, ratio_grid,
                          method, method_dir)
        net_display = 'Sioux Falls Multi-OD'
        plot_method_histograms(plot_entries, method, net_display,
                               od_label, method_dir, _BASE_CFG,
                               scenarios=scenarios, real_data=True)
        csv_path = save_od_csv(od_rows, od_dir)
        total_csvs += 1

        print(f"    {method} done ({elapsed}s)")
        print(f"  -> {csv_path}  ({len(od_rows)} rows)")

    print(f"\nDone. {total_csvs} result files written to {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
