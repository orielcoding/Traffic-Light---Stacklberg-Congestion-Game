"""Calibration ladder: measure FKM scaling with solver-precision control.

Experiment 1 (overlap): Run FKM on small/medium networks with BOTH path-flow
    and Frank-Wolfe solvers.  Same scenarios, same FKM hyperparams —
    difference isolates the "precision tax" of switching formulations.

Experiment 2 (scale ladder): Run FKM with Frank-Wolfe only at increasing
    multi-OD counts (10, 30, 50).  Combined with Exp 1, gives a
    precision-adjusted scaling curve.

Output:
    sweep_results/calibration_ladder/{network_label}/{solver_tag}/
        results.csv, fkm/scenarios.csv, fkm/histograms.pdf

Usage:
    python sweep_calibration.py                     # full ladder
    python sweep_calibration.py --quick             # triple junction only
    python sweep_calibration.py --scale-only        # skip overlap, FW only
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from networks import (get_network, sioux_falls_network, sioux_falls_multi_od,
                      sioux_falls_full_network)
from simulation import sample_scenarios, run_method_on_scenario
from output import (save_scenario_csv, plot_method_histograms)
from sioux_falls_network import OD_DEMAND


# ===================================================================
# Fixed FKM configs (not LHS — same across all scales)
# ===================================================================

FKM_CONFIGS = [
    {
        'policy_search_method': 'fkm',
        'config_id': 1,
        'label': 'fkm_A_conservative',
        'fkm_delta': 0.13,
        'policy_search_step_size': 0.0028,   # eta_over_delta ~0.022
        'policy_search_max_iter': 200,
        'policy_search_n_restarts': 3,
    },
    {
        'policy_search_method': 'fkm',
        'config_id': 2,
        'label': 'fkm_B_medium',
        'fkm_delta': 0.8,
        'policy_search_step_size': 0.008,    # eta_over_delta ~0.010
        'policy_search_max_iter': 200,
        'policy_search_n_restarts': 3,
    },
    {
        'policy_search_method': 'fkm',
        'config_id': 3,
        'label': 'fkm_C_aggressive',
        'fkm_delta': 5.0,
        'policy_search_step_size': 0.02,     # eta_over_delta ~0.004
        'policy_search_max_iter': 200,
        'policy_search_n_restarts': 3,
    },
]

# ===================================================================
# Base config (shared across all runs)
# ===================================================================

BASE_CONFIG = {
    'cost_function_type': 'bpr',
    'bpr_alpha': 0.15,
    'bpr_beta': 4,
    'bpr_free_flow_range': [0.0, 200.0],
    'bpr_capacity_range': [10.0, 50.0],
    'delay_budget_range': [30.0, 160.0],
    'demand_range': [5, 50],
    'brute_force_n_jobs': -1,
}

# Real-data flags for Sioux Falls
REAL_DATA_CFG = {
    'use_real_costs': True,
    'use_real_demand': True,
    'real_noise_sigma': 0.0,
}

# ===================================================================
# Experiment definitions
# ===================================================================

N_SCENARIOS = 100
SCENARIO_SEED = 1
N_JOBS = -1  # all cores
MAX_PATHS = 10
MAX_PATH_LENGTH = 12

# Frank-Wolfe solver settings (faster than defaults for FKM inner loop)
FW_TOL = 1e-6
FW_MAX_ITER = 1000

OUTPUT_DIR = 'sweep_results/calibration_ladder'

ALL_OD_PAIRS = list(OD_DEMAND.keys())


def _sample_od_pairs(n_ods, rng):
    """Sample n_ods unique OD pairs from Sioux Falls demand table."""
    indices = rng.choice(len(ALL_OD_PAIRS), size=n_ods, replace=False)
    return [ALL_OD_PAIRS[i] for i in indices]


def _build_experiment_tasks(args):
    """Build the list of (network, label, solver_tags, is_sioux) tasks."""
    tasks = []
    # Use a fixed RNG for OD sampling — same across runs
    rng = np.random.default_rng(42)

    if not args.scale_only:
        # --- Experiment 1: Simple networks (all 3 solvers) ---
        SIMPLE_SOLVERS = ['path', 'frank_wolfe']

        for net_name in ['braess', 'double_junction_braess', 'triple_junction']:
            net = get_network(net_name)
            tasks.append((net, net_name, SIMPLE_SOLVERS, False))

    if args.quick:
        return tasks

    # --- Experiment 2: Scale ladder (FW only) ---
    # 10-OD, 30-OD, 50-OD — all random OD pairs, frank_wolfe only

    for n_ods in [10, 30, 50]:
        od_pairs = _sample_od_pairs(n_ods, rng)
        net = sioux_falls_multi_od(od_pairs, max_paths=MAX_PATHS,
                                   max_path_length=MAX_PATH_LENGTH)
        tasks.append((net, f'sioux_{n_ods}od_fw', ['frank_wolfe'], True))

    return tasks


# ===================================================================
# Run helpers
# ===================================================================

_META_KEYS = {'label', 'config_id'}

_CSV_FIELDS = [
    'method', 'solver', 'config_id', 'label',
    'step_size', 'max_iter', 'n_restarts', 'fkm_delta', 'tlc_grid_step',
    'n_total', 'n_valid',
    'mean', 'median', 'std', 'min', 'max', 'p5', 'p95', 'elapsed_s',
]


def _save_results_csv(rows, out_dir):
    """Write results.csv with solver column."""
    import csv
    csv_path = os.path.join(out_dir, 'results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return csv_path


def _make_solver_cfg(fkm_cfg, so_solver, we_solver, is_sioux):
    """Merge FKM config with base config and solver settings."""
    cfg = dict(BASE_CONFIG)
    if is_sioux:
        cfg.update(REAL_DATA_CFG)
    cfg['so_solver'] = so_solver
    cfg['we_solver'] = we_solver
    cfg['fw_tol'] = FW_TOL
    cfg['fw_max_iter'] = FW_MAX_ITER
    # Add FKM params (skip metadata keys)
    cfg.update({k: v for k, v in fkm_cfg.items() if k not in _META_KEYS})
    return cfg


def _stats(ratios, n_total):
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


def _run_fkm(fkm_configs, scenarios, network, so_solver, we_solver, is_sioux):
    """Run FKM configs on scenarios. Returns (per_cfg, ratio_grid)."""
    solver_cfgs = [_make_solver_cfg(fc, so_solver, we_solver, is_sioux)
                   for fc in fkm_configs]
    n_cfgs = len(fkm_configs)

    def _run_one(ci, si, scenario, scfg):
        r = run_method_on_scenario(scenario, network, scfg, si)
        return ci, si, r

    jobs = [delayed(_run_one)(ci, si, s, scfg)
            for ci, scfg in enumerate(solver_cfgs)
            for si, s in enumerate(scenarios)]

    gen = Parallel(n_jobs=N_JOBS, return_as='generator')(jobs)

    per_cfg = [[] for _ in fkm_configs]
    ratio_grid = np.full((len(scenarios), n_cfgs), np.nan)

    for ci, si, r in tqdm(gen, total=len(jobs), desc="    fkm", unit="sc"):
        if r is not None:
            ratio_grid[si, ci] = r
            per_cfg[ci].append(r)

    return per_cfg, ratio_grid


def _collect_rows(fkm_configs, per_cfg, n_scenarios, elapsed_s,
                  solver_tag):
    """Build CSV rows from per-config results."""
    od_rows = []
    plot_entries = []
    for ci, fcfg in enumerate(fkm_configs):
        ratios = np.array(per_cfg[ci])
        mean_str = f"{np.nanmean(ratios):.4f}" if len(ratios) else "N/A"
        print(f"    [{solver_tag}] {fcfg['label']:30s}  "
              f"n={len(ratios):3d}  mean={mean_str}")
        od_rows.append({
            'method': 'fkm',
            'solver': solver_tag,
            'config_id': fcfg['config_id'],
            'label': fcfg['label'],
            'step_size': fcfg.get('policy_search_step_size'),
            'max_iter': fcfg.get('policy_search_max_iter'),
            'n_restarts': fcfg.get('policy_search_n_restarts'),
            'fkm_delta': fcfg.get('fkm_delta'),
            'tlc_grid_step': None,
            **_stats(ratios.tolist(), n_scenarios),
            'elapsed_s': elapsed_s,
        })
        plot_entries.append((fcfg, ratios))
    return od_rows, plot_entries


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description='FKM calibration ladder')
    parser.add_argument('--quick', action='store_true',
                        help='Only run triple junction + sioux 1-OD overlap')
    parser.add_argument('--scale-only', action='store_true',
                        help='Skip overlap experiments, FW scale ladder only')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tasks = _build_experiment_tasks(args)
    print(f"Calibration ladder: {len(tasks)} task(s)\n")

    all_results = []  # for summary at the end

    for network, net_label, solver_tags, is_sioux in tasks:
        n_paths = len(network.get('paths', []))
        n_junctions = len(network['junctions'])

        print(f"\n{'='*65}")
        print(f"Network : {net_label}")
        print(f"Paths   : {n_paths}  |  Junctions: {n_junctions}")
        print(f"Solvers : {solver_tags}")
        print(f"{'='*65}")

        for solver_tag in solver_tags:
            # Determine SO and WE solver backends
            if solver_tag == 'frank_wolfe':
                so_solver = 'frank_wolfe'
                we_solver = 'frank_wolfe'
            elif solver_tag == 'edge':
                so_solver = 'edge'
                we_solver = 'edge'
            else:  # 'path'
                so_solver = 'path'
                we_solver = 'path'

            # Build scenario-sampling config
            scenario_cfg = dict(BASE_CONFIG)
            if is_sioux:
                scenario_cfg.update(REAL_DATA_CFG)
            scenario_cfg['so_solver'] = so_solver
            scenario_cfg['we_solver'] = we_solver
            scenario_cfg['fw_tol'] = FW_TOL
            scenario_cfg['fw_max_iter'] = FW_MAX_ITER

            # Sample scenarios with fixed seed
            print(f"\n  [{solver_tag}] Sampling {N_SCENARIOS} scenarios "
                  f"(seed={SCENARIO_SEED}) ...")
            t0 = time.time()
            scenarios = sample_scenarios(network, scenario_cfg,
                                         N_SCENARIOS, SCENARIO_SEED)
            n_valid = sum(1 for s in scenarios if s is not None)
            print(f"  [{solver_tag}] {n_valid}/{N_SCENARIOS} valid "
                  f"({time.time()-t0:.1f}s)")

            # Run FKM
            print(f"  [{solver_tag}] Running FKM "
                  f"({len(FKM_CONFIGS)} configs x {N_SCENARIOS} scenarios)")
            t_method = time.time()
            per_cfg, ratio_grid = _run_fkm(
                FKM_CONFIGS, scenarios, network,
                so_solver, we_solver, is_sioux)
            elapsed = round(time.time() - t_method, 1)

            # Collect results
            od_rows, plot_entries = _collect_rows(
                FKM_CONFIGS, per_cfg, N_SCENARIOS, elapsed, solver_tag)

            # Save outputs
            out_dir = os.path.join(OUTPUT_DIR, net_label, solver_tag)
            method_dir = os.path.join(out_dir, 'fkm')
            os.makedirs(method_dir, exist_ok=True)

            save_scenario_csv(scenarios, FKM_CONFIGS, ratio_grid,
                              'fkm', method_dir)
            net_display = net_label.replace('_', ' ').title()
            plot_method_histograms(plot_entries, 'fkm', net_display,
                                   solver_tag, method_dir, BASE_CONFIG,
                                   scenarios=scenarios,
                                   real_data=is_sioux)
            # Write results CSV (with extra 'solver' column)
            _save_results_csv(od_rows, out_dir)

            # Track for summary
            for row in od_rows:
                all_results.append({
                    'network': net_label,
                    'solver': solver_tag,
                    'n_junctions': n_junctions,
                    **row,
                })

            print(f"  [{solver_tag}] Done ({elapsed}s)")

    # Print summary table
    print(f"\n\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Network':<30s} {'Solver':<12s} {'Config':<22s} "
          f"{'Valid':>5s} {'Mean':>8s} {'Median':>8s} {'Std':>8s}")
    print('-' * 100)
    for r in all_results:
        mean_s = f"{r['mean']:.4f}" if r['mean'] is not None else "N/A"
        med_s = f"{r['median']:.4f}" if r['median'] is not None else "N/A"
        std_s = f"{r['std']:.4f}" if r['std'] is not None else "N/A"
        print(f"{r['network']:<30s} {r['solver']:<12s} "
              f"{r['label']:<22s} {r['n_valid']:>5d} "
              f"{mean_s:>8s} {med_s:>8s} {std_s:>8s}")

    # Save summary CSV
    import csv
    summary_path = os.path.join(OUTPUT_DIR, 'summary.csv')
    if all_results:
        keys = all_results[0].keys()
        with open(summary_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_results)
        print(f"\nSummary saved to {summary_path}")


if __name__ == '__main__':
    main()
