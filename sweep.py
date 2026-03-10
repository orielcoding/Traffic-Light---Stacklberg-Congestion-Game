"""Hyperparameter sweep with CSV stats output."""

import csv
import time
import numpy as np

from config import CONFIG
from simulation import run_simulation
from main import plot_results


def compute_stats(ratios, n_total):
    """Compute summary statistics for a ratio array."""
    n_passed = len(ratios)
    if n_passed == 0:
        return {
            'n_total': n_total, 'n_passed': 0, 'pass_rate': 0,
            'mean': None, 'median': None, 'std': None,
            'min': None, 'max': None, 'p5': None, 'p95': None,
        }
    return {
        'n_total': n_total,
        'n_passed': n_passed,
        'pass_rate': n_passed / n_total,
        'mean': np.nanmean(ratios),
        'median': np.nanmedian(ratios),
        'std': np.nanstd(ratios),
        'min': np.nanmin(ratios),
        'max': np.nanmax(ratios),
        'p5': np.percentile(ratios, 5),
        'p95': np.percentile(ratios, 95),
    }


# ---- Hyperparameter grid ----

BPR_CONFIGS = [
    {'bpr_alpha': 0.15, 'bpr_beta': 4},
    {'bpr_alpha': 0.5,  'bpr_beta': 4},
    {'bpr_alpha': 1.0,  'bpr_beta': 4},
    {'bpr_alpha': 0.15, 'bpr_beta': 2},
    {'bpr_alpha': 0.5,  'bpr_beta': 2},
    {'bpr_alpha': 1.0,  'bpr_beta': 2},
]

POLY_CONFIGS = [
    {'poly_max_rank': 1},
    {'poly_max_rank': 2},
    {'poly_max_rank': 3},
    {'poly_max_rank': 4},
]

CSV_FIELDS = [
    'network', 'cost_type', 'params', 'subset',
    'n_total', 'n_passed', 'pass_rate',
    'mean', 'median', 'std', 'min', 'max', 'p5', 'p95', 'elapsed_s',
]


def run_sweep(networks, n_samples=1000, csv_path='sweep_results.csv'):
    rows = []

    for net_name in networks:
        print(f"\n{'#'*60}")
        print(f"# NETWORK: {net_name}")
        print(f"{'#'*60}")

        # BPR sweep
        for bpr_params in BPR_CONFIGS:
            label = f"bpr alpha={bpr_params['bpr_alpha']} beta={bpr_params['bpr_beta']}"
            cfg = {**CONFIG,
                   'networks': [net_name],
                   'N': n_samples,
                   'cost_function_type': 'bpr',
                   **bpr_params}

            t0 = time.time()
            np.random.seed(42)
            results = run_simulation(cfg)
            elapsed = time.time() - t0
            plot_results(results, cfg)

            data = results[net_name]
            for subset in ['filtered', 'all']:
                ratios = data[subset]
                stats = compute_stats(ratios, n_samples)
                rows.append({
                    'network': net_name,
                    'cost_type': 'bpr',
                    'params': f"a={bpr_params['bpr_alpha']},b={bpr_params['bpr_beta']}",
                    'subset': subset,
                    **stats,
                    'elapsed_s': round(elapsed, 1),
                })
            print(f"  {label} done in {elapsed:.1f}s")

        # Polynomial sweep
        for poly_params in POLY_CONFIGS:
            rank = poly_params['poly_max_rank']
            label = f"polynomial rank={rank}"
            cfg = {**CONFIG,
                   'networks': [net_name],
                   'N': n_samples,
                   'cost_function_type': 'polynomial',
                   **poly_params}

            t0 = time.time()
            np.random.seed(42)
            results = run_simulation(cfg)
            elapsed = time.time() - t0
            plot_results(results, cfg)

            data = results[net_name]
            for subset in ['filtered', 'all']:
                ratios = data[subset]
                stats = compute_stats(ratios, n_samples)
                rows.append({
                    'network': net_name,
                    'cost_type': 'polynomial',
                    'params': f"rank={rank}",
                    'subset': subset,
                    **stats,
                    'elapsed_s': round(elapsed, 1),
                })
            print(f"  {label} done in {elapsed:.1f}s")

    # Write CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved to {csv_path}")


if __name__ == '__main__':
    run_sweep(['braess'], csv_path='results.csv', n_samples=4)#, 'double_junction_braess', 'triple_junction']
