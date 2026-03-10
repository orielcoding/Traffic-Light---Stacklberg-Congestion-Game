"""Policy sweep: gradient vs FKM vs brute-force on identical scenarios.

For each network, N_SCENARIOS scenarios are drawn once with a fixed seed.
Every method configuration is then evaluated on the same scenarios, giving
a fair comparison that isolates the effect of hyperparameters.

Config generation uses Latin Hypercube Sampling (LHS) so all parameters
vary simultaneously across their full ranges — 20 combinations per algorithm.

Total configs per network:
  - 1  brute force
  - 20 gradient  (LHS over step_size, max_iter, n_restarts, fd_eps)
  - 20 FKM       (LHS over step_size, max_iter, n_restarts, fkm_delta)

Outputs:
  sweep_policy_results.csv       -- statistics per config / network / subset
  sweep_policy_baseline.json     -- parameter ranges used for sampling
  plots_policy/{subset}/{network}/{method}_{network}.pdf
    Each PDF has a 4×5 grid of histograms (one per config), sorted by median.

Usage:
    python sweep_policy.py
"""

import csv
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from config import CONFIG
from networks import get_network
from simulation import sample_scenarios, run_method_on_scenario


# ---------------------------------------------------------------------------
# Fixed sweep settings
# ---------------------------------------------------------------------------

NETWORKS       = ['braess', 'double_junction_braess', 'triple_junction']
N_SCENARIOS    = 5
SCENARIO_SEED  = 1   # same for every method config — ensures identical scenarios
N_CONFIGS      = 4  # LHS samples per algorithm
LHS_SEED       = 42  # reproducible sampling

# SO baseline: 'no_delay' (zero delays, no filter) or 'naive' (random delays, 5% filter)
SO_BASELINE    = 'no_delay'

_BASE_CFG = {
    **CONFIG,
    'cost_function_type': 'bpr',
    'bpr_alpha':          0.15,
    'bpr_beta':           4,
    'so_baseline':        SO_BASELINE,
}

# ---------------------------------------------------------------------------
# Parameter ranges for LHS sampling
# ---------------------------------------------------------------------------

# Gradient parameter ranges
_GRAD_RANGES = {
    'policy_search_step_size':  ('log',   1e-5,  0.01),   # η
    'policy_search_max_iter':   ('int',   50,    400),
    'policy_search_n_restarts': ('int',   1,     10),
    'policy_search_fd_eps':     ('log',   1e-6,  1e-2),   # ε
}

# FKM parameter ranges
_FKM_RANGES = {
    'policy_search_step_size':  ('log',   1e-5,  0.01),   # η
    'policy_search_max_iter':   ('int',   50,    400),
    'policy_search_n_restarts': ('int',   1,     10),
    'fkm_delta':                ('log',   0.1,   20.0),   # δ
}

# ---------------------------------------------------------------------------
# LHS config generation
# ---------------------------------------------------------------------------

def _lhs(n, d, seed=LHS_SEED):
    """Latin Hypercube Sampling: returns (n, d) array with values in [0, 1]."""
    rng = np.random.default_rng(seed)
    result = np.zeros((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        result[:, j] = (perm + rng.uniform(size=n)) / n
    return result


def _apply_range(u, range_spec):
    """Map a unit-interval value u to the parameter range."""
    kind, lo, hi = range_spec
    if kind == 'log':
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    elif kind == 'int':
        return int(np.floor(lo + u * (hi - lo + 1 - 1e-9)))
    else:  # linear
        return float(lo + u * (hi - lo))


def _build_configs(method, param_ranges, n_configs=N_CONFIGS, seed=LHS_SEED):
    """Generate n_configs parameter dicts via LHS over param_ranges."""
    keys = list(param_ranges.keys())
    n_dims = len(keys)
    unit_cube = _lhs(n_configs, n_dims, seed)

    configs = []
    for i, row in enumerate(unit_cube):
        params = {k: _apply_range(row[j], param_ranges[k])
                  for j, k in enumerate(keys)}
        label = (f"{method}_cfg{i+1:02d}"
                 f"_step{params.get('policy_search_step_size', 0):.1e}"
                 f"_iter{params.get('policy_search_max_iter', 0)}")
        cfg = {
            'policy_search_method': method,
            'label':      label,
            'config_id':  i + 1,
            **params,
        }
        configs.append(cfg)
    return configs


# -- Brute force (1 config) --
BRUTE_FORCE_CONFIGS = [
    {
        'label':      'brute_step5',
        'config_id':  1,
        'policy_search_method': 'brute_force',
        'tlc_grid_step': 5,
    },
]

GRADIENT_CONFIGS = _build_configs('gradient', _GRAD_RANGES)
FKM_CONFIGS      = _build_configs('fkm',      _FKM_RANGES)
ALL_CONFIGS      = BRUTE_FORCE_CONFIGS + GRADIENT_CONFIGS + FKM_CONFIGS

_META_KEYS = {'label', 'config_id'}

# ---------------------------------------------------------------------------
# Display-name maps
# ---------------------------------------------------------------------------

_METHOD_DISPLAY = {
    'gradient':    'Gradient',
    'fkm':         'FKM',
    'brute_force': 'Brute Force',
}

_NET_DISPLAY = {
    'braess':                 'Braess',
    'double_junction_braess': 'Double Junction Braess',
    'triple_junction':        'Triple Junction',
}

_PARAM_SHORT = {
    'policy_search_step_size':  'η',
    'policy_search_max_iter':   'iter',
    'policy_search_n_restarts': 'r',
    'policy_search_fd_eps':     'ε',
    'fkm_delta':                'δ',
    'tlc_grid_step':            'step',
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solver_cfg(method_cfg):
    """Strip metadata keys and merge with base config for the solvers."""
    return {**_BASE_CFG, **{k: v for k, v in method_cfg.items()
                             if k not in _META_KEYS}}


def _stats(ratios, n_total):
    n = len(ratios)
    if n == 0:
        return dict(n_total=n_total, n_passed=0, pass_rate=0.0,
                    mean=None, median=None, std=None,
                    min=None, max=None, p5=None, p95=None)
    a = np.array(ratios)
    return dict(
        n_total=n_total,   n_passed=n,         pass_rate=n / n_total,
        mean=float(np.nanmean(a)),              median=float(np.nanmedian(a)),
        std=float(np.nanstd(a)),               min=float(np.nanmin(a)),
        max=float(np.nanmax(a)),               p5=float(np.percentile(a, 5)),
        p95=float(np.percentile(a, 95)),
    )


def _run_config(scenarios, network, method_cfg):
    """Evaluate one method config on all scenarios in parallel."""
    cfg = _solver_cfg(method_cfg)
    raw = Parallel(n_jobs=15)(
        delayed(run_method_on_scenario)(s, network, cfg, i)
        for i, s in enumerate(scenarios)
    )
    all_ratios = [r[0] for r in raw if r is not None]
    filtered   = [r[0] for r in raw if r is not None and r[1]]
    return np.array(filtered), np.array(all_ratios)


def _config_subtitle(mcfg):
    """Short multi-line label showing all non-method, non-meta params."""
    skip = _META_KEYS | {'policy_search_method'}
    parts = []
    for k, v in mcfg.items():
        if k in skip:
            continue
        short = _PARAM_SHORT.get(k, k)
        if isinstance(v, float):
            parts.append(f"{short}={v:.2e}")
        else:
            parts.append(f"{short}={v}")
    # Split into two lines for readability
    mid = len(parts) // 2
    return '\n'.join([' '.join(parts[:mid]), ' '.join(parts[mid:])])


# ---------------------------------------------------------------------------
# Baseline / range JSON
# ---------------------------------------------------------------------------

def _save_baseline_json(json_path):
    """Save all parameter ranges and fixed baseline settings to JSON."""
    baseline = {
        'scenario_sampling': {
            'scenario_seed':      SCENARIO_SEED,
            'n_scenarios':        N_SCENARIOS,
            'n_configs_per_algo': N_CONFIGS,
            'lhs_seed':           LHS_SEED,
            'networks':           NETWORKS,
            'cost_function_type': 'bpr',
            'bpr_alpha':          _BASE_CFG['bpr_alpha'],
            'bpr_beta':           _BASE_CFG['bpr_beta'],
            'delay_budget_range': list(_BASE_CFG['delay_budget_range']),
            'demand_range':       list(_BASE_CFG['demand_range']),
            'so_baseline':        SO_BASELINE,
            'filter_threshold':   _BASE_CFG['filter_threshold'],
        },
        'gradient_ranges': {k: list(v) for k, v in _GRAD_RANGES.items()},
        'fkm_ranges':      {k: list(v) for k, v in _FKM_RANGES.items()},
        'brute_force': {
            'tlc_grid_step': BRUTE_FORCE_CONFIGS[0]['tlc_grid_step'],
        },
    }
    with open(json_path, 'w') as f:
        json.dump(baseline, f, indent=2)
    print(f"Baseline -> {json_path}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_sweep_results(ratio_data, plots_dir):
    """Generate one figure per (method, network, subset).

    Each figure contains a grid of histograms — one per config —
    sorted by ascending median ratio so the best-performing configs appear
    top-left and direct visual comparison is easy.

    ratio_data maps (net_name, method, subset) -> [(mcfg, ratios_array), ...]
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available — skipping plots.")
        return

    NCOLS = 4

    for (net_name, method, subset), entries in ratio_data.items():
        if not entries:
            continue

        # Sort configs by median ratio (ascending = best first)
        def _median(e):
            r = e[1]
            return float(np.nanmedian(r)) if len(r) > 0 else float('inf')
        entries_sorted = sorted(entries, key=_median)

        n = len(entries_sorted)
        ncols = min(NCOLS, n)
        nrows = (n + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.5 * ncols, 3.5 * nrows),
                                 sharey=False)
        axes_flat = np.array(axes).flatten() if n > 1 else [axes]

        demand_lo, demand_hi = _BASE_CFG['demand_range']
        delay_lo,  delay_hi  = _BASE_CFG['delay_budget_range']
        fig.suptitle(
            f"{_METHOD_DISPLAY.get(method, method)}  |  "
            f"{_NET_DISPLAY.get(net_name, net_name)}  |  "
            f"{subset.capitalize()} scenarios\n"
            f"OD demand ∈ [{demand_lo}, {demand_hi}]  |  "
            f"TLC delay budget ∈ [{delay_lo}, {delay_hi}]  |  "
            f"Configs sorted by ascending median ratio",
            fontsize=11, fontweight='bold',
        )

        for rank, (mcfg, ratios) in enumerate(entries_sorted):
            ax = axes_flat[rank]
            subtitle = _config_subtitle(mcfg)
            cfg_id   = mcfg.get('config_id', rank + 1)

            if len(ratios) == 0:
                ax.set_title(f"#{cfg_id}\n{subtitle}\n(no data)", fontsize=7)
                ax.set_visible(True)
                continue

            median = float(np.nanmedian(ratios))
            mean   = float(np.nanmean(ratios))
            ax.hist(ratios, bins=min(30, max(5, len(ratios) // 10)),
                    edgecolor='black', alpha=0.7)
            ax.axvline(median, color='blue',  linestyle='-',  linewidth=1.2,
                       label=f'med={median:.3f}')
            ax.axvline(mean,   color='red',   linestyle='--', linewidth=1.2,
                       label=f'μ={mean:.3f}')
            ax.set_title(f"#{rank+1}  (cfg {cfg_id})\n{subtitle}", fontsize=7)
            so_label = 'SO (no delay)' if SO_BASELINE == 'no_delay' else 'SO_naive'
            ax.set_xlabel(f'SC_min_TLC / {so_label}', fontsize=7)
            ax.set_ylabel('Count', fontsize=7)
            ax.tick_params(labelsize=6)
            ax.legend(fontsize=6)

        # Hide unused axes
        for ax in axes_flat[n:]:
            ax.set_visible(False)

        fig.tight_layout(rect=(0, 0, 1, 0.93))

        out_dir  = os.path.join(plots_dir, subset, net_name)
        os.makedirs(out_dir, exist_ok=True)
        filepath = os.path.join(out_dir, f"{method}_{net_name}.pdf")
        fig.savefig(filepath, bbox_inches='tight')
        plt.close(fig)

    print(f"Plots   -> {plots_dir}/")


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    'network', 'method', 'config_id', 'label',
    'step_size', 'max_iter', 'n_restarts', 'fd_eps', 'fkm_delta', 'tlc_grid_step',
    'subset', 'n_total', 'n_passed', 'pass_rate',
    'mean', 'median', 'std', 'min', 'max', 'p5', 'p95', 'elapsed_s',
]


def run_policy_sweep(csv_path='sweep_policy_results.csv',
                     json_path='sweep_policy_baseline.json',
                     plots_dir='plots_policy'):
    rows = []
    # ratio_data[(net, method, subset)] = [(mcfg, array), ...]
    ratio_data = {}

    for net_name in NETWORKS:
        network = get_network(net_name)
        print(f"\n{'='*60}")
        print(f"Network : {net_name}")
        print(f"Configs : {len(ALL_CONFIGS)}  |  Scenarios: {N_SCENARIOS}")
        print(f"{'='*60}")

        print(f"  Pre-sampling {N_SCENARIOS} scenarios (seed={SCENARIO_SEED}) ...", flush=True)
        t_s = time.time()
        scenarios = sample_scenarios(network, _BASE_CFG, N_SCENARIOS, SCENARIO_SEED)
        n_valid   = sum(1 for s in scenarios if s is not None)
        n_passed  = sum(1 for s in scenarios if s is not None and s['passed'])
        print(f"  {n_valid}/{N_SCENARIOS} valid  |  {n_passed} pass filter  "
              f"({time.time()-t_s:.1f}s)\n")

        for mcfg in tqdm(ALL_CONFIGS, desc=f'  {net_name}', unit='cfg'):
            method    = mcfg['policy_search_method']
            config_id = mcfg['config_id']

            t0 = time.time()
            filtered, all_r = _run_config(scenarios, network, mcfg)
            elapsed = round(time.time() - t0, 1)

            mean_str = f"{np.nanmean(all_r):.4f}" if len(all_r) else "N/A"
            tqdm.write(f"    {mcfg['label']:45s}  "
                       f"all={len(all_r):3d}  mean={mean_str}  ({elapsed}s)")

            subsets = [('all', all_r)]
            if SO_BASELINE != 'no_delay':
                subsets.insert(0, ('filtered', filtered))
            for subset, ratios in subsets:
                rows.append({
                    'network':       net_name,
                    'method':        method,
                    'config_id':     config_id,
                    'label':         mcfg['label'],
                    'step_size':     mcfg.get('policy_search_step_size'),
                    'max_iter':      mcfg.get('policy_search_max_iter'),
                    'n_restarts':    mcfg.get('policy_search_n_restarts'),
                    'fd_eps':        mcfg.get('policy_search_fd_eps'),
                    'fkm_delta':     mcfg.get('fkm_delta'),
                    'tlc_grid_step': mcfg.get('tlc_grid_step'),
                    'subset':        subset,
                    **_stats(ratios.tolist(), N_SCENARIOS),
                    'elapsed_s':     elapsed,
                })
                key = (net_name, method, subset)
                ratio_data.setdefault(key, []).append((mcfg, ratios))

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV     -> {csv_path}  ({len(rows)} rows)")

    _save_baseline_json(json_path)
    _plot_sweep_results(ratio_data, plots_dir)

    n_subsets = 1 if SO_BASELINE == 'no_delay' else 2
    print(f"\nDone.  ({len(ALL_CONFIGS)} configs × {len(NETWORKS)} networks "
          f"× {n_subsets} subset{'s' if n_subsets > 1 else ''} "
          f"= {len(ALL_CONFIGS) * len(NETWORKS) * n_subsets} expected rows)")


if __name__ == '__main__':
    run_policy_sweep()
