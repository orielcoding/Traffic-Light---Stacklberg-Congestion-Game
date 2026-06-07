"""CSV, JSON, and plot output for policy sweep results."""

import csv
import json
import os

import numpy as np


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_METHOD_DISPLAY = {
    'fkm':         'FKM',
    'brute_force': 'Brute Force',
}

_PARAM_SHORT = {
    'policy_search_step_size':  '\u03b7',      # η
    'policy_search_max_iter':   'iter',
    'policy_search_n_restarts': 'r',
    'fkm_delta':                '\u03b4',      # δ
    'tlc_grid_step':            'step',
}

_META_KEYS = {'label', 'config_id'}

_SOLVER_DISPLAY = {
    'path':        ('path-flow', 'SLSQP'),
    'edge':        ('edge-flow', 'trust-constr'),
    'frank_wolfe': ('edge-flow', 'Frank-Wolfe'),
}


def config_subtitle(mcfg):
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
    mid = len(parts) // 2
    return '\n'.join([' '.join(parts[:mid]), ' '.join(parts[mid:])])


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    'method', 'config_id', 'label',
    'step_size', 'max_iter', 'n_restarts', 'fkm_delta', 'tlc_grid_step',
    'n_total', 'n_valid',
    'mean', 'median', 'std', 'min', 'max', 'p5', 'p95', 'elapsed_s',
]


def save_od_csv(rows, od_dir):
    """Write a single results.csv for this OD pair (all methods combined)."""
    csv_path = os.path.join(od_dir, 'results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _bpr_edge_fields(num_edges):
    """Return ordered BPR column names for all edges."""
    return ([f"t0_{i}" for i in range(num_edges)]
            + [f"cap_{i}" for i in range(num_edges)])


def save_scenario_csv(scenarios, configs, ratio_grid, method, method_dir,
                      min_poa=None):
    """Write a wide-format CSV: one row per scenario.

    Single brute-force config: ratio columns simplified to a single 'ratio'.
    Multi-config (FKM sweep): one ratio_cfg{N} column per config plus
    min_ratio / max_ratio / mean_ratio cross-config summary.

    Scenario columns (both modes):
      scenario_id, demand, so, poa_naive, total_delay_budget,
      naive_mov_delays, t0_{i}, cap_{i} (per edge),
      demand_over_min_cap, delay_share

    demand_over_min_cap = demand / min(edge capacities)
      → congestion pressure; PoA tends to explode when this > 1.
    delay_share = total_delay_budget / (demand * mean_t0)
      → fraction of travel cost that is delay vs. free-flow time.

    File name encodes n (accepted scenarios) and f (PoA filter threshold),
    e.g. scenarios_n=50_f=1.5.csv or scenarios_n=100_f=none.csv.
    """
    is_single_brute_force = (len(configs) == 1
                             and configs[0].get('policy_search_method') == 'brute_force')

    # Determine edge count from first valid scenario
    first_s = next((s for s in scenarios if s is not None), None)
    num_edges = len(first_s['cost_functions']) if first_s is not None else 0
    edge_fields = _bpr_edge_fields(num_edges)

    # Ratio columns
    if is_single_brute_force:
        ratio_cols = ['ratio']
    else:
        ratio_cols = ([f"ratio_cfg{mcfg['config_id']:02d}" for mcfg in configs]
                      + ['min_ratio', 'max_ratio', 'mean_ratio'])

    fields = (['scenario_id', 'demand', 'so', 'poa_naive',
               'total_delay_budget', 'naive_mov_delays']
              + edge_fields
              + ['demand_over_min_cap', 'delay_share']
              + ratio_cols)

    n_accepted = sum(1 for s in scenarios if s is not None)
    f_tag = f"{min_poa}" if (min_poa is not None and min_poa > 1.0) else "none"
    fname = f"scenarios_n={n_accepted}_f={f_tag}.csv"

    csv_path = os.path.join(method_dir, fname)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for si, s in enumerate(scenarios):
            if s is None:
                continue

            cfs = s['cost_functions']
            d = s['demand']
            demand_scalar = float(np.sum(d)) if not np.isscalar(d) else float(d)
            demand_str = round(d, 4) if np.isscalar(d) else '|'.join(f'{x:.4f}' for x in d)
            total_budget = sum(s['junction_totals'].values())
            poa_naive = round(s['sc_wardrop_naive'] / s['so'], 6) if s['so'] > 1e-12 else ''

            # Naive movement delays as pipe-separated string
            ndv = s.get('naive_mov_delays')
            naive_delays_str = ('|'.join(f'{v:.4f}' for v in ndv)
                                if ndv is not None else '')

            # BPR params per edge (free_flow / capacity)
            edge_row = {}
            caps = []
            t0s = []
            for i, cf in enumerate(cfs):
                t0  = getattr(cf, 'free_flow', None)
                cap = getattr(cf, 'capacity',  None)
                edge_row[f"t0_{i}"]  = round(t0,  4) if t0  is not None else ''
                edge_row[f"cap_{i}"] = round(cap, 4) if cap is not None else ''
                if cap is not None:
                    caps.append(cap)
                if t0 is not None:
                    t0s.append(t0)

            min_cap  = min(caps) if caps else None
            mean_t0  = float(np.mean(t0s)) if t0s else None
            demand_over_min_cap = (round(demand_scalar / min_cap, 4)
                                   if min_cap and min_cap > 0 else '')
            delay_share = (round(total_budget / (demand_scalar * mean_t0), 4)
                           if mean_t0 and mean_t0 > 0 and demand_scalar > 0 else '')

            row = {
                'scenario_id':        si,
                'demand':             demand_str,
                'so':                 round(s['so'], 4),
                'poa_naive':          poa_naive,
                'total_delay_budget': round(total_budget, 4),
                'naive_mov_delays':   naive_delays_str,
                **edge_row,
                'demand_over_min_cap': demand_over_min_cap,
                'delay_share':         delay_share,
            }

            if is_single_brute_force:
                r = ratio_grid[si, 0]
                row['ratio'] = round(float(r), 6) if not np.isnan(r) else ''
            else:
                row_ratios = ratio_grid[si]
                valid = row_ratios[~np.isnan(row_ratios)]
                for ci, mcfg in enumerate(configs):
                    lbl = f"ratio_cfg{mcfg['config_id']:02d}"
                    row[lbl] = round(ratio_grid[si, ci], 6) if not np.isnan(ratio_grid[si, ci]) else ''
                row['min_ratio']  = round(float(np.nanmin(valid)), 6) if len(valid) else ''
                row['max_ratio']  = round(float(np.nanmax(valid)), 6) if len(valid) else ''
                row['mean_ratio'] = round(float(np.nanmean(valid)), 6) if len(valid) else ''

            writer.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# Plot output
# ---------------------------------------------------------------------------

def _compute_poa_stats(scenarios):
    """Compute mean and min PoA (WE_naive / SO_naive) from valid scenarios.

    Returns (mean_poa, min_poa) or (None, None) if no valid scenarios.
    """
    poa_values = []
    for s in scenarios:
        if s is not None and s['so'] > 1e-12:
            poa_values.append(s['sc_wardrop_naive'] / s['so'])
    if not poa_values:
        return None, None
    return float(np.mean(poa_values)), float(np.min(poa_values))


def _compute_default_poa(scenarios):
    """Compute mean PoA (WE_naive / SO_naive) from valid scenarios."""
    mean_poa, _ = _compute_poa_stats(scenarios)
    return mean_poa


def plot_method_histograms(entries, method, net_display, od_label, method_dir,
                           base_cfg, scenarios=None, real_data=False,
                           min_poa=None, n_requested=None):
    """Generate a single PDF with histogram grid for one method's configs.

    min_poa:     PoA filter threshold used when sampling (None = no filter).
    n_requested: target number of scenarios requested (before filtering).
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    if not entries:
        return

    def _mean(e):
        r = e[1]
        return float(np.nanmean(r)) if len(r) > 0 else float('inf')
    entries_sorted = sorted(entries, key=_mean)

    NCOLS = 4
    n = len(entries_sorted)
    ncols = min(NCOLS, n)
    nrows = max(1, (n + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.5 * nrows),
                             sharey=False)
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    # --- scenario count and PoA stats ---
    n_valid = sum(1 for s in (scenarios or []) if s is not None)
    if n_requested is not None:
        n_str = f"n={n_valid}/{n_requested}"
    else:
        n_str = f"n={n_valid}"

    use_filter = (min_poa is not None and min_poa > 1.0)
    filter_str = f"PoA filter\u2265{min_poa}" if use_filter else "no PoA filter"

    poa_obs_str = ''
    if scenarios is not None:
        mean_poa_obs, min_poa_obs = _compute_poa_stats(scenarios)
        if mean_poa_obs is not None:
            poa_obs_str = (f'  |  PoA mean={mean_poa_obs:.4f}'
                           f'  min={min_poa_obs:.4f}')

    we_solver = base_cfg.get('we_solver', 'path')
    so_solver = base_cfg.get('so_solver', 'path')
    we_form, we_alg = _SOLVER_DISPLAY.get(we_solver, (we_solver, we_solver))
    so_form, so_alg = _SOLVER_DISPLAY.get(so_solver, (so_solver, so_solver))
    solver_line = (f"WE: {we_form}/{we_alg}  |  SO: {so_form}/{so_alg}")

    if real_data:
        subtitle_line = f"real data  |  sorted by mean"
    else:
        demand_lo, demand_hi = base_cfg['demand_range']
        delay_lo,  delay_hi  = base_cfg['delay_budget_range']
        subtitle_line = (f"demand \u2208 [{demand_lo}, {demand_hi}]  |  "
                         f"delay budget \u2208 [{delay_lo}, {delay_hi}]  |  "
                         f"sorted by mean")

    fig.suptitle(
        f"{_METHOD_DISPLAY.get(method, method)}  |  "
        f"{net_display}  |  OD {od_label}  |  "
        f"{n_str}  |  {filter_str}{poa_obs_str}\n"
        f"{solver_line}\n"
        f"{subtitle_line}",
        fontsize=11, fontweight='bold',
    )

    for rank, (mcfg, ratios) in enumerate(entries_sorted):
        ax = axes_flat[rank]
        subtitle = config_subtitle(mcfg)
        cfg_id = mcfg.get('config_id', rank + 1)

        if len(ratios) == 0:
            ax.set_title(f"#{cfg_id}\n{subtitle}\n(no data)", fontsize=7)
            continue

        median = float(np.nanmedian(ratios))
        mean   = float(np.nanmean(ratios))
        n_bins = min(30, max(5, len(ratios) // 10))
        if np.ptp(ratios) < 1e-12:
            n_bins = 1
        ax.hist(ratios, bins=n_bins, edgecolor='black', alpha=0.7)
        ax.axvline(median, color='blue',  linestyle='-',  linewidth=1.2,
                   label=f'med={median:.3f}')
        ax.axvline(mean,   color='red',   linestyle='--', linewidth=1.2,
                   label=f'\u03bc={mean:.3f}')
        ax.set_title(f"#{rank+1}  (cfg {cfg_id})\n{subtitle}", fontsize=7)
        ax.set_xlabel('SC_min_TLC / SO_naive_delay', fontsize=7)
        ax.set_ylabel('Count', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    f_tag = f"{min_poa}" if use_filter else "none"
    fname = f"histograms_n={n_valid}_f={f_tag}.pdf"
    filepath = os.path.join(method_dir, fname)
    fig.savefig(filepath, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Config JSON (saved per OD directory)
# ---------------------------------------------------------------------------

def save_od_config(od_dir, network_name, od_label, network, method_configs,
                   scale, base_cfg, fkm_ranges, n_scenarios, scenario_seed,
                   n_configs, lhs_seed,
                   sioux_max_paths=None, sioux_max_path_length=None):
    """Save configuration metadata for this (network, OD) run."""
    info = {
        'network':            network_name,
        'od_pair':            od_label,
        'num_edges':          len(network['edges']),
        'num_paths':          len(network.get('paths', [])),
        'num_junctions':      len(network['junctions']),
        'junctions':          {str(j): inc for j, inc in network['junctions'].items()},
        'num_movements':      network.get('num_movements', 0),
        'movements':          {str(j): [[int(a), int(b)] for a, b in movs]
                               for j, movs in network.get('movements', {}).items()},
        'scenario_seed':      scenario_seed,
        'n_scenarios':        n_scenarios,
        'n_configs_per_algo': n_configs,
        'lhs_seed':           lhs_seed,
        'cost_function_type': 'bpr',
        'bpr_alpha':          base_cfg['bpr_alpha'],
        'bpr_beta':           base_cfg['bpr_beta'],
        'delay_budget_range': list(base_cfg['delay_budget_range']),
        'demand_range':       list(base_cfg['demand_range']),
        'fkm_ranges':         {k: list(v) for k, v in fkm_ranges.items()},
        'brute_force_step':   (method_configs['brute_force'][0].get('tlc_grid_step')
                              if 'brute_force' in method_configs else None),
        'brute_force_n_steps': (method_configs['brute_force'][0].get('brute_force_n_steps')
                               if 'brute_force' in method_configs else None),
    }
    if scale == 'sioux':
        info['max_paths']       = sioux_max_paths
        info['max_path_length'] = sioux_max_path_length

    path = os.path.join(od_dir, 'config.json')
    with open(path, 'w') as f:
        json.dump(info, f, indent=2)
    return path
