"""Filter scenario results by default WE/SO ratio and produce PNG plots.

Usage:
    python filter_results.py <scenarios_csv> <min_ratio> [--output-dir DIR]

Examples:
    python filter_results.py sweep_results/triple_junction/s_to_t/fkm/scenarios.csv 1.5
    python filter_results.py sweep_results/triple_junction/s_to_t/fkm/scenarios.csv 1.2 --output-dir filtered_plots
"""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_and_filter(csv_path, min_ratio):
    """Load scenarios CSV and filter by sc_wardrop_naive / so >= min_ratio.

    Returns (headers, all_rows, filtered_rows, ratio_cols) where rows are
    dicts with numeric values parsed as floats.
    """
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        all_rows = []
        for row in reader:
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (ValueError, TypeError):
                    parsed[k] = v
            parsed['poa'] = parsed['sc_wardrop_naive'] / parsed['so']
            all_rows.append(parsed)

    ratio_cols = [h for h in headers if h.startswith('ratio_cfg')]
    filtered = [r for r in all_rows if r['poa'] >= min_ratio]
    return all_rows, filtered, ratio_cols


def _get_vals(rows, col):
    """Extract non-empty numeric values for a column."""
    vals = []
    for r in rows:
        v = r.get(col)
        if isinstance(v, (int, float)) and not np.isnan(v):
            vals.append(v)
    return np.array(vals)


def plot_overview(all_rows, filtered, min_ratio, output_dir):
    """Histogram of default WE/SO ratio, showing the filter threshold."""
    all_poa = np.array([r['poa'] for r in all_rows])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(all_poa, bins=30, edgecolor='black', alpha=0.5, label='All')
    if len(filtered) > 0:
        filt_poa = np.array([r['poa'] for r in filtered])
        ax.hist(filt_poa, bins=30, edgecolor='black', alpha=0.7,
                label=f'Filtered (>= {min_ratio})')
    ax.axvline(min_ratio, color='red', linestyle='--', linewidth=1.5,
               label=f'Threshold = {min_ratio}')
    ax.set_xlabel('Default WE / SO')
    ax.set_ylabel('Count')
    ax.set_title(f'Scenario PoA Distribution  |  '
                 f'{len(filtered)}/{len(all_rows)} pass filter')
    ax.legend()
    fig.tight_layout()
    path = os.path.join(output_dir, 'poa_overview.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


def plot_per_config(filtered, ratio_cols, min_ratio, output_dir):
    """One PNG per config: histogram of SC_min_TLC/SO for filtered scenarios."""
    if not filtered:
        print('  No scenarios pass the filter -- skipping per-config plots.')
        return

    for col in ratio_cols:
        vals = _get_vals(filtered, col)
        if len(vals) == 0:
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(vals, bins=max(5, min(30, len(vals) // 3)),
                edgecolor='black', alpha=0.7)

        median = float(np.nanmedian(vals))
        mean = float(np.nanmean(vals))
        ax.axvline(median, color='blue', linestyle='-', linewidth=1.2,
                   label=f'med={median:.4f}')
        ax.axvline(mean, color='red', linestyle='--', linewidth=1.2,
                   label=f'mean={mean:.4f}')
        ax.axvline(1.0, color='green', linestyle=':', linewidth=1,
                   label='SO = 1.0')

        ax.set_xlabel('SC_min_TLC / SO')
        ax.set_ylabel('Count')
        ax.set_title(f'{col}  |  PoA >= {min_ratio}  |  n={len(vals)}')
        ax.legend(fontsize=8)
        fig.tight_layout()

        path = os.path.join(output_dir, f'{col}.png')
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f'  Saved {path}')


def plot_all_configs_grid(filtered, ratio_cols, min_ratio, output_dir):
    """Single grid PNG with all configs side by side for easy comparison."""
    if not filtered:
        return

    n = len(ratio_cols)
    ncols = min(4, n)
    nrows = max(1, (n + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.5 * nrows))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(ratio_cols):
        ax = axes_flat[i]
        vals = _get_vals(filtered, col)
        if len(vals) == 0:
            ax.set_title(f'{col}\n(no data)', fontsize=8)
            continue

        median = float(np.nanmedian(vals))
        mean = float(np.nanmean(vals))
        ax.hist(vals, bins=max(5, min(30, len(vals) // 3)),
                edgecolor='black', alpha=0.7)
        ax.axvline(median, color='blue', linestyle='-', linewidth=1.2,
                   label=f'med={median:.3f}')
        ax.axvline(mean, color='red', linestyle='--', linewidth=1.2,
                   label=f'mean={mean:.3f}')
        ax.set_title(f'{col}  (n={len(vals)})', fontsize=8)
        ax.set_xlabel('SC_min_TLC / SO', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(f'All Configs  |  PoA >= {min_ratio}  |  '
                 f'{len(filtered)} scenarios',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(output_dir, 'all_configs_grid.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Filter scenarios by PoA and produce PNG plots.')
    parser.add_argument('csv', help='Path to scenarios.csv')
    parser.add_argument('min_ratio', type=float,
                        help='Minimum sc_wardrop_naive/so ratio to include')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory (default: next to CSV)')
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        print(f'Error: {args.csv} not found')
        sys.exit(1)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(args.csv),
                                  f'filtered_poa_{args.min_ratio}')
    os.makedirs(output_dir, exist_ok=True)

    print(f'Loading {args.csv}')
    all_rows, filtered, ratio_cols = load_and_filter(args.csv, args.min_ratio)

    print(f'{len(filtered)}/{len(all_rows)} scenarios with PoA >= {args.min_ratio}')
    print(f'Found {len(ratio_cols)} config columns: {ratio_cols}')
    print(f'Output -> {output_dir}\n')

    plot_overview(all_rows, filtered, args.min_ratio, output_dir)
    plot_per_config(filtered, ratio_cols, args.min_ratio, output_dir)
    plot_all_configs_grid(filtered, ratio_cols, args.min_ratio, output_dir)

    print(f'\nDone. {len(filtered)} scenarios, plots in {output_dir}/')


if __name__ == '__main__':
    main()
