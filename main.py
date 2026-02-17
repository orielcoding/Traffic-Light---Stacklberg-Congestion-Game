"""Entry point for the Traffic Light Congestion Game simulation."""

import os
import numpy as np

from config import CONFIG
from simulation import run_simulation


def _make_filename(config):
    cost_type = config['cost_function_type']
    if cost_type == 'polynomial':
        return f"N{config['N']}_step{config['tlc_grid_step']}_rank{config['poly_max_rank']}"
    elif cost_type == 'bpr':
        return f"N{config['N']}_step{config['tlc_grid_step']}_alpha{config['bpr_alpha']}_beta{config['bpr_beta']}"
    else:
        raise ValueError(f"Unknown cost function type: {cost_type}")


def _plot_single(ax, ratios, name, tag, n_valid, label):
    median = np.nanmedian(ratios)
    mean = np.nanmean(ratios)
    ax.hist(ratios, bins=min(60, max(10, len(ratios) // 20)),
            edgecolor='black', alpha=0.7)
    ax.axvline(median, color='blue', linestyle='-',
               label=f'median = {median:.3f}')
    ax.axvline(mean, color='red', linestyle='--',
               label=f'mean = {mean:.3f}')
    ax.set_title(f'{name} | {tag} | {label}  (N = {n_valid:,})')
    ax.set_xlabel('SC_min_TLC / SO_naive')
    ax.set_ylabel('Count')
    ax.legend()


def plot_results(results, config):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available — skipping plots.")
        return

    cost_type = config['cost_function_type']
    tag = f"poly_rank" if cost_type == 'polynomial' else cost_type
    base_name = _make_filename(config)

    for name, data in results.items():
        for subset, folder in [('filtered', 'plots_filtered'), ('all', 'plots_all')]:
            ratios = data[subset]
            n_valid = len(ratios)
            if n_valid == 0:
                print(f"\n  No {subset} samples for {name} — skipping.")
                continue

            out_dir = os.path.join(folder, name, tag)
            os.makedirs(out_dir, exist_ok=True)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            _plot_single(ax, ratios, name, tag, n_valid, subset)
            fig.tight_layout()

            filename = os.path.join(out_dir, f'{base_name}.pdf')
            fig.savefig(filename)
            plt.close(fig)
            print(f"  Plot saved to {filename}")


if __name__ == '__main__':
    np.random.seed(42)
    results = run_simulation(CONFIG)
    plot_results(results, CONFIG)
