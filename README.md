# Traffic Light Congestion Game Simulation

Monte Carlo simulation comparing naive delay allocation against optimized Traffic Light Control (TLC) policy on traffic networks under selfish routing.

## Motivation

In traffic networks with junctions (traffic lights), a central planner can distribute delay budgets across incoming edges at each junction. Selfish drivers then route according to Wardrop equilibrium. The question: **can an optimized TLC policy reduce the social cost of selfish routing toward the social optimum?**

The core metric is **SC_min_TLC / SO_naive** -- the ratio of the best achievable Wardrop social cost (over all TLC policies) to the social optimum under a naive (random) delay allocation.

## How It Works

Each Monte Carlo sample:

1. **Samples** random edge cost functions, demand, and per-junction delay budgets
2. **Computes** the Social Optimum (SO) and Wardrop Equilibrium (WE) under a naive random delay split
3. **Searches** over all grid-aligned delay splits (full Cartesian product across junctions) to find the TLC policy minimizing Wardrop social cost
4. **Records** the ratio SC_min_TLC / SO_naive

Samples are optionally filtered to cases where `SO_naive <= (1 - threshold) * WE_naive`, i.e., the social optimum is at least 5% better than the Wardrop equilibrium under naive delays. This ensures the comparison is meaningful.

## Networks

| Network | Nodes | Edges | Junctions | Paths |
|---------|-------|-------|-----------|-------|
| Braess | 4 | 5 | 1 (w) | 3 |
| Double Junction Braess | 4 | 6 | 2 (v, w) | 4 |
| Triple Junction | 5 | 9 | 3 (v, w, u) | 8 |

A **junction** is a node with more than one incoming edge and at least one outgoing edge. If a junction has a single outgoing edge, that edge receives a reduced free-flow time (BPR) or zero bias (polynomial).

## Cost Functions

- **BPR**: `c(x) = t0 * (1 + alpha * (x / capacity)^beta) + delay`
- **Polynomial**: `c(x) = sum_k a_k * x^k + delay`

Parameters (free-flow times, capacities, coefficients) are sampled uniformly per edge. Demand and per-junction delay budgets are also sampled uniformly.

## Solvers

- **Social Optimum**: Minimizes total social cost `sum_e x_e * c_e(x_e)` via SLSQP
- **Wardrop Equilibrium**: Beckmann formulation -- minimizes `sum_e integral_0^{x_e} c_e(t) dt` via SLSQP. The optimization objective is the Beckmann integral, but the returned value is the social cost (for direct comparison with SO).

Both use a path-based formulation with flow conservation constraints.

## Project Structure

| File | Description |
|------|-------------|
| `config.py` | Global configuration (cost parameters, sampling ranges, grid step) |
| `networks.py` | Network definitions (nodes, edges, junctions, paths) |
| `cost_functions.py` | BPR and Polynomial cost function classes |
| `solvers.py` | Social Optimum and Wardrop Equilibrium solvers |
| `simulation.py` | Sampling, TLC grid search, and parallelized simulation loop |
| `main.py` | Single-config run with histogram plots |
| `sweep.py` | Hyperparameter sweep across BPR/polynomial configs with CSV output |
| `plot_networks.py` | Network graph structure visualization |

## Usage

Single run:
```bash
python main.py
```

Hyperparameter sweep with CSV output:
```bash
python sweep.py
```

Configuration is in `config.py`. Key parameters:

- `N` -- number of Monte Carlo samples
- `cost_function_type` -- `'bpr'` or `'polynomial'`
- `delay_budget_range` -- per-junction delay budget sampling range
- `tlc_grid_step` -- grid resolution for TLC search
- `filter_threshold` -- minimum SO improvement over WE for filtered results
