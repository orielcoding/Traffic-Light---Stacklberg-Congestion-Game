# Traffic Light Congestion Game Simulation

Monte Carlo simulation comparing naive delay allocation against optimized Traffic Light Control (TLC) policy on traffic networks under selfish routing.

## Motivation

In traffic networks with junctions (traffic lights), a central planner can distribute delay budgets across incoming edges at each junction. Selfish drivers then route according to Wardrop equilibrium. The question: **can an optimized TLC policy reduce the social cost of selfish routing toward the social optimum?**

The core metric is **SC_min_TLC / SO_naive** -- the ratio of the best achievable Wardrop social cost (over all TLC policies) to the social optimum under a naive (random) delay allocation.

## How It Works

Each Monte Carlo sample:

1. **Samples** random edge cost functions, demand, and per-junction delay budgets
2. **Computes** the Social Optimum (SO) and Wardrop Equilibrium (WE) under a naive random delay split
3. **Searches** over TLC policies to find the one minimising Wardrop social cost (see Policy Search below)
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

## Policy Search Methods

The TLC policy search optimizes over the **product of per-junction delay simplices**:

> D = Π_j D_j,   D_j = { d ≥ 0 : Σ_{i∈I(j)} d_i = B_j }

Three methods are available via `policy_search_method`:

### `brute_force`
Exhaustive grid search. Enumerates all delay splits at resolution `tlc_grid_step` seconds across every junction and evaluates Wardrop SC at each. Finds the global minimum on the grid. Cost: O((B/step)^(Σ|I(j)|)) WE solves per sample.

### `gradient`
Gradient projection on the continuous simplex. Estimates the gradient of SC(WE(d)) with respect to d via forward finite differences (one extra WE solve per junction edge), then projects the gradient step back onto D using the Duchi et al. (2008) simplex projection. Runs `n_restarts` independent random starts; convergence is not guaranteed and the method stops after `max_iter` iterations. Best SC found is returned.

Cost per restart: `1 + max_iter * (|junction_edges| + 1)` WE solves.

### `fkm`
Flaxman-Kalai-McMahan (FKM) one-point bandit gradient estimator. At each step a random direction `u` is sampled from the unit sphere in the tangent space of D (zero-sum per junction, so no budget is shifted between junctions), SC is evaluated at the single perturbed point `d + δu`, and the gradient is estimated as `(dim/δ) * SC(d+δu) * u`. Only 2 WE solves are needed per iteration. Runs `n_restarts` independent random starts; best SC found is returned.

Cost per restart: `1 + max_iter * 2` WE solves.

| Method | WE solves / iter | Gradient info | Convergence |
|--------|-----------------|---------------|-------------|
| `brute_force` | — (exhaustive) | Exact (grid) | Global on grid |
| `gradient` | \|junction_edges\| + 1 | Finite differences | Not guaranteed |
| `fkm` | 2 | One-point bandit estimate | Not guaranteed |

## Project Structure

| File | Description |
|------|-------------|
| `config.py` | Global configuration (cost parameters, sampling ranges, policy search settings) |
| `networks.py` | Network definitions (nodes, edges, junctions, paths) |
| `cost_functions.py` | BPR and Polynomial cost function classes |
| `solvers.py` | Social Optimum and Wardrop Equilibrium solvers |
| `simulation.py` | Sampling, simplex projection, policy search (brute force / gradient / FKM), parallelized simulation loop |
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
- `filter_threshold` -- minimum SO improvement over WE for filtered results

### Brute-force settings
- `tlc_grid_step` -- grid resolution in seconds (only used when `policy_search_method = 'brute_force'`)

### Gradient / FKM shared settings
- `policy_search_method` -- `'brute_force'` | `'gradient'` | `'fkm'`
- `policy_search_max_iter` -- maximum iterations per restart (not a convergence criterion)
- `policy_search_n_restarts` -- number of independent random starting points
- `policy_search_step_size` -- learning rate η for the gradient step

### Gradient-only settings
- `policy_search_fd_eps` -- finite-difference epsilon ε for gradient estimation

### FKM-only settings
- `fkm_delta` -- perturbation radius δ for the one-point gradient estimate

## Output

Plots are saved under `plots_filtered/{method}/{network}/{cost_type}/` and `plots_all/{method}/{cost_type}/`. Filenames encode the key hyperparameters, e.g.:

- Brute force: `N1000_alpha0.15_beta4_brute_step5.pdf`
- Gradient: `N1000_alpha0.15_beta4_gradient_iter100_r5_eta0.1_eps0.0001.pdf`
- FKM: `N1000_alpha0.15_beta4_fkm_iter100_r5_eta0.1_delta2.0.pdf`
