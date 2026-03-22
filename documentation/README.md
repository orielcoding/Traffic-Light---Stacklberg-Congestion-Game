# Traffic Light Congestion Game Simulation

Monte Carlo simulation comparing naive delay allocation against optimized Traffic Light Control (TLC) policy on traffic networks under selfish routing.

## Motivation

In traffic networks with junctions (traffic lights), a central planner can distribute delay budgets across incoming edges at each junction. Selfish drivers then route according to Wardrop equilibrium. The question: **can an optimized TLC policy reduce the social cost of selfish routing toward the social optimum?**

The core metric is **SC_min_TLC / SO** -- the ratio of the best achievable Wardrop social cost (over all TLC policies) to the social optimum (computed with zero delays).

## How It Works

For each (network, OD pair), the sweep pipeline:

1. **Pre-samples** N scenarios with a fixed seed -- each draws random cost functions, demand, and delay budgets, then computes SO and WE(naive) baselines
2. **Generates** hyperparameter configurations via Latin Hypercube Sampling (LHS)
3. **Evaluates** every configuration on every scenario in parallel (fair comparison -- identical problem instances)
4. **Records** SC_min_TLC / SO ratios and exports CSV + histogram plots

## Networks

### Small Networks

| Network | Nodes | Edges | Junctions | Paths |
|---------|-------|-------|-----------|-------|
| Pigou | 2 | 2 | 0 | 2 |
| Braess | 4 | 5 | 1 (w) | 3 |
| Double Junction Braess | 4 | 6 | 2 (v, w) | 4 |
| Triple Junction | 5 | 9 | 3 (v, w, u) | 8 |

### Sioux Falls

The Sioux Falls transportation network (24 nodes, 76 directed edges) with real BPR parameters. For a given OD pair, paths are enumerated via DFS (configurable `max_paths` and `max_path_length`), and junctions are computed over the active subgraph. Multi-OD is supported (multiple OD pairs sharing one network and delay policy).

A **junction** is a node with more than one incoming edge and at least one outgoing edge.

## Cost Functions

- **BPR**: `c(x) = t0 * (1 + alpha * (x / capacity)^beta) + delay`
- **Polynomial**: `c(x) = sum_k a_k * x^k + delay`

See [cost_functions.md](cost_functions.md) for mathematical details.

## Solvers

Both SO and WE are convex optimization problems solved through the same three formulation+algorithm combinations. The choice of formulation (decision variables) and algorithm (optimizer) are orthogonal:

| Config value | Formulation | Algorithm | Best for |
|-------------|-------------|-----------|----------|
| `'path'` | Path-flow ($f_p$) | SLSQP | Small networks ($P < 20$) |
| `'edge'` | Edge-flow ($x_e$) | trust-constr + Hessian | Medium networks ($K < 10$) |
| `'frank_wolfe'` | Implicit (aggregate) | Frank-Wolfe (Dijkstra) | Large networks ($K$ up to hundreds) |

- **Path-flow + SLSQP**: fast but fails when paths overlap (rank-deficient Hessian causes premature convergence).
- **Edge-flow + trust-constr**: no degeneracy; analytical Hessian clipped at $10^{15}$ to prevent overflow when flows >> capacity.
- **Frank-Wolfe**: no path enumeration; $O(1/k)$ convergence but scales linearly in number of origins.

See [so_solver_formulation.md](so_solver_formulation.md) for the full architecture and mathematical derivation.

## Policy Search Methods

The TLC policy search optimizes over the **product of per-junction delay simplices**:

> D = Pi_j D_j,   D_j = { d >= 0 : sum_{i in I(j)} d_i = B_j }

Two methods are available:

### `brute_force`
Exhaustive grid search over all delay splits at a given resolution.

### `fkm`
Flaxman-Kalai-McMahan (FKM) one-point bandit gradient estimator. Only 2 WE solves per iteration.

See [policy_search.md](policy_search.md) for the full mathematical derivation.

| Method | WE solves / iter | Gradient info | Convergence |
|--------|-----------------|---------------|-------------|
| `brute_force` | -- (exhaustive) | Exact (grid) | Global on grid |
| `fkm` | 2 | One-point bandit estimate | Not guaranteed |

## Project Structure

| File | Description |
|------|-------------|
| `sweep_policy.py` | Entry point: policy sweep comparing FKM and brute-force on identical scenarios using LHS for hyperparameters |
| `simulation.py` | Scenario sampling, simplex projection, policy search (brute force / FKM) |
| `solvers.py` | Social Optimum and Wardrop Equilibrium solvers (path-flow + edge-flow) |
| `networks.py` | Network definitions and path enumeration |
| `cost_functions.py` | BPR and Polynomial cost function classes |
| `output.py` | CSV, JSON, and histogram plot output |
| `sioux_falls_network.py` | Sioux Falls network data (24 nodes, 76 edges) |
| `test_qa.py` | QA validation script (60 tests across all components) |

### Documentation

| File | Description |
|------|-------------|
| `so_solver_formulation.md` | Path-flow vs edge-flow SO formulation, degeneracy analysis |
| `policy_search.md` | FKM and brute-force policy search derivation |
| `cost_functions.md` | BPR and polynomial cost functions, integrals, marginal costs |
| `wardrop_equilibrium.md` | Beckmann formulation and Wardrop equilibrium derivation |

## Usage

```bash
python sweep_policy.py
```

Edit the "EASY CONTROLS" section at the top of `sweep_policy.py` to configure:
- Which networks and OD pairs to run
- Number of scenarios and LHS configurations
- Whether to use real Sioux Falls parameters
- Real Sioux Falls cost/demand noise

### Validation

```bash
python test_qa.py
```

Runs 60 tests covering cost functions, solvers, policy search, scenario sampling, and end-to-end sweep.

## Output

Results are organized under `sweep_results/{network}/{od_label}/`:
- `config.json` -- full configuration metadata for the run
- `results.csv` -- summary statistics for all method configurations
- `{method}/scenarios.csv` -- per-scenario ratios for each config
- `{method}/histograms.pdf` -- histogram grid comparing configs, sorted by median ratio
