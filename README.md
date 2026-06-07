# Traffic Light Congestion Game Simulation

Monte Carlo simulation comparing naive delay allocation against optimized Traffic Light Control (TLC) policy on traffic networks under selfish routing.

## Interactive Flow Diagram

**[→ Open simulation_flow.html](simulation_flow.html)** — interactive black-box diagram of the full simulation pipeline.
Three levels of detail: overview → 5-component pipeline → component internals. Click any box to drill in; hover for a 1–2 line description of inputs, outputs, and purpose.

## Motivation

In traffic networks with junctions (traffic lights), a central planner can distribute delay budgets across **movements** at each junction. A movement is a specific (incoming edge, outgoing edge) pair — i.e., a turning direction. Selfish drivers then route according to Wardrop equilibrium. The question: **can an optimized TLC policy reduce the social cost of selfish routing toward the social optimum?**

The core metric is **SC_min_TLC / SO_naive_delay** -- the ratio of the best achievable Wardrop social cost (over all TLC policies) to the social optimum computed under the default (naive) delay allocation.

## How It Works

For each (network, OD pair), the sweep pipeline:

1. **Pre-samples** N scenarios with a fixed seed -- each draws random cost functions, demand, and delay budgets, then computes SO and WE(naive) baselines
2. **Generates** hyperparameter configurations via Latin Hypercube Sampling (LHS)
3. **Evaluates** every configuration on every scenario in parallel (fair comparison -- identical problem instances)
4. **Records** SC_min_TLC / SO ratios and exports CSV + histogram plots

## Delay Allocation: Movements

A **junction** is a node with more than one incoming edge and at least one outgoing edge.

A **movement** at a junction is a `(in_edge, out_edge)` pair defined by network topology — every combination of an incoming and outgoing edge at the junction, regardless of which routes or OD scenarios exist. A junction with $k$ incoming and $\ell$ outgoing edges has $k \cdot \ell$ movements. Movements not traversed by any route still receive delay budget (the traffic light serves all turning directions).

Each junction's delay budget $B_j$ is split among its movements (not just incoming edges). The delay simplex per junction has dimension equal to the number of movements:

$$\mathcal{D}_j = \left\{ d \geq 0 \;\middle|\; \sum_{m \in M(j)} d_m = B_j \right\}$$

Per-path delays are computed by summing the movement delays along each path's route through junctions. This produces a `path_delays` vector (length = num_paths) that is passed to the solvers.

## Networks

| Network | Nodes | Edges | Junctions | Movements | Paths |
|---------|-------|-------|-----------|-----------|-------|
| Pigou | 2 | 2 | 0 | 0 | 2 |
| Braess | 4 | 5 | 1 (w) | 2 | 3 |
| Double Junction Braess | 4 | 6 | 2 (v, w) | 8 | 4 |
| Triple Junction | 5 | 9 | 3 (v, w, u) | 14 | 8 |

### Sioux Falls

The Sioux Falls transportation network (24 nodes, 76 directed edges) with real BPR parameters. For a given OD pair, paths are enumerated via DFS (configurable `max_paths` and `max_path_length`), and junctions/movements are computed over the active subgraph. Multi-OD is supported.

## Cost Functions

- **BPR**: `c(x) = t0 * (1 + alpha * (x / capacity)^beta)`
- **Polynomial**: `c(x) = sum_k a_k * x^k`

Cost functions are evaluated with `delay=0`. Delays are added separately as per-path quantities in the solver objective. See [cost_functions.md](cost_functions.md).

## Solvers

Currently only the path-flow formulation supports movement-based delays:

| Config value | Formulation | Algorithm | Status |
|-------------|-------------|-----------|--------|
| `'path'` | Path-flow ($f_p$) | SLSQP | Supported. Includes Wardrop gap verification and null-space retry (`we_gap_tol=1e-4`, `we_max_retries=10`). Raises `WardropConvergenceError` if gap exceeds tolerance after all retries. |
| `'edge'` | Edge-flow ($x_e$) | trust-constr | Not yet supported (raises `NotImplementedError`) |
| `'frank_wolfe'` | Implicit (aggregate) | Frank-Wolfe | Not yet supported (raises `NotImplementedError`) |

The path-flow solver receives `path_delays` (length = num_paths). The objective separates into congestion cost (from edge cost functions, no delay) plus `path_delays @ f` (delay cost).

See [so_solver_formulation.md](so_solver_formulation.md) and [wardrop_equilibrium.md](wardrop_equilibrium.md).

## Policy Search Methods

The TLC policy search optimizes over the **product of per-junction movement-delay simplices**:

$$\mathcal{D} = \prod_{j \in J} \mathcal{D}_j, \quad \mathcal{D}_j = \left\{ d \geq 0 \;\middle|\; \sum_{m \in M(j)} d_m = B_j \right\}$$

Two methods are available:

### `brute_force`
Exhaustive grid search over all movement-delay splits at a given resolution.

### `fkm`
Flaxman-Kalai-McMahan (FKM) one-point bandit gradient estimator. Only 2 WE solves per iteration.

See [policy_search.md](policy_search.md).

| Method | WE solves / iter | Gradient info | Convergence |
|--------|-----------------|---------------|-------------|
| `brute_force` | -- (exhaustive) | Exact (grid) | Global on grid |
| `fkm` | 2 | One-point bandit estimate | Not guaranteed |

## Project Structure

### Core library

| File | Description |
|------|-------------|
| `simulation.py` | Scenario sampling, movement-delay construction, simplex projection, policy search (brute force / FKM) |
| `solvers.py` | Social Optimum and Wardrop Equilibrium solvers (path-flow) |
| `networks.py` | Network definitions, path enumeration, movement computation |
| `cost_functions.py` | BPR and Polynomial cost function classes |
| `output.py` | CSV, JSON, and histogram plot output |
| `sioux_falls_network.py` | Sioux Falls network data (24 nodes, 76 edges) |
| `test_qa.py` | QA validation script (75 tests across all components) |

### Experiments

See [`TLC_initial_exploration/`](../TLC_initial_exploration/README.md) for sweep scripts and analysis notebooks that use the core library to investigate TLC effectiveness.

### Documentation

| File | Description |
|------|-------------|
| `CHANGELOG.md` | Log of modifications |
| `so_solver_formulation.md` | Path-flow vs edge-flow SO formulation, degeneracy analysis |
| `policy_search.md` | FKM and brute-force policy search derivation |
| `cost_functions.md` | BPR and polynomial cost functions, integrals, marginal costs |
| `wardrop_equilibrium.md` | Beckmann formulation and Wardrop equilibrium derivation |

## Usage

Sweep scripts and analysis notebooks live in [`TLC_initial_exploration/`](../TLC_initial_exploration/README.md). The root directory is a library — import its modules directly or run the validation suite.

### Validation

```bash
python test_qa.py
```

Runs 75 tests covering cost functions, solvers, policy search, scenario sampling, and end-to-end sweep.

## Output

Results are organized under `sweep_results/{network}/{od_label}/`:
- `config.json` -- full configuration metadata for the run
- `results.csv` -- summary statistics for all method configurations
- `{method}/scenarios.csv` -- per-scenario ratios for each config
- `{method}/histograms.pdf` -- histogram grid comparing configs, sorted by median ratio
