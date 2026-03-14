# Policy Search: TLC Delay Optimization

## Problem Formulation

Given a traffic network with junctions (traffic lights), the TLC policy search finds the delay allocation that minimizes the Wardrop equilibrium social cost.

### Decision Variable

The delay vector $d \in \mathbb{R}^E$ must lie in the **product of per-junction delay simplices**:

$$\mathcal{D} = \prod_{j \in J} \mathcal{D}_j, \quad \mathcal{D}_j = \left\{ d \geq 0 \;\middle|\; \sum_{i \in I(j)} d_i = B_j \right\}$$

where:
- $J$ is the set of junction nodes
- $I(j)$ is the set of incoming edges at junction $j$
- $B_j$ is the total delay budget at junction $j$ (sampled per scenario)
- Edges not belonging to any junction have $d_e = 0$

### Objective

$$\min_{d \in \mathcal{D}} \; \text{SC}\bigl(\text{WE}(d)\bigr) = \min_{d \in \mathcal{D}} \sum_e x_e^*(d) \cdot c_e\bigl(x_e^*(d), d_e\bigr)$$

where $x^*(d)$ is the Wardrop equilibrium flow under delays $d$.

This is a **bilevel optimization**: the outer problem chooses delays, the inner problem solves for equilibrium. The objective is generally **non-convex** in $d$ because the WE flow $x^*(d)$ depends non-linearly on the delays.

### Degrees of Freedom

$$\text{dim}(\mathcal{D}) = \sum_{j \in J} \bigl(|I(j)| - 1\bigr)$$

Each junction with $k$ incoming edges contributes $k-1$ free parameters (one is determined by the budget constraint).

---

## Method 1: Brute-Force Grid Search

### Algorithm

Enumerate all grid-aligned delay splits at each junction and evaluate the WE social cost at each.

For each junction $j$ with budget $B_j$ and $k$ incoming edges, generate all non-negative integer tuples $(n_1, \ldots, n_k)$ with $\sum n_i = N_j$ and set $d_i = n_i \cdot s_j$ where $s_j = B_j / N_j$ is the step size.

The total grid is the Cartesian product across junctions.

### Grid Resolution

Two modes:
- **Fixed step**: $s_j = s$ for all junctions (parameter `tlc_grid_step`)
- **Adaptive**: $s_j = B_j / n_{\text{steps}}$ (parameter `brute_force_n_steps`), so each junction gets the same number of discretization levels regardless of budget size

### Complexity

$$\text{WE solves} = \prod_{j \in J} \binom{N_j + k_j - 1}{k_j - 1}$$

where $N_j = \lfloor B_j / s_j \rfloor$ and $k_j = |I(j)|$. Grows exponentially in the number of edges per junction.

### Parallelism

Grid points are evaluated in parallel using `ThreadPoolExecutor`. Threads share memory (no data copying), and numpy/scipy release the GIL during computation, giving true parallelism.

### Implementation

`simulation.py: tlc_grid_search()`

Helper functions:
- `_integer_compositions(total, parts)` -- yields all non-negative integer tuples summing to `total`
- `_junction_split_options(total, num_edges, step)` -- maps compositions to delay values

---

## Method 2: FKM One-Point Bandit

### Background

The FKM algorithm (Flaxman, Kalai, McMahan 2005) estimates the gradient of a function using a single function evaluation at a randomly perturbed point. It was designed for online convex optimization but applies here as a zeroth-order optimization method.

### Key Idea

For a function $f: \mathbb{R}^n \to \mathbb{R}$, the **smoothed** version is:

$$\hat{f}(x) = \mathbb{E}_{u \sim S^{n-1}}[f(x + \delta u)]$$

The gradient of the smoothed function can be estimated from a single evaluation:

$$\nabla \hat{f}(x) \approx \frac{n}{\delta} \cdot f(x + \delta u) \cdot u$$

where $u$ is a random unit vector and $\delta$ is the perturbation radius.

### Adaptation to the Delay Simplex

The delay vector lives on a product of simplices, not $\mathbb{R}^n$. We adapt FKM as follows:

**Tangent space sampling**: Instead of sampling $u$ from the full unit sphere, we sample from the tangent space of $\mathcal{D}$:

1. For each junction $j$, draw $r_j \sim \mathcal{N}(0, I_{k_j})$
2. Center: $r_j \leftarrow r_j - \overline{r}_j$ (subtract mean, so $\sum r_{j,i} = 0$)
3. Concatenate into $u \in \mathbb{R}^E$ (non-junction edges get 0)
4. Normalize: $u \leftarrow u / \|u\|$

This ensures $u$ is tangent to each simplex (budget-preserving direction) and has unit norm.

**Gradient step with projection**: After the gradient step $d \leftarrow d - \eta \cdot \hat{g}$, project back onto $\mathcal{D}$ using the Duchi et al. (2008) simplex projection (applied independently per junction).

### Algorithm

```
for restart = 1, ..., n_restarts:
    d = random Dirichlet split of each junction's budget
    sc = WE_social_cost(d)
    best_sc = min(best_sc, sc)

    for t = 1, ..., max_iter:
        u = sample_tangent_direction()           # unit vector in tangent space
        d_perturbed = project(d + delta * u)     # perturb and project
        sc_perturbed = WE_social_cost(d_perturbed)   # 1 WE solve

        g_hat = (dim / delta) * sc_perturbed * u     # one-point gradient estimate
        d = project(d - eta * g_hat)                  # gradient step + project
        sc = WE_social_cost(d)                         # 1 WE solve
        best_sc = min(best_sc, sc)
```

### Hyperparameters

| Parameter | Symbol | Role |
|-----------|--------|------|
| `policy_search_step_size` | $\eta$ | Learning rate for the gradient step |
| `fkm_delta` | $\delta$ | Perturbation radius for gradient estimate |
| `policy_search_max_iter` | $T$ | Iterations per restart |
| `policy_search_n_restarts` | $R$ | Independent random starting points |

The effective learning rate scales as $\eta / \delta$ (the `fkm_eta_over_delta` parameter in the LHS sweep). This ratio controls the step size relative to the perturbation scale.

### Complexity

$$\text{WE solves per restart} = 1 + 2T$$

Independent of network size (number of junctions, edges). This makes FKM the only tractable method for high-dimensional delay spaces (Sioux Falls with 20+ junctions).

### Implementation

`simulation.py: tlc_fkm_search()`, `_sample_tangent_direction()`

---

## Simplex Projection

Both FKM and the gradient step require projecting a vector onto the simplex $\{x \geq 0, \sum x_i = B\}$.

### Duchi et al. (2008) Algorithm

Given $v \in \mathbb{R}^n$ and target sum $B$:

1. Sort $v$ in decreasing order: $u_1 \geq u_2 \geq \cdots \geq u_n$
2. Find $\rho = \max\left\{j : u_j > \frac{\sum_{i=1}^j u_i - B}{j}\right\}$
3. Set $\theta = \frac{\sum_{i=1}^\rho u_i - B}{\rho}$
4. Return $\max(v_i - \theta, 0)$

**Time complexity**: $O(n \log n)$ (dominated by sorting).

For the product simplex, projection is applied independently to each junction's edges.

### Implementation

`simulation.py: _project_to_simplex()`, `_project_delays()`

---

## Comparison

| Property | Brute Force | FKM |
|----------|-------------|-----|
| WE solves | $\prod_j \binom{N_j + k_j - 1}{k_j - 1}$ | $R \cdot (1 + 2T)$ |
| Guarantee | Global optimum on the grid | Local (stochastic) |
| Scales with DOF | Exponentially | Linearly |
| Suitable for | Small networks (1-3 junctions) | Any size |
| Hyperparameters | Step size or n_steps | $\eta$, $\delta$, $T$, $R$ |
