# SO Solver: Path-Flow vs Edge-Flow Formulation

## Problem Statement

The Social Optimum (SO) minimizes total social cost across all edges:

$$\min \sum_{e} x_e \cdot c_e(x_e)$$

where $x_e$ is total flow on edge $e$ and $c_e$ is the edge cost function (e.g., BPR).

This objective is **convex** in edge flows $x$ — each term $x_e \cdot c_e(x_e)$ is convex for standard cost functions (BPR, polynomial with non-negative coefficients).

---

## Path-Flow Formulation (Current Default)

### Variables
$f_p \geq 0$ for each path $p \in \{1, \ldots, P\}$.

### Edge Flows
Derived via the **path-edge incidence matrix** $A$:

$$x = A \cdot f, \quad A[e,p] = \begin{cases} 1 & \text{if edge } e \text{ is on path } p \\ 0 & \text{otherwise} \end{cases}$$

### Objective
$$\min_{f} \sum_{e} (Af)_e \cdot c_e\!\bigl((Af)_e\bigr)$$

### Constraints
- **Single-OD**: $\sum_p f_p = d$ (total demand)
- **Multi-OD**: $\sum_{p \in \text{paths}(k)} f_p = d_k$ for each OD pair $k$
- $f_p \geq 0$

### Gradient
The gradient with respect to path flows:

$$\nabla_f J = A^\top \cdot \text{mc}(x)$$

where $\text{mc}_e(x_e) = c_e(x_e) + x_e \cdot c_e'(x_e)$ is the **marginal cost** on edge $e$.

For BPR $c_e(x) = t_e^0 \bigl(1 + \alpha (x/\text{cap}_e)^\beta\bigr)$:

$$\text{mc}_e(x) = t_e^0 \bigl(1 + \alpha(1+\beta)(x/\text{cap}_e)^\beta\bigr)$$

### Hessian
$$H_f = A^\top \cdot H_x \cdot A$$

where $H_x = \text{diag}\bigl(2 c_e'(x_e) + x_e \cdot c_e''(x_e)\bigr)$ is diagonal and positive definite on active edges.

### The Degeneracy Problem

When paths overlap heavily, the matrix $A$ becomes **rank-deficient**: $\text{rank}(A) < P$.

For Sioux Falls with 20 paths sharing many edges, $\text{rank}(A) \approx 12$, leaving $\sim 8$ **null-space directions** in $f$-space where $A \cdot \Delta f = 0$. Along these directions:

- Edge flows $x$ do not change
- The objective value does not change
- The gradient $\nabla_f J = A^\top \text{mc}(x)$ is zero

The Hessian $H_f = A^\top H_x A$ inherits these null directions: it has $\sim 8$ zero eigenvalues, making it **rank-deficient** and the optimization landscape **flat** in those directions.

**Consequence**: SLSQP, starting from a uniform initial point $f_0 = d/P$, encounters near-zero gradients along the degenerate directions and declares convergence prematurely — even when the edge flows $x = A f$ are far from optimal. The solver reports `success=True` with a solution that can be $10\times$ worse than the true optimum.

---

## Edge-Flow Formulation (Alternative)

### Variables
$x_e \geq 0$ for each edge $e \in \{1, \ldots, E\}$.

### Objective
$$\min_{x} \sum_{e} x_e \cdot c_e(x_e)$$

Directly optimized — no intermediate path-flow mapping.

### Constraints — Flow Conservation

Define the **node-edge incidence matrix** $B$:

$$B[n,e] = \begin{cases} -1 & \text{if edge } e \text{ leaves node } n \\ +1 & \text{if edge } e \text{ enters node } n \\ 0 & \text{otherwise} \end{cases}$$

**Single-OD** (origin $s$, destination $t$, demand $d$):

$$B \cdot x = b, \quad b_n = \begin{cases} -d & n = s \\ +d & n = t \\ 0 & \text{otherwise} \end{cases}$$

One row per node, one column per edge. The system has $N-1$ independent equations (one node is redundant by flow balance).

### Gradient
$$\nabla_x J = \text{mc}(x)$$

Direct marginal cost — no multiplication by $A^\top$ needed.

### Hessian
$$H_x = \text{diag}\bigl(2 c_e'(x_e) + x_e \cdot c_e''(x_e)\bigr)$$

**Diagonal and strictly positive** on edges with $x_e > 0$. Full rank, no degenerate directions.

---

## Multi-OD Edge-Flow Formulation

For $K$ OD pairs sharing the same network, we need **per-commodity** edge flows to enforce separate flow conservation.

### Variables
$x_e^k \geq 0$ for each edge $e$ and OD pair $k$.

Total edge flow: $x_e = \sum_k x_e^k$.

Variable count: $E \times K$.

### Objective
$$\min \sum_{e} x_e \cdot c_e(x_e), \quad x_e = \sum_k x_e^k$$

Cost depends on **total** flow — commodities are coupled through the objective.

### Constraints
Per commodity $k$ with origin $s_k$, destination $t_k$, demand $d_k$:

$$\sum_{e \in \text{in}(n)} x_e^k - \sum_{e \in \text{out}(n)} x_e^k = b_n^k$$

where $b_{s_k}^k = -d_k$, $b_{t_k}^k = +d_k$, $b_n^k = 0$ otherwise.

Constraint count: $(N-1) \times K$ independent equalities.

### Convexity
Each $x_e \cdot c_e(x_e)$ is convex in $x_e$, and $x_e = \sum_k x_e^k$ is linear in the variables. Convexity of a convex function composed with a linear mapping is preserved. The multi-OD problem remains convex.

---

## Comparison

| Property | Path-flow | Edge-flow |
|----------|-----------|-----------|
| Variables | $P$ paths | $E$ edges (or $E \times K$ for multi-OD) |
| Hessian | $A^\top H_x A$ — rank-deficient when paths overlap | $H_x$ — diagonal, full rank |
| Flat directions | $P - \text{rank}(A)$ zero eigenvalues | None |
| Solver convergence | Fails with many overlapping paths | Guaranteed (convex, well-conditioned) |
| Constraints | 1 equality per OD pair | 1 equality per node per OD pair |
| Requires path enumeration | Yes | No |

---

## Solver Choice: Why trust-constr over SLSQP

Even in the well-conditioned edge-flow space, **SLSQP still fails** on Sioux Falls with the uniform starting point. The issue: BPR cost $c(x) \propto x^\beta$ has a flat gradient near $x = 0$ (the gradient is just the free-flow time $t_e^0$, with zero curvature). SLSQP's sequential quadratic approximation sees a locally linear landscape near zero-flow edges and converges prematurely.

`trust-constr` uses a barrier/interior-point approach that naturally handles bound constraints and explores the full feasible region. Empirical results on 20 random seeds (Sioux Falls, OD 1→20):

| Metric | Path-flow + SLSQP | Edge-flow + SLSQP | Edge-flow + trust-constr |
|--------|-------------------|--------------------|--------------------------|
| Seeds correct (within 1%) | 0/20 | 4/20 | 20/20 |
| Worst-case error | 48.9× | 30× | 0× |

The edge-flow solver provides the analytical Hessian to `trust-constr`, avoiding quasi-Newton approximation overhead and improving convergence.

## Implementation

The edge-flow solver is available as an alternative via config:

```python
config['so_solver'] = 'edge'    # default: 'path'
```

Both solvers are called through the same public API `solve_social_optimum(...)`. The path-flow solver remains the default for backward compatibility and works correctly on small networks (Braess, double junction) where $A$ has full column rank.
