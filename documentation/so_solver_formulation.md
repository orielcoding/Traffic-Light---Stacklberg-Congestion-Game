# Solver Architecture: Formulations and Algorithms

Both the Social Optimum (SO) and Wardrop Equilibrium (WE) are convex optimization problems. Solving them involves two independent choices:

1. **Formulation** (decision variables): path-flow or edge-flow
2. **Algorithm** (optimization method): SLSQP, trust-constr, or Frank-Wolfe

These are orthogonal axes. The formulation determines the variable space and constraints; the algorithm determines how the optimizer navigates that space.

---

## Axis 1: Formulations (Decision Variables)

### Path-Flow Formulation

**Variables**: $f_p \geq 0$ for each path $p$.

**Edge flows** derived via the path-edge incidence matrix $A$:

$$x = A \cdot f, \quad A[e,p] = \begin{cases} 1 & \text{if edge } e \text{ is on path } p \\ 0 & \text{otherwise} \end{cases}$$

**Constraints**:
- Single-OD: $\sum_p f_p = d$
- Multi-OD: $\sum_{p \in \text{paths}(k)} f_p = d_k$ for each OD pair $k$

**Gradient** (SO): $\nabla_f J = A^\top \cdot \text{mc}(x)$ where $\text{mc}_e = c_e + x_e c_e'$.

**Gradient** (WE): $\nabla_f Z = A^\top \cdot c(x)$ where $c_e$ is the edge cost.

**Hessian**: $H_f = A^\top H_x A$. When paths overlap heavily, $A$ is rank-deficient and $H_f$ has zero eigenvalues — degenerate directions where the objective is flat.

**Requires** path enumeration (DFS with `max_paths`, `max_path_length`).

### Edge-Flow Formulation

**Variables**: $x_e \geq 0$ for each edge (or $x_e^k$ per edge per commodity for multi-OD).

**Constraints** — flow conservation via node-edge incidence matrix $B$:

$$B[n,e] = \begin{cases} -1 & \text{edge } e \text{ leaves } n \\ +1 & \text{edge } e \text{ enters } n \\ 0 & \text{otherwise} \end{cases}$$

Single-OD: $Bx = b$ where $b_s = -d$, $b_t = +d$, else $0$.
Multi-OD: per-commodity conservation with $E \times K$ variables and $(N-1) \times K$ constraints.

**Gradient** (SO): $\nabla_x J = \text{mc}(x)$ — direct marginal cost, no $A^\top$ multiplication.

**Gradient** (WE): $\nabla_x Z = c(x)$ — direct edge cost.

**Hessian** (SO): $H_x = \text{diag}\bigl(t_e^0 \alpha \beta (1+\beta) (x_e/\text{cap}_e)^{\beta-1} / \text{cap}_e\bigr)$ — diagonal, full rank.

**Hessian** (WE): $H_x = \text{diag}\bigl(t_e^0 \alpha \beta (x_e/\text{cap}_e)^{\beta-1} / \text{cap}_e\bigr)$ — diagonal, full rank.

No path enumeration needed. No degeneracy.

### Frank-Wolfe (Implicit Formulation)

Frank-Wolfe avoids explicit decision variables entirely. It works with aggregate edge flows $x_e$ and iteratively linearizes the objective. The linearized subproblem decomposes into independent shortest-path problems (one per OD pair), solved via Dijkstra. No path enumeration or per-commodity variables are needed.

```
1. Initialize: x = all-or-nothing assignment at free-flow costs
2. Repeat until convergence:
   a. Compute edge weights: mc(x) for SO, c(x) for WE
   b. All-or-nothing: for each origin, Dijkstra → direction y
   c. Convergence check: relative gap < ε
   d. Line search: α* = argmin obj((1-α)x + αy), α ∈ [0,1]
   e. Update: x ← (1-α*)x + α*y
```

---

## Axis 2: Optimization Algorithms

### SLSQP (Sequential Least Squares Programming)

- **Uses**: gradient only (no Hessian)
- **Paired with**: path-flow formulation
- **Strengths**: fast per-iteration, simple implementation
- **Weakness**: with edge-flow formulation, BPR cost has flat curvature near $x = 0$ (gradient $\approx t_e^0$, zero second derivative for $\beta > 1$). SLSQP sees a locally linear landscape and converges prematurely. This affects **both SO and WE**.

### trust-constr (Interior Point / Barrier)

- **Uses**: gradient + analytical Hessian
- **Paired with**: edge-flow formulation
- **Strengths**: handles bound constraints naturally, explores the full feasible region, does not get stuck at flat-gradient points near $x = 0$
- **Weakness**: Hessian diagonal $(x/\text{cap})^{\beta-1}/\text{cap}$ overflows float64 when flows $\gg$ capacity (common in multi-OD). Solved by clipping the Hessian diagonal at $10^{15}$ — objective and gradient remain exact; only curvature guidance is capped.

### Frank-Wolfe (Conditional Gradient)

- **Uses**: gradient only (via shortest-path subproblem)
- **Paired with**: its own implicit formulation
- **Strengths**: linear per-iteration cost ($|\text{Origins}|$ Dijkstra calls), no path enumeration, scales to hundreds of OD pairs
- **Weakness**: $O(1/k)$ sublinear convergence — slower precision than SLSQP/trust-constr

---

## Why SLSQP Fails with Edge-Flow

Even in the well-conditioned edge-flow space, SLSQP fails on Sioux Falls. The issue applies to both SO and WE identically:

BPR cost $c(x) = t_e^0(1 + \alpha(x/\text{cap})^\beta)$ has zero curvature at $x = 0$ for $\beta > 1$. Near zero-flow edges, the gradient is just $t_e^0$ (constant), and the Hessian is zero. SLSQP's quadratic model sees a linear landscape and declares convergence prematurely.

trust-constr's barrier approach naturally keeps iterates away from the boundary and uses the analytical Hessian to detect curvature at interior points.

Empirical results on 20 random seeds (Sioux Falls SO, OD 1→20):

| Metric | Path-flow + SLSQP | Edge-flow + SLSQP | Edge-flow + trust-constr |
|--------|-------------------|--------------------|--------------------------|
| Seeds correct (within 1%) | 0/20 | 4/20 | 20/20 |
| Worst-case error | 48.9× | 30× | 0× |

---

## Hessian Overflow and Clipping

The edge-flow Hessian diagonal for BPR costs:

- **SO**: $h_e = t_e^0 \alpha \beta (1+\beta) (x_e/\text{cap}_e)^{\beta-1} / \text{cap}_e$
- **WE**: $h_e = t_e^0 \alpha \beta (x_e/\text{cap}_e)^{\beta-1} / \text{cap}_e$

With $\beta = 4$, this grows as $(x/\text{cap})^3$. In multi-OD scenarios where total flow on bottleneck edges far exceeds capacity, intermediate iterations can produce values exceeding float64 range.

**Fix**: clip `h_diag` to $[0, 10^{15}]$ after computation. The Hessian only guides the optimizer's step direction — the objective and gradient (which determine the solution) remain exact. Clipping tells the optimizer "curvature is very large here" without numerical overflow.

This does **not** distort the solution. The converged result is determined by the first-order optimality conditions (gradient = 0 on active constraints), which are unaffected by Hessian clipping.

---

## Summary: Formulation × Algorithm Combinations

| Config value | Formulation | Algorithm | Hessian | Best for |
|-------------|-------------|-----------|---------|----------|
| `'path'` | Path-flow | SLSQP | Not used | Small networks ($P < 20$, $A$ full rank) |
| `'edge'` | Edge-flow | trust-constr | Analytical, clipped | Medium networks ($K < 10$) |
| `'frank_wolfe'` | Implicit (aggregate) | Frank-Wolfe | Not needed | Large networks ($K$ up to hundreds) |

All three solve the **same** convex optimization problem — they differ only in parameterization and numerical method.

```python
config['so_solver'] = 'path'         # path-flow + SLSQP
config['so_solver'] = 'edge'         # edge-flow + trust-constr
config['so_solver'] = 'frank_wolfe'  # Frank-Wolfe

config['we_solver'] = 'path'         # path-flow + SLSQP (default)
config['we_solver'] = 'edge'         # edge-flow + trust-constr
config['we_solver'] = 'frank_wolfe'  # Frank-Wolfe
```

### Path-Flow Degeneracy (Why Edge-Flow Was Introduced)

When paths overlap heavily (common in Sioux Falls), the path-edge incidence matrix $A$ becomes rank-deficient: $\text{rank}(A) < P$. This creates null-space directions in $f$-space where $A \Delta f = 0$ — the edge flows, objective, and gradient do not change. The Hessian $H_f = A^\top H_x A$ inherits these zero eigenvalues.

SLSQP encounters near-zero gradients along these degenerate directions and declares convergence prematurely — even when edge flows $x = Af$ are far from optimal. The edge-flow formulation eliminates this by optimizing $x$ directly: $H_x$ is diagonal and full rank.

### Scalability

| Property | Path-flow | Edge-flow | Frank-Wolfe |
|----------|-----------|-----------|-------------|
| Variables | $P$ paths | $E \times K$ | $E$ (aggregate) |
| Per-solve cost | SLSQP on $P$ vars | trust-constr on $E \times K$ vars | $K_{\text{origins}}$ Dijkstra per iter |
| Path enumeration | Required | Not needed | Not needed |
| Multi-OD scaling | Linear in $\sum P_k$ | Quadratic in $E \times K$ | Linear in $K_{\text{origins}}$ |
| Sioux Falls (528 OD) | Infeasible | ~40K vars, slow | 24 Dijkstra × ~300 iters |
