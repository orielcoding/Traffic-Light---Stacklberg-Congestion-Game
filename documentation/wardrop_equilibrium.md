# Wardrop Equilibrium and Beckmann Formulation

## Wardrop's First Principle

At equilibrium, for each OD pair, all paths carrying positive flow have equal cost, and no unused path has lower cost:

$$c_p(f^*) = \begin{cases} \pi_{od} & \text{if } f_p^* > 0 \\ \geq \pi_{od} & \text{if } f_p^* = 0 \end{cases}$$

where $c_p(f) = \sum_{e \in p} c_e(x_e)$ is the total cost of path $p$ and $\pi_{od}$ is the equilibrium OD cost.

This models **selfish routing**: each driver minimizes their own travel time, taking other drivers' decisions as given.

## Beckmann Formulation (1956)

Beckmann showed that the Wardrop equilibrium can be computed by solving a convex optimization problem:

$$\min_{f \geq 0} \; Z(f) = \sum_{e} \int_0^{x_e} c_e(t)\,dt$$

subject to:
- $\sum_{p \in P_{od}} f_p = d_{od}$ for each OD pair
- $f_p \geq 0$
- $x_e = \sum_{p \ni e} f_p$ (edge flows derived from path flows)

### Why This Works

The KKT conditions of the Beckmann problem are exactly Wardrop's conditions:

$$\frac{\partial Z}{\partial f_p} = \sum_{e \in p} c_e(x_e) = c_p(f) \begin{cases} = \pi_{od} & \text{if } f_p > 0 \\ \geq \pi_{od} & \text{if } f_p = 0 \end{cases}$$

The gradient of $Z$ with respect to path flow $f_p$ is the path cost $c_p$. At the optimum, all used paths for the same OD pair have equal cost (the dual variable $\pi_{od}$).

### Convexity

$Z(f)$ is convex because each $\int_0^{x_e} c_e(t)\,dt$ is convex in $x_e$ (since $c_e$ is non-decreasing), and $x_e = \sum_{p \ni e} f_p$ is linear in $f$. The composition of a convex function with a linear mapping preserves convexity.

### Uniqueness

The Beckmann objective is **strictly convex in edge flows** $x$ (since $c_e$ is strictly increasing). Therefore the equilibrium edge flows $x^*$ are unique. However, the path flows $f^*$ may not be unique when paths overlap (multiple path-flow decompositions can yield the same edge flows).

## Social Cost Extraction

The solver minimizes the Beckmann integral $Z(f)$, but we need the **social cost** $\text{SC} = \sum_e x_e \cdot c_e(x_e)$ for comparison with SO. After solving, we compute SC from the equilibrium edge flows:

$$\text{SC} = \sum_e x_e^* \cdot c_e(x_e^*)$$

Note: $\text{SC} \neq Z$ in general. The Beckmann integral is always less than or equal to the social cost:

$$Z = \sum_e \int_0^{x_e} c_e(t)\,dt \leq \sum_e x_e \cdot c_e(x_e) = \text{SC}$$

with equality only when all cost functions are constant.

## Price of Anarchy

The **Price of Anarchy** (PoA) measures the inefficiency of selfish routing:

$$\text{PoA} = \frac{\text{SC}(\text{WE})}{\text{SC}(\text{SO})} \geq 1$$

For BPR functions with $\beta = 4$, the worst-case PoA is known to be $\approx 2.15$ (Roughgarden & Tardos, 2002).

The TLC policy search tries to reduce this ratio by finding delays $d^*$ such that:

$$\frac{\text{SC}(\text{WE}(d^*))}{\text{SC}(\text{SO})} < \frac{\text{SC}(\text{WE}(d_{\text{naive}}))}{\text{SC}(\text{SO})}$$

## Multi-OD Extension

For multiple OD pairs sharing one network, the Beckmann formulation extends naturally:

$$\min \sum_e \int_0^{x_e} c_e(t)\,dt, \quad x_e = \sum_k x_e^k = \sum_k \sum_{p \in P_k, e \in p} f_p$$

Each OD pair has its own flow conservation constraint. The cost functions depend on **total** edge flow (all commodities combined), so commodities interact through congestion.

## SO vs WE: Same Formulations, Different Objectives

Both SO and WE are solved using the same three formulation+algorithm combinations (see [so_solver_formulation.md](so_solver_formulation.md) for full details):

| Config value | Formulation | Algorithm | Notes |
|-------------|-------------|-----------|-------|
| `'path'` | Path-flow ($f_p$) | SLSQP | Small networks only; degeneracy when paths overlap |
| `'edge'` | Edge-flow ($x_e$) | trust-constr | Analytical Hessian, clipped at $10^{15}$ to prevent overflow |
| `'frank_wolfe'` | Implicit (aggregate $x_e$) | Frank-Wolfe | Scales to hundreds of OD pairs; $O(1/k)$ convergence |

The difference between SO and WE is only in the **objective function**:

| | SO objective | WE objective (Beckmann) |
|---|---|---|
| Function | $\sum_e x_e \cdot c_e(x_e)$ | $\sum_e \int_0^{x_e} c_e(t)\,dt$ |
| Gradient | Marginal cost: $\text{mc}_e = c_e + x_e c_e'$ | Edge cost: $c_e$ |
| Hessian (edge-flow) | $t_e^0 \alpha \beta (1+\beta) (x/\text{cap})^{\beta-1} / \text{cap}$ | $t_e^0 \alpha \beta (x/\text{cap})^{\beta-1} / \text{cap}$ |
| Frank-Wolfe weights | Marginal costs (Pigouvian tax) | Edge costs (driver-perceived) |

The formulation, algorithm, constraints, and convergence properties are identical — only the function being minimized changes.
