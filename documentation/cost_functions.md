# Cost Functions

## Overview

Each directed edge $e$ in the network has a cost function $c_e(x_e, d_e)$ that maps the total flow $x_e$ and delay $d_e$ to a travel time. The cost functions support three operations needed by the solvers:

1. **Cost** $c_e(x_e)$ -- marginal travel time (used for Wardrop conditions)
2. **Integral** $\int_0^{x_e} c_e(t)\,dt$ -- Beckmann objective term (used for WE solver)
3. **Social cost term** $x_e \cdot c_e(x_e)$ -- total cost on edge (used for SO objective)

## BPR Cost Function

The Bureau of Public Roads (BPR) function is the standard model for road congestion:

$$c_e(x) = t_e^0 \left(1 + \alpha \left(\frac{x}{\text{cap}_e}\right)^\beta\right) + d_e$$

where:
- $t_e^0$ is the free-flow travel time
- $\text{cap}_e$ is the practical capacity
- $\alpha, \beta$ are shape parameters (typically $\alpha = 0.15$, $\beta = 4$)
- $d_e$ is the externally imposed delay (from TLC policy)

### Properties

**Monotonicity**: $c_e'(x) = t_e^0 \cdot \alpha \cdot \beta \cdot x^{\beta-1} / \text{cap}_e^\beta \geq 0$ for $x \geq 0$.

**Convexity**: $c_e''(x) = t_e^0 \cdot \alpha \cdot \beta \cdot (\beta-1) \cdot x^{\beta-2} / \text{cap}_e^\beta \geq 0$ for $\beta \geq 1$.

### Beckmann Integral

The integral of the cost function, used in the Wardrop equilibrium (Beckmann) objective:

$$\int_0^x c_e(t)\,dt = t_e^0 \cdot x + \frac{t_e^0 \cdot \alpha}{\text{cap}_e^\beta \cdot (\beta + 1)} \cdot x^{\beta+1} + d_e \cdot x$$

**Derivation**: Integrate term by term:
- $\int_0^x t_e^0\,dt = t_e^0 \cdot x$
- $\int_0^x t_e^0 \cdot \alpha \cdot (t/\text{cap}_e)^\beta\,dt = t_e^0 \cdot \alpha / (\text{cap}_e^\beta \cdot (\beta+1)) \cdot x^{\beta+1}$
- $\int_0^x d_e\,dt = d_e \cdot x$

### Social Cost Term

Total cost on edge $e$ (for the SO objective):

$$x \cdot c_e(x) = t_e^0 \cdot x + t_e^0 \cdot \alpha \cdot \frac{x^{\beta+1}}{\text{cap}_e^\beta} + d_e \cdot x$$

### Marginal Social Cost

The derivative of $x \cdot c_e(x)$ with respect to $x$ (used for SO gradient):

$$\text{mc}_e(x) = \frac{d}{dx}\bigl[x \cdot c_e(x)\bigr] = t_e^0 \left(1 + \alpha(1 + \beta)\left(\frac{x}{\text{cap}_e}\right)^\beta\right) + d_e$$

Note the factor $(1 + \beta)$ vs the factor $1$ in the cost itself. This reflects the congestion externality: a marginal driver increases cost for all existing drivers.

### Second Derivative (Hessian diagonal)

$$\frac{d^2}{dx^2}\bigl[x \cdot c_e(x)\bigr] = t_e^0 \cdot \alpha \cdot \beta \cdot (1+\beta) \cdot \frac{(x/\text{cap}_e)^{\beta-1}}{\text{cap}_e}$$

This is strictly positive for $x > 0$, confirming convexity of the SO objective.

## Polynomial Cost Function

A general polynomial cost function for testing:

$$c_e(x) = \sum_{k=0}^{K} a_k \cdot x^k + d_e$$

where $a_k \geq 0$ are coefficients and $K$ is the polynomial degree.

### Beckmann Integral

$$\int_0^x c_e(t)\,dt = \sum_{k=0}^{K} \frac{a_k}{k+1} \cdot x^{k+1} + d_e \cdot x$$

### Social Cost Term

$$x \cdot c_e(x) = \sum_{k=0}^{K} a_k \cdot x^{k+1} + d_e \cdot x$$

## Implementation

Both classes are in `cost_functions.py` and share the same interface:
- `cost(x, delay=0.0)` -- returns $c_e(x, d_e)$
- `integral(x, delay=0.0)` -- returns $\int_0^x c_e(t)\,dt$
- `social_cost_term(x, delay=0.0)` -- returns $x \cdot c_e(x, d_e)$

The BPR class stores `free_flow`, `capacity`, `alpha`, `beta` as instance attributes. The solvers extract these into vectorized numpy arrays for fast batch computation.

## Numerical Stability

The BPR solvers compute $(x/\text{cap})^\beta$ rather than $x^\beta / \text{cap}^\beta$ to avoid overflow when capacities are small (the `_xcap_beta` helper in `solvers.py`).
