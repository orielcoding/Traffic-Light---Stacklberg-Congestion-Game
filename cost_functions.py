"""Edge cost functions with integration support for Beckmann formulation."""

import numpy as np


class BPRCost:
    """BPR cost: c(x) = free_flow * (1 + alpha * (x / capacity)^beta) + delay."""

    def __init__(self, free_flow, capacity, alpha=0.15, beta=4):
        self.free_flow = free_flow
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta

    def cost(self, x, delay=0.0):
        return self.free_flow * (1 + self.alpha * (x / self.capacity) ** self.beta) + delay

    def integral(self, x, delay=0.0):
        """Integral of c(t) dt from 0 to x (Beckmann objective term)."""
        b = self.beta
        return (self.free_flow * x
                + self.free_flow * self.alpha / (self.capacity ** b * (b + 1)) * x ** (b + 1)
                + delay * x)

    def marginal_social_cost(self, x, delay=0.0):
        """x * c(x) for social cost."""
        return x * self.cost(x, delay)


class PolynomialCost:
    """Polynomial cost: c(x) = sum_k a_k * x^k + delay."""

    def __init__(self, coeffs):
        self.coeffs = np.array(coeffs, dtype=float)

    def cost(self, x, delay=0.0):
        return sum(a * x ** k for k, a in enumerate(self.coeffs)) + delay

    def integral(self, x, delay=0.0):
        """Integral of c(t) dt from 0 to x."""
        return sum(a / (k + 1) * x ** (k + 1) for k, a in enumerate(self.coeffs)) + delay * x

    def marginal_social_cost(self, x, delay=0.0):
        return x * self.cost(x, delay)
