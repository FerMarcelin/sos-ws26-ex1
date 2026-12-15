"""A3 - continuous benchmark functions (minimisation).

Definitions, domains and global optima follow the Virtual Library of Simulation
Experiments (Surjanovic & Bingham, https://www.sfu.ca/~ssurjano/), as required in
Exercise PDF Section A3. All functions are vectorised: X has shape (k, d).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rastrigin(X):
    # regular grid of local optima; separable; f* = 0 at x = 0
    return 10.0 * X.shape[1] + np.sum(X**2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def rosenbrock(X):
    # long, narrow, curved valley; non-separable; f* = 0 at x = (1, ..., 1)
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (X[:, :-1] - 1.0) ** 2, axis=1)


SCHWEFEL_CONST = 418.9828872724338  # makes f(x*) ~ 0 to ~1e-10 per dimension


def schwefel(X):
    # deceptive: global optimum near the domain corner (x_i = 420.9687), far
    # from the next-best local optima; f* = 0
    return SCHWEFEL_CONST * X.shape[1] - np.sum(X * np.sin(np.sqrt(np.abs(X))), axis=1)


def ackley(X, a=20.0, b=0.2, c=2.0 * np.pi):
    d = X.shape[1]
    s1 = np.sum(X**2, axis=1) / d
    s2 = np.sum(np.cos(c * X), axis=1) / d
    return -a * np.exp(-b * np.sqrt(s1)) - np.exp(s2) + a + np.e


def sphere(X):
    # used only in unit tests
    return np.sum(X**2, axis=1)


# name -> (function, lower bound, upper bound, optimum location per dim)
FUNCTIONS = {
    "rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "rosenbrock": (rosenbrock, -5.0, 10.0, 1.0),
    "schwefel": (schwefel, -500.0, 500.0, 420.968746),
    "ackley": (ackley, -32.768, 32.768, 0.0),
    "sphere": (sphere, -5.12, 5.12, 0.0),
}


@dataclass
class ContinuousProblem:
    function: str
    dim: int
    kind: str = "continuous"
    sense: str = "min"

    def __post_init__(self):
        if self.function not in FUNCTIONS:
            raise ValueError(f"unknown function {self.function!r}; choose from {list(FUNCTIONS)}")
        f, lo, hi, xstar = FUNCTIONS[self.function]
        self._f = f
        self.lb = np.full(self.dim, lo, dtype=float)
        self.ub = np.full(self.dim, hi, dtype=float)
        self.x_star = np.full(self.dim, xstar, dtype=float)
        self.reference = 0.0  # global optimum value f*
        self.reference_kind = "optimum"
        self.size = self.dim

    @property
    def id(self) -> str:
        return f"{self.function}_d{self.dim}"

    def evaluate(self, X):
        X = np.asarray(X, dtype=float)
        f = self._f(X)
        return f, f, X  # fitness, quality, decoded X

    def gap(self, quality):
        """Absolute error f - f*. (A relative gap is undefined because f* = 0.)"""
        return np.maximum(np.asarray(quality, dtype=float) - self.reference, 0.0)
