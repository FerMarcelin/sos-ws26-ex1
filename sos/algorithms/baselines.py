"""Baselines (Exercise PDF Section 2.2 "Baselines"):

* random search with the same budget (continuous and binary);
* problem-specific heuristics:
  - A3: multistart Nelder-Mead simplex (SciPy, reused code) - a classic local
        search restarted from random points until the budget is used;
  - A2: greedy by pseudo-utility (value per unit of capacity-normalised
        resource), as suggested in the PDF.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize

from sos.core.budget import BudgetExhausted


def random_search(bp, rng, batch=500):
    prob = bp.problem
    while True:
        X = rng.uniform(prob.lb, prob.ub, size=(batch, prob.dim))
        bp.evaluate(X)


def random_search_binary(bp, rng, batch=200, p_one=0.5):
    prob = bp.problem
    while True:
        bp.evaluate(rng.random((batch, prob.dim)) < p_one)


def nelder_mead_multistart(bp, rng, maxfev_scale=500, adaptive=True):
    """Restart Nelder-Mead from uniform random points; each start may use up to
    maxfev_scale * d evaluations. Stops when the global budget is exhausted."""
    prob = bp.problem
    bounds = list(zip(prob.lb, prob.ub))

    def fun(x):
        return float(bp.evaluate(x[None, :])[0][0])

    while True:
        x0 = rng.uniform(prob.lb, prob.ub)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            minimize(fun, x0, method="Nelder-Mead", bounds=bounds,
                     options={"maxfev": maxfev_scale * prob.dim, "xatol": 1e-10,
                              "fatol": 1e-12, "adaptive": adaptive})
        if bp.remaining <= 0:
            raise BudgetExhausted


def greedy_mkp(bp, rng):
    """Deterministic: one evaluation. The runner marks it as deterministic, so
    'budget used < budget' is expected for this baseline."""
    bp.evaluate(bp.problem.greedy()[None, :])
