"""Real-valued genetic algorithm for continuous problems (A3).

Evolutionary cycle as in lecture [L02 s.64-65]: selection -> recombination ->
mutation -> evaluation -> replacement, with elitism [L02 s.92].

* selection:   tournament of size `tournament_k`
* crossover:   BLX-alpha (Eshelman & Schaffer 1993) with probability `pc`:
               each child gene ~ U[min - a*I, max + a*I], I = |parent1 - parent2|
* mutation:    Gaussian, per gene with probability pm = pm_scale / d
               (the "1/L per gene" rule of thumb, [L02 s.74]),
               sigma = sigma_frac * (ub - lb)
* replacement: generational, the `elitism` best individuals survive unchanged
"""
from __future__ import annotations

import numpy as np


def _tournament(f, n, k, rng):
    cand = rng.integers(0, len(f), size=(n, k))
    return cand[np.arange(n), np.argmin(f[cand], axis=1)]


def ga_real(bp, rng, pop_size=50, tournament_k=3, pc=0.9, blx_alpha=0.5,
            pm_scale=1.0, sigma_frac=0.1, elitism=2):
    prob = bp.problem
    lb, ub, d = prob.lb, prob.ub, prob.dim
    span = ub - lb
    pm = min(1.0, pm_scale / d)
    X = rng.uniform(lb, ub, size=(pop_size, d))
    f, _ = bp.evaluate(X)
    n_off = pop_size - elitism
    while True:
        # selection
        p1 = X[_tournament(f, n_off, tournament_k, rng)]
        p2 = X[_tournament(f, n_off, tournament_k, rng)]
        # BLX-alpha crossover
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        I = hi - lo
        child = rng.uniform(lo - blx_alpha * I, hi + blx_alpha * I)
        no_cx = rng.random(n_off) >= pc
        child[no_cx] = p1[no_cx]
        # Gaussian mutation
        mask = rng.random((n_off, d)) < pm
        child = child + mask * rng.normal(0.0, 1.0, (n_off, d)) * sigma_frac * span
        child = np.clip(child, lb, ub)
        fc, _ = bp.evaluate(child)
        # elitist generational replacement
        elite = np.argsort(f)[:elitism]
        X = np.vstack([X[elite], child])
        f = np.concatenate([f[elite], fc])
