"""Binary genetic algorithm for the MKP (A2).

Encoding: one bit per item (1 = packed), as in lecture [L02 s.90].
* selection:   tournament of size `tournament_k`
* crossover:   "uniform", "one_point" or "two_point" with probability `pc`
* mutation:    bit flip, per gene with probability pm = pm_scale / n ([L02 s.74])
* replacement: generational with `elitism` survivors ([L02 s.92])
* constraints: handled by the PROBLEM (repair or penalty). With repair the
               repaired chromosome is written back (Lamarckian, as in Chu &
               Beasley 1998) unless lamarckian=False.
"""
from __future__ import annotations

import numpy as np

from sos.algorithms.ga_real import _tournament


def _crossover(p1, p2, kind, rng):
    n_off, n = p1.shape
    if kind == "uniform":
        mask = rng.random((n_off, n)) < 0.5
    elif kind == "one_point":
        cut = rng.integers(1, n, size=n_off)
        mask = np.arange(n)[None, :] < cut[:, None]
    elif kind == "two_point":
        c = np.sort(rng.integers(1, n, size=(n_off, 2)), axis=1)
        j = np.arange(n)[None, :]
        mask = (j < c[:, :1]) | (j >= c[:, 1:])
    else:
        raise ValueError(f"unknown crossover {kind!r}")
    return np.where(mask, p1, p2)


def ga_binary(bp, rng, pop_size=100, tournament_k=2, pc=0.9, crossover="uniform",
              pm_scale=1.0, elitism=2, p_init=0.5, lamarckian=True):
    n = bp.problem.dim
    pm = min(1.0, pm_scale / n)
    X = rng.random((pop_size, n)) < p_init
    f, Xd = bp.evaluate(X)
    if lamarckian:
        X = Xd.copy()
    n_off = pop_size - elitism
    while True:
        p1 = X[_tournament(f, n_off, tournament_k, rng)]
        p2 = X[_tournament(f, n_off, tournament_k, rng)]
        child = _crossover(p1, p2, crossover, rng)
        no_cx = rng.random(n_off) >= pc
        child[no_cx] = p1[no_cx]
        child ^= rng.random((n_off, n)) < pm
        fc, Cd = bp.evaluate(child)
        if lamarckian:
            child = Cd
        elite = np.argsort(f)[:elitism]
        X = np.vstack([X[elite], child])
        f = np.concatenate([f[elite], fc])
