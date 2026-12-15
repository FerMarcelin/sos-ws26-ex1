"""Particle swarm optimisation for continuous problems (A3).

Velocity update (lecture [L04], notation omega, c1, c2, r1, r2, pBest, gBest):

    v <- omega * v + c1 * r1 * (pBest - x) + c2 * r2 * (lBest - x)
    x <- x + v

lBest is the best personal best in the particle's neighbourhood:
* topology="gbest": the whole swarm (star / fully connected)  -> lBest = gBest
* topology="ring":  particle i sees i-k..i+k (lbest PSO, Kennedy & Mendes 2002)

Inertia: constant omega, or linearly decreasing from `w` to `w_end`
(Shi & Eberhart 1998). Defaults w = 0.7298, c1 = c2 = 1.49618 are the
constriction-equivalent values of Clerc & Kennedy (2002). If c2 is not given,
c2 = c1 (so tuning c1 tunes both acceleration coefficients).
Bounds: positions are clipped to [lb, ub]; the velocity component that hit the
bound is set to 0 ("absorbing wall").
The run ends when BudgetedProblem raises BudgetExhausted.
"""
from __future__ import annotations

import numpy as np


def _neighbourhood_best(P, pf, topology, ring_k):
    if topology == "gbest":
        return np.broadcast_to(P[np.argmin(pf)], P.shape)
    if topology == "ring":
        N = len(pf)
        offsets = np.arange(-ring_k, ring_k + 1)
        nb_idx = (np.arange(N)[:, None] + offsets[None, :]) % N  # (N, 2k+1)
        best = nb_idx[np.arange(N), np.argmin(pf[nb_idx], axis=1)]
        return P[best]
    raise ValueError(f"unknown topology {topology!r}")


def pso(bp, rng, n_particles=40, w=0.7298, w_end=None, c1=1.49618, c2=None,
        topology="gbest", ring_k=1, vmax_frac=0.2):
    c2 = c1 if c2 is None else c2  # default: c1 = c2 (equal personal/social confidence)
    prob = bp.problem
    lb, ub, d = prob.lb, prob.ub, prob.dim
    vmax = vmax_frac * (ub - lb)
    X = rng.uniform(lb, ub, size=(n_particles, d))
    V = rng.uniform(-vmax, vmax, size=(n_particles, d))
    f, _ = bp.evaluate(X)
    P, pf = X.copy(), f.copy()
    T = max(1, bp.budget // n_particles)  # planned iterations (for the w schedule)
    t = 0
    while True:
        w_t = w if w_end is None else w + (w_end - w) * min(t / T, 1.0)
        L = _neighbourhood_best(P, pf, topology, ring_k)
        r1 = rng.random((n_particles, d))
        r2 = rng.random((n_particles, d))
        V = w_t * V + c1 * r1 * (P - X) + c2 * r2 * (L - X)
        np.clip(V, -vmax, vmax, out=V)
        X = X + V
        out = (X < lb) | (X > ub)
        X = np.clip(X, lb, ub)
        V[out] = 0.0
        f, _ = bp.evaluate(X)
        better = f < pf
        P[better], pf[better] = X[better], f[better]
        t += 1
