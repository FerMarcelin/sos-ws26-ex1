"""Binary PSO (Kennedy & Eberhart 1997) for the MKP (A2).

Velocities stay real-valued; positions are bits obtained with the sigmoid
("Boolean codification", lecture [L04 s.53]):

    v <- omega v + c1 r1 (pBest - x) + c2 r2 (gBest - x),   v clipped to [-vmax, vmax]
    x_j = 1 if rand() <= Sig(v_j) = 1 / (1 + exp(-v_j)) else 0

vmax bounds Sig(v) to [Sig(-vmax), Sig(vmax)], i.e. it fixes a minimum
probability of flipping each bit (vmax = 4 -> ~1.8 %): it acts like a mutation rate.
Constraint handling is done by the problem (repair or penalty); with repair the
repaired bit vector is written back (Lamarckian) unless lamarckian=False.
"""
from __future__ import annotations

import numpy as np


def bpso(bp, rng, n_particles=30, w=1.0, c1=2.0, c2=2.0, vmax=4.0, p_init=0.5,
         lamarckian=True):
    n = bp.problem.dim
    X = rng.random((n_particles, n)) < p_init
    V = rng.uniform(-vmax, vmax, size=(n_particles, n))
    f, Xd = bp.evaluate(X)
    if lamarckian:
        X = Xd.copy()
    P, pf = X.copy(), f.copy()
    while True:
        G = P[np.argmin(pf)]
        r1 = rng.random((n_particles, n))
        r2 = rng.random((n_particles, n))
        Xf = X.astype(float)
        V = w * V + c1 * r1 * (P - Xf) + c2 * r2 * (G[None, :] - Xf)
        np.clip(V, -vmax, vmax, out=V)
        X = rng.random((n_particles, n)) < 1.0 / (1.0 + np.exp(-V))
        f, Xd = bp.evaluate(X)
        if lamarckian:
            X = Xd
        better = f < pf
        P[better], pf[better] = X[better], f[better]
