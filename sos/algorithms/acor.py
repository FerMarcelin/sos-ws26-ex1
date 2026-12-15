"""ACO for continuous domains, ACO_R (Socha & Dorigo 2008) (A3).

The pheromone is a *solution archive* of the k best solutions found so far,
sorted by fitness. Each solution l gets the weight

    w_l = 1 / (q k sqrt(2 pi)) * exp(-(l-1)^2 / (2 q^2 k^2)),   l = 1..k

Each ant picks one archive solution l with probability w_l / sum(w) (q small
-> strong preference for the best solutions = exploitation), then samples every
coordinate i from a Gaussian N(s_l^i, sigma_l^i) with

    sigma_l^i = xi * sum_e |s_e^i - s_l^i| / (k - 1)

(xi large -> slower convergence, more exploration). New solutions are merged into
the archive and only the k best are kept (positive feedback, cf. pheromone
reinforcement + evaporation in the discrete Ant System, [L03 s.55]).
"""
from __future__ import annotations

import numpy as np


def acor(bp, rng, archive_size=50, n_ants=10, q=0.1, xi=0.85):
    prob = bp.problem
    lb, ub, d = prob.lb, prob.ub, prob.dim
    k = archive_size
    S = rng.uniform(lb, ub, size=(k, d))
    f, _ = bp.evaluate(S)
    order = np.argsort(f)
    S, f = S[order], f[order]
    ranks = np.arange(k)
    w = np.exp(-(ranks**2) / (2.0 * (q * k) ** 2)) / (q * k * np.sqrt(2.0 * np.pi))
    prob_l = w / w.sum()
    while True:
        ls = rng.choice(k, size=n_ants, p=prob_l)
        mu = S[ls]  # (A, d)
        sigma = xi * np.abs(S[None, :, :] - mu[:, None, :]).sum(axis=1) / (k - 1)
        new = np.clip(mu + sigma * rng.normal(size=(n_ants, d)), lb, ub)
        fn, _ = bp.evaluate(new)
        S = np.vstack([S, new])
        f = np.concatenate([f, fn])
        order = np.argsort(f, kind="stable")[:k]
        S, f = S[order], f[order]
