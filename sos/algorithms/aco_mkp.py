"""Ant colony optimisation for the MKP (A2).

Exercise PDF A2: "for ACO, put pheromone on the items and let each ant add items
until no further item fits" (item-based pheromone as in Leguizamon & Michalewicz 1999).

* pheromone tau_j on item j, heuristic eta_j = normalised pseudo-utility
  (profit per unit of capacity-normalised resource; a-priori knowledge, [L03 s.53])
* construction: an ant repeatedly picks a not-yet-packed item that still fits with
  probability  tau_j^alpha eta_j^beta / sum_l tau_l^alpha eta_l^beta
  (same form as the Ant System transition rule, [L03 s.52]; formula rebuilt in
  standard form because the slide glyphs are broken) until no item fits.
  Implementation: sampling a Plackett-Luce order with weights tau^alpha eta^beta
  (Gumbel-top-k trick) and adding items in that order if they fit is EXACTLY
  equivalent, because an item that does not fit never fits again later. This is
  vectorised over all ants.
* update (MAX-MIN style, [L03 s.76-77]): evaporation with rate rho, only the best
  ant deposits ("iteration_best" or "best_so_far"), tau kept in [tau_min, tau_max],
  initialised at tau_max:
      tau_j <- (1 - rho) tau_j + rho * [j in S_best],  then clipped.
Every constructed solution is feasible and maximal, so constraint handling is
built into the construction (no penalty or repair needed).
"""
from __future__ import annotations

import numpy as np


def aco_mkp(bp, rng, n_ants=20, alpha=1.0, beta=2.0, rho=0.1, tau_min=0.01,
            tau_max=1.0, deposit="iteration_best"):
    prob = bp.problem
    inst = prob.inst
    n, R, b = inst.n, inst.R, inst.b
    eta = prob.utility / prob.utility.max()
    log_eta = np.log(np.maximum(eta, 1e-300))
    tau = np.full(n, tau_max)
    best_sol, best_f = None, np.inf
    while True:
        logw = alpha * np.log(tau) + beta * log_eta  # (n,)
        gumbel = -np.log(-np.log(rng.random((n_ants, n))))
        order = np.argsort(-(logw[None, :] + gumbel), axis=1)  # (A, n)
        X = np.zeros((n_ants, n), dtype=bool)
        L = np.zeros((n_ants, inst.m))
        rows = np.arange(n_ants)
        for t in range(n):
            j = order[:, t]
            Rj = R[:, j].T  # (A, m)
            fits = np.all(L + Rj <= b + 1e-9, axis=1)
            X[rows[fits], j[fits]] = True
            L[fits] += Rj[fits]
        f, Xd = bp.evaluate(X)
        i_best = int(np.argmin(f))
        if f[i_best] < best_f:
            best_f, best_sol = f[i_best], Xd[i_best].copy()
        S = Xd[i_best] if deposit == "iteration_best" else best_sol
        tau = (1.0 - rho) * tau + rho * S
        np.clip(tau, tau_min, tau_max, out=tau)
