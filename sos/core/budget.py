"""Evaluation budget and logging.

`BudgetedProblem` is the single source of truth for every run:

* it counts fitness evaluations and stops the algorithm *exactly* at the budget
  (by raising `BudgetExhausted`), so every technique gets the same budget
  (Exercise PDF, Section 2.2 "Same budget");
* it records every improvement of the best-so-far quality, so convergence
  curves and "evaluations to target" can be computed exactly afterwards
  (Exercise PDF, Section 2.3, question 2).

Convention used everywhere in this repo
---------------------------------------
* Algorithms ALWAYS MINIMISE `fitness`.
* `quality` is what we REPORT, in the problem's natural units and sense
  (continuous functions: f(x), minimised; MKP: profit of a FEASIBLE solution,
  maximised; infeasible solutions have quality -inf so they never count).
"""
from __future__ import annotations

import numpy as np


class BudgetExhausted(Exception):
    """Raised as soon as the evaluation budget is used up. The runner catches it."""


class BudgetedProblem:
    def __init__(self, problem, budget: int):
        self.problem = problem
        self.budget = int(budget)
        self.evals = 0
        self.sense = problem.sense  # "min" or "max" (for quality)
        self.best_quality = np.inf if self.sense == "min" else -np.inf
        self.best_x = None
        # sparse trace: (evaluation index 1..budget, best quality after it)
        self.trace_evals: list[int] = []
        self.trace_quality: list[float] = []

    # ------------------------------------------------------------------ API
    @property
    def remaining(self) -> int:
        return self.budget - self.evals

    def evaluate(self, X):
        """Evaluate a batch (rows = candidate solutions).

        Returns ``(fitness, X_decoded)``. ``X_decoded`` is the solution that was
        actually evaluated (e.g. after the MKP repair operator); algorithms that
        use Lamarckian repair write it back into their population.

        If the batch is larger than the remaining budget, only the first
        `remaining` rows are evaluated and logged, then `BudgetExhausted` is raised.
        """
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None, :]
        k = min(len(X), self.remaining)
        if k <= 0:
            raise BudgetExhausted
        fit, qual, Xd = self.problem.evaluate(X[:k])
        self._log(np.asarray(qual, dtype=float), Xd)
        self.evals += k
        if k < len(X):
            raise BudgetExhausted
        return np.asarray(fit, dtype=float), Xd

    # ------------------------------------------------------------- internals
    def _log(self, qual: np.ndarray, Xd: np.ndarray) -> None:
        if self.sense == "min":
            running = np.minimum.accumulate(qual)
            better = running < self.best_quality
        else:
            running = np.maximum.accumulate(qual)
            better = running > self.best_quality
        if not better.any():
            return
        # indices where the running best strictly improves (within the batch)
        prev = np.concatenate(([self.best_quality], running[:-1]))
        improved = (running < prev) if self.sense == "min" else (running > prev)
        improved &= better
        for i in np.flatnonzero(improved):
            self.trace_evals.append(self.evals + int(i) + 1)
            self.trace_quality.append(float(running[i]))
        i_best = int(np.argmin(qual) if self.sense == "min" else np.argmax(qual))
        self.best_quality = float(running[-1])
        self.best_x = np.array(Xd[i_best], copy=True)
