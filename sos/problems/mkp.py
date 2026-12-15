"""A2 - 0/1 multidimensional knapsack problem (MKP), maximisation.

    max  sum_j p_j x_j   s.t.  sum_j r_ij x_j <= b_i  (i = 1..m),  x_j in {0, 1}

Instances: OR-Library files mknapcb1..9 (Chu & Beasley 1998). File format
(OR-Library mknapinfo): K, then per problem: n m opt; p_1..p_n; r_11..r_mn
(row by row); b_1..b_m. Problems 1-10 / 11-20 / 21-30 of each file have
tightness ratio alpha = 0.25 / 0.50 / 0.75.

Constraint handling (Exercise PDF A2 requires comparing at least two):
* "repair"  - Chu & Beasley style DROP/ADD operator driven by a pseudo-utility
              ratio; the solution becomes feasible AND maximal (no further item fits).
* "penalty" - static penalty on the normalised constraint violation
              (cf. penalty method, lecture [L04 s.50]; knapsack [L02 s.90]).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- instances
@dataclass
class MKPInstance:
    name: str
    p: np.ndarray  # (n,) profits
    R: np.ndarray  # (m, n) resource consumption
    b: np.ndarray  # (m,) capacities
    opt: float = 0.0  # optimum given in the file (0 = unknown)
    alpha: float | None = None  # tightness ratio
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.p)

    @property
    def m(self) -> int:
        return len(self.b)


def parse_orlib(path) -> list[MKPInstance]:
    path = Path(path)
    tok = path.read_text().split()
    vals = [float(t) for t in tok]
    pos = 0

    def take(k):
        nonlocal pos
        out = np.array(vals[pos : pos + k], dtype=float)
        pos += k
        return out

    K = int(take(1)[0])
    instances = []
    for k in range(K):
        n, m, opt = take(3)
        n, m = int(n), int(m)
        p = take(n)
        R = take(m * n).reshape(m, n)
        b = take(m)
        alpha = None
        if K == 30:  # Chu & Beasley layout
            alpha = (0.25, 0.50, 0.75)[k // 10]
        instances.append(MKPInstance(f"{path.stem}_{k + 1:02d}", p, R, b, float(opt), alpha))
    return instances


def write_orlib(instances, path) -> None:
    """Write instances in OR-Library format (used for synthetic test data)."""
    lines = [str(len(instances))]
    for inst in instances:
        lines.append(f"{inst.n} {inst.m} {int(inst.opt)}")
        lines.append(" ".join(str(int(v)) for v in inst.p))
        for row in inst.R:
            lines.append(" ".join(str(int(v)) for v in row))
        lines.append(" ".join(str(int(v)) for v in inst.b))
    Path(path).write_text("\n".join(lines) + "\n")


def generate_cb_like(n, m, alpha, rng, name="synthetic") -> MKPInstance:
    """Random instance generated like Chu & Beasley (1998): r_ij ~ U{0..1000},
    b_i = alpha * sum_j r_ij, p_j = sum_i r_ij / m + 500 q_j with q_j ~ U(0,1).
    For OFFLINE TESTING ONLY - experiments use the real OR-Library files."""
    R = rng.integers(0, 1001, size=(m, n)).astype(float)
    b = np.floor(alpha * R.sum(axis=1))
    p = np.floor(R.sum(axis=0) / m + 500 * rng.random(n))
    return MKPInstance(name, p, R, b, 0.0, alpha)


_CACHE: dict[str, list[MKPInstance]] = {}


def load_instance(file, index) -> MKPInstance:
    """index is 0-based (index 0 = problem 1 of the file)."""
    key = str(Path(file).resolve())
    if key not in _CACHE:
        _CACHE[key] = parse_orlib(file)
    return _CACHE[key][int(index)]


def load_references(path) -> dict[str, dict]:
    """Reference values written by scripts/mkp_reference.py."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open() as fh:
        return {row["instance"]: row for row in csv.DictReader(fh)}


# ------------------------------------------------------------------ problem
class MKPProblem:
    kind = "binary"
    sense = "max"

    def __init__(self, instance: MKPInstance, handling: str = "repair",
                 penalty_rho: float = 2.0, reference: float | None = None,
                 reference_kind: str = "none"):
        if handling not in ("repair", "penalty"):
            raise ValueError("handling must be 'repair' or 'penalty'")
        self.inst = instance
        self.handling = handling
        self.penalty_rho = float(penalty_rho)
        self.dim = self.size = instance.n
        p, R, b = instance.p, instance.R, instance.b
        # pseudo-utility: profit per unit of (capacity-normalised) resource
        self.utility = p / np.maximum((R / b[:, None]).sum(axis=0), 1e-12)
        self.order_drop = np.argsort(self.utility, kind="stable")  # least useful first
        self.order_add = self.order_drop[::-1]  # most useful first
        self.R_drop = R[:, self.order_drop]  # (m, n) columns in drop order
        self.total_profit = float(p.sum())
        if reference is None and instance.opt > 0:
            reference, reference_kind = float(instance.opt), "file_optimum"
        self.reference = reference
        self.reference_kind = reference_kind if reference is not None else "none"

    @property
    def id(self) -> str:
        return self.inst.name

    # -- helpers -------------------------------------------------------------
    def loads(self, X):
        return X.astype(float) @ self.inst.R.T  # (k, m)

    def profit(self, X):
        return X.astype(float) @ self.inst.p

    def is_feasible(self, X):
        return np.all(self.loads(X) <= self.inst.b + 1e-9, axis=1)

    def repair(self, X):
        """DROP items in increasing utility order until feasible, then ADD items
        in decreasing utility order while they fit (Chu & Beasley 1998).
        Vectorised over the rows of X. Returns a new boolean array."""
        X = np.asarray(X, dtype=bool).copy()
        b = self.inst.b
        L = self.loads(X)  # (k, m)
        infeasible = np.any(L > b + 1e-9, axis=1)
        if infeasible.any():
            idx = np.flatnonzero(infeasible)
            Xs = X[np.ix_(idx, self.order_drop)]  # (q, n) bits in drop order
            dropped = np.cumsum(Xs[:, None, :] * self.R_drop[None, :, :], axis=2)  # (q, m, n)
            ok = np.all(L[idx][:, :, None] - dropped <= b[None, :, None] + 1e-9, axis=1)  # (q, n)
            t = np.argmax(ok, axis=1)  # first position where feasible (always exists)
            drop_mask = (np.arange(self.inst.n)[None, :] <= t[:, None]) & Xs
            Xs = Xs & ~drop_mask
            X[np.ix_(idx, self.order_drop)] = Xs
            L[idx] = self.loads(X[idx])
        return self._add(X, L)

    def _add(self, X, L):
        R, b = self.inst.R, self.inst.b
        for j in self.order_add:
            cand = ~X[:, j]
            if not cand.any():
                continue
            fits = cand & np.all(L + R[:, j] <= b + 1e-9, axis=1)
            if fits.any():
                X[fits, j] = True
                L[fits] += R[:, j]
        return X

    def greedy(self):
        """Greedy baseline: add items by decreasing pseudo-utility while they fit."""
        X = np.zeros((1, self.inst.n), dtype=bool)
        return self._add(X, np.zeros((1, self.inst.m)))[0]

    # -- evaluation ------------------------------------------------------------
    def evaluate(self, X):
        X = np.asarray(X, dtype=bool)
        if self.handling == "repair":
            Xd = self.repair(X)
            q = self.profit(Xd)
            return -q, q, Xd
        L = self.loads(X)
        viol = np.sum(np.maximum(L - self.inst.b, 0.0) / self.inst.b, axis=1)
        prof = self.profit(X)
        fitness = -(prof - self.penalty_rho * self.total_profit * viol)
        quality = np.where(viol <= 1e-12, prof, -np.inf)
        return fitness, quality, X

    def gap(self, quality):
        """Percentage gap to the reference value (best-known / optimum)."""
        q = np.asarray(quality, dtype=float)
        if not self.reference:
            return np.full_like(q, np.nan)
        return 100.0 * (self.reference - q) / self.reference
