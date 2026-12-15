# Context bundle (A2) - repository sos-ws26-ex1

Every file below is reproduced in full, in a fenced block headed by its path.

## File index

- `sos/problems/mkp.py`
- `sos/algorithms/ga_binary.py`
- `sos/algorithms/bpso.py`
- `sos/algorithms/aco_mkp.py`
- `scripts/download_mkp.py`
- `scripts/mkp_reference.py`
- `configs/a2_smoke.yaml`
- `configs/a2_smoke_synthetic.yaml`
- `configs/a2_tuning.yaml`
- `configs/a2_final.yaml`
- `report/sections/02_problems.tex`
- `report/sections/07_results_a2.tex`
- `data/mkp/references.csv`
- `README.md`
- `requirements.txt`
- `configs/README.md`
- `docs/02_PHASE2_MANUAL.md`
- `sos/core/budget.py`
- `sos/core/runner.py`
- `sos/algorithms/__init__.py`
- `sos/algorithms/baselines.py`
- `sos/analysis/report.py`
- `scripts/run_experiment.py`
- `scripts/checkpoint.py`
- `scripts/make_report_assets.py`
- `tests/test_core.py`
- `report/main.tex`
- `report/sections/03_methods.tex`
- `report/sections/04_setup.tex`
- `report/sections/05_hypotheses.tex`
- `report/sections/08_discussion.tex`


## `sos/problems/mkp.py`

```python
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
```


## `sos/algorithms/ga_binary.py`

```python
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
```


## `sos/algorithms/bpso.py`

```python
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
```


## `sos/algorithms/aco_mkp.py`

```python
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
```


## `scripts/download_mkp.py`

```python
"""Download the Chu & Beasley MKP instances from OR-Library into data/mkp/.

    python scripts/download_mkp.py              # mknapcb1-3 (m=5; n=100, 250, 500) + mkcbres
    python scripts/download_mkp.py --files 1 2 3 4
    python scripts/download_mkp.py --synthetic  # offline: CB-like random files for TESTING only

If the download fails (proxy, site down), open
https://people.brunel.ac.uk/~mastjjb/jeb/orlib/mknapinfo.html in a browser,
save the files manually into data/mkp/ with the names mknapcb1.txt etc.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sos.problems.mkp import generate_cb_like, write_orlib  # noqa: E402

BASE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/"
DATA = Path(__file__).resolve().parents[1] / "data" / "mkp"


def fetch(name: str) -> bool:
    target = DATA / name
    if target.exists() and target.stat().st_size > 0:
        print(f"  exists: {target.name}")
        return True
    try:
        with urllib.request.urlopen(BASE + name, timeout=60) as r:
            target.write_bytes(r.read())
        print(f"  downloaded: {name} ({target.stat().st_size // 1024} KB)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {name}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        rng = np.random.default_rng(12345)
        for k, n in zip([1, 2, 3], [100, 250, 500]):
            insts = [generate_cb_like(n, 5, (0.25, 0.5, 0.75)[i // 10], rng) for i in range(30)]
            write_orlib(insts, DATA / f"synthcb{k}.txt")
            print(f"  wrote synthcb{k}.txt (n={n}, m=5, 30 instances) - FOR TESTING ONLY")
        return
    ok = all(fetch(f"mknapcb{i}.txt") for i in a.files)
    # best-known values + LP bounds published with the instances (name per OR-Library page)
    if not fetch("mkcbres.txt"):
        print("  (mkcbres is optional: we compute our own references with scripts/mkp_reference.py)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
```


## `scripts/mkp_reference.py`

```python
"""Compute reference values for the MKP instances we use (Exercise PDF 2.2:
"Report the known optimum or best-known value where it is available").

For each instance:
* LP relaxation upper bound (SciPy / HiGHS linprog)  -> no solution can be better
* MILP solution with a time limit (SciPy / HiGHS milp) -> "optimal" if proven,
  otherwise the best feasible value found in the time limit
Writes data/mkp/references.csv, which the runner reads automatically
(gap = 100 * (reference - profit) / reference).

    python scripts/mkp_reference.py --files data/mkp/mknapcb1.txt data/mkp/mknapcb2.txt data/mkp/mknapcb3.txt --indices 0 10 20 --time-limit 120

Cross-check (recommended): compare with the best-known values in OR-Library's
mkcbres file (downloaded by scripts/download_mkp.py) and note any difference.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sos.problems.mkp import parse_orlib  # noqa: E402


def solve(inst, time_limit):
    c = -inst.p
    lp = linprog(c, A_ub=inst.R, b_ub=inst.b, bounds=[(0, 1)] * inst.n, method="highs")
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(inst.R, -np.inf, inst.b),
               integrality=np.ones(inst.n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    t = time.perf_counter() - t0
    val = -res.fun if res.x is not None else float("nan")
    if res.x is not None:  # verify feasibility independently
        x = np.round(res.x)
        assert np.all(inst.R @ x <= inst.b + 1e-6), "MILP solution infeasible?!"
        val = float(inst.p @ x)
    status = "optimal" if res.status == 0 else "time_limit_best_found"
    return -lp.fun, val, status, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--indices", nargs="+", type=int, default=[0, 10, 20], help="0-based")
    ap.add_argument("--time-limit", type=float, default=120.0, help="seconds per instance")
    ap.add_argument("--out", default="data/mkp/references.csv")
    a = ap.parse_args()
    out = ROOT / a.out
    existing = {}
    if out.exists():
        with out.open() as fh:
            existing = {r["instance"]: r for r in csv.DictReader(fh)}
    for f in a.files:
        insts = parse_orlib(ROOT / f if not Path(f).is_absolute() else f)
        for i in a.indices:
            inst = insts[i]
            lpb, val, status, t = solve(inst, a.time_limit)
            existing[inst.name] = {
                "instance": inst.name, "n": inst.n, "m": inst.m, "alpha": inst.alpha,
                "lp_bound": round(lpb, 3), "milp_value": val, "milp_status": status,
                "milp_time_s": round(t, 1), "reference": val,
                "reference_kind": "optimum_highs" if status == "optimal" else "best_found_highs",
            }
            print(f"{inst.name}: LP bound {lpb:.1f}  MILP {val:.0f} ({status}, {t:.1f}s)  "
                  f"LP-gap {100 * (lpb - val) / val:.3f}%")
    fields = ["instance", "n", "m", "alpha", "lp_bound", "milp_value", "milp_status",
              "milp_time_s", "reference", "reference_kind"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(existing[k] for k in sorted(existing))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```


## `configs/a2_smoke.yaml`

```yaml
# Phase 2 checkpoint for A2 on the REAL OR-Library data (quick, ~1-2 min).
# Needs: python scripts/download_mkp.py  and  python scripts/mkp_reference.py ... (see manual)
experiment: a2_smoke
seeds: [0, 1, 2]
budget: {per_item: 50}
targets: [5.0, 1.0]
problems:
  - {type: mkp, files: [data/mkp/mknapcb1.txt], indices: [0, 20]}   # n=100, alpha 0.25 and 0.75
algorithms:
  - {name: ga_binary, problem_params: {handling: [repair, penalty]}}
  - {name: bpso,      problem_params: {handling: [repair, penalty]}}
  - {name: aco_mkp}
  - {name: random_search_binary}
  - {name: greedy_mkp}
```


## `configs/a2_smoke_synthetic.yaml`

```yaml
# OFFLINE test for A2 before the real data is downloaded.
# Needs: python scripts/download_mkp.py --synthetic   (creates data/mkp/synthcb*.txt)
experiment: a2_smoke_synthetic
seeds: [0, 1, 2]
budget: {per_item: 50}                 # 5,000 evaluations for n = 100
targets: [5.0, 1.0]                    # % gap to the reference value
problems:
  - {type: mkp, files: [data/mkp/synthcb1.txt], indices: [0], references: data/mkp/references_synth.csv}
algorithms:
  - {name: ga_binary, problem_params: {handling: [repair, penalty]}}
  - {name: bpso,      problem_params: {handling: [repair, penalty]}}
  - {name: aco_mkp}
  - {name: random_search_binary}
  - {name: greedy_mkp}
```


## `configs/a2_tuning.yaml`

```yaml
# Phase 4a - tuning + parameter sensitivity for A2. Same tuning effort for every
# technique: 3 x 3 grid = 9 configurations, seeds 100-102, one medium instance
# (n = 250, alpha = 0.5), full budget, repair handling (penalty is analysed separately).
experiment: a2_tuning
seeds: [100, 101, 102]
budget: {per_item: 200}
targets: [5.0, 1.0]
problems:
  - {type: mkp, files: [data/mkp/mknapcb2.txt], indices: [10]}
algorithms:
  - {name: ga_binary, grid: {pop_size: [50, 100, 200], pm_scale: [0.5, 1.0, 2.0]}}
  - {name: bpso,      grid: {w: [0.6, 0.8, 1.0], vmax: [2.0, 4.0, 6.0]}}
  - {name: aco_mkp,   grid: {rho: [0.02, 0.1, 0.3], beta: [1.0, 2.0, 5.0]}}
  # Extra: penalty-coefficient sensitivity (lecture [L04 s.50]: "optimal r_i are problem dependent")
  - {name: ga_binary, label: ga_binary_penalty_rho, problem_params: {handling: penalty, penalty_rho: [0.5, 1.0, 2.0, 5.0]}}
```


## `configs/a2_final.yaml`

```yaml
# Phase 4b - final A2 runs. m = 5, n in {100, 250, 500} (files mknapcb1-3),
# one instance per tightness ratio (problems 1, 11, 21 -> indices 0, 10, 20),
# seeds 0-4, budget 200 * n. FILL IN tuned values (TODO).
experiment: a2_final
seeds: {start: 0, count: 5}
budget: {per_item: 200}
targets: [5.0, 1.0]
problems:
  - {type: mkp, files: [data/mkp/mknapcb1.txt, data/mkp/mknapcb2.txt, data/mkp/mknapcb3.txt], indices: [0, 10, 20]}
algorithms:
  - {name: ga_binary, grid: {pop_size: 100, pm_scale: 1.0}, problem_params: {handling: [repair, penalty]}}   # TODO tuned
  - {name: bpso,      grid: {w: 1.0, vmax: 4.0},          problem_params: {handling: [repair, penalty]}}   # TODO tuned
  - {name: aco_mkp,   grid: {rho: 0.1, beta: 2.0}}                                                         # TODO tuned
  - {name: random_search_binary, problem_params: {handling: repair}}
  - {name: greedy_mkp}
```


## `report/sections/02_problems.tex`

```latex
\section{Problems and instances}\label{sec:problems}

\subsection{A3: continuous benchmark functions}\owner{F}
We minimise three standard test functions on their usual domains, in
$d\in\{2,10,30\}$ dimensions (definitions and optima from the Virtual Library of
Simulation Experiments \citep{vlse}). All have the global optimum $f^*=0$.
\begin{align}
f_{\text{Ras}}(\mathbf{x}) &= 10d + \textstyle\sum_{i=1}^{d}\left[x_i^2 - 10\cos(2\pi x_i)\right],
  & x_i&\in[-5.12,5.12], & \mathbf{x}^*&=\mathbf{0},\\
f_{\text{Ros}}(\mathbf{x}) &= \textstyle\sum_{i=1}^{d-1}\left[100(x_{i+1}-x_i^2)^2 + (x_i-1)^2\right],
  & x_i&\in[-5,10], & \mathbf{x}^*&=\mathbf{1},\\
f_{\text{Sch}}(\mathbf{x}) &= 418.9829\,d - \textstyle\sum_{i=1}^{d} x_i\sin\!\sqrt{|x_i|},
  & x_i&\in[-500,500], & x^*_i&\approx 420.9687.
\end{align}
The three landscapes were chosen to differ (exercise, A3):
\textbf{Rastrigin} -- a regular grid of $\approx 10^d$ local optima, separable;
\textbf{Rosenbrock} -- one long, narrow, curved valley, non-separable (variables interact);
\textbf{Schwefel} -- deceptive: the global optimum lies near the corner of the domain,
far from the next-best local optima, so attraction to good regions found early is misleading.
\todo{optional: one 2-D contour figure of the three functions (Phase 4).}

\subsection{A2: 0/1 multidimensional knapsack problem (MKP)}\owner{A}
\begin{equation}
\max_{\mathbf{x}\in\{0,1\}^n} \ \sum_{j=1}^{n} p_j x_j
\quad\text{s.t.}\quad \sum_{j=1}^{n} r_{ij}x_j \le b_i,\quad i=1,\dots,m.
\end{equation}
The 0/1 knapsack problem of the lecture \slide{L02 s.89--90} is the case $m=1$.
\textbf{Instances:} OR-Library set of \citet{chu1998}, files \texttt{mknapcb1--3}
($m=5$; $n=100, 250, 500$) \citep{beasley1990}. Each file holds 30 instances; instances
1--10, 11--20, 21--30 have tightness ratio $\alpha_{\text{tight}}=b_i/\sum_j r_{ij} =0.25, 0.50, 0.75$.
We use instances 1, 11 and 21 of each file (one per tightness ratio), i.e.\ 9 instances,
which gives the required three sizes and lets us study how tightness affects constraint handling.

\textbf{Reference values.} For each instance we computed the LP-relaxation upper bound
and the best solution found by the exact MILP solver HiGHS within a time limit
\citep{highs} (script \texttt{mkp\_reference.py}); if the solver proved optimality the
reference is the optimum, otherwise it is a best-known value. \todo{A: table with
instance, LP bound, reference value, status (optimal/time limit); cross-check with
OR-Library's \texttt{mkcbres} file and with the best-known values in the literature.}

\resulttable{../data/mkp/references_table.tex}{create from data/mkp/references.csv (Phase 3)}
```


## `report/sections/07_results_a2.tex`

```latex
\section{Results: A2 multidimensional knapsack}\label{sec:results-a2}\owner{A}
\todo{A, Phase 4: \texttt{python scripts/make\_report\_assets.py results/a2\_tuning -{}-copy-to-report} and
\texttt{... results/a2\_final -{}-copy-to-report}; then describe the figures. Facts here,
interpretation in \cref{sec:discussion}.}

\subsection{Tuning and parameter sensitivity}
\resultfig{figures/a2_tuning/sensitivity_ga_binary.pdf}{Binary GA (repair): median gap [\%] over population size $\times$ mutation scale, $n=250$.}{fig:a2-sens-ga}
\resultfig{figures/a2_tuning/sensitivity_bpso.pdf}{Binary PSO (repair): median gap over $\omega\times v_{\max}$.}{fig:a2-sens-bpso}
\resultfig{figures/a2_tuning/sensitivity_aco_mkp.pdf}{ACO: median gap over evaporation $\rho\times\beta$.}{fig:a2-sens-aco}
\resultfig{figures/a2_tuning/sensitivity_ga_binary_penalty_rho.pdf}{Penalty GA: median gap vs.\ penalty coefficient $\rho_{\text{pen}}$.}{fig:a2-sens-pen}

\subsection{Solution quality and constraint handling (Q1)}
\resulttable{figures/a2_final/summary_table.tex}{final A2 table}
\todo{gap to the reference per instance; repair vs.\ penalty for GA and binary PSO; fraction of penalty runs that end feasible.}

\subsection{Convergence (Q2)}
\resultfig{figures/a2_final/convergence_mknapcb3_01.pdf}{$n=500$, $\alpha_{\text{tight}}=0.25$: best-so-far gap over evaluations.}{fig:a2-conv-500}
\todo{evaluations to the 5\% and 1\% targets.}

\subsection{Scaling with the number of items (Q3)}
\resultfig[\linewidth]{figures/a2_final/scaling_mkp.pdf}{Final gap and runtime vs.\ $n$ (mean over instances and runs).}{fig:a2-scale}
```


## `data/mkp/references.csv`

*(not present yet - created later in the workflow)*


## `README.md`

````markdown
# Self-Organising Systems (188.413, WS 2026/27) - Exercise 1: Heuristic Optimisation

**Topic A - comparative experimentation.** Group: Fer & Aaradhya.

We compare **three techniques (GA, PSO, ACO)** on **two problems with different structure**:

| Problem | Owner | Encoding | Instances (sizes) | Techniques | Baselines |
|---|---|---|---|---|---|
| **A3** continuous benchmark functions (Rastrigin, Rosenbrock, Schwefel) | Fer | real vector | d = 2, 10, 30 | PSO (gbest + ring, constant + decreasing inertia), real-valued GA, ACO_R | random search, multistart Nelder-Mead |
| **A2** multidimensional knapsack (OR-Library, Chu & Beasley) | Aaradhya | bit string | n = 100, 250, 500 (m = 5) | binary GA, binary PSO (sigmoid), item-pheromone ACO; repair vs penalty | random search, greedy |

3 techniques + 2 problems = 5, the minimum required by the exercise (PDF Section 3).
The full plan and hypotheses are in the report: `report/main.tex`.

## Quick start (details: `docs/02_PHASE2_MANUAL.md`)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 40 tests must pass

# A3 checkpoint (Fer)
python scripts/run_experiment.py configs/a3_smoke.yaml --jobs 4
python scripts/checkpoint.py a3
python scripts/make_report_assets.py results/a3_smoke

# A2 checkpoint (Aaradhya)
python scripts/download_mkp.py
python scripts/mkp_reference.py --files data/mkp/mknapcb1.txt data/mkp/mknapcb2.txt data/mkp/mknapcb3.txt --indices 0 10 20 --time-limit 120
python scripts/run_experiment.py configs/a2_smoke.yaml --jobs 4
python scripts/checkpoint.py a2
python scripts/make_report_assets.py results/a2_smoke
```

## Repository layout

```
sos/                        the Python package (shared framework)
  core/budget.py            BudgetedProblem: exact evaluation budget + best-so-far logging   [SHARED]
  core/runner.py            YAML config -> runs -> results/<exp>/runs.csv, traces.csv, meta.json [SHARED]
  problems/continuous.py    A3 test functions                                                [Fer]
  problems/mkp.py           A2 instances, loader, repair, penalty, greedy                    [Aaradhya]
  algorithms/pso.py ga_real.py acor.py                    A3 algorithms                      [Fer]
  algorithms/ga_binary.py bpso.py aco_mkp.py              A2 algorithms                      [Aaradhya]
  algorithms/baselines.py   random search, Nelder-Mead, greedy                               [shared]
  analysis/report.py        summary tables + figures                                         [SHARED]
configs/                    one YAML per experiment (smoke, tuning, final) - see configs/README.md
scripts/                    run_experiment, checkpoint, make_report_assets, download_mkp, mkp_reference
tests/                      pytest unit tests
data/mkp/                   OR-Library files + references.csv (committed, so we both use identical data)
results/<experiment>/       raw results (CSV) + figures - committed (they are a deliverable)
report/                     LaTeX report (main.tex + sections/) - the hand-in PDF
docs/                       GitHub guide, setup manual / Phase 2 checkpoint
handover/                   handover pack for Aaradhya's ChatGPT
```

**[SHARED]** files are changed only through a pull request that the other person reviews.

## Conventions (do not break these - the fairness of the comparison depends on them)

* Algorithms **minimise `fitness`**; we **report `quality`** in natural units (A3: f(x); A2: profit of a feasible solution, infeasible = -inf).
* The budget is counted **in fitness evaluations** by `BudgetedProblem` and is exactly the same for every technique.
* Seeds: tuning 100-102, final 0-4.
* Every number in the report must come from a CSV in `results/` produced by a committed config.

## Code reuse statement (for the report, PDF 2.1)

Reused: NumPy, SciPy (Nelder-Mead simplex; HiGHS LP/MILP solvers for MKP reference values), pandas, matplotlib, PyYAML, pytest. Benchmark definitions follow the Virtual Library of Simulation Experiments; MKP instances from OR-Library.
Written by us (with AI assistance, see report): the evaluation/budget framework, all optimisation algorithms (compact NumPy implementations following the cited papers), the MKP repair/penalty operators, the experiment runner and the analysis scripts.
````


## `requirements.txt`

```text
# Python >= 3.10 (tested with 3.13). Install with:  pip install -r requirements.txt
numpy>=1.26
scipy>=1.11        # Nelder-Mead with bounds, HiGHS LP/MILP (milp)
pandas>=2.2
matplotlib>=3.8
pyyaml>=6.0
pytest>=7.4
```


## `configs/README.md`

````markdown
# Experiment configs

One YAML file = one experiment = one folder `results/<experiment>/`.

```yaml
experiment: a3_smoke            # output folder name (must be unique)
seeds: [0, 1, 2]                # or {start: 0, count: 5}
budget: {per_dim: 2000}         # A3: per_dim * d | A2: {per_item: 200} -> 200 * n | or a plain number
targets: [1.0, 0.01]            # gap thresholds for "evaluations to target" (A3 absolute f-f*, A2 % gap)
problems:                       # every list is expanded (cartesian product)
  - {type: continuous, functions: [rastrigin, rosenbrock], dims: [2, 10]}
  - {type: mkp, files: [data/mkp/mknapcb1.txt], indices: [0, 10, 20]}   # indices are 0-based
algorithms:
  - name: pso                   # see sos/algorithms/__init__.py for all names
    label: pso_ring             # optional display name (used in tables/plots)
    grid: {topology: ring, w: [0.4, 0.7298]}   # lists -> one configuration per value
    variants: [{...}, {...}]    # optional explicit parameter sets
    problem_params: {handling: [repair, penalty]}   # A2 only: passed to the problem
```

Rules we agreed on (keep the comparison fair, PDF Section 2.2):
* tuning seeds 100-102, final seeds 0-4 (never tune on the final seeds);
* the same number of tuning configurations (9) for every technique;
* budgets are counted in fitness evaluations, never in iterations;
* never edit a config after its final run - create a new experiment name instead.
````


## `docs/02_PHASE2_MANUAL.md`

````markdown
# 02 · Setup manual and Phase 2 checkpoint (Fer: A3 · Aaradhya: A2)

This manual takes each of you from an empty laptop to a **verified checkpoint**. At that
point we merge both parts into `main` and start Phase 4 (tuning + final runs).

| Part | Who | Time |
|---|---|---|
| A · Tool setup | both | 20–30 min |
| B · A3 checkpoint | Fer | 15 min |
| C · A2 checkpoint | Aaradhya | 40 min (incl. up to 18 min of solver time) |
| D · Merge into one project | both | 15 min |
| E · How the checkpoint review with Claude / ChatGPT works | both | – |
| F · What comes next (Phase 4–5) and timetable to 23 Dec | both | – |
| G · Troubleshooting | – | – |

The 5-phase workflow: **0** admin ✅ · **1** plan + hypotheses ✅ (`report/`, v0.1) ·
**2** framework + smoke checkpoint ⬅ *you are here* · **3** merge (A2 + A3) · **4** tuning,
final runs, analysis · **5** report + hand-in.

---

## A · Tool setup (both, on your own laptop)

### A1 · Python 3.11, 3.12 or 3.13
* **Windows:** <https://www.python.org/downloads/>. In the installer, tick **"Add python.exe to PATH"**.
  Then, in a new terminal: `py --version`.
* **macOS:** `brew install python@3.12` (or the installer from python.org) → `python3 --version`.
* **Linux:** `sudo apt install python3 python3-venv` → `python3 --version`.

> Below, `python` means `py` on Windows and `python3` on macOS/Linux, *outside* the virtual
> environment. *Inside* the activated environment, `python` always works.

### A2 · Git + repository
Follow `docs/01_GITHUB_SETUP.md`. You should end up inside the repository folder, on your
branch (`git branch` shows `* a3-fer` or `* a2-aaradhya`).

### A3 · Editor (recommended): VS Code
<https://code.visualstudio.com> + the extensions **Python** (Microsoft) and, for the report,
**LaTeX Workshop**. Open the repository folder with *File → Open Folder*.

### A4 · Virtual environment + packages
Run these inside the repository folder:
```bash
# create (once)
python -m venv .venv            # Windows: py -m venv .venv
# activate (every new terminal)
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1   | cmd: .venv\Scripts\activate.bat
# install (once)
python -m pip install --upgrade pip
pip install -r requirements.txt
```
The prompt now starts with `(.venv)`. In VS Code: *Ctrl/Cmd+Shift+P → "Python: Select
Interpreter" → .venv*.

### A5 · Verify the installation
```bash
python -m pytest -q
```
✅ Expected: `40 passed in …s`. Anything else → section G.

### A6 · LaTeX for the report (can wait until Phase 4)
* Easiest: **Overleaf** (<https://www.overleaf.com>). Upload the `report/` folder as a zip
  (*New Project → Upload Project*). Figures are copied into `report/figures/` by our scripts,
  so re-upload them when they change. Only **one** person edits on Overleaf at a time, and that
  person copies the `.tex` files back into the repo afterwards.
* Or locally: TeX Live (Linux) / MacTeX (macOS) / MiKTeX (Windows) + LaTeX Workshop, then
  `cd report && latexmk -pdf main.tex`. This is better with Git because there's nothing to copy back.

The report compiles **now** (~17 pages, with grey boxes where figures will go). Check that it
does on your machine.

---

## B · Fer: A3 checkpoint (continuous functions)

### B1 · Run the smoke experiment
```bash
python scripts/run_experiment.py configs/a3_smoke.yaml --dry-run     # shows: 108 runs, 6 labels
python scripts/run_experiment.py configs/a3_smoke.yaml --jobs 4      # ~10-30 s
```
This runs 3 functions × d ∈ {2, 10} × 6 methods × 3 seeds with a **small** budget (2,000·d).
It tests the pipeline. The numbers are **not** report results.
Output: `results/a3_smoke/runs.csv`, `traces.csv`, `meta.json`.

### B2 · Verify (the actual checkpoint)
```bash
python scripts/checkpoint.py a3
```
✅ Expected: `# CHECKPOINT A3 - PASSED`, exit code 0, and the file
`results/a3_smoke/CHECKPOINT_a3.md`. What each check means:

| Check | Why it matters (PDF section) | If it FAILs |
|---|---|---|
| unit tests | code works on your machine | section G |
| all runs finished | nothing crashed | re-run B1 (it resumes) |
| exact evaluation budget | fair comparison: "same budget, counted in fitness evaluations" (2.2) | **stop**, send to Claude |
| convergence traces monotone | best-so-far curves must never get worse (2.3 Q2) | **stop**, send to Claude |
| reported best = re-evaluated best_x | the numbers we report are real | **stop**, send to Claude |
| same seed → same result | reproducibility (2.4 README) | **stop**, send to Claude |
| d=10: every metaheuristic beats random search | sanity: the algorithms actually search | send to Claude |
| d=2 Rastrigin: median gap < 1 | sanity: they can solve an easy case | send to Claude |

### B3 · Look at the figures (2 min)
```bash
python scripts/make_report_assets.py results/a3_smoke
```
Open `results/a3_smoke/figures/convergence_*.png` and `scaling_*.png`. Plausibility checks:
* All curves go **down** (the y-axis is logarithmic, so lower is better).
* `random_search` is the worst (or close to it) at d = 10.
* `nelder_mead` is excellent on **Rosenbrock** (a single valley) and poor on Rastrigin and
  Schwefel (many local optima). This is expected; see hypothesis H5.
* Every metaheuristic is **worse at d = 10** than at d = 2 (scaling).

### B4 · Understand your code (defense prep, 30–45 min; do it before Phase 4)
Read, in this order: `sos/core/budget.py` → `sos/problems/continuous.py` → `sos/algorithms/pso.py`
→ `ga_real.py` → `acor.py` → `baselines.py`. You should be able to answer:
1. How does the framework guarantee the *same* budget for PSO (40 particles) and ACO_R (10 ants)?
2. What does `topology="ring"` change in the velocity update, and why should it help on Rastrigin? [L04 s.38–39]
3. Why is the A3 gap the *absolute* error f − f*, and not a % gap?
4. What do `q` and `xi` do in ACO_R? Which one is like "exploitation"?
5. Why is BLX-α per gene a good fit for separable functions (Rastrigin) and a poor fit for Rosenbrock?

### B5 · Commit and open the PR
```bash
git add results/a3_smoke
git commit -m "A3: Phase 2 smoke checkpoint passed"
git push
```
Then open a PR `a3-fer → main` and paste `CHECKPOINT_a3.md` into the description (see 01_GITHUB_SETUP, Part 3).

---

## C · Aaradhya: A2 checkpoint (multidimensional knapsack)

### C1 · (optional, 1 min) Offline test without real data
```bash
python scripts/run_experiment.py configs/a2_smoke_synthetic.yaml --jobs 4
python scripts/checkpoint.py a2 --experiment results/a2_smoke_synthetic
```
✅ `PASSED`. This uses `data/mkp/synthcb1.txt`, a random instance generated like Chu & Beasley's.
It is only for testing; never report it.

### C2 · Download the real instances
```bash
python scripts/download_mkp.py
```
✅ `downloaded: mknapcb1.txt / mknapcb2.txt / mknapcb3.txt` (+ `mkcbres.txt`). If the download
fails (university proxy, site down): open
<https://people.brunel.ac.uk/~mastjjb/jeb/orlib/mknapinfo.html> in the browser, click the
files, save them as `data/mkp/mknapcb1.txt` etc., and run the command again. It skips files it already has.

Sanity check (prints n, m, alpha of the first instance):
```bash
python -c "from sos.problems.mkp import load_instance as L; i=L('data/mkp/mknapcb1.txt',0); print(i.name,i.n,i.m,i.alpha)"
```
✅ `mknapcb1_01 100 5 0.25`

### C3 · Reference values (optimum / best-known) for the 9 instances
```bash
python scripts/mkp_reference.py --files data/mkp/mknapcb1.txt data/mkp/mknapcb2.txt data/mkp/mknapcb3.txt --indices 0 10 20 --time-limit 120
```
This takes up to 9 × 2 min. Lines like `HighsMipSolverData::…` are solver noise and can be ignored. It writes
`data/mkp/references.csv` with, per instance, the **LP upper bound** and the **MILP value**,
either `optimal` (proven) or `time_limit_best_found`.
* **Cross-check:** open `data/mkp/mkcbres.txt` (best-known values published by OR-Library) and compare
  them with our references for problems 1, 11 and 21 of cb5.100 / cb5.250 / cb5.500. Write any difference into the
  report (§2.2 table). If the published best-known value is **higher**, put it into the
  `reference` column of `references.csv` and set `reference_kind` to `best_known_orlib`.
* For n = 100 HiGHS usually proves optimality. For n = 250/500 it may stop at the time limit, and
  then the reference is a best-known value. That is fine; just state it in the report.

### C4 · Smoke experiment on the real data + verify
```bash
python scripts/run_experiment.py configs/a2_smoke.yaml --jobs 4       # ~30 s
python scripts/checkpoint.py a2
python scripts/make_report_assets.py results/a2_smoke
```
✅ `# CHECKPOINT A2 - PASSED`. The A2-specific checks:

| Check | Meaning | If not OK |
|---|---|---|
| all reported MKP solutions feasible | no capacity is ever exceeded in a reported result | **stop**, send to Claude/ChatGPT |
| GA-repair and ACO ≥ greedy | sanity: the search improves on the simple heuristic | send for review |
| no run beats the reference value | the reference really is the best-known | WARN only: raise `--time-limit` for that instance, or set the reference to the best value found (C3) |
| reference values available | gaps can be computed | run C3 |
| penalty runs ending feasible (info) | how often the penalty method finds a feasible solution | info only; we analyse this later (H8, H13) |

What to expect in the figures: GA-repair, BPSO-repair and ACO are within a few % of the reference;
the **penalty** variants are clearly worse (hypothesis H8); random search uses repair and is
therefore not terrible (H11).

### C5 · Understand your code (defense prep, before Phase 4)
Read `sos/problems/mkp.py` (repair, penalty, greedy) → `ga_binary.py` → `bpso.py` → `aco_mkp.py`.
You should be able to answer:
1. What exactly do DROP and ADD do in the repair operator, and why is the result *maximal*? (Chu & Beasley 1998)
2. Why can random search with the *penalty* method find no feasible solution at tightness 0.25?
3. In binary PSO, what does `vmax` do to the probability of flipping a bit? [L04 s.53]
4. Why does every ACO ant build a feasible solution without repair? What is `rho`, and what does the MAX–MIN bound do? [L03 s.76–77]
5. Why is ACO's "random order + pack if it fits" equivalent to choosing items step by step? (docstring in `aco_mkp.py`)

### C6 · Commit and open the PR
```bash
git add data/mkp/mknapcb1.txt data/mkp/mknapcb2.txt data/mkp/mknapcb3.txt data/mkp/mkcbres.txt data/mkp/references.csv results/a2_smoke
git commit -m "A2: real OR-Library data, reference values, Phase 2 smoke checkpoint passed"
git push
```
PR `a2-aaradhya → main` with `CHECKPOINT_a2.md` in the description.

---

## D · Merge into one project (both, once both PRs exist)

1. Fer reviews Aaradhya's PR, Aaradhya reviews Fer's PR (*Files changed* → read → **Approve**).
2. Merge the first PR on GitHub. For the second PR, GitHub may say "This branch is out-of-date".
   Click **Update branch**, or run `git merge origin/main` on that branch, then merge.
   Conflicts are unlikely because you own different files.
3. Both update your branches:
   ```bash
   git switch <your-branch> && git pull && git merge origin/main && git push
   ```
4. On `main` (or your updated branch), run **everything once** to check the merged project:
   ```bash
   python -m pytest -q
   python scripts/checkpoint.py a3
   python scripts/checkpoint.py a2
   cd report && latexmk -pdf main.tex
   ```
5. Mark the milestone: on GitHub, **Releases → Draft a new release → tag `v0.2-phase2`**.

---

## E · How the checkpoint review with Claude / ChatGPT works

**Fer → Claude (this project chat):** send
1. `results/a3_smoke/CHECKPOINT_a3.md` (attach the file or paste it),
2. 1–2 figures (e.g. `convergence_rastrigin_d10.png`, `scaling_schwefel.png`),
3. your laptop: CPU, RAM, OS (for the report),
4. any question from B4 you could not answer.

**Aaradhya → her ChatGPT** (the handover pack is in `handover/`): the same with
`CHECKPOINT_a2.md`, `data/mkp/references.csv` and 1–2 figures.

What the assistant checks at the checkpoint:
1. All correctness checks PASS: budget, monotone traces, re-evaluation, feasibility, reproducibility.
2. The numbers are plausible against known behaviour (e.g. Nelder–Mead wins on Rosenbrock;
   penalty < repair; greedy within a few % of the reference).
3. No early sign that a hypothesis cannot be tested (e.g. a target that is never or always reached → adjust `targets`).
4. Runtime per run is extrapolated to the final budgets, so the final runs fit in the timetable.
5. Then it gives a **go** for Phase 4, together with the next set of commands.

> **Honesty rule for both assistants:** they may only describe results you actually ran and pasted.
> If a number appears in the report, it must exist in a CSV in `results/`.

---

## F · What comes next and timetable (deadline Wed 23 Dec 2026)

| Day | Phase | Fer (A3) | Aaradhya (A2) |
|---|---|---|---|
| Mon 14 | 0–2 | repo, setup, A3 checkpoint | setup, data, references, A2 checkpoint |
| Tue 15 | 3 | review + merge both PRs, tag v0.2 | review + merge |
| Tue 15–Wed 16 | 4a tuning | `configs/a3_tuning.yaml` (~2 min), choose values, edit `a3_final.yaml` TODOs | `configs/a2_tuning.yaml` (~5–10 min), choose values, edit `a2_final.yaml` TODOs |
| Wed 16–Thu 17 | 4b final runs | `configs/a3_final.yaml` (~5 min with --jobs 4) | `configs/a2_final.yaml` (~5–15 min with --jobs 4) |
| Thu 17–Fri 18 | 4c assets | `make_report_assets.py … --copy-to-report`, results section 6 | same, section 7 |
| Sat 19–Sun 20 | 5 | discussion Q1–Q5, hypotheses outcomes (together) | |
| Mon 21 | 5 | conclusions, abstract, AI statement, code-reuse statement | |
| Tue 22 | 5 | final read-through, remove all `\todo`, `\showownersfalse`, README check | |
| Wed 23 | hand-in | submit early in the day (check the exact time in TUWEL) | |

Commands for Phase 4 (each person on their own part):
```bash
python scripts/run_experiment.py configs/a3_tuning.yaml --jobs 4
python scripts/make_report_assets.py results/a3_tuning --copy-to-report
#   -> pick the best (lowest median gap) configuration per technique, write it into configs/a3_final.yaml (TODO lines)
python scripts/run_experiment.py configs/a3_final.yaml --jobs 4
python scripts/make_report_assets.py results/a3_final --copy-to-report
```
(A2: the same with `a2_tuning` / `a2_final`.) **Do not edit a config after its final run.** If something must
change, create a new experiment name (e.g. `a3_final_v2`) so the old results stay reproducible.

---

## G · Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | use `py`, or reinstall Python with "Add to PATH" ticked |
| PowerShell: "running scripts is disabled" when activating | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `ModuleNotFoundError: sos` | run commands from the **repository root** (the folder with `README.md`), venv activated |
| `ModuleNotFoundError: yaml / scipy` | venv not activated → activate it, then `pip install -r requirements.txt` |
| pip SSL / proxy errors (university network) | try another network (phone hotspot), or `pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt` |
| `--jobs 4` crashes or hangs (Windows) | use `--jobs 1` (slower but always works) |
| An experiment was interrupted | run the same command again; finished runs are skipped |
| You want to re-run a smoke test from scratch | delete its folder, e.g. `results/a3_smoke`, then run again |
| `latexmk` not found | use Overleaf (A6), or install TeX Live/MiKTeX |
| A checkpoint check FAILs | do **not** "fix" the numbers. Send the CHECKPOINT file + the full error to the assistant |
````


## `sos/core/budget.py`

```python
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
```


## `sos/core/runner.py`

```python
"""Experiment runner: YAML config -> list of runs -> results/<experiment>/*.csv

Outputs (all appended run by run, so an interrupted experiment can be resumed):
* runs.csv    one row per run (final quality, gap, evals, time, evals-to-target, best_x)
* traces.csv  best-so-far quality at ~100 checkpoints per run (for convergence curves)
* meta.json   hardware, package versions, git commit, the config itself

Config format: see configs/README.md.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from sos.algorithms import ALGORITHMS
from sos.core.budget import BudgetedProblem, BudgetExhausted
from sos.problems.continuous import ContinuousProblem
from sos.problems.mkp import MKPProblem, load_instance, load_references

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_FIELDS = ["run_id", "experiment", "problem_id", "problem_type", "size", "algorithm",
              "label", "params", "problem_params", "seed", "budget", "evals_used",
              "deterministic", "best_quality", "best_gap", "reference", "reference_kind",
              "time_s", "targets", "evals_to_targets", "best_x"]


# ------------------------------------------------------------------ helpers
def _as_list(v):
    return v if isinstance(v, list) else [v]


def _grid(d: dict | None) -> list[dict]:
    d = d or {}
    keys = list(d)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(_as_list(d[k]) for k in keys))]


def _short(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(params.items()))


def _hash(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def make_problem(spec: dict):
    spec = dict(spec)
    t = spec.pop("type")
    if t == "continuous":
        return ContinuousProblem(spec["function"], int(spec["dim"]))
    if t == "mkp":
        inst = load_instance(REPO_ROOT / spec["file"], spec["index"])
        refs = load_references(REPO_ROOT / spec.get("references", "data/mkp/references.csv"))
        ref, kind = None, "none"
        if inst.name in refs and refs[inst.name].get("reference"):
            ref = float(refs[inst.name]["reference"])
            kind = refs[inst.name].get("reference_kind", "reference_file")
        return MKPProblem(inst, handling=spec.get("handling", "repair"),
                          penalty_rho=float(spec.get("penalty_rho", 2.0)),
                          reference=ref, reference_kind=kind)
    raise ValueError(f"unknown problem type {t!r}")


def expand_problems(entries: list[dict]) -> list[dict]:
    """Every list-valued field of a problem entry is expanded (cartesian product).
    Plural keys are accepted for readability: functions/dims/files/indices."""
    plural = {"functions": "function", "dims": "dim", "files": "file", "indices": "index"}
    out = []
    for e in entries:
        e = {plural.get(k, k): v for k, v in e.items()}
        out.extend(_grid(e))
    return out


def expand_algorithms(entries: list[dict]) -> list[dict]:
    """An entry: {name, label?, grid?, variants?, problem_params?}.
    grid       -> cartesian product of list values
    variants   -> explicit list of param dicts (each combined with the grid)
    problem_params -> grid of settings passed to the PROBLEM (e.g. handling)."""
    out = []
    for e in entries:
        name = e["name"]
        if name not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {name!r}; choose from {list(ALGORITHMS)}")
        grid_keys = set((e.get("grid") or {}).keys())
        for var in (e.get("variants") or [{}]):
            for g in _grid(e.get("grid")):
                params = {**g, **var}
                for pp in _grid(e.get("problem_params")):
                    label = e.get("label", name)
                    parts = {k: params[k] for k in params if k in grid_keys and len(_as_list(e["grid"][k])) > 1}
                    if len(e.get("variants") or []) > 1:
                        parts.update(var)
                    if parts:
                        label += "[" + _short(parts) + "]"
                    if pp:
                        label += "{" + _short(pp) + "}"
                    out.append({"name": name, "params": params, "problem_params": pp, "label": label})
    return out


def budget_for(cfg_budget, problem) -> int:
    if isinstance(cfg_budget, (int, float)):
        return int(cfg_budget)
    if "per_dim" in cfg_budget:
        return int(cfg_budget["per_dim"] * problem.size)
    if "per_item" in cfg_budget:
        return int(cfg_budget["per_item"] * problem.size)
    return int(cfg_budget["fixed"])


def checkpoints(budget: int, n_lin: int = 50, n_log: int = 50) -> np.ndarray:
    lin = np.linspace(budget / n_lin, budget, n_lin)
    log = np.geomspace(1, budget, n_log)
    return np.unique(np.round(np.concatenate([lin, log])).astype(int))


def _encode_x(x, kind):
    if x is None:
        return ""
    if kind == "binary":
        bits = np.asarray(x, dtype=np.uint8)
        return "bits:" + np.packbits(bits).tobytes().hex() + f":{len(bits)}"
    return json.dumps([float(v) for v in np.asarray(x)])


def decode_x(s: str):
    if not s:
        return None
    if s.startswith("bits:"):
        _, hx, n = s.split(":")
        return np.unpackbits(np.frombuffer(bytes.fromhex(hx), dtype=np.uint8))[: int(n)].astype(bool)
    return np.array(json.loads(s))


# ---------------------------------------------------------------- one run
def run_single(task: dict) -> tuple[dict, list[dict]]:
    problem = make_problem({**task["problem"], **task["problem_params"]})
    func, kind, deterministic = ALGORITHMS[task["algorithm"]]
    if kind != problem.kind:
        raise ValueError(f"{task['algorithm']} is for {kind} problems, not {problem.kind}")
    budget = budget_for(task["budget"], problem)
    bp = BudgetedProblem(problem, budget)
    rng = np.random.default_rng(int(task["seed"]))
    t0 = time.perf_counter()
    try:
        func(bp, rng, **task["params"])
    except BudgetExhausted:
        pass
    elapsed = time.perf_counter() - t0

    targets = list(task.get("targets", []))
    te = np.array(bp.trace_evals)
    tq = np.array(bp.trace_quality)
    gaps = problem.gap(tq) if len(tq) else np.array([])
    e2t = []
    for tau in targets:
        hit = np.flatnonzero(gaps <= tau) if len(gaps) else []
        e2t.append(int(te[hit[0]]) if len(hit) else None)
    best_gap = float(problem.gap(np.array([bp.best_quality]))[0]) if np.isfinite(bp.best_quality) else float("nan")
    row = {
        "run_id": task["run_id"], "experiment": task["experiment"],
        "problem_id": problem.id, "problem_type": task["problem"]["type"],
        "size": problem.size, "algorithm": task["algorithm"], "label": task["label"],
        "params": json.dumps(task["params"], sort_keys=True),
        "problem_params": json.dumps(task["problem_params"], sort_keys=True),
        "seed": task["seed"], "budget": budget, "evals_used": bp.evals,
        "deterministic": deterministic, "best_quality": bp.best_quality,
        "best_gap": best_gap, "reference": problem.reference,
        "reference_kind": problem.reference_kind, "time_s": round(elapsed, 4),
        "targets": json.dumps(targets), "evals_to_targets": json.dumps(e2t),
        "best_x": _encode_x(bp.best_x, problem.kind),
    }
    trace_rows = []
    for c in checkpoints(budget):
        i = np.searchsorted(te, c, side="right") - 1
        q = float(tq[i]) if i >= 0 else float("nan")
        g = float(problem.gap(np.array([q]))[0]) if i >= 0 and np.isfinite(q) else float("nan")
        trace_rows.append({"run_id": task["run_id"], "eval": int(c), "best_quality": q, "best_gap": g})
    return row, trace_rows


# ------------------------------------------------------------- experiment
def build_tasks(cfg: dict) -> list[dict]:
    seeds = cfg["seeds"]
    if isinstance(seeds, dict):
        seeds = list(range(seeds["start"], seeds["start"] + seeds["count"]))
    tasks = []
    for prob in expand_problems(cfg["problems"]):
        for alg in expand_algorithms(cfg["algorithms"]):
            det = ALGORITHMS[alg["name"]][2]
            for seed in (seeds[:1] if det else seeds):
                key = {"p": prob, "a": alg["name"], "params": alg["params"],
                       "pp": alg["problem_params"], "seed": seed, "budget": cfg["budget"]}
                tasks.append({
                    "run_id": _hash(key), "experiment": cfg["experiment"], "problem": prob,
                    "algorithm": alg["name"], "params": alg["params"],
                    "problem_params": alg["problem_params"], "label": alg["label"],
                    "seed": seed, "budget": cfg["budget"], "targets": cfg.get("targets", []),
                })
    return tasks


def environment_info() -> dict:
    import numpy, scipy  # noqa: E401
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        commit = "unknown"
    return {
        "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor() or "unknown", "cpu_count": os.cpu_count(),
        "git_commit": commit, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_experiment(cfg: dict, jobs: int = 1, out_root: str | Path = "results",
                   limit: int | None = None) -> Path:
    out = REPO_ROOT / out_root / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    runs_csv, traces_csv = out / "runs.csv", out / "traces.csv"
    done = set()
    if runs_csv.exists():
        with runs_csv.open() as fh:
            done = {r["run_id"] for r in csv.DictReader(fh)}
    tasks = [t for t in build_tasks(cfg) if t["run_id"] not in done]
    if limit:
        tasks = tasks[:limit]
    (out / "meta.json").write_text(json.dumps({"environment": environment_info(), "config": cfg}, indent=2))
    print(f"[{cfg['experiment']}] {len(done)} runs already done, {len(tasks)} to run, jobs={jobs}")
    new_runs = not runs_csv.exists()
    with runs_csv.open("a", newline="") as fr, traces_csv.open("a", newline="") as ft:
        wr = csv.DictWriter(fr, fieldnames=RUN_FIELDS)
        wt = csv.DictWriter(ft, fieldnames=["run_id", "eval", "best_quality", "best_gap"])
        if new_runs:
            wr.writeheader()
            wt.writeheader()

        def write(res, i):
            row, trace = res
            wr.writerow(row)
            wt.writerows(trace)
            fr.flush()
            ft.flush()
            print(f"  [{i}/{len(tasks)}] {row['problem_id']:<16} {row['label']:<40} seed={row['seed']:<4} "
                  f"gap={row['best_gap']:.4g}  evals={row['evals_used']}  t={row['time_s']:.1f}s")

        if jobs <= 1:
            for i, t in enumerate(tasks, 1):
                write(run_single(t), i)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futs = [ex.submit(run_single, t) for t in tasks]
                for i, fu in enumerate(as_completed(futs), 1):
                    write(fu.result(), i)
    return out
```


## `sos/algorithms/__init__.py`

```python
"""Algorithm registry. name -> (function, problem kind, deterministic?)

Every algorithm has the signature  algo(bp: BudgetedProblem, rng, **params)
and runs until bp raises BudgetExhausted (deterministic baselines may return).
"""
from sos.algorithms.aco_mkp import aco_mkp
from sos.algorithms.acor import acor
from sos.algorithms.baselines import (greedy_mkp, nelder_mead_multistart,
                                      random_search, random_search_binary)
from sos.algorithms.bpso import bpso
from sos.algorithms.ga_binary import ga_binary
from sos.algorithms.ga_real import ga_real
from sos.algorithms.pso import pso

ALGORITHMS = {
    # A3 - continuous
    "pso": (pso, "continuous", False),
    "ga_real": (ga_real, "continuous", False),
    "acor": (acor, "continuous", False),
    "random_search": (random_search, "continuous", False),
    "nelder_mead": (nelder_mead_multistart, "continuous", False),
    # A2 - binary (MKP)
    "ga_binary": (ga_binary, "binary", False),
    "bpso": (bpso, "binary", False),
    "aco_mkp": (aco_mkp, "binary", False),
    "random_search_binary": (random_search_binary, "binary", False),
    "greedy_mkp": (greedy_mkp, "binary", True),
}
```


## `sos/algorithms/baselines.py`

```python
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
```


## `sos/analysis/report.py`

```python
"""Summaries, LaTeX tables and figures from results/<experiment>/{runs,traces}.csv.

Figures (PDF + PNG, for the LaTeX report):
* convergence_<problem>.pdf  mean best-so-far gap over evaluations (line), shaded
                              band = interquartile range over the runs
                              (Exercise PDF 2.3 Q2: "averaged over the runs")
* scaling_<function|mkp>.pdf  final gap vs problem size (Q3)
* sensitivity_<family>.pdf   median final gap over a 1- or 2-parameter grid (Q4)
Colours: fixed categorical order (colour follows the algorithm, never its rank).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, GRID = "#333333", "#e5e5e5"
# preferred, stable order of labels -> stable colours across all figures
PREFERRED = ["pso_gbest", "pso_ring", "pso_gbest_wlin", "ga_real", "acor", "nelder_mead", "random_search",
             "ga_binary{handling=repair}", "ga_binary{handling=penalty}", "bpso{handling=repair}",
             "bpso{handling=penalty}", "aco_mkp", "greedy_mkp", "random_search_binary"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.0, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def colour_map(labels) -> dict:
    ordered = [l for l in PREFERRED if l in labels] + sorted(l for l in labels if l not in PREFERRED)
    return {l: CATEGORICAL[i % len(CATEGORICAL)] for i, l in enumerate(ordered)}


def load(exp_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp_dir = Path(exp_dir)
    runs = pd.read_csv(exp_dir / "runs.csv")
    traces = pd.read_csv(exp_dir / "traces.csv")
    runs["best_gap"] = pd.to_numeric(runs["best_gap"], errors="coerce")
    targets = json.loads(runs["targets"].iloc[0]) if len(runs) else []
    e2t = runs["evals_to_targets"].apply(json.loads)
    for i, t in enumerate(targets):
        runs[f"e2t_{t:g}"] = e2t.apply(lambda v, i=i: v[i] if v[i] is not None else np.nan)
    return runs, traces


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    e2t_cols = [c for c in runs.columns if c.startswith("e2t_")]

    def agg(g):
        gap = g["best_gap"]
        out = {
            "runs": len(g), "mean_gap": gap.mean(), "std_gap": gap.std(ddof=1) if len(g) > 1 else 0.0,
            "median_gap": gap.median(), "iqr_gap": gap.quantile(0.75) - gap.quantile(0.25),
            "best_gap": gap.min(), "best_quality": g["best_quality"].min() if g["problem_type"].iloc[0] == "continuous"
            else g["best_quality"].max(), "mean_time_s": g["time_s"].mean(), "budget": g["budget"].iloc[0],
            "feasible_runs": int(np.isfinite(g["best_quality"]).sum()),
        }
        for c in e2t_cols:
            hit = g[c].notna()
            out[f"success_{c[4:]}"] = hit.mean()
            out[f"mean_{c}"] = g.loc[hit, c].mean() if hit.any() else np.nan
        return pd.Series(out)

    keys = ["problem_id", "size", "label"]
    return runs.groupby(keys, sort=True).apply(agg, include_groups=False).reset_index()


def latex_table(summary: pd.DataFrame, caption: str, label: str, gap_unit: str) -> str:
    """Booktabs table: one block per problem, mean +- std, median, best gap, success."""
    succ = [c for c in summary.columns if c.startswith("success_")]
    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{ll" + "r" * (4 + len(succ)) + "}", r"\toprule",
             f"Problem & Method & Mean $\\pm$ std & Median & Best & Time [s]"
             + "".join(f" & Hit $\\le{c.split('_')[1]}$" for c in succ) + r" \\", r"\midrule"]
    for pid, g in summary.groupby("problem_id", sort=False):
        for k, (_, r) in enumerate(g.iterrows()):
            name = pid.replace("_", r"\_") if k == 0 else ""
            lab = str(r["label"]).replace("_", r"\_").replace("{", r"\{").replace("}", r"\}")
            lines.append(f"{name} & {lab} & {r['mean_gap']:.3g} $\\pm$ {r['std_gap']:.2g} & {r['median_gap']:.3g} & "
                         f"{r['best_gap']:.3g} & {r['mean_time_s']:.2f}"
                         + "".join(f" & {r[c]:.0%}".replace("%", r"\%") for c in succ) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    return "\n".join(lines)


def convergence_plot(runs, traces, problem_id, out_dir, log_y=True):
    sub = runs[runs["problem_id"] == problem_id][["run_id", "label"]]
    tr = traces.merge(sub, on="run_id")
    if tr.empty:
        return None
    cmap = colour_map(set(sub["label"]))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    floor = 1e-12
    for lab in cmap:
        t = tr[tr["label"] == lab]
        if t.empty or t["best_gap"].notna().sum() == 0:
            continue
        g = t.groupby("eval")["best_gap"]
        mean, q25, q75 = g.mean(), g.quantile(0.25), g.quantile(0.75)
        x = mean.index.values
        if log_y:
            mean, q25, q75 = (v.clip(lower=floor) for v in (mean, q25, q75))
        ax.plot(x, mean, color=cmap[lab], label=lab)
        ax.fill_between(x, q25, q75, color=cmap[lab], alpha=0.12, lw=0)
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("fitness evaluations")
    ax.set_ylabel("best-so-far gap" + (" (f - f*)" if log_y else " to reference [%]"))
    ax.set_title(problem_id, loc="left", color=TEXT, fontsize=10)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    out = Path(out_dir) / f"convergence_{problem_id}"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    return out


def scaling_plot(summary, group_name, problem_ids, out_dir, log_y=True, xlabel="size"):
    s = summary[summary["problem_id"].isin(problem_ids)]
    if s.empty:
        return None
    cmap = colour_map(set(s["label"]))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for lab in cmap:
        t = s[s["label"] == lab].groupby("size")[["mean_gap", "mean_time_s"]].mean()
        axes[0].plot(t.index, t["mean_gap"].clip(lower=1e-12) if log_y else t["mean_gap"], "o-",
                     color=cmap[lab], label=lab, ms=5)
        axes[1].plot(t.index, t["mean_time_s"], "o-", color=cmap[lab], label=lab, ms=5)
    if log_y:
        axes[0].set_yscale("log")
    axes[0].set_ylabel("mean final gap")
    axes[1].set_ylabel("mean wall-clock time per run [s]")
    for ax in axes:
        ax.set_xlabel(xlabel)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle(f"Scaling: {group_name}", x=0.01, ha="left", color=TEXT, fontsize=10)
    out = Path(out_dir) / f"scaling_{group_name}"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    return out


def _base(label: str) -> str:
    return label.split("[")[0].split("{")[0]


def sensitivity_plots(runs, out_dir):
    """One figure per algorithm label family (label without [..] / {..}).
    Parameters = algorithm params + problem params that vary within the family.
    2 varying parameters -> heatmap per problem; 1 -> line plot; else skipped."""
    runs = runs.copy()
    runs["family"] = runs["label"].apply(_base)
    outs = []
    for fam, r in runs.groupby("family"):
        allp = r.apply(lambda row: {**json.loads(row["params"]), **json.loads(row["problem_params"])}, axis=1)
        keys = sorted({k for p in allp for k in p})
        keys = [k for k in keys if allp.apply(lambda p: str(p.get(k))).nunique() > 1]
        # only numeric parameters form a sensitivity analysis (e.g. not 'handling' or 'topology')
        keys = [k for k in keys if all(isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool)
                                       for p in allp)]
        if len(keys) not in (1, 2):
            continue
        for k in keys:
            r[k] = allp.apply(lambda p: p.get(k))
        probs = sorted(r["problem_id"].unique())
        fig, axes = plt.subplots(1, len(probs), figsize=(3.9 * len(probs), 3.0), squeeze=False,
                                 layout="constrained")
        for col, (ax, pid) in enumerate(zip(axes[0], probs)):
            sub = r[r["problem_id"] == pid]
            ax.set_title(pid, fontsize=9, loc="left", color=TEXT)
            if len(keys) == 1:
                med = sub.groupby(keys[0])["best_gap"].median()
                ax.plot(med.index.astype(float), med.values, "o-", color=CATEGORICAL[0], ms=6)
                ax.set_xlabel(keys[0])
                ax.set_ylabel("median final gap")
                continue
            piv = sub.pivot_table(index=keys[0], columns=keys[1], values="best_gap", aggfunc="median")
            im = ax.imshow(piv.values, cmap=LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE), aspect="auto")
            ax.set_xticks(range(len(piv.columns)), [f"{c:.4g}" if isinstance(c, (int, float)) else str(c) for c in piv.columns])
            ax.set_yticks(range(len(piv.index)), [f"{c:.4g}" if isinstance(c, (int, float)) else str(c) for c in piv.index])
            ax.set_xlabel(keys[1])
            if col == 0:
                ax.set_ylabel(keys[0])
            ax.grid(False)
            vmax = np.nanmax(piv.values)
            for (i, j), v in np.ndenumerate(piv.values):
                ax.text(j, i, f"{v:.3g}", ha="center", va="center", fontsize=7,
                        color="white" if vmax and v > 0.55 * vmax else TEXT)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        fig.suptitle(f"Sensitivity of {fam}: median final gap over seeds (lower = better)",
                     ha="center", color=TEXT, fontsize=10)
        out = Path(out_dir) / f"sensitivity_{fam}"
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_suffix(".png"))
        plt.close(fig)
        outs.append(out)
    return outs
```


## `scripts/run_experiment.py`

```python
"""Run an experiment from a YAML config.

    python scripts/run_experiment.py configs/a3_smoke.yaml --jobs 4
    python scripts/run_experiment.py configs/a2_smoke.yaml --dry-run

Re-running the same command resumes: finished runs (same run_id) are skipped.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sos.core.runner import build_tasks, run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--dry-run", action="store_true", help="only list the runs")
    ap.add_argument("--limit", type=int, default=None, help="run at most N runs (testing)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.dry_run:
        tasks = build_tasks(cfg)
        labels = sorted({(t["label"]) for t in tasks})
        print(f"{len(tasks)} runs. Algorithm labels:")
        for lab in labels:
            print("  ", lab)
        return
    out = run_experiment(cfg, jobs=a.jobs, limit=a.limit)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
```


## `scripts/checkpoint.py`

```python
"""Phase 2 checkpoint: verify that the pipeline is correct on YOUR machine.

    python scripts/checkpoint.py a3                       # uses results/a3_smoke
    python scripts/checkpoint.py a2                       # uses results/a2_smoke
    python scripts/checkpoint.py a2 --experiment results/a2_smoke_synthetic

Runs the unit tests, re-checks every smoke run independently and writes
results/<experiment>/CHECKPOINT_<part>.md  -> send this file to Claude / ChatGPT.
Exit code 0 = all checks passed.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sos.analysis.report import load, summarise  # noqa: E402
from sos.core.runner import build_tasks, decode_x, environment_info, make_problem, run_single  # noqa: E402

META = {"pso_gbest", "pso_ring", "ga_real", "acor"}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["a3", "a2"])
    ap.add_argument("--experiment", default=None)
    a = ap.parse_args()
    exp = ROOT / (a.experiment or f"results/{a.part}_smoke")
    checks = []  # (name, ok: True/False/None(=info), detail)

    # 0. unit tests
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["no output"])[-1]
    checks.append(("unit tests (pytest)", r.returncode == 0, last))

    runs, traces = load(exp)
    meta = json.loads((exp / "meta.json").read_text())
    cfg = meta["config"]
    expected = len(build_tasks(cfg))
    checks.append(("all runs finished", len(runs) == expected, f"{len(runs)}/{expected} runs in runs.csv"))

    # 1. exact budget
    nd = runs[~runs["deterministic"].astype(bool)]
    bad = nd[nd["evals_used"] != nd["budget"]]
    checks.append(("exact evaluation budget", bad.empty, f"{len(bad)} runs with evals_used != budget"))

    # 2. best-so-far traces never get worse
    tr = traces.merge(runs[["run_id", "problem_type"]], on="run_id").dropna(subset=["best_quality"])
    worse = 0
    for rid, t in tr.groupby("run_id"):
        q = t.sort_values("eval")["best_quality"].values
        sense_min = t["problem_type"].iloc[0] == "continuous"
        worse += int(np.any(np.diff(q) > 1e-12) if sense_min else np.any(np.diff(q) < -1e-12))
    checks.append(("convergence traces monotone", worse == 0, f"{worse} non-monotone traces"))

    # 3. independent re-evaluation of every reported best solution
    mism, infeas = 0, 0
    for _, row in runs.iterrows():
        x = decode_x(row["best_x"]) if isinstance(row["best_x"], str) else None
        if x is None:
            continue
        task_problem = {k: v for k, v in json.loads(row["problem_params"]).items()}
        spec = next(t["problem"] for t in build_tasks(cfg) if t["run_id"] == row["run_id"])
        prob = make_problem({**spec, **task_problem})
        if row["problem_type"] == "continuous":
            mism += int(abs(prob.evaluate(x[None, :])[0][0] - row["best_quality"]) > 1e-9 * max(1, abs(row["best_quality"])))
        else:
            infeas += int(not prob.is_feasible(x[None, :])[0])
            mism += int(prob.profit(x[None, :])[0] != row["best_quality"])
    checks.append(("reported best = re-evaluated best_x", mism == 0, f"{mism} mismatches"))
    if a.part == "a2":
        checks.append(("all reported MKP solutions feasible", infeas == 0, f"{infeas} infeasible"))

    # 4. reproducibility: re-run the first non-deterministic run
    t0 = next(t for t in build_tasks(cfg) if t["run_id"] == nd["run_id"].iloc[0])
    again, _ = run_single(t0)
    same = float(again["best_quality"]) == float(nd["best_quality"].iloc[0])
    checks.append(("same seed -> same result", same, f"run {t0['run_id']} ({t0['label']}, seed {t0['seed']})"))

    summary = summarise(runs)
    med = summary.set_index(["problem_id", "label"])["median_gap"]

    # 5. sanity of solution quality (smoke budget - NOT the report results)
    if a.part == "a3":
        fails = []
        for pid in summary["problem_id"].unique():
            if not pid.endswith("_d10") or (pid, "random_search") not in med:
                continue
            for lab in META:
                if (pid, lab) in med and not med[(pid, lab)] < med[(pid, "random_search")]:
                    fails.append(f"{lab} on {pid}")
        checks.append(("d=10: every metaheuristic beats random search (median)", not fails, "; ".join(fails) or "ok"))
        fails = [lab for lab in META if ("rastrigin_d2", lab) in med and not med[("rastrigin_d2", lab)] < 1.0]
        checks.append(("d=2 Rastrigin: every metaheuristic median gap < 1", not fails, ", ".join(fails) or "ok"))
    else:
        fails, notes = [], []
        for pid in summary["problem_id"].unique():
            g = runs[(runs["problem_id"] == pid) & (runs["algorithm"] == "greedy_mkp")]["best_quality"]
            if g.empty:
                continue
            greedy = float(g.iloc[0])
            for lab in ["ga_binary{handling=repair}", "aco_mkp"]:
                q = runs[(runs["problem_id"] == pid) & (runs["label"] == lab)]["best_quality"]
                if len(q) and not q.median() >= greedy:
                    fails.append(f"{lab} on {pid}")
        checks.append(("GA-repair and ACO >= greedy (median profit)", not fails, "; ".join(fails) or "ok"))
        neg = runs[pd.to_numeric(runs["best_gap"], errors="coerce") < -1e-9]
        checks.append(("no run beats the reference value", None if not neg.empty else True,
                       "OK" if neg.empty else f"{len(neg)} runs have NEGATIVE gap -> reference is not optimal; "
                       "set reference = best value found (see manual 6.4)"))
        noref = runs["reference"].isna() | (runs["reference"].astype(str).isin(["", "nan", "None"]))
        checks.append(("reference values available", None if noref.any() else True,
                       f"{int(noref.sum())} runs without reference (run scripts/mkp_reference.py)" if noref.any() else "OK"))
        pen = runs[runs["label"].str.contains("penalty")]
        if len(pen):
            checks.append(("penalty runs ending feasible (info)", None,
                           f"{int(np.isfinite(pen['best_quality']).sum())}/{len(pen)}"))

    ok = all(c[1] is not False for c in checks)
    env = environment_info()
    lines = [f"# CHECKPOINT {a.part.upper()} - {'PASSED' if ok else 'FAILED'}", "",
             f"experiment: `{exp.relative_to(ROOT)}`  |  {env['timestamp']}  |  git {env['git_commit']}",
             f"python {env['python']}, numpy {env['numpy']}, scipy {env['scipy']}  |  {env['platform']}  |  "
             f"CPU: {env['processor']} ({env['cpu_count']} logical cores)", "",
             "| check | result | detail |", "|---|---|---|"]
    for name, res, det in checks:
        lines.append(f"| {name} | {'PASS' if res else ('INFO/WARN' if res is None else 'FAIL')} | {det} |")
    cols = ["problem_id", "label", "runs", "mean_gap", "std_gap", "median_gap", "best_gap", "mean_time_s"]
    lines += ["", "## Summary (smoke budget - only a sanity check, not report results)", "", md_table(summary[cols])]
    out = exp / f"CHECKPOINT_{a.part}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12 + len(checks)]))
    print(f"\n-> wrote {out.relative_to(ROOT)}  (send this file at the checkpoint)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
```


## `scripts/make_report_assets.py`

```python
"""Turn an experiment's CSVs into tables and figures for the report.

    python scripts/make_report_assets.py results/a3_smoke
    python scripts/make_report_assets.py results/a3_final --copy-to-report

Writes into results/<exp>/figures/ and results/<exp>/summary.csv + summary_table.tex.
With --copy-to-report the figures/table are also copied into report/figures/<exp>/.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sos.analysis.report import (convergence_plot, latex_table, load, scaling_plot,  # noqa: E402
                                 sensitivity_plots, summarise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--copy-to-report", action="store_true")
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    runs, traces = load(exp)
    figs = exp / "figures"
    figs.mkdir(exist_ok=True)
    summary = summarise(runs)
    summary.to_csv(exp / "summary.csv", index=False)
    is_cont = (runs["problem_type"] == "continuous").all()
    unit = "absolute error $f-f^*$" if is_cont else "gap to the reference value in \\%"
    caption = (f"Experiment \\texttt{{{exp.name.replace('_', chr(92) + '_')}}}: final {unit} over "
               f"{runs['seed'].nunique()} seeds; Hit = fraction of runs reaching the target.")
    (exp / "summary_table.tex").write_text(latex_table(summary, caption, f"tab:{exp.name}", unit))
    for pid in runs["problem_id"].unique():
        convergence_plot(runs, traces, pid, figs, log_y=is_cont)
    if is_cont:
        for fn in sorted({p.rsplit("_d", 1)[0] for p in runs["problem_id"].unique()}):
            pids = [p for p in runs["problem_id"].unique() if p.startswith(fn + "_d")]
            if len(pids) > 1:
                scaling_plot(summary, fn, pids, figs, log_y=True, xlabel="dimension d")
    else:
        if runs["size"].nunique() > 1:
            scaling_plot(summary, "mkp", list(runs["problem_id"].unique()), figs, log_y=False,
                         xlabel="number of items n")
    sensitivity_plots(runs, figs)
    print(summary.to_string(max_rows=80, float_format=lambda v: f"{v:.4g}"))
    print(f"\nfigures -> {figs}")
    if a.copy_to_report:
        dst = ROOT / "report" / "figures" / exp.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in figs.glob("*.pdf"):
            shutil.copy(f, dst / f.name)
        shutil.copy(exp / "summary_table.tex", dst / "summary_table.tex")
        print(f"copied to {dst}")


if __name__ == "__main__":
    main()
```


## `tests/test_core.py`

```python
"""Unit tests - run with:  python -m pytest -q"""
import numpy as np
import pytest

from sos.algorithms import ALGORITHMS
from sos.core.budget import BudgetedProblem, BudgetExhausted
from sos.problems.continuous import FUNCTIONS, ContinuousProblem
from sos.problems.mkp import MKPProblem, generate_cb_like, parse_orlib, write_orlib


# ---------------------------------------------------------------- problems
@pytest.mark.parametrize("fn", list(FUNCTIONS))
@pytest.mark.parametrize("d", [2, 10, 30])
def test_known_optimum_is_zero(fn, d):
    p = ContinuousProblem(fn, d)
    f, q, _ = p.evaluate(p.x_star[None, :])
    assert abs(f[0]) < 1e-6 and q[0] == f[0]


def test_functions_positive_elsewhere():
    rng = np.random.default_rng(0)
    for fn in ["rastrigin", "rosenbrock", "schwefel"]:
        p = ContinuousProblem(fn, 5)
        X = rng.uniform(p.lb, p.ub, size=(1000, 5))
        assert np.all(p.evaluate(X)[0] >= -1e-6)


@pytest.fixture
def mkp_instance():
    return generate_cb_like(60, 5, 0.25, np.random.default_rng(1), name="t")


def test_orlib_roundtrip(tmp_path, mkp_instance):
    write_orlib([mkp_instance, mkp_instance], tmp_path / "x.txt")
    back = parse_orlib(tmp_path / "x.txt")
    assert len(back) == 2
    assert np.array_equal(back[0].R, mkp_instance.R) and np.array_equal(back[1].b, mkp_instance.b)


def test_repair_feasible_and_maximal(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    X = np.random.default_rng(0).random((200, mkp_instance.n)) < 0.7  # mostly infeasible
    Xr = p.repair(X)
    assert p.is_feasible(Xr).all()
    # maximal: no single unpacked item still fits
    L = p.loads(Xr)
    for i in range(len(Xr)):
        free = np.flatnonzero(~Xr[i])
        fits = np.all(L[i][:, None] + mkp_instance.R[:, free] <= mkp_instance.b[:, None], axis=0)
        assert not fits.any()


def test_repair_keeps_feasible_items(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    g = p.greedy()[None, :]
    assert np.array_equal(p.repair(g), g)  # greedy is already feasible and maximal


def test_penalty_quality(mkp_instance):
    p = MKPProblem(mkp_instance, "penalty")
    allin = np.ones((1, mkp_instance.n), dtype=bool)
    fit, q, _ = p.evaluate(allin)
    assert q[0] == -np.inf  # infeasible never counts as a result
    g = p.greedy()[None, :]
    fit_g, q_g, _ = p.evaluate(g)
    assert q_g[0] == p.profit(g)[0] and fit_g[0] == -q_g[0]  # no penalty when feasible


# ------------------------------------------------------------------ budget
def test_budget_is_exact_with_partial_batch():
    bp = BudgetedProblem(ContinuousProblem("sphere", 3), budget=25)
    bp.evaluate(np.zeros((10, 3)) + 1)
    bp.evaluate(np.zeros((10, 3)) + 0.5)
    with pytest.raises(BudgetExhausted):
        bp.evaluate(np.zeros((10, 3)))  # only 5 of these are evaluated
    assert bp.evals == 25
    assert bp.best_quality == 0.0 and bp.trace_evals[-1] == 21


def test_trace_monotone():
    bp = BudgetedProblem(ContinuousProblem("rastrigin", 5), budget=3000)
    try:
        ALGORITHMS["random_search"][0](bp, np.random.default_rng(0))
    except BudgetExhausted:
        pass
    assert np.all(np.diff(bp.trace_quality) < 0) and np.all(np.diff(bp.trace_evals) > 0)


# -------------------------------------------------------------- algorithms
CONT = ["pso", "ga_real", "acor", "random_search", "nelder_mead"]
BIN = ["ga_binary", "bpso", "aco_mkp", "random_search_binary"]


def _run(name, problem, budget, seed=0, **params):
    bp = BudgetedProblem(problem, budget)
    try:
        ALGORITHMS[name][0](bp, np.random.default_rng(seed), **params)
    except BudgetExhausted:
        pass
    return bp


@pytest.mark.parametrize("name", CONT)
def test_continuous_algorithms_use_exact_budget_and_are_deterministic(name):
    p = ContinuousProblem("rastrigin", 5)
    a, b = _run(name, p, 2000), _run(name, p, 2000)
    assert a.evals == 2000 and a.best_quality == b.best_quality


@pytest.mark.parametrize("name", ["pso", "ga_real", "acor"])
def test_metaheuristics_beat_random_on_sphere(name):
    p = ContinuousProblem("sphere", 10)
    assert _run(name, p, 5000).best_quality < _run("random_search", p, 5000).best_quality


def test_pso_ring_topology_runs():
    assert _run("pso", ContinuousProblem("sphere", 5), 1000, topology="ring").evals == 1000


@pytest.mark.parametrize("name", BIN)
@pytest.mark.parametrize("handling", ["repair", "penalty"])
def test_binary_algorithms(name, handling, mkp_instance):
    p = MKPProblem(mkp_instance, handling)
    a, b = _run(name, p, 1500), _run(name, p, 1500)
    assert a.evals == 1500 and a.best_quality == b.best_quality
    if np.isfinite(a.best_quality):
        assert p.is_feasible(a.best_x[None, :])[0]
        assert p.profit(a.best_x[None, :])[0] == a.best_quality


def test_aco_solutions_always_feasible_and_beat_greedy_or_equal(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    bp = _run("aco_mkp", p, 3000)
    assert bp.best_quality >= p.profit(p.greedy()[None, :])[0] - 1e-9
```


## `report/main.tex`

```latex
% =====================================================================
%  Self-Organising Systems (188.413), WS 2026/27 - Exercise 1 report
%  Version 0.1 (Phase 1 plan + hypotheses), 14 Dec 2026
%
%  Build:   cd report && latexmk -pdf main.tex      (or upload the folder to Overleaf)
%  Status markers used in the text:
%     \todo{...}     something we still have to write / fill in (red)
%     \owner{F|A}    who is responsible for a section (F = Fer, A = Aaradhya)
%  Before hand-in: search for "\todo" - there must be none left, and set
%  \showownersfalse below.
% =====================================================================
\documentclass[11pt,a4paper]{article}

\usepackage[margin=2.3cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,tabularx,multirow}
\usepackage{adjustbox}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[hidelinks]{hyperref}
\usepackage{cleveref}
\usepackage[section]{placeins}   % floats stay inside their section

% ---------- workflow macros ------------------------------------------
\newif\ifshowowners \showownerstrue           % set \showownersfalse before hand-in
\newcommand{\todo}[1]{\textcolor{red}{\textbf{[TODO:} #1\textbf{]}}}
\newcommand{\owner}[1]{\ifshowowners\marginpar{\footnotesize\textcolor{blue}{owner: #1}}\fi}
\newcommand{\slide}[1]{[#1]}                  % lecture slide reference, e.g. \slide{L04 s.53}
% include a figure if it exists, otherwise draw a placeholder box (so the
% document always compiles, also before the experiments have run)
\newcommand{\resultfig}[4][0.85\linewidth]{%
  \begin{figure}[t]\centering
  \IfFileExists{#2}{\includegraphics[width=#1]{#2}}%
    {\fbox{\parbox[c][3.2cm][c]{0.8\linewidth}{\centering\small\textcolor{gray}{%
      figure not generated yet:\\ \texttt{\detokenize{#2}}}}}}%
  \caption{#3}\label{#4}\end{figure}}
% include a generated LaTeX table if it exists
\newcommand{\resulttable}[2]{\IfFileExists{#1}{\input{#1}}{%
  \begin{center}\fbox{\parbox{0.8\linewidth}{\centering\small\textcolor{gray}{%
  table not generated yet: \texttt{\detokenize{#1}} -- #2}}}\end{center}}}

\newcommand{\pbest}{\mathit{pBest}}
\newcommand{\gbest}{\mathit{gBest}}
\newcommand{\lbest}{\mathit{lBest}}

\title{\textbf{Exercise 1: Heuristic Optimisation}\\[2pt]
  \large Comparing GA, PSO and ACO on continuous benchmark functions\\
  and the multidimensional knapsack problem (Topic A)}
\author{Fer \todo{full name, matr.\ no.} \and Aaradhya \todo{full name, matr.\ no.}\\[2pt]
  \small Self-Organising Systems (188.413 VU), TU Wien, WS 2026/27 -- Group \todo{no.}}
\date{\todo{hand-in date} \quad (draft v0.1: plan \& hypotheses, 14 Dec 2026)}

\begin{document}
\maketitle

\begin{abstract}
\todo{Write last (Phase 5), 120--150 words: problems, techniques, setup in one sentence,
the 3--4 main findings with numbers, and the one-sentence conclusion.}
\end{abstract}

\tableofcontents
\bigskip

\input{sections/01_introduction}
\input{sections/02_problems}
\input{sections/03_methods}
\input{sections/04_setup}
\input{sections/05_hypotheses}
\input{sections/06_results_a3}
\input{sections/07_results_a2}
\input{sections/08_discussion}
\input{sections/09_conclusion}

\bibliographystyle{unsrtnat}
\bibliography{references}

\appendix
\input{sections/A_appendix}

\end{document}
```


## `report/sections/03_methods.tex`

```latex
\section{Techniques and problem representation}\label{sec:methods}
The exercise assesses ``how you represent the problem domain'' (Section 2.5); this
section therefore states, for every technique and problem, the encoding, the fitness
function and the constraint handling. Notation follows the lecture slides.

\subsection{Common framework}\owner{F}
All techniques run inside one framework (\texttt{sos/core/budget.py}). A wrapper counts
every fitness evaluation and stops the algorithm \emph{exactly} when the budget is used
up, so all techniques get the same budget even if their population sizes differ.
The wrapper also records every improvement of the best-so-far solution, from which
convergence curves and evaluations-to-target are computed. Algorithms minimise a
\emph{fitness}; we report the \emph{quality} in natural units (A3: $f(\mathbf{x})$;
A2: profit of a \emph{feasible} solution -- an infeasible solution never counts as a result).

\subsection{Techniques for A3 (continuous)}\owner{F}
\paragraph{PSO.} Each particle $i$ has a position $\mathbf{x}_i$ (a solution), a velocity $\mathbf{v}_i$
and a personal best $\pbest_i$ \slide{L04 s.6}. With inertia $\omega$ and acceleration
coefficients $c_1,c_2$ \slide{L04 s.29}:
\begin{equation}
\mathbf{v}_i \leftarrow \omega\mathbf{v}_i + c_1\mathbf{r}_1\odot(\pbest_i-\mathbf{x}_i)
 + c_2\mathbf{r}_2\odot(\lbest_i-\mathbf{x}_i),\qquad
\mathbf{x}_i \leftarrow \mathbf{x}_i + \mathbf{v}_i,
\end{equation}
$\mathbf{r}_1,\mathbf{r}_2\sim U[0,1]^d$. $\lbest_i$ is the best personal best in the
neighbourhood of $i$: the whole swarm (\textbf{gbest}, $\lbest_i=\gbest$) or the
\textbf{ring} $\{i-1,i,i+1\}$ \slide{L04 s.38--39} \citep{kennedy2002topology}. Inertia is either constant
($\omega=0.7298$, $c_1=c_2=1.49618$, the constriction-equivalent setting of
\citet{clerc2002}) or decreases linearly from 0.9 to 0.4 over the budget \citep{shi1998}.
Velocities are clamped to $\pm v_{\max}=\pm0.2(ub-lb)$; positions leaving the box are
clipped and that velocity component is set to zero. Swarm size $N=40$.
\todo{F: final values after tuning.}

\paragraph{Real-valued GA.} Evolutionary cycle \slide{L02 s.64--65} with tournament
selection ($k=3$), BLX-$\alpha$ crossover ($\alpha_{\text{BLX}}=0.5$, $p_c=0.9$)
\citep{eshelman1993}, Gaussian mutation per gene with probability $p_m = s_m/d$
(``$\approx 1/L$ per gene'' \slide{L02 s.74}) and step $\sigma=0.1(ub-lb)$, and
generational replacement with 2 elites \slide{L02 s.92}. Population size $\mu$.
\todo{F: final $\mu$, $s_m$.}

\paragraph{ACO$_\mathbb{R}$.} ACO for continuous domains \citep{socha2008}: the pheromone is an
archive of the $k$ best solutions $\mathbf{s}_1,\dots,\mathbf{s}_k$ (sorted). Solution $l$ is
chosen as a ``guide'' with probability $\propto w_l$ and every coordinate is sampled from
a Gaussian around it:
\begin{equation}
w_l=\frac{1}{qk\sqrt{2\pi}}\,e^{-\frac{(l-1)^2}{2q^2k^2}},\qquad
\sigma_l^i=\xi\sum_{e=1}^{k}\frac{|s_e^i-s_l^i|}{k-1}.
\end{equation}
A small $q$ concentrates sampling around the best solutions (exploitation); $\xi$
controls how fast the search narrows (like evaporation). New solutions replace the worst
archive members -- positive feedback, as pheromone reinforcement in the Ant System
\slide{L03 s.55}. $n_{\text{ants}}=10$ per iteration, $\xi=0.85$. \todo{F: final $k$, $q$.}

\subsection{Techniques for A2 (MKP)}\owner{A}
\paragraph{Encoding and constraint handling.} A solution is a bit string, one bit per item
(1 = packed) \slide{L02 s.90}. Random bit strings almost always violate a constraint, so we compare two
methods (exercise A2; lecture \slide{L02 s.90}, \slide{L04 s.49--50}):
\begin{itemize}[nosep]
\item \textbf{Repair} \citep{chu1998}: items are ranked by the pseudo-utility
  $u_j = p_j / \sum_i (r_{ij}/b_i)$ (profit per unit of capacity-normalised resource).
  DROP: remove packed items in increasing $u_j$ until the solution is feasible;
  ADD: add unpacked items in decreasing $u_j$ while they fit. The result is feasible and
  maximal, and it is written back into the population (Lamarckian).
\item \textbf{Penalty}: the search maximises
  $F(\mathbf{x}) = \sum_j p_jx_j - \rho_{\text{pen}}\,P\sum_i \max\!\big(0,\tfrac{\sum_j r_{ij}x_j-b_i}{b_i}\big)$,
  $P=\sum_j p_j$, i.e.\ an overload of 1\% of one capacity costs $\rho_{\text{pen}}\%$ of the total
  profit. Removing the overload costs about $\alpha_{\text{tight}}\cdot P$ per unit of relative
  violation, so $\rho_{\text{pen}}>\alpha_{\text{tight}}$ is needed; we use $\rho_{\text{pen}}=2$ and
  study its sensitivity (lecture: ``optimal $r_i$ are problem dependent'' \slide{L04 s.50}).
\end{itemize}

\paragraph{Binary GA.} Tournament selection ($k=2$), uniform crossover ($p_c=0.9$), bit-flip
mutation with $p_m = s_m/n$, 2 elites, population $\mu=100$. \todo{A: final values.}

\paragraph{Binary PSO.} Velocities stay real; positions are sampled with the sigmoid
(``Boolean codification'' \slide{L04 s.53}, \citet{kennedy1997binary}):
$x_{ij}=1$ if $\text{rand}()\le \text{Sig}(v_{ij})=1/(1+e^{-v_{ij}})$. Velocities are clamped to
$\pm v_{\max}$; $v_{\max}$ therefore fixes a minimum bit-flip probability
($\text{Sig}(-4)\approx1.8\%$), acting like a mutation rate. gbest topology, $N=30$.
\todo{A: final $\omega$, $v_{\max}$.}

\paragraph{ACO with item pheromone.} Following the exercise (``put pheromone on the items'')
and \citet{leguizamon1999}: item $j$ carries pheromone $\tau_j$ and heuristic
$\eta_j=u_j/\max_l u_l$. An ant repeatedly adds a not-yet-packed item that still fits, with
probability $\tau_j^\alpha\eta_j^\beta/\sum_l\tau_l^\alpha\eta_l^\beta$ (the Ant System transition rule
\slide{L03 s.52}; formula rebuilt in standard form because the slide glyphs are broken), until no item fits.
Every ant therefore builds a feasible, maximal solution -- constraint handling is part of the
construction. Update in MAX--MIN style \slide{L03 s.76--77} \citep{stutzle2000}: only the
iteration-best ant deposits, $\tau_j\leftarrow(1-\rho)\tau_j+\rho\,[j\in S_{\text{best}}]$,
$\tau_j\in[0.01,1]$, initialised at $\tau_{\max}=1$; 20 ants, $\alpha=1$.
\todo{A: final $\rho$, $\beta$.}
\emph{Implementation note:} sampling a random order of all items with weights
$\tau^\alpha\eta^\beta$ (Plackett--Luce, Gumbel trick) and packing items in that order when they fit
is exactly equivalent to the step-by-step rule, because an item that does not fit never fits
later; this lets us construct all ants in parallel.

\subsection{Baselines}\owner{F + A}
\textbf{Random search} with the same budget (A3: uniform in the box; A2: uniform bit strings
evaluated with the \emph{repair} operator, since with the penalty it never finds a feasible solution
at $\alpha_{\text{tight}}=0.25$ -- \todo{A: confirm with numbers}).
\textbf{Problem-specific heuristics}: A3 -- the Nelder--Mead simplex method \citep{nelder1965}
(SciPy implementation \citep{scipy2020}), restarted from random points until the budget is used;
A2 -- greedy packing by decreasing $u_j$ (exercise A2).

\subsection{Implementation and code reuse}\owner{F + A}
Python~3, NumPy \citep{numpy2020}, SciPy \citep{scipy2020}; repository and commit:
\todo{GitHub URL + final commit hash}. \textbf{Reused:} SciPy's Nelder--Mead and HiGHS LP/MILP solvers
(reference values only), NumPy/pandas/matplotlib. \textbf{Written by us} (with AI assistance, see
\cref{app:ai}): the budget framework, all optimisation algorithms (compact implementations
following the cited papers -- chosen over library versions so that every technique is counted
with exactly the same evaluation budget and logged identically), repair/penalty operators,
experiment runner and analysis scripts. All algorithms are covered by unit tests
(\texttt{tests/}).
```


## `report/sections/04_setup.tex`

```latex
\section{Experimental setup}\label{sec:setup}\owner{F + A}
The setup follows Section 2.2 of the exercise (same budget, repeated runs, same tuning
effort, baselines, several sizes).

\paragraph{Budgets} (fitness evaluations per run, identical for all techniques of a problem):
\begin{center}\small
\begin{tabular}{@{}lccc@{\qquad}lccc@{}}\toprule
A3 & $d=2$ & $d=10$ & $d=30$ & A2 & $n=100$ & $n=250$ & $n=500$\\\midrule
$10\,000\cdot d$ & 20\,000 & 100\,000 & 300\,000 & $200\cdot n$ & 20\,000 & 50\,000 & 100\,000\\\bottomrule
\end{tabular}\end{center}
The A3 budget is the one suggested in the exercise. For A2 we chose a budget that grows linearly with
$n$ \todo{A: justify / adjust after the smoke test, e.g.\ by runtime}.

\paragraph{Repeated runs.} Every configuration is run with 5 seeds (0--4). We report mean $\pm$ standard
deviation, median and interquartile range, and the best run. \todo{optional: two-sided Mann--Whitney U test
(5 vs.\ 5 runs) wherever we claim that one technique is better.}

\paragraph{Tuning (same effort for every technique).} Each technique gets the same tuning effort: a
$3\times3$ grid of its two main parameters (9 configurations), 3 tuning seeds (100--102, disjoint from the
final seeds), full budget, on one representative size ($d=10$ for all three functions; for A2 the
$n=250$, $\alpha_{\text{tight}}=0.5$ instance). The configuration with the best median gap is used in the final runs. The same grids
form the sensitivity analysis (Q4):
\begin{center}\small
\begin{tabular}{@{}lll@{}}\toprule
Technique & Parameter 1 & Parameter 2\\\midrule
PSO (gbest) & $\omega\in\{0.4, 0.7298, 0.9\}$ & $c_1=c_2\in\{1.0, 1.49618, 2.0\}$\\
GA (real) & $\mu\in\{20,50,100\}$ & $s_m\in\{0.5,1,2\}$ ($p_m=s_m/d$)\\
ACO$_\mathbb{R}$ & $k\in\{10,50,100\}$ & $q\in\{0.01,0.1,0.5\}$\\\midrule
GA (binary) & $\mu\in\{50,100,200\}$ & $s_m\in\{0.5,1,2\}$ ($p_m=s_m/n$)\\
Binary PSO & $\omega\in\{0.6,0.8,1.0\}$ & $v_{\max}\in\{2,4,6\}$\\
ACO (MKP) & $\rho\in\{0.02,0.1,0.3\}$ & $\beta\in\{1,2,5\}$\\
GA + penalty (extra) & $\rho_{\text{pen}}\in\{0.5,1,2,5\}$ & --\\\bottomrule
\end{tabular}\end{center}
In addition, the final A3 runs compare two PSO topologies (gbest, ring) and two inertia settings
(constant, linearly decreasing), as required by the exercise.

\paragraph{Metrics.}
\begin{itemize}[nosep]
\item \textbf{Gap.} A3: absolute error $f(\mathbf{x})-f^*$ (a relative gap is undefined because $f^*=0$).
  A2: $100\cdot(\text{ref}-\text{profit})/\text{ref}$ in \%, with the reference of \cref{sec:problems}.
\item \textbf{Convergence:} best-so-far gap over evaluations, averaged over the 5 runs (line) with the
  interquartile range (band).
\item \textbf{Evaluations to target:} first evaluation at which the gap is $\le\tau$; A3: $\tau\in\{1, 0.01\}$,
  A2: $\tau\in\{5\%, 1\%\}$ (the exercise's example ``within 5\% of the best-known value''), with the
  fraction of runs that reach the target.
\item \textbf{Runtime:} wall-clock seconds per run, on the hardware below.
\end{itemize}

\paragraph{Hardware and software.} \todo{from results/*/meta.json: CPU, cores, RAM, OS, Python/NumPy/SciPy
versions; note that A3 and A2 ran on different laptops, so runtimes are compared only within a problem.}

\paragraph{Reproducibility.} Every number in this report comes from a CSV file in \texttt{results/}
produced by a committed YAML configuration (\cref{app:repro}).
```


## `report/sections/05_hypotheses.tex`

```latex
\section{Hypotheses (written before the experiments)}\label{sec:hypotheses}\owner{F + A}
As required by the exercise, we wrote down what we expect \emph{before} running the
tuning and final experiments (version of 14 Dec 2026; only a short pipeline test had been
run, with a 5$\times$ smaller budget). Each hypothesis states the lecture concept behind it and
how we test it. The column ``Outcome'' is filled in after the experiments
(\cref{sec:discussion}); \cref{tab:hypotheses,tab:hypotheses-a2}. A refuted hypothesis is kept and explained, not deleted.

\renewcommand{\arraystretch}{1.25}
\begin{table}[ht]\centering\footnotesize
\begin{tabularx}{\linewidth}{@{}l>{\raggedright}X>{\raggedright}X>{\raggedright}p{2.6cm}l@{}}\toprule
ID & Expectation & Reason (lecture concept) & Test & Outcome\\\midrule
\multicolumn{5}{@{}l}{\textbf{A3 -- continuous functions}}\\
H1 & On Rastrigin and Schwefel ($d\ge10$) PSO-ring reaches a lower median gap than PSO-gbest; on Rosenbrock gbest is at least as good. &
 fully connected: ``fast convergence, but subject to falling in local minimum'' \slide{L04 s.38}; ring ``increases diversity'' \slide{L04 s.39}. &
 final gap, ring vs.\ gbest & \todo{}\\
H2 & Schwefel is the hardest function for all techniques at $d\ge10$; PSO-gbest reaches the target $\tau=1$ least often. &
 deceptive landscape: the swarm is attracted to good regions found early, far from the global optimum. &
 success rate at $\tau=1$, gap & \todo{}\\
H3 & The GA performs relatively better on Rastrigin than on Rosenbrock (rank among the metaheuristics). &
 Rastrigin is separable, so per-gene crossover/mutation can combine good coordinates; Rosenbrock's curved valley needs coordinated moves. &
 rank per function & \todo{}\\
H4 & All gaps grow with $d$, random search fastest; at $d=2$ all metaheuristics reach $\tau=0.01$ on Rastrigin and Rosenbrock in $\ge 4$ of 5 runs. &
 search-space volume grows exponentially with $d$; the budget only linearly. &
 scaling plots, success rate & \todo{}\\
H5 & Multistart Nelder--Mead is best on Rosenbrock (all $d$) and among the worst on Rastrigin and Schwefel for $d\ge10$. &
 a local search finds the optimum of a single valley quickly but is trapped by many local optima \slide{L03 s.69--70}. &
 rank per function & \todo{}\\
H6 & Linearly decreasing $\omega$ (0.9$\to$0.4) is slower at first but reaches an equal or better final gap than constant $\omega$ on Rastrigin and Schwefel. &
 high inertia = exploration early, low inertia = exploitation late. &
 convergence curves & \todo{}\\
H7 & PSO is most sensitive to $\omega$ (0.9 with $c=2$: no convergence within the budget; 0.4: premature convergence); the GA to the mutation rate; ACO$_\mathbb{R}$ to $q$. &
 parameter tuning controls the exploration/exploitation balance \slide{L04 s.29}, \slide{L02 s.72--74}. &
 sensitivity heatmaps & \todo{}\\\bottomrule
\end{tabularx}
\caption{Hypotheses for A3, written before the experiments.}\label{tab:hypotheses}
\end{table}

\begin{table}[ht]\centering\footnotesize
\begin{tabularx}{\linewidth}{@{}l>{\raggedright}X>{\raggedright}X>{\raggedright}p{2.6cm}l@{}}\toprule
ID & Expectation & Reason (lecture concept) & Test & Outcome\\\midrule
\multicolumn{5}{@{}l}{\textbf{A2 -- multidimensional knapsack}}\\
H8 & For GA and binary PSO, repair gives a lower gap than penalty on every instance, most clearly at $\alpha_{\text{tight}}=0.25$; the effect of the constraint handling is larger than the difference between techniques. &
 most random bit strings are infeasible; repair moves every solution to the feasible boundary and adds problem knowledge (exercise A2). &
 gap by handling $\times$ technique & \todo{}\\
H9 & ACO reaches the 5\% target in the fewest evaluations, but at $n=500$ its final gap is not better than GA-repair. &
 heuristic $\eta$ gives near-greedy ants from the start; positive feedback can lead to stagnation \slide{L03 s.76}. &
 evaluations to target, final gap & \todo{}\\
H10 & Binary PSO (repair) is the weakest of the three repair-based techniques at $n=500$. &
 the sigmoid rule resamples every bit each iteration, so the swarm behaves like a noisy random search around $\gbest$ \citep{kennedy1997binary}. &
 final gap & \todo{}\\
H11 & Greedy is within $\approx$1--3\% of the reference; random search with repair is better than greedy; random search with penalty finds no feasible solution at $\alpha_{\text{tight}}=0.25$. &
 the repair operator itself is a greedy heuristic. &
 baseline gaps & \todo{}\\
H12 & Gaps grow with $n$ at the budget $200\cdot n$; time per evaluation grows roughly linearly with $n$. &
 larger search space; repair and construction cost $O(nm)$ per solution. &
 scaling plots & \todo{}\\
H13 & ACO is most sensitive to $\rho$ (large $\rho$ $\Rightarrow$ early stagnation); the penalty GA to $\rho_{\text{pen}}$ (too small $\Rightarrow$ infeasible results). &
 evaporation balances exploration/exploitation \slide{L03 s.55, s.76}; ``optimal $r_i$ are problem dependent'' \slide{L04 s.50}. &
 sensitivity plots & \todo{}\\\midrule
\multicolumn{5}{@{}l}{\textbf{Across problems}}\\
H14 & PSO ranks better on A3 than on A2; ACO ranks better on A2 than on A3. &
 PSO was designed for continuous problems \slide{L04 s.56}; ACO for discrete, constructive problems \slide{L03 s.38}. &
 rank of each technique per problem & \todo{}\\\bottomrule
\end{tabularx}
\caption{Hypotheses for A2 and across problems, written before the experiments.}\label{tab:hypotheses-a2}
\end{table}
```


## `report/sections/08_discussion.tex`

```latex
\section{Analysis and discussion}\label{sec:discussion}\owner{F + A}
\todo{Phase 4/5. Answer each question with our own numbers, then explain \emph{why} with lecture concepts.
Keep apart: what we measured / what we infer / what we recommend.}

\subsection{Q1 -- Best technique and distance to the optimum}
\todo{one paragraph per problem + one sentence comparing across problems (H14).}

\subsection{Q2 -- Speed of convergence}
\todo{evaluations to target; early vs.\ late behaviour (e.g.\ ACO fast start, H9; decreasing inertia, H6).}

\subsection{Q3 -- Scaling with problem size}
\todo{quality and runtime vs.\ $d$ and $n$ (H4, H12).}

\subsection{Q4 -- Parameter sensitivity}
\todo{which parameter matters most per technique; robust vs.\ fragile techniques (H7, H13).}

\subsection{Q5 -- Why? Explanation with the lecture concepts}
\begin{itemize}[nosep]
\item \textbf{Exploration vs.\ exploitation; premature convergence and diversity:} \todo{gbest vs ring, $\omega$, mutation rate, $q$ in ACO$_\mathbb{R}$.}
\item \textbf{Positive feedback through pheromone:} \todo{ACO on MKP: fast start, stagnation, effect of $\rho$ and $\tau_{\min}$.}
\item \textbf{Constraint handling:} \todo{repair vs penalty; ACO's feasible construction.}
\item \textbf{Encoding of solutions:} \todo{PSO in $\mathbb{R}^d$ vs.\ sigmoid binary PSO; BLX per gene vs.\ non-separable Rosenbrock.}
\end{itemize}

\subsection{Hypotheses revisited}
\todo{for H1--H14: confirmed / partly / refuted + one sentence why (fill the Outcome column of \cref{tab:hypotheses}).}

\subsection{Threats to validity}
\todo{only 5 seeds; tuning on one size only; different laptops for A3 and A2 (runtimes not comparable across problems);
own implementations instead of library versions; MKP reference values not always proven optimal.}
```
