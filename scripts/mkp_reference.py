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
