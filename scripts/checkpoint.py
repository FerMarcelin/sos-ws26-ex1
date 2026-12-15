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
