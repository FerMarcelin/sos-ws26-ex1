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
