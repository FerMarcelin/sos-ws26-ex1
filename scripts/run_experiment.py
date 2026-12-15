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
