"""Concatenate the files an external assistant needs for the A2 part into ONE markdown
file (handover/A2_CONTEXT_BUNDLE.md), so it can be uploaded to ChatGPT in one go.

    python scripts/make_handover_bundle.py
    python scripts/make_handover_bundle.py --part a3 --out handover/A3_CONTEXT_BUNDLE.md
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ["README.md", "requirements.txt", "configs/README.md", "docs/02_PHASE2_MANUAL.md",
          "sos/core/budget.py", "sos/core/runner.py", "sos/algorithms/__init__.py",
          "sos/algorithms/baselines.py", "sos/analysis/report.py",
          "scripts/run_experiment.py", "scripts/checkpoint.py", "scripts/make_report_assets.py",
          "tests/test_core.py", "report/main.tex", "report/sections/03_methods.tex",
          "report/sections/04_setup.tex", "report/sections/05_hypotheses.tex",
          "report/sections/08_discussion.tex"]
PARTS = {
    "a2": ["sos/problems/mkp.py", "sos/algorithms/ga_binary.py", "sos/algorithms/bpso.py",
           "sos/algorithms/aco_mkp.py", "scripts/download_mkp.py", "scripts/mkp_reference.py",
           "configs/a2_smoke.yaml", "configs/a2_smoke_synthetic.yaml", "configs/a2_tuning.yaml",
           "configs/a2_final.yaml", "report/sections/02_problems.tex",
           "report/sections/07_results_a2.tex", "data/mkp/references.csv"],
    "a3": ["sos/problems/continuous.py", "sos/algorithms/pso.py", "sos/algorithms/ga_real.py",
           "sos/algorithms/acor.py", "configs/a3_smoke.yaml", "configs/a3_tuning.yaml",
           "configs/a3_final.yaml", "report/sections/02_problems.tex",
           "report/sections/06_results_a3.tex"],
}
LANG = {".py": "python", ".yaml": "yaml", ".tex": "latex", ".md": "markdown", ".txt": "text", ".csv": "csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list(PARTS), default="a2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = ROOT / (a.out or f"handover/{a.part.upper()}_CONTEXT_BUNDLE.md")
    files = PARTS[a.part] + COMMON
    parts = [f"# Context bundle ({a.part.upper()}) - repository sos-ws26-ex1\n",
             "Every file below is reproduced in full, in a fenced block headed by its path.\n",
             "## File index\n"] + [f"- `{f}`" for f in files] + [""]
    for f in files:
        p = ROOT / f
        if not p.exists():
            parts.append(f"\n## `{f}`\n\n*(not present yet - created later in the workflow)*\n")
            continue
        fence = "````" if "```" in p.read_text() else "```"
        parts.append(f"\n## `{f}`\n\n{fence}{LANG.get(p.suffix, '')}\n{p.read_text().rstrip()}\n{fence}\n")
    out.write_text("\n".join(parts))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB, {len(files)} files)")


if __name__ == "__main__":
    main()
