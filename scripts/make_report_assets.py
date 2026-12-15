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
