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
