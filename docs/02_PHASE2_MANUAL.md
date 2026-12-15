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
