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
