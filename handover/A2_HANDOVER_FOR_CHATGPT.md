# Handover: A2 (multidimensional knapsack) for Aaradhya's ChatGPT

*Prepared 14 Dec 2026 by Claude (Fer's assistant) at the end of Phases 1–2.
Project deadline: **Wed 23 Dec 2026** (TUWEL). AI tools are allowed and expected in this course.*

---

## 0 · For Aaradhya: how to use this pack (5 minutes)

1. Open a **new ChatGPT chat** (or a ChatGPT *Project*, which keeps the files for later chats).
2. **Upload these 3 files:**
   * `handover/A2_HANDOVER_FOR_CHATGPT.md` (this file)
   * `handover/A2_CONTEXT_BUNDLE.md`: all relevant code, configs and report sections in **one** file
     (regenerate it any time with `python scripts/make_handover_bundle.py`)
   * `handover/SOS_WS26_ProjectInstructions.pdf`: the official exercise description
3. Copy the **prompt in section 1** into the chat and send it.
4. At every checkpoint, upload the `CHECKPOINT_a2.md` file the scripts produce, plus any error
   messages or figures. Paste real outputs only. The assistant must never guess results.

---

## 1 · PROMPT (copy everything inside the box)

```text
You are my tutor and pair-programmer for the group project "Exercise 1: Heuristic Optimisation"
of the course Self-Organising Systems (188.413 VU, TU Wien, WS 2026/27). I am Aaradhya; my
teammate Fer works on the other half. Deadline: Wed 23 Dec 2026. AI use is allowed and expected.

I uploaded three files:
(1) A2_HANDOVER_FOR_CHATGPT.md - decisions, conventions, my tasks, checkpoints, open issues.
(2) A2_CONTEXT_BUNDLE.md - the current code, configs and report sections of our repository.
(3) SOS_WS26_ProjectInstructions.pdf - the official exercise description (source of truth for requirements).

My part is A2: the 0/1 multidimensional knapsack problem (OR-Library, Chu & Beasley 1998) with a
binary GA, binary PSO and an item-pheromone ACO, repair vs. penalty constraint handling, random
search and greedy baselines. The framework, the algorithms and the experiment configs are already
written and unit-tested; my job is to run, verify, tune, analyse and write the A2 parts of the report,
and to be able to explain every design decision in a hand-in discussion.

How I want you to work:
1. Read the handover file completely first, then the parts of the bundle you need. Treat the
   decisions in section 3 of the handover as fixed unless you find a real error; if you think
   something should change, explain why and what it costs before changing anything.
2. Work in small, verifiable steps: give me ONE step at a time with the exact commands, tell me
   what output to expect, and wait for me to paste the real output before continuing.
3. Never invent numbers, results, slide numbers, quotes or references. Every number in the report
   must come from a CSV in results/ that I produced. If you are unsure, say so.
4. Do not change shared files (sos/core/*, sos/analysis/*, scripts/*, tests/*, report/main.tex and
   report sections 01-05, 08-09) without telling me; such changes must be coordinated with Fer.
5. Keep the slide notation (ACO: tau, eta, alpha, beta, rho; PSO: omega, c1, c2, r1, r2, pBest, gBest)
   and cite lecture slides only with the tags given in the handover, e.g. [L02 s.90]. Label
   anything that is not from the slides or the exercise PDF as [General knowledge].
6. When code changes are needed, give complete replacement functions/files, explain them, and
   make sure "python -m pytest -q" still passes.
7. Keep three things visibly apart in your answers: what the data shows, what you infer, what you recommend.

Start by summarising in 8-10 bullet points what you understood (problem, techniques, fairness
rules, my current phase and next step), then give me the first step of section 5 of the handover.
```

---

## 2 · The project at a glance

* **Option A (comparative experimentation):** at least 2 techniques and 2 problems with
  techniques + problems ≥ 5, problems that differ in structure (PDF §3). Our choice:
  **3 techniques (GA, PSO, ACO) × 2 problems (A3 continuous functions by Fer, A2 MKP by Aaradhya) = 5.**
* **Requirements for every topic (PDF §2):**
  * **Same budget:** counted in fitness evaluations; also report wall-clock time and hardware.
  * **≥5 seeds:** report mean ± std (or median + IQR) and the best run.
  * **Same tuning effort per technique:** report what was tuned, in which range, and the chosen values.
  * **Baselines:** random search with the same budget, plus a problem-specific heuristic (greedy for the MKP). Report the optimum or best-known value.
  * **≥3 instance sizes.**
  * **Analysis Q1–Q5:** best technique and gap; convergence curves and evaluations to a target (e.g. 5 %); scaling; sensitivity to ≥2 parameters per technique; *why* (exploration/exploitation, premature convergence, pheromone feedback, constraint handling, encoding).
  * **Expectations before each experiment.**
  * **Deliverables:** report PDF, code + README, raw CSV results.
  * **Grading focus:** representation and analysis; fair, reproducible comparison; conclusions that follow from the results (PDF §2.5).
* **A2-specific requirements (PDF §A2):** Chu & Beasley OR-Library instances (100/250/500 items;
  5/10/30 constraints). GA on bit strings, PSO with binary (sigmoid) codification, ACO with
  pheromone on items where each ant adds items until none fits. **Compare at least two
  constraint-handling methods (penalty vs. repair)**. Greedy baseline by value per unit of resource.
  The PDF notes: *"Constraint handling often decides more than the choice of technique; your analysis
  should show whether that is the case here."*
* **Grade:** assignments are 50 % of the course grade, and each part needs ≥40 % [L00 s.13].
  Late hand-in: −20 points up to one week [L00 s.12].

## 3 · Decisions already taken (and why)

| Decision | Value | Reason |
|---|---|---|
| Instances | files `mknapcb1–3` (m = 5; n = 100, 250, 500), problems **1, 11, 21** of each (tightness α = 0.25 / 0.50 / 0.75) → 9 instances, `indices: [0, 10, 20]` (0-based) | three sizes (required); tightness varies, which is the interesting factor for constraint handling; m fixed at 5 keeps the runtime small |
| Reference values | `scripts/mkp_reference.py`: LP bound + HiGHS MILP (time limit) → `data/mkp/references.csv`; cross-check with OR-Library `mkcbres` | the PDF requires the optimum or best-known value; this makes it computable and verifiable |
| Gap | `100·(reference − profit)/reference` [%]; targets 5 % and 1 % | the PDF's example target is 5 % |
| Budget | **200·n** evaluations (20k / 50k / 100k) | grows with size; the whole A2 final run takes ~5–15 min. Justify or adjust in the report (§4) |
| Seeds | final 0–4; tuning 100–102 (disjoint) | ≥5 runs; never tune on the final seeds |
| Repair | Chu & Beasley DROP (increasing pseudo-utility until feasible) + ADD (decreasing utility while it fits); Lamarckian write-back | lecture [L02 s.90] "Repair: remove items until the limit is met" + PDF A2 |
| Pseudo-utility | u_j = p_j / Σ_i (r_ij / b_i) | "value per unit of resource used" (PDF), with capacity-normalised resources |
| Penalty | F = profit − ρ_pen · P_total · Σ_i max(0, (load_i − b_i)/b_i), **ρ_pen = 2**, plus sensitivity ρ_pen ∈ {0.5, 1, 2, 5} | removing an overload costs ≈ α·P per unit of relative violation, so ρ_pen > α is needed; lecture: "optimal r_i are problem dependent" [L04 s.50] |
| Infeasible results | quality = −inf: an infeasible solution never counts as a result, even if the search uses it | fair comparison |
| Binary GA | tournament k = 2, uniform crossover p_c = 0.9, bit flip p_m = s_m/n, 2 elites, μ = 100 | lecture [L02 s.74] typical settings, [L02 s.92] elitism |
| Binary PSO | Kennedy & Eberhart 1997, sigmoid [L04 s.53], ω = 1.0, c1 = c2 = 2, vmax = 4, N = 30, gbest | vmax sets a minimum flip probability (Sig(−4) ≈ 1.8 %) |
| ACO | τ on items, η = normalised u_j, α = 1, β = 2, 20 ants, MMAS-style: iteration-best deposit, τ ∈ [0.01, 1], init τ_max [L03 s.76–77] | PDF A2 wording; Leguizamón & Michalewicz 1999; formula = Ant System transition rule [L03 s.52] (rebuilt in standard form because the slide glyphs are broken) |
| Random search | uniform bits **with repair** | with the penalty it never finds a feasible solution at α = 0.25 (seen in the test runs) |
| Tuning grids (3×3 = 9 configs each) | GA: μ ∈ {50,100,200} × s_m ∈ {0.5,1,2}; BPSO: ω ∈ {0.6,0.8,1.0} × vmax ∈ {2,4,6}; ACO: ρ ∈ {0.02,0.1,0.3} × β ∈ {1,2,5}; on mknapcb2 problem 11 (n = 250, α = 0.5) | same tuning effort for all; the grids double as the sensitivity analysis (Q4) |
| Own implementations | NumPy implementations instead of library versions | exact, identical evaluation counting for all techniques; reuse is declared in the report (SciPy HiGHS, NumPy, …) |

## 4 · Conventions that must not be broken

* Every algorithm has the signature `algo(bp, rng, **params)` and **minimises** `fitness` returned
  by `bp.evaluate(X)`. The call returns `(fitness, X_decoded)`, where `X_decoded` is the repaired solution.
* `BudgetedProblem` raises `BudgetExhausted` exactly at the budget. Algorithms never count evaluations themselves.
* Reported `quality` for the MKP = profit of a feasible solution (maximised), −inf if infeasible.
* Each config = one experiment = one folder `results/<experiment>/` (`runs.csv`, `traces.csv`, `meta.json`).
  Re-running resumes. **Never edit a config after its final run**; create `..._v2` instead.
* Labels: `ga_binary{handling=repair}` etc. Colours in the figures follow the label (fixed order in `sos/analysis/report.py`).
* File ownership: Aaradhya edits `sos/problems/mkp.py`, `sos/algorithms/{ga_binary,bpso,aco_mkp}.py`,
  `configs/a2_*`, `data/mkp/`, `results/a2_*`, `report/sections/07_results_a2.tex` and the A2 paragraphs of
  sections 02–04. Everything else is shared: tell Fer first.
* Git: work on branch `a2-aaradhya`, merge into `main` only via a pull request that Fer reviews (`docs/01_GITHUB_SETUP.md`).

## 5 · Aaradhya's tasks, step by step, with "done" criteria

**Phase 2: checkpoint (today/tomorrow)**, details in `docs/02_PHASE2_MANUAL.md`, parts A and C:
1. Set up Python, the venv and the packages. `python -m pytest -q` → **40 passed**.
2. (optional) Offline test: `configs/a2_smoke_synthetic.yaml` + `checkpoint.py a2 --experiment results/a2_smoke_synthetic` → PASSED.
3. `python scripts/download_mkp.py` → the 3 files exist; the sanity check prints `mknapcb1_01 100 5 0.25`.
4. `mkp_reference.py … --indices 0 10 20 --time-limit 120` → `references.csv` with 9 rows; cross-check with `mkcbres`.
5. `run_experiment.py configs/a2_smoke.yaml` + `checkpoint.py a2` → **PASSED**; `make_report_assets.py results/a2_smoke`.
6. Answer the 5 understanding questions in manual §C5 (defense prep).
7. Commit + PR with `CHECKPOINT_a2.md`. **Done when:** Fer has merged the PR into `main`.

**Phase 4a: tuning (~Tue 15–Wed 16)**
8. Write down the tuning expectations first (they already exist as H13 in `report/sections/05_hypotheses.tex`; add any new ones *before* running).
9. `run_experiment.py configs/a2_tuning.yaml --jobs 4`, then `make_report_assets.py results/a2_tuning --copy-to-report`.
10. Per technique, choose the configuration with the **lowest median gap**. Write it into the `# TODO tuned` lines of `configs/a2_final.yaml`.
    **Done when:** the sensitivity figures exist, and the chosen values plus one-sentence reasons are in report §7.1 and §3.3.

**Phase 4b: final runs (~Wed 16–Thu 17)**
11. `run_experiment.py configs/a2_final.yaml --jobs 4` (9 instances × 6 variants × 5 seeds + greedy).
12. `make_report_assets.py results/a2_final --copy-to-report`.
    **Done when:** `summary_table.tex`, the convergence and scaling figures are in `report/figures/a2_final/`.

**Phase 5: writing (~Thu 17–Mon 21)**, in `report/sections/07_results_a2.tex` (facts) and together with Fer in `08_discussion.tex` (why):
13. Q1: gap per instance; **repair vs. penalty**, and whether the handling matters more than the technique (H8, PDF A2).
14. Q2: evaluations to the 5 % and 1 % targets; ACO's fast start? (H9)
15. Q3: gap and time vs. n (H12). Q4: sensitivity (H13). Q5: explanation with lecture concepts.
16. Fill the "Outcome" column for H8–H14 (confirmed / partly / refuted + one reason).

## 6 · Lecture slides relevant to A2 (cite with these tags)

| Tag | Content |
|---|---|
| [L02 s.89–90] | 0/1 knapsack as GA: binary chromosome, one bit per item; fitness = total value; constraint via **penalty** ("reduce the fitness of overweight solutions") or **repair** ("remove items until the limit is met"); bit-flip mutation, one-/two-point crossover |
| [L02 s.72–73] | diversity; premature convergence; niching |
| [L02 s.74] | typical GA settings: population tens to a few hundred, crossover ≈ 0.6–0.9, mutation ≈ 1/L per gene |
| [L02 s.92] | elitism: always keep the best-known solution |
| [L03 s.38] | ACO: "suitable for discrete problems, represented by graphs"; PSO: continuous |
| [L03 s.52–55] | Ant System: transition probability p_ij^k ∝ τ^α η^β; η = a-priori, τ = a-posteriori; update τ ← (1−ρ)τ + Δτ (ACO formulas rebuilt in standard form; slide glyphs are broken) |
| [L03 s.62, s.76–78] | AS extensions; MAX–MIN Ant System: only the best ant updates, τ_min/τ_max bounds against stagnation, init τ_max |
| [L03 s.69–75] | Hybrid Ant System: ACO + local search (optional extension) |
| [L04 s.49] | rejection method: isolated feasible areas |
| [L04 s.50] | penalty method P(X) = f(X) + Σ r_i (min[0, C_i(X)])²; disadvantage: how to choose r_i, problem-dependent |
| [L04 s.51–53] | discretisation; Boolean codification: Sig(x) = 1/(1+e^(−x)), x = 1 if rand() ≤ Sig(v) |
| [L04 s.56] | PSO originally for continuous problems; discretisation is an extension |
| [L00 s.12–13] | assignment rules: late penalty, grading, ≥40 % per part |

## 7 · Open issues and risks (please handle them consciously)

1. **ACO stagnation at n = 500.** In a test on a *synthetic* n = 500 instance, ACO reached the same best
   value at 50k and 100k evaluations (no further progress), and stayed below GA-repair. The tuning grid (ρ, β)
   will show whether this is a parameter effect. If you want to change the algorithm (e.g. a larger τ_min, or
   alternating iteration-best and best-so-far deposit), do it **before** the tuning and keep the same tuning
   effort. Either way it is good material for Q5 ("positive feedback", "stagnation" [L03 s.76]).
2. **Penalty coefficient.** ρ_pen = 2 is a reasoned default, not tuned. The extra sensitivity run
   (`ga_binary_penalty_rho`) shows its effect. Report the fraction of penalty runs that end feasible.
3. **Reference values for n = 250/500** may be "best found in 120 s", not proven optima. Report this. If any
   algorithm beats a reference (negative gap), update the reference to the best value known and say so.
4. **Budget 200·n** is our choice (the PDF fixes none for A2). Justify it in report §4: runtime, and that the
   convergence curves flatten (or not) before the end.
5. **Only 5 seeds.** Use medians/IQR; an optional Mann–Whitney U test (scipy.stats.mannwhitneyu) can back
   "A is better than B" claims.
6. **Runtime comparisons** between A2 and A3 are not valid (different laptops). Compare only within A2.

## 8 · Questions she may get in a hand-in discussion (prepare short answers)

* Why is repair Lamarckian here, and what would Baldwinian mean?
* How do you guarantee that all techniques get the same budget? *(BudgetedProblem counts every evaluation, including repaired ones.)*
* Why random search with repair and not with the penalty?
* What does vmax do in binary PSO, and why does BPSO behave differently from continuous PSO?
* What do ρ and τ_min do in your ACO? What is stagnation?
* Does constraint handling matter more than the technique in your results? Show the numbers.
