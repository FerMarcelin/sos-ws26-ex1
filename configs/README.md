# Experiment configs

One YAML file = one experiment = one folder `results/<experiment>/`.

```yaml
experiment: a3_smoke            # output folder name (must be unique)
seeds: [0, 1, 2]                # or {start: 0, count: 5}
budget: {per_dim: 2000}         # A3: per_dim * d | A2: {per_item: 200} -> 200 * n | or a plain number
targets: [1.0, 0.01]            # gap thresholds for "evaluations to target" (A3 absolute f-f*, A2 % gap)
problems:                       # every list is expanded (cartesian product)
  - {type: continuous, functions: [rastrigin, rosenbrock], dims: [2, 10]}
  - {type: mkp, files: [data/mkp/mknapcb1.txt], indices: [0, 10, 20]}   # indices are 0-based
algorithms:
  - name: pso                   # see sos/algorithms/__init__.py for all names
    label: pso_ring             # optional display name (used in tables/plots)
    grid: {topology: ring, w: [0.4, 0.7298]}   # lists -> one configuration per value
    variants: [{...}, {...}]    # optional explicit parameter sets
    problem_params: {handling: [repair, penalty]}   # A2 only: passed to the problem
```

Rules we agreed on (keep the comparison fair, PDF Section 2.2):
* tuning seeds 100-102, final seeds 0-4 (never tune on the final seeds);
* the same number of tuning configurations (9) for every technique;
* budgets are counted in fitness evaluations, never in iterations;
* never edit a config after its final run - create a new experiment name instead.
