# CHECKPOINT A3 - PASSED

experiment: `results\a3_smoke`  |  2026-12-21 05:46:30  |  git aad3650
python 3.13.1, numpy 2.5.5, scipy 1.18.1  |  Windows-11-10.0.26300-SP0  |  CPU: AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (16 logical cores)

| check | result | detail |
|---|---|---|
| unit tests (pytest) | PASS | 40 passed in 2.23s |
| all runs finished | PASS | 108/108 runs in runs.csv |
| exact evaluation budget | PASS | 0 runs with evals_used != budget |
| convergence traces monotone | PASS | 0 non-monotone traces |
| reported best = re-evaluated best_x | PASS | 0 mismatches |
| same seed -> same result | PASS | run 5c40e98f (pso_gbest, seed 0) |
| d=10: every metaheuristic beats random search (median) | PASS | ok |
| d=2 Rastrigin: every metaheuristic median gap < 1 | PASS | ok |

## Summary (smoke budget - only a sanity check, not report results)

| problem_id | label | runs | mean_gap | std_gap | median_gap | best_gap | mean_time_s |
|---|---|---|---|---|---|---|---|
| rastrigin_d10 | acor | 3 | 24.54 | 8.424 | 20.53 | 18.88 | 0.1998 |
| rastrigin_d10 | ga_real | 3 | 0.7796 | 1.098 | 0.1957 | 0.09741 | 0.07763 |
| rastrigin_d10 | nelder_mead | 3 | 60.03 | 3.767 | 61.69 | 55.72 | 0.7423 |
| rastrigin_d10 | pso_gbest | 3 | 6.633 | 3.04 | 5.97 | 3.98 | 0.03957 |
| rastrigin_d10 | pso_ring | 3 | 7.96 | 2.985 | 7.96 | 4.975 | 0.04993 |
| rastrigin_d10 | random_search | 3 | 64.46 | 5.875 | 67.35 | 57.71 | 0.006267 |
| rastrigin_d2 | acor | 3 | 0 | 0 | 0 | 0 | 0.0461 |
| rastrigin_d2 | ga_real | 3 | 0.003816 | 0.003718 | 0.00336 | 0.0003476 | 0.01517 |
| rastrigin_d2 | nelder_mead | 3 | 2.322 | 1.52 | 1.99 | 0.995 | 0.1441 |
| rastrigin_d2 | pso_gbest | 3 | 4.818e-09 | 4.387e-09 | 5.845e-09 | 8.292e-12 | 0.0073 |
| rastrigin_d2 | pso_ring | 3 | 3.776e-06 | 3.288e-06 | 4.878e-06 | 7.799e-08 | 0.007933 |
| rastrigin_d2 | random_search | 3 | 0.5256 | 0.2479 | 0.6438 | 0.2408 | 0.0007 |
| rosenbrock_d10 | acor | 3 | 2.306 | 1.051 | 2.833 | 1.095 | 0.2254 |
| rosenbrock_d10 | ga_real | 3 | 3.968 | 1.465 | 4.617 | 2.29 | 0.0653 |
| rosenbrock_d10 | nelder_mead | 3 | 6.382e-21 | 2.594e-21 | 7.67e-21 | 3.396e-21 | 0.8332 |
| rosenbrock_d10 | pso_gbest | 3 | 3.276 | 1.016 | 3.123 | 2.345 | 0.04603 |
| rosenbrock_d10 | pso_ring | 3 | 0.5157 | 0.4531 | 0.6969 | 9.707e-05 | 0.0472 |
| rosenbrock_d10 | random_search | 3 | 6819 | 4320 | 4499 | 4155 | 0.004567 |
| rosenbrock_d2 | acor | 3 | 1.091e-06 | 4.844e-07 | 1.283e-06 | 5.405e-07 | 0.03823 |
| rosenbrock_d2 | ga_real | 3 | 0.008416 | 0.009516 | 0.005283 | 0.0008621 | 0.01093 |
| rosenbrock_d2 | nelder_mead | 3 | 1.069e-22 | 4.086e-24 | 1.059e-22 | 1.034e-22 | 0.1548 |
| rosenbrock_d2 | pso_gbest | 3 | 1.525e-05 | 2.283e-05 | 2.927e-06 | 1.218e-06 | 0.008367 |
| rosenbrock_d2 | pso_ring | 3 | 6.021e-05 | 7.546e-05 | 1.73e-05 | 1.599e-05 | 0.0086 |
| rosenbrock_d2 | random_search | 3 | 0.1234 | 0.2038 | 0.006337 | 0.005176 | 0.0005333 |
| schwefel_d10 | acor | 3 | 1110 | 342.3 | 1307 | 715.2 | 0.2138 |
| schwefel_d10 | ga_real | 3 | 750.3 | 68.26 | 711.1 | 710.8 | 0.0644 |
| schwefel_d10 | nelder_mead | 3 | 1655 | 220.1 | 1766 | 1402 | 0.718 |
| schwefel_d10 | pso_gbest | 3 | 730.4 | 432.9 | 908 | 236.9 | 0.0404 |
| schwefel_d10 | pso_ring | 3 | 862.5 | 440.7 | 1066 | 356.8 | 0.04813 |
| schwefel_d10 | random_search | 3 | 1713 | 40.87 | 1713 | 1672 | 0.007667 |
| schwefel_d2 | acor | 3 | 78.96 | 68.38 | 118.4 | 0 | 0.0364 |
| schwefel_d2 | ga_real | 3 | 39.52 | 68.36 | 0.1007 | 0.0004308 | 0.0114 |
| schwefel_d2 | nelder_mead | 3 | 78.96 | 68.38 | 118.4 | 0 | 0.1326 |
| schwefel_d2 | pso_gbest | 3 | 78.96 | 68.38 | 118.4 | 4.508e-09 | 0.006633 |
| schwefel_d2 | pso_ring | 3 | 39.48 | 68.38 | 1.128e-06 | 1.035e-06 | 0.007767 |
| schwefel_d2 | random_search | 3 | 3.455 | 0.7748 | 3.391 | 2.714 | 0.0005667 |
