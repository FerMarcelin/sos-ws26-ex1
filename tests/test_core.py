"""Unit tests - run with:  python -m pytest -q"""
import numpy as np
import pytest

from sos.algorithms import ALGORITHMS
from sos.core.budget import BudgetedProblem, BudgetExhausted
from sos.problems.continuous import FUNCTIONS, ContinuousProblem
from sos.problems.mkp import MKPProblem, generate_cb_like, parse_orlib, write_orlib


# ---------------------------------------------------------------- problems
@pytest.mark.parametrize("fn", list(FUNCTIONS))
@pytest.mark.parametrize("d", [2, 10, 30])
def test_known_optimum_is_zero(fn, d):
    p = ContinuousProblem(fn, d)
    f, q, _ = p.evaluate(p.x_star[None, :])
    assert abs(f[0]) < 1e-6 and q[0] == f[0]


def test_functions_positive_elsewhere():
    rng = np.random.default_rng(0)
    for fn in ["rastrigin", "rosenbrock", "schwefel"]:
        p = ContinuousProblem(fn, 5)
        X = rng.uniform(p.lb, p.ub, size=(1000, 5))
        assert np.all(p.evaluate(X)[0] >= -1e-6)


@pytest.fixture
def mkp_instance():
    return generate_cb_like(60, 5, 0.25, np.random.default_rng(1), name="t")


def test_orlib_roundtrip(tmp_path, mkp_instance):
    write_orlib([mkp_instance, mkp_instance], tmp_path / "x.txt")
    back = parse_orlib(tmp_path / "x.txt")
    assert len(back) == 2
    assert np.array_equal(back[0].R, mkp_instance.R) and np.array_equal(back[1].b, mkp_instance.b)


def test_repair_feasible_and_maximal(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    X = np.random.default_rng(0).random((200, mkp_instance.n)) < 0.7  # mostly infeasible
    Xr = p.repair(X)
    assert p.is_feasible(Xr).all()
    # maximal: no single unpacked item still fits
    L = p.loads(Xr)
    for i in range(len(Xr)):
        free = np.flatnonzero(~Xr[i])
        fits = np.all(L[i][:, None] + mkp_instance.R[:, free] <= mkp_instance.b[:, None], axis=0)
        assert not fits.any()


def test_repair_keeps_feasible_items(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    g = p.greedy()[None, :]
    assert np.array_equal(p.repair(g), g)  # greedy is already feasible and maximal


def test_penalty_quality(mkp_instance):
    p = MKPProblem(mkp_instance, "penalty")
    allin = np.ones((1, mkp_instance.n), dtype=bool)
    fit, q, _ = p.evaluate(allin)
    assert q[0] == -np.inf  # infeasible never counts as a result
    g = p.greedy()[None, :]
    fit_g, q_g, _ = p.evaluate(g)
    assert q_g[0] == p.profit(g)[0] and fit_g[0] == -q_g[0]  # no penalty when feasible


# ------------------------------------------------------------------ budget
def test_budget_is_exact_with_partial_batch():
    bp = BudgetedProblem(ContinuousProblem("sphere", 3), budget=25)
    bp.evaluate(np.zeros((10, 3)) + 1)
    bp.evaluate(np.zeros((10, 3)) + 0.5)
    with pytest.raises(BudgetExhausted):
        bp.evaluate(np.zeros((10, 3)))  # only 5 of these are evaluated
    assert bp.evals == 25
    assert bp.best_quality == 0.0 and bp.trace_evals[-1] == 21


def test_trace_monotone():
    bp = BudgetedProblem(ContinuousProblem("rastrigin", 5), budget=3000)
    try:
        ALGORITHMS["random_search"][0](bp, np.random.default_rng(0))
    except BudgetExhausted:
        pass
    assert np.all(np.diff(bp.trace_quality) < 0) and np.all(np.diff(bp.trace_evals) > 0)


# -------------------------------------------------------------- algorithms
CONT = ["pso", "ga_real", "acor", "random_search", "nelder_mead"]
BIN = ["ga_binary", "bpso", "aco_mkp", "random_search_binary"]


def _run(name, problem, budget, seed=0, **params):
    bp = BudgetedProblem(problem, budget)
    try:
        ALGORITHMS[name][0](bp, np.random.default_rng(seed), **params)
    except BudgetExhausted:
        pass
    return bp


@pytest.mark.parametrize("name", CONT)
def test_continuous_algorithms_use_exact_budget_and_are_deterministic(name):
    p = ContinuousProblem("rastrigin", 5)
    a, b = _run(name, p, 2000), _run(name, p, 2000)
    assert a.evals == 2000 and a.best_quality == b.best_quality


@pytest.mark.parametrize("name", ["pso", "ga_real", "acor"])
def test_metaheuristics_beat_random_on_sphere(name):
    p = ContinuousProblem("sphere", 10)
    assert _run(name, p, 5000).best_quality < _run("random_search", p, 5000).best_quality


def test_pso_ring_topology_runs():
    assert _run("pso", ContinuousProblem("sphere", 5), 1000, topology="ring").evals == 1000


@pytest.mark.parametrize("name", BIN)
@pytest.mark.parametrize("handling", ["repair", "penalty"])
def test_binary_algorithms(name, handling, mkp_instance):
    p = MKPProblem(mkp_instance, handling)
    a, b = _run(name, p, 1500), _run(name, p, 1500)
    assert a.evals == 1500 and a.best_quality == b.best_quality
    if np.isfinite(a.best_quality):
        assert p.is_feasible(a.best_x[None, :])[0]
        assert p.profit(a.best_x[None, :])[0] == a.best_quality


def test_aco_solutions_always_feasible_and_beat_greedy_or_equal(mkp_instance):
    p = MKPProblem(mkp_instance, "repair")
    bp = _run("aco_mkp", p, 3000)
    assert bp.best_quality >= p.profit(p.greedy()[None, :])[0] - 1e-9
