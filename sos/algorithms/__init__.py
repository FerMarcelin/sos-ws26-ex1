"""Algorithm registry. name -> (function, problem kind, deterministic?)

Every algorithm has the signature  algo(bp: BudgetedProblem, rng, **params)
and runs until bp raises BudgetExhausted (deterministic baselines may return).
"""
from sos.algorithms.aco_mkp import aco_mkp
from sos.algorithms.acor import acor
from sos.algorithms.baselines import (greedy_mkp, nelder_mead_multistart,
                                      random_search, random_search_binary)
from sos.algorithms.bpso import bpso
from sos.algorithms.ga_binary import ga_binary
from sos.algorithms.ga_real import ga_real
from sos.algorithms.pso import pso

ALGORITHMS = {
    # A3 - continuous
    "pso": (pso, "continuous", False),
    "ga_real": (ga_real, "continuous", False),
    "acor": (acor, "continuous", False),
    "random_search": (random_search, "continuous", False),
    "nelder_mead": (nelder_mead_multistart, "continuous", False),
    # A2 - binary (MKP)
    "ga_binary": (ga_binary, "binary", False),
    "bpso": (bpso, "binary", False),
    "aco_mkp": (aco_mkp, "binary", False),
    "random_search_binary": (random_search_binary, "binary", False),
    "greedy_mkp": (greedy_mkp, "binary", True),
}
