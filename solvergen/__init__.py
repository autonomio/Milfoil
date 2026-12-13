"""Public Python interface for SolverGen."""

__version__ = "0.1.0.dev3"

from formalgen.equation_catalog import check_equation, equation, lookup
from formalgen.inference import investigate
from formalgen.phenomena import predict, report
from formalgen.solver_evidence import Claim, Evidence, QUESTIONS, STATUSES
from formalgen.solvergen import Stage, evaluate, evaluate_plan

from .experiments import compile_experiment, run_experiment, replay, fork, compare

__all__ = [
    "Claim", "Evidence", "QUESTIONS", "STATUSES", "Stage", "check_equation",
    "equation", "evaluate", "evaluate_plan", "investigate", "lookup", "predict", "report",
    "compile_experiment", "run_experiment", "replay", "fork", "compare",
]
