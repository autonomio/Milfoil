"""Public Python interface for Milfoil."""

__version__ = "0.1.0.dev110"

from formalgen.equation_catalog import check_equation, equation, lookup
from formalgen.inference import investigate
from formalgen.phenomena import predict, report
from formalgen.solver_evidence import Claim, Evidence, QUESTIONS, STATUSES
from formalgen.milfoil import Stage, evaluate, evaluate_plan

from .experiments import compile_experiment, run_experiment, replay, fork, compare
from .behavior import analyze_behavior

# Only the public entry points are traced. Internal imports stay off the event path.
from .tracing import traced as _traced

check_equation = _traced(check_equation)
equation = _traced(equation)
evaluate = _traced(evaluate)
evaluate_plan = _traced(evaluate_plan)
investigate = _traced(investigate)
predict = _traced(predict)
report = _traced(report)
compile_experiment = _traced(compile_experiment)
run_experiment = _traced(run_experiment)
replay = _traced(replay)
fork = _traced(fork)
compare = _traced(compare)

__all__ = [
    "Claim", "Evidence", "QUESTIONS", "STATUSES", "Stage", "check_equation",
    "equation", "evaluate", "evaluate_plan", "investigate", "lookup", "predict", "report",
    "compile_experiment", "run_experiment", "replay", "fork", "compare", "analyze_behavior",
]
