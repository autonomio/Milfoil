"""The evidence contract shared by Milfoil's independent backends."""

from dataclasses import dataclass, field


QUESTIONS = (
    "logical_possibility",
    "mathematical_possibility",
    "physical_feasibility",
    "practical_feasibility",
    "empirical_validity",
)

STATUSES = ("supported", "counterexample", "inconclusive", "unavailable", "error", "skipped")

# What a solver's evidence is: worked out, searched for, enclosed, played out, learned, proved, simulated physically,
# followed from rules, traced to its causes, played against others or left to run on itself.
KINDS = ("derivation", "constraint", "bound", "simulation", "uncertainty", "proof", "physical_simulation",
         "consequence", "causal", "strategy", "dynamics")


@dataclass(frozen=True)
class Claim:
    id: str
    statement: str
    assumptions: tuple[str, ...] = ()
    domain: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    question: str = "mathematical_possibility"


@dataclass(frozen=True)
class Evidence:
    solver: str
    claim_id: str
    kind: str
    status: str
    details: dict
    limitations: tuple[str, ...] = ()
    counterexample: dict | None = None
