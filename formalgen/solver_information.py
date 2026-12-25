"""Implications of the elemental Shannon inequalities for finite discrete variables."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from operator import eq, ge, le
import re

from .solver_bounds import _fields, _rational, z3
from .solver_evidence import Claim, Evidence


_TERM = re.compile(r"(?:H\(([A-Z]+)|I\(([A-Z]+);([A-Z]+))(?:\|([A-Z]+))?\)")
_OPS = {"==": eq, ">=": ge, "<=": le}
_LIMITS = (
    "Only the encoded finite discrete assumptions are checked. Their realizability is not established.",
    "Shannon inequalities are incomplete. An abstract entropy vector is not a probability distribution.",
)


def _subsets(names):
    for size in range(len(names) + 1):
        for group in combinations(names, size):
            yield "".join(group)


def _expand(terms, names):
    # H(A|C) = H(AC) - H(C). I(A;B|C) = H(A|C) - H(A|BC).
    result = {}

    def add(group, weight):
        if group:
            key = "h" + "".join(sorted(set(group)))
            result[key] = result.get(key, 0) + weight

    for term, weight in terms.items():
        match = _TERM.fullmatch(term)
        if not match:
            raise ValueError(f"Expected H(X), H(X|Y), I(X;Y) or I(X;Y|Z), got {term!r}")
        h, x, y, given = match.groups("")
        for group in (h, x, y, given):
            if len(set(group)) != len(group) or not set(group) <= set(names):
                raise ValueError(f"Unknown or repeated variable in {term!r}")
        weight = _rational(weight)
        add((h or x) + given, weight)
        add(given, -weight)
        if y:
            add(y + given, weight)
            add(x + y + given, -weight)
    return {key: str(value) for key, value in sorted(result.items()) if value}


def _comparison(row, names):
    terms, op, rhs = _fields(row, "coefficients", "op", "rhs")
    if not isinstance(terms, dict) or not terms or not isinstance(op, str) or op not in _OPS:
        raise ValueError("Provide information coefficients and one of ==, >=, <=.")
    return {"coefficients": _expand(terms, names), "op": op, "rhs": str(_rational(rhs))}


def _elemental(names):
    # Yeung, Information Theory and Network Coding, §14.1.
    for x in names:
        rest = names.replace(x, "")
        yield f"H({x}|{rest})" if rest else f"H({x})"
    for x, y in combinations(names, 2):
        for group in _subsets(names.replace(x, "").replace(y, "")):
            yield f"I({x};{y}|{group})" if group else f"I({x};{y})"


def _binary_witness(names, assumptions, target):
    """Try copies of one fair bit and constants. Every joint entropy is exactly zero or one bit."""
    def holds(row, varying):
        value = sum(Fraction(c) for key, c in row["coefficients"].items() if varying.intersection(key[1:]))
        return _OPS[row["op"]](value, Fraction(row["rhs"]))

    for group in _subsets(names):
        varying = set(group)
        if not holds(target, varying) and all(holds(row, varying) for row in assumptions):
            return {"variables": names, "outcomes": [
                {"values": [0 for _ in names], "probability": "1/2"},
                {"values": [int(x in varying) for x in names], "probability": "1/2"},
            ]}


def information(claim: Claim) -> Evidence:
    """Check a linear information inequality by reducing its negation to exact arithmetic."""
    names, unit, assumptions, target = _fields(claim.parameters, "variables", "unit", "assumptions", "target")
    if not isinstance(names, str) or not re.fullmatch("[A-Z]{1,6}", names) or len(set(names)) != len(names):
        raise ValueError("Use one to six distinct capital letters for variables.")
    if unit not in ("bits", "nats") or not isinstance(assumptions, list):
        raise ValueError("Specify bits or nats and an array of assumptions.")
    names = "".join(sorted(names))
    constraints = [_comparison(row, names) for row in assumptions]
    goal = _comparison(target, names)
    rules = [{"coefficients": _expand({term: 1}, names), "op": ">=", "rhs": 0}
             for term in _elemental(names)]
    binding = {"variables": {"h" + s: "real" for s in _subsets(names) if s},
               "assumptions": rules + constraints, "target": goal}
    result = z3(replace(claim, parameters=binding))
    details = {"rules": "elemental-shannon-v1", "elemental_count": len(rules), "binding": claim.parameters,
               "expanded_assumptions": constraints, "expanded_target": goal, "z3": result.details}
    status, witness = result.status, None
    if status == "counterexample":
        if unit == "bits":
            witness = _binary_witness(names, constraints, goal)
        if witness is None:
            status = "inconclusive"
            details["reason"] = "No implication from Shannon inequalities and no verified distribution witness."
    return Evidence("information", claim.id, "constraint", status, details, _LIMITS, witness)
