"""Allocation under scarcity."""

from fractions import Fraction

from . import compare, finite_inputs


SPEC = {
    "title": "Allocation under scarcity",
    "native": "Allocate a divisible budget across two activities to maximize weighted log utility "
              "with a cap on the first.",
    "relation": "Maximize w₁ log x + w₂ log y with x+y = B and x ≤ cap. The interior solution "
                "equalizes marginal benefits.",
    "inputs": {
        "budget": "resource units",
        "weight_a": "positive utility weight",
        "weight_b": "positive utility weight",
        "cap_a": "resource units",
    },
    "outputs": {
        "amount_a": "resource units",
        "amount_b": "resource units",
        "binding": "1 if cap strictly reduces allocation to A, else 0",
    },
    "domain": "Positive finite budget, weights and cap. Divisible goods. Natural logarithms and "
              "positive final allocations.",
    "example": {"budget": 12, "weight_a": 2, "weight_b": 1, "cap_a": 6},
    "transfers": [{
        "target": "Compute budget",
        "mapping": "Use divisible compute hours and a limit on the first workload. Weights represent "
                   "assumed benefit per log hour.",
        "limit": "Assumed diminishing returns require calibration. Fixed start-up costs, discrete "
                 "jobs and interactions are excluded.",
    }],
    "sources": [
        "https://web.stanford.edu/~boyd/papers/pdf/resource_alloc.pdf#page=7",
    ],
}


@finite_inputs(SPEC)
def predict(budget, weight_a, weight_b, cap_a):
    if min(budget, weight_a, weight_b, cap_a) <= 0:
        raise ValueError(SPEC["domain"])
    # Decide strict inequality on the supplied values before rounding either share.
    a, b = Fraction(weight_a), Fraction(weight_b)
    unit = Fraction(budget) / (a + b)
    first = unit * a
    binding = first > cap_a
    if binding:
        first, second = cap_a, budget - cap_a
    else:
        first, second = float(first), float(unit * b)
    if min(first, second) <= 0:
        raise ValueError(SPEC["domain"])
    return dict(amount_a=first, amount_b=second, binding=int(binding))


def checks():
    return [
        compare("Equal weights", predict(10, 1, 1, 10)["amount_a"], 5,
                method="symmetry and strict concavity"),
        compare("Equal marginal returns", predict(12, 2, 1, 12)["amount_b"], 4,
                method="marginal values 2/8 and 1/4 coincide"),
        compare("Capped compute hours", predict(12, 2, 1, 6)["amount_b"], 6,
                method="at equal hours A still has higher marginal value but cannot receive more"),
    ]
