"""Fading memory and persistence."""

from math import exp, log

from . import compare, finite_inputs


SPEC = {
    "title": "Fading memory and persistence",
    "native": "Stress relaxes after a unit step strain through fast and slow exponential modes.",
    "relation": "Residual fraction = w exp(−t/τ₁) + (1 − w) exp(−t/τ₂).",
    "inputs": {"fast_weight": "initial fraction", "fast_s": "s", "slow_s": "s", "time_s": "s"},
    "outputs": {"residual": "normalized fraction", "stress_rate": "normalized change per second"},
    "domain": "Weight in [0,1], 0 < fast_s ≤ slow_s and time_s ≥ 0. No equilibrium elastic term or "
              "further forcing.",
    "example": {"fast_weight": 0.4, "fast_s": 1, "slow_s": 5, "time_s": 3},
    "transfers": [{
        "target": "Memory retention",
        "mapping": "Treat residual as the retained fraction in a mixture of two decaying traces.",
        "limit": "Testable forgetting hypothesis only. No rehearsal, reinforcement or individual calibration.",
    }],
    "sources": [
        "https://cts-d10resmod-prd.oit.umn.edu/pdf/mndot-2007-43.pdf#page=53",
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(fast_weight, fast_s, slow_s, time_s):
    if not 0 <= fast_weight <= 1 or not 0 < fast_s <= slow_s or time_s < 0:
        raise ValueError(SPEC["domain"])
    a = fast_weight * exp(-time_s / fast_s)
    b = (1 - fast_weight) * exp(-time_s / slow_s)
    return dict(residual=a + b, stress_rate=-(a / fast_s + b / slow_s))


def checks():
    return [
        compare("Initial rate", predict(0.5, 1, 2, 0)["stress_rate"], -0.75,
                method="two initial rates in equal proportions"),
        compare("Single time scale", predict(0.25, 2, 2, 2)["residual"], 0.36787944117144233,
                method="one e-fold independent of mixture weights"),
        compare("Two retention half-lives", predict(0.5, 1, 2, 2 * log(2))["residual"], 0.375,
                method="mean of one quarter and one half"),
    ]
