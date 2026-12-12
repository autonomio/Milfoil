"""Deterministic chaos."""

from . import compare, finite_inputs


SPEC = {
    "title": "Deterministic chaos",
    "native": "Compare two nearby starting fractions under identical iterations of a discrete logistic map.",
    "relation": "xₙ₊₁ = r xₙ(1 − xₙ). Report the final states and their separation.",
    "inputs": {
        "initial": "first fraction",
        "other": "second fraction",
        "rate": "dimensionless r",
        "steps": "iterations",
    },
    "outputs": {"first": "fraction", "second": "fraction", "distance": "absolute separation"},
    "domain": "Fractions in [0,1], r in [0,4], integer steps 0 to 10000. Finite precision "
              "trajectories. Separation alone cannot prove chaos.",
    "example": {"initial": 0.2, "other": 0.20001, "rate": 4, "steps": 10},
    "transfers": [{
        "target": "Discrete population renewal",
        "mapping": "Use each iterate as the next normalized population after a non-overlapping generation.",
        "limit": "Fixed reproduction rule with density dependence. Continuous logistic growth has "
                 "different stability properties.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/12-006j-nonlinear-dynamics-chaos-fall-2022/pages/lecture-notes/",
        "https://pdodds.w3.uvm.edu/research/papers/others/1991/campbell1991a.pdf#page=12",
    ],
}


@finite_inputs(SPEC)
def predict(initial, other, rate, steps):
    if not (0 <= initial <= 1 and 0 <= other <= 1 and 0 <= rate <= 4
            and int(steps) == steps and 0 <= steps <= 10000):
        raise ValueError(SPEC["domain"])
    a, b = initial, other
    for _ in range(int(steps)):
        a = rate * a * (1 - a)
        b = rate * b * (1 - b)
    return dict(first=a, second=b, distance=abs(a - b))


def checks():
    return [
        compare("Reflection symmetry", predict(0.25, 0.75, 4, 1)["distance"], 0,
                method="complementary starting fractions coalesce"),
        compare("Critical orbit", predict(0.5, 0.75, 4, 2)["first"], 0,
                method="half maps to one and then zero"),
        compare("Population equilibrium", predict(0.5, 0.1, 2, 10)["first"], 0.5,
                method="positive fixed fraction 1 − 1/r"),
        compare("Local separation", predict(0.25, 0.26, 4, 1)["distance"], 0.0196,
                method="difference factors into 4 times 0.01 times 0.49"),
    ]
