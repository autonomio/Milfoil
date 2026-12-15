"""Stochastic switching."""

from . import compare, finite_inputs


SPEC = {
    "title": "Stochastic switching",
    "native": "A system switches between two states with fixed conditional probabilities each step.",
    "relation": "pₜ₊₁ = pₜ(1 − leave) + (1 − pₜ)enter, where p is the probability of being active.",
    "inputs": {
        "initial": "active probability",
        "enter": "inactive to active probability",
        "leave": "active to inactive probability",
        "steps": "integer observation intervals",
    },
    "outputs": {"active": "probability after the requested steps"},
    "domain": "Probabilities in [0,1]. Markov transitions and integer steps from 0 to 10000.",
    "example": {"initial": 0, "enter": 0.2, "leave": 0.1, "steps": 10},
    "transfers": [{
        "target": "Practice after a lapse",
        "mapping": "Enter means practice after a miss. Leave means a miss after practice. "
                   "See behavior for the four right efforts.",
        "limit": "Compare like opportunities with fixed rates. Measure withdrawal and context changes separately.",
    }, {
        "target": "Equipment availability",
        "mapping": "Use working as active and repair and fault as the two transitions.",
        "limit": "Each interval uses the same repair and failure probabilities regardless of age or "
                 "earlier history.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(initial, enter, leave, steps):
    if not (0 <= initial <= 1 and 0 <= enter <= 1 and 0 <= leave <= 1
            and int(steps) == steps and 0 <= steps <= 10000):
        raise ValueError(SPEC["domain"])
    p = initial
    for _ in range(int(steps)):
        p = min(1.0, p * (1 - leave) + (1 - p) * enter)
    return dict(active=p)


def checks():
    return [
        compare("Alternating states", predict(1, 1, 1, 7)["active"], 0,
                method="odd number of flips"),
        compare("Invariant distribution", predict(0.75, 0.3, 0.1, 8)["active"], 0.75,
                method="detailed balance at three to one odds"),
        compare("Two repair opportunities", predict(0, 0.5, 0, 2)["active"], 0.75,
                method="only two consecutive missed repairs leave it down"),
    ]
