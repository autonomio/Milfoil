"""Reaction and conversion."""

from math import exp, expm1, log

from . import compare, finite_inputs


SPEC = {
    "title": "Reaction and conversion",
    "native": "A closed vessel converts A irreversibly into B with a constant first-order rate.",
    "relation": "A(t) = A₀ exp(−kt), B(t) = B₀ + A₀(1 − exp(−kt)).",
    "inputs": {"initial_a": "mol", "initial_b": "mol", "rate": "1/s", "time": "s"},
    "outputs": {"a": "mol", "b": "mol", "converted": "mol"},
    "domain": "All inputs nonnegative. One product per reactant, constant volume and no reverse reaction.",
    "example": {"initial_a": 8, "initial_b": 1, "rate": 0.2, "time": 5},
    "transfers": [{
        "target": "Outstanding and completed tasks",
        "mapping": "Initial tasks become completed with an independent, constant hazard per second. "
                   "Outputs are expected counts.",
        "limit": "No new arrivals, blocking, rework or shared limit on the number of workers.",
    }],
    "sources": [
        "https://openstax.org/books/chemistry/pages/12-4-integrated-rate-laws",
    ],
}


@finite_inputs(SPEC)
def predict(initial_a, initial_b, rate, time):
    if min(initial_a, initial_b, rate, time) < 0:
        raise ValueError(SPEC["domain"])
    exponent = -rate * time
    converted = -initial_a * expm1(exponent)
    return dict(a=initial_a * exp(exponent), b=initial_b + converted, converted=converted)


def checks():
    return [
        compare("Two half-lives", predict(8, 0, log(2), 2)["a"], 2,
                method="halve eight twice"),
        compare("Conserved amount", predict(8, 1, log(2), 2)["b"], 7,
                method="nine total less two unconverted"),
        compare("Expected completions", predict(100, 0, log(2), 1)["converted"], 50,
                method="one half of the tasks finish by their median time"),
    ]
