"""Reaction and conversion."""

from math import exp, expm1, log
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Reaction and conversion",
    "native": "A closed vessel converts A into B with a constant first-order rate. B may also turn back into A.",
    "relation": "dA/dt = −kA + rB with A + B fixed. One way, A(t) = A₀ exp(−kt) and B(t) = B₀ + A₀(1 − exp(−kt)). "
                "With a way back both settle where kA = rB.",
    "inputs": {"initial_a": "mol", "initial_b": "mol", "rate": "1/s", "time": "s", "reverse": "1/s"},
    "outputs": {"a": "mol", "b": "mol", "converted": "mol"},
    "domain": "All inputs nonnegative. One product per reactant and constant volume.",
    "example": {"initial_a": 8, "initial_b": 1, "rate": 0.2, "time": 5, "reverse": 0},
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
def predict(initial_a, initial_b, rate, time, reverse=0):
    if min(initial_a, initial_b, rate, time, reverse) < 0:
        raise ValueError(SPEC["domain"])
    if not reverse:
        exponent = -rate * time
        converted = -initial_a * expm1(exponent)
        return dict(a=initial_a * exp(exponent), b=initial_b + converted, converted=converted)
    both = rate + reverse
    gap = (initial_a * rate - initial_b * reverse) / both  # Distance of A from its balance.
    converted = -gap * expm1(-both * time)
    return dict(a=initial_a - converted, b=initial_b + converted, converted=converted)


def sample(r):
    return dict(initial_a=r.uniform(0, 10), initial_b=r.uniform(0, 10), rate=r.uniform(0, 2), time=r.uniform(0, 10),
                reverse=r.choice([0, r.uniform(0, 2)]))


def own_test():
    one, two = (predict(a, 0, .2, 5) for a in (8, 16))
    late = [predict(8, 1, .2, 500, reverse=r) for r in (0, .1)]
    return [
        shows("Twice the reactant gives twice the product", two["b"], "=", 2 * one["b"]),
        shows("One way, no reactant is left in the end", late[0]["a"], "<", 1e-30),
        shows("With a way back the two settle at a fixed ratio", late[1]["b"] / late[1]["a"], "=", 2),
    ]


def invariants():
    def total(x):
        y = predict(**x)
        return y["a"] + y["b"], x["initial_a"] + x["initial_b"]

    def halves(x):
        half = x | dict(time=x["time"] / 2)
        y = predict(**half)
        return predict(**half | dict(initial_a=y["a"], initial_b=y["b"]))["a"], predict(**x)["a"]

    return [holds("Sum of amounts fixed", sample, total),
            holds("Two half intervals equal one whole interval", sample, halves)]


def evidence():
    """Fit one rate to the midpoint. A fifth of the starting amount decays at 30 % of that rate."""
    import numpy as np

    errors, data = {}, table("conversion")
    single = "one rate for the entire amount"

    def mixture(rate, time):
        return predict(.8, 0, rate, time)["a"] + predict(.2, 0, .3 * rate, time)["a"]

    # Time since the first measurement and the share of it that is left.
    curves = {row["person"]: ([t - row["time"][0] for t in row["time"]], [c / row["concentration"][0] for c in row["concentration"]])
              for row in data["rows"]}
    for person, (t, c) in curves.items():
        middle = (len(t) - 1) // 2
        if c[middle] >= 1:
            continue
        alike = [curve for other, curve in curves.items()
                 if other != person and other.rsplit(" ", 1)[0] == person.rsplit(" ", 1)[0] and not held_back(other)]
        rate, slope = log(1 / c[middle]) / t[middle], (1 - c[middle]) / t[middle]
        lo, hi = rate, rate / .3
        for _ in range(50):
            mid = (lo + hi) / 2
            if mixture(mid, t[middle]) > c[middle]:
                lo = mid
            else:
                hi = mid
        errors[person] = [[100 * abs(guess - left) for guess in (
            mixture(mid, s), predict(1, 0, rate, s)["a"], max(0, 1 - slope * s), mean(float(np.interp(s, *curve)) for curve in alike))]
            for s, left in zip(t[middle + 1:], c[middle + 1:])]
    return [versus(errors, rivals=[single, "the same amount every hour", "the same drug in other people"],
                   unit="people's blood levels", variants={single: {}},
                   error="% of the peak off", source=data["source"], locator=data["locator"], gives="a", times=(.01, "initial_a"),
                   scope="Second half of each curve, for five drugs. Two independent conversions in an 80/20 split with rate "
                         "ratio 0.3 chosen on the development set. The range for one conversion uses the single-rate comparison.")]


def checks():
    return [
        compare("Two half-lives", predict(8, 0, log(2), 2)["a"], 2,
                method="halve eight twice"),
        compare("Conserved amount", predict(8, 1, log(2), 2)["b"], 7,
                method="nine total less two unconverted"),
        compare("Expected completions", predict(100, 0, log(2), 1)["converted"], 50,
                method="one half of the tasks finish by their median time"),
        compare("Balance of a two-way reaction", predict(0, 9, 2, 1e3, reverse=1)["a"], 3,
                method="one third of nine moles where 2A = B"),
    ]
