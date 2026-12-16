"""Deterministic chaos."""

from math import log
from statistics import fmean, mean, median

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Deterministic chaos",
    "native": "Compare two nearby starting fractions under identical iterations of a discrete logistic map.",
    "relation": "xₙ₊₁ = r xₙ(1 − xₙ). Report the final states, their separation and the growth rate of a tiny separation, the "
                "mean of log |r(1 − 2xₙ)| along the first path.",
    "inputs": {
        "initial": "first fraction",
        "other": "second fraction",
        "rate": "dimensionless r",
        "steps": "iterations",
    },
    "outputs": {"first": "fraction", "second": "fraction", "distance": "absolute separation",
                "stretch": "per step, natural log. Positive means tiny errors grow"},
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
    logs = []
    for _ in range(int(steps)):
        # A step through the exact middle stretches by zero. The smallest float keeps its logarithm finite.
        logs.append(log(max(abs(rate * (1 - 2 * a)), 5e-324)))
        a = rate * a * (1 - a)
        b = rate * b * (1 - b)
    return dict(first=a, second=b, distance=abs(a - b), stretch=fmean(logs) if logs else 0)


def sample(r):
    return dict(initial=r.random(), other=r.random(), rate=r.uniform(0, 4), steps=r.randint(0, 12))


def own_test():
    def stretch(rate, gap=1e-9, steps=15):
        """Growth per step of a small separation, read off before it fills the interval."""
        return log(predict(.2, .2 + gap, rate, steps)["distance"] / gap) / steps

    return [
        shows("At r = 4 the tiniest difference grows", stretch(4), ">", .4),
        shows("At r = 2.5 it dies out", stretch(2.5), "<", 0),
        shows("The same start gives the same path", predict(.2, .2, 4, 1000)["distance"], "=", 0),
        shows("The long-run growth rate at r = 4 is log 2", abs(predict(.2, .2, 4, 10000)["stretch"] - log(2)), "<", .01),
    ]


def invariants():
    def mirrored(x):
        steps = x["steps"] + 1
        return predict(**x | dict(steps=steps))["first"], predict(**x | dict(initial=1 - x["initial"], steps=steps))["first"]

    def halves(x):
        whole, first = predict(**x | dict(steps=2 * x["steps"])), predict(**x)
        rest = predict(**x | dict(initial=first["first"], other=first["second"]))
        return whole["first"] + whole["stretch"], rest["first"] + (first["stretch"] + rest["stretch"]) / 2

    def swapped(x):
        return predict(**x)["distance"], predict(**x | dict(initial=x["other"], other=x["initial"]))["distance"]

    # Rounding errors grow along chaotic paths too, so twelve steps leave some of them.
    return [holds("Complementary initial states share the next iterate", sample, mirrored),
            holds("A long run equals two shorter ones in a row", sample, halves),
            holds("Either path can be called the first", sample, swapped)]


def _fit(counts):
    """Growth factor within [0, 4] and curvature of the map by least squares on one-step changes."""
    now, then = counts[:-1], counts[1:]
    n2, n3, n4 = (sum(a ** k for a in now) for k in (2, 3, 4))
    x1, x2 = (sum(a ** k * b for a, b in zip(now, then)) for k in (1, 2))
    if not n2:
        return 0, 0
    area = n2 * n4 - n3 ** 2
    grow, bend = ((x1 * n4 - x2 * n3) / area, (x1 * n3 - x2 * n2) / area) if area > 0 else (-1, 0)
    options = [(min(4, max(0, x1 / n2)), 0), (4, max(0, (4 * n3 - x2) / n4))]
    options += [(grow, bend)] if 0 <= grow <= 4 and bend >= 0 else []
    return min(options, key=lambda o: sum((b - o[0] * a + o[1] * a * a) ** 2 for a, b in zip(now, then)))


def _next(count, grow, bend):
    """One step of the map. Its fraction is the count over grow / bend, beyond which nothing is left."""
    scale = grow / max(bend, 1e-9)
    return scale * predict(min(1, count / scale), 0, grow, 1)["first"] if scale else 0


def _forecasts(counts):
    """Fit once, then forecast each new observation using only the preceding observations."""
    half = len(counts) // 2
    scale = max(counts[:half]) or 1
    fit = _fit([c / scale for c in counts[:half]])
    for i in range(half, len(counts)):
        last, typical = counts[i - 1], median(counts[:i])
        raw = scale * _next(last / scale, *fit)
        # Allow the map to pull a noisy count toward its historical median, without overshooting it.
        yield median((raw, last, typical)), last, typical, raw


def evidence():
    """Insect counts from one generation to the next. The first half of each series sets the map."""
    errors, data = {}, table("chaos")
    for row in data["rows"]:
        cases = []
        for counts in row["series"]:
            if not any(counts):
                continue
            later = counts[len(counts) // 2:]
            usual = mean(later) or max(counts)
            cases += [[100 * abs(guess - seen) / usual for guess in forecasts]
                      for forecasts, seen in zip(_forecasts(counts), later, strict=True)]
        if cases:
            errors[row["source"]] = cases
    return [versus(errors, rivals=["next year like this year", "the median count so far", "the map alone"],
                   unit="data sources", error="% of the usual count off",
                   source=data["source"], locator=data["locator"],
                   scope="Insects with one generation a year. Fit on the first half, then limit each one-year forecast to the "
                         "interval between the latest count and the median so far. This tests that forecast only. A win "
                         "does not establish chaos.")]


def checks():
    return [
        compare("Reflection symmetry", predict(0.25, 0.75, 4, 1)["distance"], 0,
                method="complementary starting fractions coalesce"),
        compare("Critical orbit", predict(0.5, 0.75, 4, 2)["first"], 0,
                method="half maps to one and then zero"),
        compare("Second orbit after one step", predict(0.5, 0.25, 4, 1)["second"], 0.75, method="4 × ¼ × ¾"),
        compare("Population equilibrium", predict(0.5, 0.1, 2, 10)["first"], 0.5,
                method="positive fixed fraction 1 − 1/r"),
        compare("Local separation", predict(0.25, 0.26, 4, 1)["distance"], 0.0196,
                method="difference factors into 4 times 0.01 times 0.49"),
    ]
