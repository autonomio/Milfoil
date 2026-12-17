"""Spatial pattern formation."""

from math import isfinite, sqrt

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Spatial pattern formation",
    "native": "Two coupled fields are linearized about a uniform stationary state. Compare uniform "
              "and spatial perturbations and find the wave that grows fastest.",
    "relation": "The largest real part of an eigenvalue of J − k² diag(D₁,D₂) determines the mode growth rate. The fastest "
                "steady wave has k² = [(D₁+D₂) sqrt(−bc/(D₁D₂)) − (a−d)]/(D₂−D₁) for D₂ > D₁.",
    "inputs": {
        "a": "J11 in 1/s",
        "b": "J12 in 1/s",
        "c": "J21 in 1/s",
        "d": "J22 in 1/s",
        "diff_a": "m²/s",
        "diff_b": "m²/s",
        "wave_number": "rad/m",
    },
    "outputs": {
        "uniform_rate": "1/s",
        "mode_rate": "1/s",
        "unstable_mode": "1 if uniform mode decays and this mode grows, else 0",
        "fastest_wave_number": "rad/m, 0 if no nonzero wave outgrows the uniform mode",
        "fastest_rate": "1/s",
    },
    "domain": "Nonnegative diffusivities and wave number. Normalized fields. Linear onset only. The "
              "geometry must admit the mode.",
    "example": {"a": 1, "b": -2, "c": 2, "d": -3, "diff_a": 0.1, "diff_b": 10, "wave_number": 1},
    "transfers": [{
        "target": "Network pattern formation",
        "mapping": "Use a nonnegative graph Laplacian eigenvalue for k² and per-edge mixing rates for "
                   "the diffusivities.",
        "limit": "Both fields must use the same symmetric graph. This test cannot determine the final "
                 "nonlinear pattern.",
    }],
    "sources": [
        "https://neurophysics.ucsd.edu/courses/physics_173_273/BZ_Epstein_Review.pdf#page=14",
        "https://polymathic-ai.org/the_well/datasets_overview/",
    ],
}


@finite_inputs(SPEC)
def predict(a, b, c, d, diff_a, diff_b, wave_number):
    if min(diff_a, diff_b, wave_number) < 0:
        raise ValueError(SPEC["domain"])

    def rate(square):
        x, y = a - diff_a * square, d - diff_b * square
        # The real part is half the trace for a complex pair.
        discriminant = ((x - y) / 2) ** 2 + b * c
        half_trace = (x + y) / 2
        if discriminant <= 0:
            return half_trace
        root = sqrt(discriminant)
        if half_trace < 0:
            return (x * y - b * c) / (half_trace - root)
        return half_trace + root

    uniform = rate(0)
    mode = rate(wave_number**2)
    # Only opposite-signed coupling and unequal spreading let a nonzero wave outgrow the uniform mode.
    fastest = 0
    if b * c < 0 < min(diff_a, diff_b) and diff_a != diff_b:
        pull = (diff_a + diff_b) * sqrt(-b / diff_a * c / diff_b)
        sides = ((pull + sign * (a - d)) / (sign * (diff_a - diff_b)) for sign in (1, -1))
        fastest = max((square for square in sides if square > 0 and isfinite(square)), key=rate, default=0)
        if rate(fastest) <= uniform:
            fastest = 0
    return dict(uniform_rate=uniform, mode_rate=mode, unstable_mode=int(uniform < 0 < mode),
                fastest_wave_number=sqrt(fastest), fastest_rate=rate(fastest))


def sample(r):
    return dict(a=r.uniform(-3, 3), b=r.uniform(-3, 3), c=r.uniform(-3, 3), d=r.uniform(-3, 3), diff_a=r.uniform(0, 3),
                diff_b=r.uniform(0, 3), wave_number=r.uniform(0, 5))


def own_test():
    fields = dict(a=1, b=-2, c=2, d=-3)
    apart = [predict(**fields, diff_a=.1, diff_b=10, wave_number=k) for k in (0, .5, 1, 2, 5)]
    alike = [predict(**fields, diff_a=1, diff_b=1, wave_number=k)["mode_rate"] for k in (.5, 1, 2, 5)]
    return [
        shows("The uniform state alone is stable", apart[0]["uniform_rate"], "<", 0),
        shows("With one field spreading faster a band of waves grows", min(x["mode_rate"] for x in apart[1:4]), ">", 0),
        shows("Very short waves still die out", apart[4]["mode_rate"], "<", 0),
        shows("With both spreading alike no wave grows", max(alike), "<", 0),
    ]


def invariants():
    def uniform(x):
        return (predict(**x)["uniform_rate"],
                predict(**x | dict(diff_a=2 * x["diff_a"] + 1, diff_b=x["diff_b"] + 5))["uniform_rate"])

    def swapped(x):
        names = dict(a="d", b="c", c="b", d="a", diff_a="diff_b", diff_b="diff_a")
        there = predict(**x | {k: x[v] for k, v in names.items()})
        here = predict(**x)
        return here["mode_rate"] + here["fastest_rate"], there["mode_rate"] + there["fastest_rate"]

    def stretched(x):
        wide = predict(**x | dict(diff_a=9 * x["diff_a"], diff_b=9 * x["diff_b"], wave_number=x["wave_number"] / 3))
        here = predict(**x)
        return here["mode_rate"] + here["fastest_wave_number"], wide["mode_rate"] + 3 * wide["fastest_wave_number"]

    return [holds("Diffusion leaves the uniform mode unchanged", sample, uniform),
            holds("Renaming the two fields changes nothing", sample, swapped),
            holds("Nine times the spreading makes the same pattern three times as wide", sample, stretched)]


def decay_rate(low_wave, low_rate, high_wave, high_rate, wave_number):
    """Interpolate a relaxation rate when both fields spread equally. Rates are positive for decay."""
    if not (all(map(isfinite, (low_wave, low_rate, high_wave, high_rate, wave_number)))
            and 0 <= low_wave < high_wave and low_wave <= wave_number <= high_wave and 0 <= low_rate <= high_rate):
        raise ValueError("Give two distinct ordered wave numbers bracketing the target and nonnegative, nondecreasing rates.")
    # Equal spreading subtracts D k² from both eigenvalues. The anchors identify only the dominant rate.
    diffusion = (high_rate - low_rate) / (high_wave ** 2 - low_wave ** 2)
    uniform = diffusion * low_wave ** 2 - low_rate
    return -predict(uniform, 0, 0, uniform, diffusion, diffusion, wave_number)["mode_rate"]


def evidence():
    from statistics import mean

    data, errors = table("mode_rates"), {}
    for row in data["rows"]:
        points = row["points"]
        lo, hi = min(x for x, _ in points), max(x for x, _ in points)
        a, b = [mean(y for x, y in points if x == edge) for edge in (lo, hi)]
        pure = (lo * a + hi * b) / (lo ** 2 + hi ** 2)
        for x, rate in points:
            if x == lo or x == hi:
                continue
            estimate = decay_rate(sqrt(lo), a, sqrt(hi), b, sqrt(x))
            line = a + (b - a) * (sqrt(x) - sqrt(lo)) / (sqrt(hi) - sqrt(lo))
            nearest = a if x - lo < hi - x else b
            errors.setdefault(row["arxiv"], []).append(
                [100 * abs(guess - rate) for guess in (estimate, a, b, (a + b) / 2, nearest, line, pure * x)])
    return [versus(errors, rivals=["the coarsest mode", "the finest mode", "the mean of the endpoints",
                                   "the closer endpoint in squared wave number", "a line in wave number",
                                   "diffusion without uniform loss"],
                   unit="relaxation papers", error="% of the plotted scale", source=data["source"], locator=data["locator"],
                   scope="Use the two extreme wave numbers in each series to estimate the intermediate decay rates. "
                         "This tests the mode rate with equal spreading. Only four of eleven candidate systems qualified "
                         "for a separate test of spontaneous spacing, too few to judge.") | dict(cases="readings")]


def checks():
    return [
        compare("Uniform decay", predict(1, -2, 2, -3, 0.1, 10, 1)["uniform_rate"], -1,
                method="characteristic polynomial (λ+1)²"),
        compare("Spatial instability", predict(1, -2, 2, -3, 0.1, 10, 1)["unstable_mode"], 1,
                method="negative mode determinant −7.7 with stable uniform dynamics"),
        compare("Equal network mixing", predict(1, -2, 2, -3, 1, 1, 2)["mode_rate"], -5,
                method="Laplacian eigenvalue four shifts both roots down by four"),
        compare("Rotating decay", predict(-1, 1, -1, -1, 0, 0, 0)["mode_rate"], -1,
                method="complex conjugate roots −1 ± i"),
        compare("Fastest wave", predict(1, -2, 2, -3, .1, 10, 1)["fastest_rate"],
                max(predict(1, -2, 2, -3, .1, 10, i / 1000)["mode_rate"] for i in range(4000)), atol=1e-6,
                method="best of 4000 wave numbers"),
    ]
