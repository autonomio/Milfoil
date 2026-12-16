"""Continuous selection between two strategies under random matching."""

from math import ceil, exp, log
from statistics import mean, median

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Competition and selection",
    "native": "Two strategies compete in a well-mixed population without mutation or drift.",
    "relation": "For A frequency x, dx/dt = x (1 - x) [x gap_vs_A + (1 - x) gap_vs_B].",
    "inputs": {"initial_A": "initial fraction using A (dimensionless)",
               "gap_vs_A": "payoff of A minus B against A, per generation",
               "gap_vs_B": "payoff of A minus B against B, per generation",
               "generations": "elapsed generations (continuous)"},
    "outputs": {"frequency_A": "final fraction using A (dimensionless)"},
    "domain": "Initial fraction in [0, 1]. Nonnegative time. Each absolute payoff gap times time at most 24.",
    "example": {"initial_A": 0.25, "gap_vs_A": -1, "gap_vs_B": 1, "generations": 2},
    "transfers": [
        {"target": "Route choice",
         "mapping": "x is route A's traffic share. Gaps are cost B minus cost A times the switching rate "
                    "when everyone uses A or B respectively. Time counts adjustment periods.",
         "limit": "Model only. Two routes, fixed demand, affine costs and no exploration of unused routes."},
        {"target": "Virus variants",
         "mapping": "A is the new variant among all sequenced cases. Both gaps equal its advantage per week.",
         "limit": "Steady advantage over a mix of older variants. Imports and changing immunity shift it."},
    ],
    "sources": ["https://doi.org/10.1016/0025-5564(78)90077-9", "https://doi.org/10.1109/OJCSYS.2024.3397270"],
}


@finite_inputs(SPEC)
def predict(initial_A, gap_vs_A, gap_vs_B, generations):
    a, b = gap_vs_A * generations, gap_vs_B * generations
    scale = max(abs(a), abs(b))
    if not 0 <= initial_A <= 1 or generations < 0 or scale > 24:
        raise ValueError(SPEC["domain"])
    if initial_A in (0, 1) or scale == 0:
        return {"frequency_A": initial_A}

    # Integrate the change in log odds to preserve the frequency bounds.
    def share(z):
        weight = initial_A * exp(z)
        return weight / (weight + (1 - initial_A))

    steps = ceil(256 * scale)

    def step(z):
        x = share(z)
        return (a * x + b * (1 - x)) / steps

    z = 0.0
    for _ in range(steps):
        k1 = step(z)
        k2 = step(z + k1 / 2)
        k3 = step(z + k2 / 2)
        k4 = step(z + k3)
        z += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return {"frequency_A": share(z)}


def sample(r):
    return dict(initial_A=r.random(), gap_vs_A=r.uniform(-2, 2), gap_vs_B=r.uniform(-2, 2), generations=r.uniform(0, 5))


def own_test():
    def after(against_a, against_b, start=.3, time=6):
        return predict(start, against_a, against_b, time)["frequency_A"]

    up, down = after(.4, .4), after(-.4, -.4)
    return [
        shows("With the advantage A gains", up, ">", .3),
        shows("With the advantage reversed it loses from the same start", down, "<", .3),
        shows("A reversed advantage takes back exactly what was won", after(-.4, -.4, start=up), "=", .3),
        shows("When being rare pays, both stay", abs(after(-1, 1, .02, 20) - .5), "<", 1e-3),
    ]


def invariants():
    def pure(x):
        return predict(**x | dict(initial_A=0))["frequency_A"] + 2 * predict(**x | dict(initial_A=1))["frequency_A"], 2

    def renamed(x):
        other = predict(1 - x["initial_A"], -x["gap_vs_B"], -x["gap_vs_A"], x["generations"])
        return predict(**x)["frequency_A"] + other["frequency_A"], 1

    def faster(x):
        halved = {k: x[k] / 2 for k in ("gap_vs_A", "gap_vs_B")}
        return predict(**x)["frequency_A"], predict(**x | halved | dict(generations=2 * x["generations"]))["frequency_A"]

    return [holds("Pure strategies are absorbing", sample, pure),
            holds("Renaming the strategies changes nothing", sample, renamed),
            holds("Half the advantage takes twice the time", sample, faster)]


def evidence():
    """New virus variants in Europe. Four weeks of shares forecast the next five."""
    def trend(y):
        # Weeks 0 to 3.
        slope = sum((i - 1.5) * v for i, v in enumerate(y)) / 5
        return slope, mean(y) + 1.5 * slope

    errors, data = {}, table("variants")
    known = [(row["country"], *wave) for row in data["rows"] if not held_back(row["country"]) for wave in row["waves"]]
    for row in data["rows"]:
        country, errors[row["country"]] = row["country"], []
        for wave, shares, later in row["waves"]:
            gap, start = trend([log(s / (1 - s)) for s in shares])
            slope, last = trend(shares)
            for weeks, seen in later:
                curve = predict(1 / (1 + exp(-start)), gap, gap, weeks)["frequency_A"]
                elsewhere = median(share for place, other, _, path in known if place != country and other != wave
                                   for week, share in path if week == weeks)
                errors[country].append([100 * abs(guess - seen) for guess in (
                    curve, min(1, max(0, last + slope * weeks)), shares[-1], elsewhere)])
    return [versus(errors, rivals=["a share that rises in a straight line", "the last share held",
                                   "the usual path of other waves elsewhere"], unit="European countries' virus variants",
                   error="points off the share", source=data["source"], locator=data["locator"], gives="frequency_A", times=(.01,),
                   scope="Five waves of one virus, so countries are not fully independent. Each variant was picked because it won.")]


def checks():
    from . import growth

    return [
        compare("Rare strategy advantage", predict(0.25, -1, 1, log(5))["frequency_A"], 0.375,
                method="For y = 1 - 2x, y²/(1 - y²) decays from 1/3 to 1/15"),
        compare("Constant advantage", predict(0.3, 0.4, 0.4, 6)["frequency_A"],
                growth.predict(30, 100, 0.4, 6)["saturation"], method="Closed-form logistic growth"),
        compare("Route A share with costs 1 + 2x and 2 - x", predict(0.5, -2, 1, log(12) / 2)["frequency_A"],
                0.4, method="At unit switching rate, separation gives x²(1 - x)/(3x - 1)³ = exp(2t)"),
    ]
