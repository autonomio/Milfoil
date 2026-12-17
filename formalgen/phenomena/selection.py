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


def _spectral_inputs(upper, lower, middle):
    from math import isfinite

    # Compare samples at 380 and 412 nm to the same 490 nm reference.
    p, a, b, c = upper
    q, d, e, f = lower
    z, g, h = middle
    if not all(map(isfinite, [p, a, b, c, q, d, e, f, z, g, h])) or not 0 <= p < z < q or min(a, b, c, d, e, f, g, h) <= 0:
        raise ValueError("Supply finite positive spectral readings, with the missing point strictly between the endpoints.")
    t = (z - p) / (q - p)
    first, last = log(a) - log(c), log(d) - log(f)
    above, below, here = log(b) - log(c), log(e) - log(f), log(g) - log(h)
    bend = here - ((1 - t) * above + t * below)
    gap = t * (last - first) + (490 - 380) / (490 - 412) * bend
    return 1 / (1 + c / a), gap, t, bend


def spectral_share(upper, lower, middle):
    """Estimate 380 nm's share of two readings at 380 and 490 nm inside a profile.

    Endpoints give pressure and irradiance at 380, 412 and 490 nm in order. At the middle pressure
    give only 412 and 490 nm. Use nonnegative pressure. Scale the deviation from a constant attenuation difference at 412 nm
    by the ratio of wavelength spans. Use the resulting integrated advantage over one interval.
    """
    initial, gap, _, _ = _spectral_inputs(upper, lower, middle)
    return predict(initial, gap, gap, 1)["frequency_A"]


def _intervals(row):
    points = row["readings"]
    for end in (2, 4, 6):
        if points[end] is not None and min(points[end][1:]) >= .001:
            for j in range(1, end):
                if points[j] is not None:
                    yield end, j, points[0], points[end], points[j]


def _spectra(rows):
    typical = {}
    for row in rows:
        key = row["float"]
        if not held_back(key):
            for end, j, _, _, (_, a, _, b) in _intervals(row):
                typical.setdefault((end, j), {}).setdefault(key, []).append(a / (a + b))
    medians = {pair: {key: median(group) for key, group in values.items()} for pair, values in typical.items()}

    errors = {}
    for row in rows:
        key = row["float"]
        for end, j, upper, lower, (z, actual, violet, blue) in _intervals(row):
            middle = z, violet, blue
            estimate = spectral_share(upper, lower, middle)
            x, gap, t, bend = _spectral_inputs(upper, lower, middle)
            _, a, b, c = upper
            _, d, e, f = lower
            y = d / (d + f)
            start, finish, observed = b / (b + c), e / (e + f), violet / (violet + blue)
            initial = log(a / c)
            delta = log(d / f) - initial
            base = 1 / (1 + exp(-initial - t * delta))
            move = gap * x * (1 - x)
            other = median(v for name, v in medians[end, j].items() if name != key)
            line = x + t * (y - x)
            geometric = x ** (1 - t) * y ** t
            shift = observed - ((1 - t) * start + t * finish)
            factor = observed / (start ** (1 - t) * finish ** t)
            marker = log(e / f) - log(b / c)
            fraction = min(1, max(0, t + bend / marker)) if marker else t
            guesses = [
                estimate, line, x, other, base, y, observed, geometric,
                1 / (1 + exp(-initial - t * delta - bend)),
                1 / (1 + exp(-initial - t * delta - 2 * bend)),
                1 / (1 + exp(-initial - fraction * delta)),
                base + base * (1 - base) * (gap - t * delta),
                x + move, x + move * (1 + (.5 - x) * gap),
                x + move * (1 + (.5 - x) * gap + (1 / 6 - x * (1 - x)) * gap ** 2),
                x * exp(gap),
            ]
            for scale in _SCALES:
                guesses.extend((line + scale * shift, geometric * factor ** scale, geometric * exp(scale * bend)))
            found = actual / (actual + blue)
            errors.setdefault(key, []).append([100 * abs(min(1, max(0, v)) - found) for v in guesses])
    return errors


_SCALES = (.75, 1, 1.25, 110 / 78, 1.5, 1.75, 2)


def evidence():
    """Test changes in relative share across two settings. Keep the original forecasts unchanged."""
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
    profiles = table("spectral_shares")
    direct = "a constant advantage between the endpoints"
    extra = [direct, "the final share", "the violet share", "geometric interpolation of the share",
             "the violet correction at face value", "twice the violet correction", "progress along the violet profile",
             "a linear correction to the constant-advantage share", "a first-order share change",
             "a second-order share change", "a third-order share change", "exponential change in share"]
    for scale in _SCALES:
        extra.extend(f"{label} at {scale:.3g}" for label in ("additive share correction", "multiplicative share correction",
                                                           "exponential correction to geometric interpolation"))
    # The original series have no intervening wavelength. Every guess needing it keeps the original prediction.
    combined = _spectra(profiles["rows"])
    for country, cases in errors.items():
        combined[country] = [case + [case[0]] * len(extra) for case in cases]
    return [versus(combined, rivals=["a straight line in share", "the last share held", "a typical share elsewhere", *extra],
                   unit="floats and countries", error="points off the share", source=profiles["source"],
                   locator=profiles["locator"] + " " + data["source"] + ". " + data["locator"],
                   gives="frequency_A", times=(.01,), variants={direct: {}},
                   scope="The gain needs two endpoints and the intervening 412 and 490 nm readings. A float can supply "
                         "several profiles and overlapping intervals. Raw readings include unverified values. The direct "
                         "range combines both settings without the spectral correction. The original five waves alone "
                         "remain inconclusive. Countries can share waves and each variant was picked because it won.")]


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
