"""Available work."""

from functools import lru_cache
from math import isfinite, sqrt
from statistics import mean
from typing import NamedTuple

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Available work",
    "native": "Heat flows from a hot place to a cold one. Part of it can be turned into work on the way, and work can push heat back up. "
              "The two temperatures alone set how much.",
    "relation": "W = share × Q(1−Tc/Th). At full share no entropy is made. An engine run for the most power, with equal losses to both "
                "sides, gets near 1−√(Tc/Th). Run backward, each unit of work delivers share × Th/(Th−Tc) units of heat.",
    "inputs": {
        "hot_K": "K",
        "cold_K": "K",
        "heat_J": "J taken from the hot side",
        "share": "share of the limit that is reached",
    },
    "outputs": {"work_J": "J", "limit": "largest share of the heat that can become work",
                "at_full_power": "share of the heat that becomes work at the most power, with equal losses",
                "entropy_J_K": "J/K made by the engine", "heat_per_work": "J of heat delivered per J of work, run backward"},
    "domain": "Two large reservoirs at fixed temperatures, hot above cold above 0 K. Heat at least 0, share in [0,1].",
    "example": {"hot_K": 600, "cold_K": 300, "heat_J": 1000, "share": 1},
    "transfers": [{
        "target": "Heat pump at a higher water temperature",
        "mapping": "Use a hot side 3 K above water and a cold side 3 K below air. Multiply the reference share by "
                   "1 − 0.003 times the temperature lift in kelvins. Infer the reference share from a cooler water test.",
        "limit": "An empirical correction from the four pairs of heat pump tests, with the same air temperature in each pair.",
    }, {
        "target": "Warm water from a data center",
        "mapping": "The hot side is the cooling water, the cold side outside air. Compare selling heat with making power from it.",
        "limit": "The limit is for fixed temperatures. Water that cools as it gives off heat yields less.",
    }],
    "sources": [
        "https://openstax.org/books/university-physics-volume-2/pages/4-5-the-carnot-cycle",
        "https://doi.org/10.1119/1.10023",
        "https://arxiv.org/abs/1008.2464",
        "https://www.diva-portal.org/smash/get/diva2%3A1312951/FULLTEXT01.pdf#page=30",
        "https://www.chiltrix.com/miscellaneous/App-B-Teknical-SCOP-NEF-EN14825.pdf#page=7",
    ],
}


@finite_inputs(SPEC)
def predict(hot_K, cold_K, heat_J, share):
    if not 0 < cold_K < hot_K or heat_J < 0 or not 0 <= share <= 1:
        raise ValueError(SPEC["domain"])
    limit = (hot_K - cold_K) / hot_K
    work = share * limit * heat_J
    # Heat given up over the cold temperature, minus heat taken over the hot one.
    return dict(work_J=work, limit=limit, at_full_power=1 - sqrt(cold_K / hot_K),
                entropy_J_K=heat_J * (1 - share) * limit / cold_K, heat_per_work=share / limit)


def sample(r):
    cold = r.uniform(200, 400)
    return dict(hot_K=cold * r.uniform(1.02, 4), cold_K=cold, heat_J=r.uniform(1, 1000), share=r.uniform(.05, 1))


def own_test():
    near, far = predict(330, 300, 1000, 1), predict(600, 300, 1000, 1)
    return [
        shows("A larger gap in temperature gives more work from the same heat", far["work_J"], ">", near["work_J"]),
        shows("It also makes pushing heat back cost more", far["heat_per_work"], "<", near["heat_per_work"]),
        shows("At the limit no entropy is made", far["entropy_J_K"], "=", 0),
        shows("Short of it some is", predict(600, 300, 1000, .5)["entropy_J_K"], ">", 0),
    ]


def invariants():
    def both(x):
        y, z = predict(**x), predict(**x | dict(hot_K=3 * x["hot_K"], cold_K=3 * x["cold_K"]))
        return y["work_J"] + y["at_full_power"], z["work_J"] + z["at_full_power"]

    def entropy(x):
        y = predict(**x)
        return y["entropy_J_K"], (x["heat_J"] - y["work_J"]) / x["cold_K"] - x["heat_J"] / x["hot_K"]

    def round_trip(x):
        y = predict(**x | dict(share=1))
        return y["work_J"] * y["heat_per_work"], x["heat_J"]

    def two_stages(x):
        middle = (x["hot_K"] * x["cold_K"]) ** .5
        first = predict(x["hot_K"], middle, x["heat_J"], 1)["work_J"]
        second = predict(middle, x["cold_K"], x["heat_J"] - first, 1)["work_J"]
        return first + second, predict(**x | dict(share=1))["work_J"]

    def full_power(x):
        # Either of two engines in a row, at the geometric middle, has the efficiency found at full power.
        middle = (x["hot_K"] * x["cold_K"]) ** .5
        return predict(**x)["at_full_power"], predict(x["hot_K"], middle, 1, 1)["limit"]

    return [holds("Only the ratio of the two temperatures matters", sample, both),
            holds("Heat and work balance, and entropy never falls", sample, entropy),
            holds("The best engine drives the best pump back to the start", sample, round_trip),
            holds("Two best engines in a row do as much as one", sample, two_stages),
            holds("Full power is one of two equal stages", sample, full_power)]


OUTSIDE, COOL, WARM = (-7, 2, 7, 12), (34, 30, 27, 24), (52, 42, 36, 30)


def _pumped(water, outside, share):
    return predict(water + 273.15, outside + 273.15, 0, share)["heat_per_work"]


# Hours by outdoor temperature in the average heating season, −10 to +15 °C.
_HOURS = (1, 25, 23, 24, 27, 68, 91, 89, 165, 173, 240, 280, 320, 357, 356, 303, 330, 326, 348, 335, 315, 215,
          169, 151, 105, 74)


class PumpTest(NamedTuple):
    """Average climate test at OUTSIDE, in °C and kW. The last two records give (air temperature, output, COP)."""
    cop: tuple
    seasonal: float
    design: float
    capacity: tuple
    cycling: tuple
    bivalent: tuple
    limit: tuple


def _balance(test, j, guess):
    """Electric work per unit of seasonal heat above the rating and its sensitivity to the missing COP."""
    import numpy as np

    weather = np.arange(-10, 16)
    # Heating demand drops to zero at 16 °C. Cycling reduces COP below full output.
    load = (16 - weather) / 26
    ratio = np.minimum(1, (16 - np.array(OUTSIDE)) * test.design / (26 * np.array(test.capacity)))
    part = ratio / (1 - np.array(test.cycling) * (1 - ratio))
    cop = [guess if i == j else v for i, v in enumerate(test.cop)]
    anchors = {t: (test.capacity[i], cop[i] * part[i], part[i] if i == j else 0) for i, t in enumerate(OUTSIDE)}
    # Ordering matters. A bivalent or limit test can repeat the very reading being reconstructed.
    for t, power, value in (test.bivalent, test.limit):
        anchors.setdefault(t, (power, value, 0))
    air = sorted(anchors)
    power, efficiency, change = np.array([anchors[t] for t in air]).T

    def interpolate(values):
        curve = np.interp(weather, air, values)
        curve[-3:] += np.arange(1, 4) * (values[-1] - values[-2]) / 5
        return curve

    fraction = np.where(weather < test.bivalent[0], np.minimum(1, interpolate(power) / (load * test.design)), 1.)
    fraction[weather < test.limit[0]] = 0
    heat = load * _HOURS
    cop = np.maximum(1, interpolate(efficiency))
    # Resistance heating meets the shortfall. Ignore auxiliary electricity on both settings.
    work = heat @ (1 - fraction + fraction / cop) / heat.sum()
    slope = heat @ (fraction * interpolate(change) / cop**2) / heat.sum()
    return work - 1 / test.seasonal, slope, part


def _pump_inputs(cool, warm, j):
    """Use only the three known points on the warm curve."""
    air = OUTSIDE[j]

    def reference(water):
        return _pumped(water + 3, air - 3, 1 - .003 * (water - air + 6))

    prior = cool.cop[j] * reference(WARM[j]) / reference(COOL[j])
    cold, _, a = _balance(cool, j, cool.cop[j])
    hot, slope, b = _balance(warm, j, prior)
    # One relative correction toward the same unaccounted electricity as in the cooler test.
    # Bound it when the missing temperature carries little weight in the season.
    step = max(-.4, min(.4, (hot - cold) / (prior * max(.001, slope))))
    known = [*cool.cop, *(v for i, v in enumerate(warm.cop) if i != j), cool.seasonal, warm.seasonal]

    def extra(test):
        t, power, value = test.bivalent
        low, bottom, other = test.limit
        return [16 - t, 16 - low, power / test.design, test.seasonal if t in (air, low) else value,
                bottom / test.design, test.seasonal if low == air else other]

    loads = [output / test.design for test in (cool, warm) for output in test.capacity]
    return [*known, *a, *b], step, [*extra(cool), *extra(warm), *loads]


def _fit(x, y, weights):
    """Four reweightings limit the influence of a reading far off the fitted curve."""
    import numpy as np

    def fit(w):
        return np.linalg.lstsq(x.T @ (w[:, None] * x), x.T @ (w * y), rcond=None)[0]

    coeff = fit(weights)
    for _ in range(4):
        miss = abs(x @ coeff - y)
        coeff = fit(weights / np.maximum(miss, max(1e-12, .25 * np.median(miss))))
    return coeff


def _samples(rows, j):
    import numpy as np

    profiles, counts, makers, targets, weights = [], [], [], [], []
    for i, row in enumerate(rows):
        for count, cool, warm in row["tests"]:
            profiles.append(_pump_inputs(PumpTest(*cool), PumpTest(*warm), j))
            counts.append(count)
            makers.append(i)
            targets.append(warm[0][j])
            weights.append(1 / row["models"])
    x, step, extra = map(np.array, zip(*profiles))
    design = np.c_[np.ones(len(x)), np.log(x), step]
    return design, x, extra, np.array(makers), np.array(counts), np.array(targets), np.array(weights)


@lru_cache(maxsize=4)
def _coefficients(j):
    import numpy as np

    rows = [r for r in table("pumps")["rows"] if not held_back(r["maker"])]
    x, _, _, _, count, y, weight = _samples(rows, j)
    idx = np.repeat(np.arange(len(y)), count)
    return _fit(x[idx], np.log(y[idx]), weight[idx])


def missing_cop(cool, warm):
    """Reconstruct one missing warm COP from two PumpTests. Put None at the absent point in warm.cop."""
    import numpy as np

    if len(cool.cop) != 4 or None in cool.cop or len(warm.cop) != 4 or list(warm.cop).count(None) != 1:
        raise ValueError("Supply four cool readings and one gap in four warm readings")
    for test in (cool, warm):
        if (len(test.capacity) != 4 or len(test.cycling) != 4 or len(test.bivalent) != 3 or len(test.limit) != 3
                or not -28 <= test.limit[0] <= test.bivalent[0] <= 2 or test.limit[0] > -7
                or not all(0 < c <= 1 for c in test.cycling)):
            raise ValueError("Use four average-climate outputs and cycling coefficients with two cold-weather tests")
        values = [test.design, test.seasonal, *test.capacity, *test.bivalent[1:], *test.limit[1:],
                  *(v for v in test.cop if v is not None)]
        if not all(isfinite(v) and v > 0 for v in values):
            raise ValueError("Heat output and COP must be positive finite numbers")
    j = list(warm.cop).index(None)
    x, step, _ = _pump_inputs(cool, warm, j)
    return float(np.exp(np.r_[1, np.log(x), step] @ _coefficients(j)))


def _reconstruct(rows, j):
    """Hold out entire makers. Predict each model separately, then take the same median as the original test."""
    import numpy as np

    x, plain, extra, maker, count, y, weight = _samples(rows, j)
    dev = np.array([not held_back(row["maker"]) for row in rows])
    features = np.c_[plain, extra[:, :12]]
    loads = np.c_[plain[:, :9], extra[:, 12:]]
    designs = [(x, np.log(y), np.exp), (x[:, :-1], np.log(y), np.exp),
               (np.c_[np.ones(len(y)), np.log(features)], np.log(y), np.exp),
               (np.c_[np.ones(len(y)), np.log(loads)], np.log(y), np.exp),
               (np.c_[np.ones(len(y)), plain], y, lambda v: v)]
    for columns in (features, plain, plain[:, :9]):
        designs.append((np.c_[np.ones(len(y)), 1 / columns], 1 / y, lambda v: 1 / np.maximum(.03, v)))
    results = np.empty((len(x), len(designs) + 1))
    for omit in [-1, *np.flatnonzero(dev)]:
        test = ~dev[maker] if omit < 0 else maker == omit
        fit = dev[maker] & ~test
        train = np.repeat(np.flatnonzero(fit), count[fit])
        for col, (matrix, response, invert) in enumerate(designs):
            coeff = _fit(matrix[train], response[train], weight[train])
            results[test, col] = invert(matrix[test] @ coeff)
        # Closest other test on the seven available log COPs.
        for row in np.flatnonzero(test):
            dist = ((x[train, 1:8] - x[row, 1:8])**2).sum(axis=1)
            results[row, -1] = np.median(y[train[dist == dist.min()]])
    return [np.median(np.repeat(results[maker == i], count[maker == i], axis=0), axis=0) for i in range(len(rows))]


def evidence():
    """Reconstruct each missing warm test in turn. Keep the cooler-only estimate for direct calibration."""
    pumps, plants = table("pumps"), table("plants")
    errors = {}
    ratios = {row["maker"]: [after / before for before, after in zip(row["cop_cool_water"], row["cop_warm_water"])]
            for row in pumps["rows"]}
    drop = {maker: mean(values) for maker, values in ratios.items()}
    weather = [dict(zip(ratios, values)) for values in zip(*ratios.values())]
    constant = "a constant share of the external temperature limit"

    def delivered(water, outside, share):
        # The fluid runs 3 K beyond either reservoir. Each kelvin of lift costs 0.003 of the reference share.
        lift = water - outside + 6
        return _pumped(water + 3, outside - 3, share * (1 - .003 * lift))

    estimated = zip(*(_reconstruct(pumps["rows"], j) for j in range(4)))
    for row, tests in zip(pumps["rows"], estimated, strict=True):
        maker = row["maker"]
        errors[maker] = []
        for out, cool, warm, before, after, local, recovered in zip(
                OUTSIDE, COOL, WARM, row["cop_cool_water"], row["cop_warm_water"], weather, tests):
            share = min(1, before / _pumped(cool, out, 1))
            fitted = min(1, before / delivered(cool, out, 1))
            errors[maker].append([100 * abs(guess / after - 1)
                                  for guess in (*recovered, delivered(warm, out, fitted), _pumped(warm, out, share), before,
                                                before * usual(drop, maker), before * usual(local, maker))])
    found = {row["plant"]: (row["hot_K"], row["cold_K"], row["efficiency"]) for row in plants["rows"]}
    made = {}
    for name, (hot, cold, efficiency) in found.items():
        others = [v for other, v in found.items() if other != name and not held_back(other)]
        share = mean(e / predict(h, c, 1, 1)["limit"] for h, c, e in others)
        guesses = predict(hot, cold, 1, share)["work_J"], mean(e for *_, e in others)
        made[name] = [[100 * abs(guess - efficiency) for guess in guesses]]
    direct = "the cooler test with a loss for each kelvin of lift"
    return [
        versus(errors, rivals=["the same fit without the seasonal work balance", "a log fit including the two cold tests",
                               "a log fit with relative heat outputs", "a linear fit with cycling losses",
                               "recovering one missing test from seasonal ratings by fitting work directly",
                               "a fit to work with cycling losses",
                               "a fit to work from the seven readings and two ratings", "the nearest measured curve",
                               direct, constant, "the same heat per unit of work at any temperature", "the usual drop of other makers",
                               "the usual drop at the same outside temperature"],
               unit="makers of heat pumps", error="% off the heat delivered", source=pumps["source"], locator=pumps["locator"],
               gives="heat_per_work", variants={direct: {}},
               scope="Reconstruct one missing warm test from the cool curve, the other warm readings and both seasonal "
                     "ratings. These ratings already summarize the missing point. Compare maker medians after estimating "
                     "each model. Brands can share machines. The range on heat_per_work still uses the cooler test alone."),
        versus(made, rivals=["the same efficiency in every plant"], unit="power plants", error="points of efficiency off",
               source=plants["source"], locator=plants["locator"], gives="work_J", times=(.01, "heat_J"),
               scope="Each plant from the others. They are of several kinds, and the observed efficiencies were known before this test was set up."),
    ]


def checks():
    return [
        compare("Half the heat", predict(600, 300, 1000, 1)["work_J"], 500, method="a cold side at half the temperature takes half"),
        compare("Full power", predict(400, 100, 1, 1)["at_full_power"], .5, method="the root of a quarter"),
        compare("Entropy of plain flow", predict(400, 200, 800, 0)["entropy_J_K"], 2, method="800/200 received less 800/400 given"),
        compare("A heat pump", predict(300, 270, 0, .5)["heat_per_work"], 5, method="half of 300/30"),
        compare("Share of the limit", predict(500, 300, 1, .3)["limit"], .4, method="two hundred of five hundred"),
    ]
