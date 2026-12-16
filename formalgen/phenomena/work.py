"""Available work."""

from math import sqrt
from statistics import mean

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


def evidence():
    """Compare two water temperatures at fixed weather. Fit one pump efficiency from the cooler test."""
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

    for row in pumps["rows"]:
        maker = row["maker"]
        errors[maker] = []
        for out, cool, warm, before, after, local in zip(OUTSIDE, COOL, WARM, row["cop_cool_water"], row["cop_warm_water"], weather):
            share = min(1, before / _pumped(cool, out, 1))
            fitted = min(1, before / delivered(cool, out, 1))
            errors[maker].append([100 * abs(guess / after - 1)
                                  for guess in (delivered(warm, out, fitted), _pumped(warm, out, share), before,
                                                before * usual(drop, maker), before * usual(local, maker))])
    found = {row["plant"]: (row["hot_K"], row["cold_K"], row["efficiency"]) for row in plants["rows"]}
    made = {}
    for name, (hot, cold, efficiency) in found.items():
        others = [v for other, v in found.items() if other != name and not held_back(other)]
        share = mean(e / predict(h, c, 1, 1)["limit"] for h, c, e in others)
        guesses = predict(hot, cold, 1, share)["work_J"], mean(e for *_, e in others)
        made[name] = [[100 * abs(guess - efficiency) for guess in guesses]]
    return [
        versus(errors, rivals=[constant, "the same heat per unit of work at any temperature", "the usual drop of other makers",
                               "the usual drop at the same outside temperature"],
               unit="makers of heat pumps", error="% off the heat delivered", source=pumps["source"], locator=pumps["locator"],
               gives="heat_per_work",
               scope="Warm water from a cooler test in the same air. Development makers set 3 K per heat exchanger and a "
                     "fractional loss of 0.003 per kelvin of lift. Makers selling each other's machines count separately."),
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
