"""Extremes and rare events."""

from math import expm1, log

from .. import numerics
from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Extremes and rare events",
    "native": "Track the largest of a fixed number of draws against a given threshold. Draws are independent, or large ones "
              "come in runs. The tail beyond the threshold sets how large the worst one is.",
    "relation": "If each draw exceeds the threshold with probability p and runs leave a share θ of independent draws, then "
                "Pr(max exceeds) = 1 − (1 − p)^(nθ). Beyond the threshold Pr(excess > y) = (1 + ξy/σ)^(−1/ξ), or exp(−y/σ) at "
                "ξ = 0.",
    "inputs": {"tail": "one-draw exceedance probability", "draws": "number of observations",
               "independent": "share θ of draws that count as independent",
               "excess_scale": "σ, typical excess beyond the threshold", "tail_shape": "ξ, above 0 for a heavy tail"},
    "outputs": {"exceedance": "probability at least one observation exceeds the threshold",
                "worst_excess": "excess of the largest draw beyond the threshold in half of all cases, 0 if it stays below"},
    "domain": "Probability in [0,1], integer draws from 1 to 1000000000, θ in (0,1], nonnegative scale and shape from −1 to 1. "
              "Identically distributed draws.",
    "example": {"tail": 0.001, "draws": 1000, "independent": 1, "excess_scale": 0, "tail_shape": 0},
    "transfers": [{
        "target": "Latency across parallel requests",
        "mapping": "A batch exceeds its time limit if any required request exceeds that limit.",
        "limit": "No retries, shared slowdowns or correlated requests. Tail probability must come "
                 "from an appropriate distribution.",
    }, {
        "target": "Heaviest rain in a season",
        "mapping": "Each day is a draw. The tail is the share of days above a level.",
        "limit": "Days in the same season and place. Wet seasons and slow storms bring heavy days in runs.",
    }],
    "sources": [
        "https://doi.org/10.1214/aos/1176343003",
        "https://www.itl.nist.gov/div898/handbook/eda/section3/eda366g.htm",
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


def validate(tail, draws, independent=1, excess_scale=0, tail_shape=0):
    if (not 0 <= tail <= 1 or not 1 <= draws <= 1_000_000_000 or int(draws) != draws or not 0 < independent <= 1
            or excess_scale < 0 or not -1 <= tail_shape <= 1):
        raise ValueError(SPEC["domain"])


@finite_inputs(SPEC)
def predict(tail, draws, independent=1, excess_scale=0, tail_shape=0):
    validate(tail, draws, independent, excess_scale, tail_shape)
    draws *= independent
    worst = 0
    # Tail probability of one draw at the level that the largest passes in half of all cases.
    level = -expm1(-log(2) / draws)
    if excess_scale and level < tail:
        beyond = log(tail / level)
        worst = excess_scale * (expm1(tail_shape * beyond) / tail_shape if tail_shape else beyond)
    return dict(exceedance=1 if tail == 1 else numerics.any_success(tail, draws), worst_excess=worst)


def sample(r):
    return dict(tail=r.choice([r.random(), r.uniform(0, .01)]), draws=r.randint(1, 5000), independent=r.choice([1, r.uniform(.1, 1)]),
                excess_scale=r.choice([0, r.uniform(0, 10)]), tail_shape=r.choice([0, r.uniform(-.5, .9)]))


def own_test():
    small, large = (predict(.01, n)["exceedance"] for n in (10, 100))
    runs = predict(.01, 100, independent=.25)["exceedance"]
    light, heavy = ([predict(.01, n, excess_scale=1, tail_shape=shape)["worst_excess"] for n in (1000, 10_000, 100_000)]
                    for shape in (0, .5))
    return [
        shows("Ten times the window follows from independent draws", large, "=", 1 - (1 - small) ** 10),
        shows("Maxima fall short of that if large draws come in runs", runs, "<", large),
        shows("With a light tail each tenfold of exposure adds the same amount", abs(light[2] - 2 * light[1] + light[0]), "<", .01),
        shows("With a heavy one it adds more each time", heavy[2] - heavy[1], ">", 2 * (heavy[1] - heavy[0])),
    ]


def invariants():
    def blocks(x):
        missed = [1 - predict(**x | dict(draws=n))["exceedance"] for n in (x["draws"], 7, x["draws"] + 7)]
        return missed[2], missed[1] * missed[0]

    def runs(x):
        return (predict(**x | dict(draws=4 * x["draws"], independent=x["independent"] / 4))["exceedance"],
                predict(**x)["exceedance"])

    def halfway(x):
        x = x | dict(excess_scale=2, tail=x["tail"] / 2 + .2)
        shape, excess = x["tail_shape"], predict(**x)["worst_excess"]
        beyond = (1 + shape * excess / 2) ** (-1 / shape) if shape else 2.718281828459045 ** (-excess / 2)
        return predict(**x | dict(tail=x["tail"] * beyond))["exceedance"], max(.5, predict(**x)["exceedance"]) if not excess else .5

    return [holds("Blocks of draws can be taken in any order", sample, blocks),
            holds("Runs of four make a window worth a quarter of its draws", sample, runs),
            holds("Half of all maxima pass the stated worst excess", lambda r: sample(r) | dict(draws=r.randint(20, 5000), independent=1),
                  halfway)]


def evidence():
    """Rain at one station per country. A level passed on one day in a hundred, and the wettest of 10, 30 and 90 later days."""
    errors, data = {}, table("rain")
    separate = "independent days"
    shares = {}
    for row in data["rows"]:
        for size, n, seen in row["later_windows"] or ():
            shares.setdefault(size, {})[row["station"]] = seen / n
    for row in data["rows"]:
        if row["later_windows"]:
            days, above = row["first_days"]
            errors[row["station"]] = [[100 * abs(guess - seen / n) for guess in (
                predict(above / days, size, independent=.84)["exceedance"], predict(above / days, size)["exceedance"],
                min(1, size * above / days), usual(shares[size], row["station"]))]
                for size, n, seen in row["later_windows"]]
    return [versus(errors, rivals=[separate, "a risk in proportion to the days", "the usual share at other stations"],
                   variants={"lens": dict(independent=.84), separate: dict(independent=1)}, unit="weather stations",
                   error="points off the share of windows", source=data["source"], locator=data["locator"],
                   gives="exceedance", times=(.01,),
                   scope="Share of windows whose wettest day passes the level. Heavy days come in runs. Development stations "
                         "set the effective number of independent draws at 84 % of the days.")]


def checks():
    return [
        compare("Two independent draws", predict(0.5, 2)["exceedance"], 0.75,
                method="three of four configurations contain an exceedance"),
        compare("Impossible event", predict(0, 1000)["exceedance"], 0,
                method="empty tail"),
        compare("Batch deadline", predict(0.1, 3)["exceedance"], 0.271,
                method="exactly one, two or three misses contribute 0.243, 0.027 and 0.001"),
        compare("Typical worst of many light-tailed draws", predict(.01, 1_000_000, excess_scale=3)["worst_excess"],
                3 * log(10_000 / log(2)), atol=1e-5, method="Gumbel limit of the largest of many draws"),
    ]
