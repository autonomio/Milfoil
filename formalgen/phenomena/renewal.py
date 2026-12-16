"""Event timing and renewal."""

from .. import numerics
from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Event timing and renewal",
    "native": "Time between renewals follows a Weibull law. Condition on survival to the current age.",
    "relation": "Pr(event in next h given age a) = 1 − exp((a/s)^k − ((a+h)/s)^k).",
    "inputs": {
        "age": "s since last event",
        "horizon": "s",
        "scale": "s Weibull scale",
        "shape": "dimensionless Weibull shape",
    },
    "outputs": {"event": "probability of at least one event during horizon"},
    "domain": "Age and horizon between 0 and one million scale units, positive scale and shape from "
              "0.1 to 10. Independent intervals.",
    "example": {"age": 4, "horizon": 2, "scale": 10, "shape": 2},
    "transfers": [{
        "target": "Return to practice after a lapse",
        "mapping": "Start the clock at the lapse. Given no return so far, compare the chance of returning in the next "
                   "day at different ages of the lapse. Supply all times in seconds.",
        "limit": "Comparable independent spells under unchanged support. Retain unfinished spells as censored when fitting. "
                 "Use switching for linked practice opportunities instead of elapsed time.",
    }, {
        "target": "Waiting for equipment replacement",
        "mapping": "Time since installation becomes age, and an event means replacement.",
        "limit": "Identically distributed lifetimes after full renewal. Repairs that retain age need "
                 "a different rule.",
    }],
    "sources": [
        "https://www.itl.nist.gov/div898/handbook/apr/section1/apr162.htm?trk=article-ssr-frontend-pulse_little-text-block",
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


def validate(age, horizon, scale, shape):
    if scale <= 0 or min(age, horizon) < 0 or max(age, horizon) / scale > 1e6 or not 0.1 <= shape <= 10:
        raise ValueError(SPEC["domain"])


@finite_inputs(SPEC)
def predict(age, horizon, scale, shape):
    validate(age, horizon, scale, shape)
    if shape == 1:
        probability = numerics.memoryless(horizon, scale)
    elif horizon >= age:
        probability = numerics.wide_window(age, horizon, scale, shape)
    else:
        probability = numerics.short_window(age, horizon, scale, shape)
    return dict(event=probability)


def sample(r):
    scale = r.uniform(.5, 20)
    return dict(age=scale * r.choice([0, r.uniform(0, 3)]), horizon=scale * r.uniform(0, 3), scale=scale, shape=r.uniform(.2, 5))


def own_test():
    def young_old(shape):
        return [predict(age, 1, 10, shape)["event"] for age in (1, 15)]

    worn, steady, settled = map(young_old, (3, 1, .5))
    return [
        shows("Things that wear fail more as they age", worn[1], ">", worn[0]),
        shows("Things that only break by chance do not", steady[1], "=", steady[0]),
        shows("Things with early faults fail less", settled[1], "<", settled[0]),
    ]


def invariants():
    def start(x):
        return 1 - predict(**x | dict(horizon=0))["event"], 1

    def chained(x):
        first, rest = predict(**x), predict(**x | dict(age=x["age"] + x["horizon"], horizon=x["scale"]))
        return 1 - predict(**x | dict(horizon=x["horizon"] + x["scale"]))["event"], (1 - first["event"]) * (1 - rest["event"])

    def unit(x):
        return predict(**x)["event"], predict(**x | {k: 60 * x[k] for k in ("age", "horizon", "scale")})["event"]

    return [holds("Conditional survival is one at zero horizon", sample, start),
            holds("Surviving two stretches is surviving the first and then the second", sample, chained),
            holds("Measuring every time in another unit changes no chance", sample, unit)]


def _fit(ages, counts, shapes):
    """Most likely scale and shape given cases at risk and events per age, over a fine grid."""
    import numpy as np

    risk, events = np.array(counts, float).T
    last, marks = ages[-1], np.array(ages) / ages[-1]
    # Cumulative hazard at the last age replaces the scale, so one grid suits every shape.
    total = np.geomspace(1e-3, 100, 700)
    best = None
    for shape in shapes:
        change = total[:, None] * np.diff(marks ** shape)
        likely = (events * np.log(-np.expm1(-change)) - (risk - events) * change).sum(1)
        i = int(likely.argmax())
        if best is None or likely[i] > best[0]:
            best = likely[i], float(last * total[i] ** (-1 / shape)), float(shape)
    return best[1:]


def evidence():
    """Waiting times of 53 studies. One half of the cases sets the curve, the other half shows how many events come at each age."""
    errors, data = {}, table("renewal")
    for row in data["rows"]:
        ages = row["ages"]
        curves = [_fit(ages, row["first"], shapes) for shapes in ([.2 * 1.03 ** i for i in range(133)], [1])]
        errors[row["study"]] = [
            [100 * abs(guess - events / risk) for guess in (
                *(predict(low, high - low, *curve)["event"] for curve in curves), before / cases if cases else 0)]
            for low, high, (cases, before), (risk, events) in zip(ages, ages[1:], row["first"], row["other"]) if risk >= 10]
    return [versus(errors, rivals=["a chance that ignores age", "the chance at that age in the first half of the cases"],
                   unit="studies of how long things last", error="points off the chance per age span", source=data["source"], locator=data["locator"],
                   gives="event", times=(.01,),
                   scope="Illness, unemployment, strikes and machines, at ages that ten or more reached. Each is one renewal, the "
                         "first, so this tests the age effect and not repeated renewals.")]


def checks():
    return [
        compare("Memoryless interval", predict(20, 1, 1, 1)["event"], 0.6321205588285577,
                method="one exponential mean regardless of age"),
        compare("Increasing hazard", predict(1, 1, 1, 2)["event"], 0.950212931632136,
                method="integral of 2t from one to two equals three"),
        compare("No replacement window", predict(4, 0, 2, 4)["event"], 0,
                method="a zero-length interval has zero event probability"),
    ]
