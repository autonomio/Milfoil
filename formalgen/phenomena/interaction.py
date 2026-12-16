"""Interdependence and resource coupling."""

from math import exp, log, sqrt

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "model",
    "title": "Interdependence and resource coupling",
    "native": "A resource supports consumers. Encounters remove resource and increase consumer numbers. Consumers can be kept "
              "busy by what they caught, and the resource can crowd itself. Both can be followed over time.",
    "relation": "Encounter rate E = aRC/(1 + ahR). Resource change = rR(1 − cR) − E. Consumer change = yE − mC. Without "
                "handling time h and crowding c, E = aRC.",
    "inputs": {
        "resource": "resource units",
        "consumers": "consumer units",
        "growth": "1/day",
        "contact": "1/(consumer day)",
        "yield_factor": "consumers per resource",
        "loss": "1/day",
        "handling": "h, consumer days per resource unit caught",
        "crowding": "c, 1/resource unit",
        "days": "time to follow both",
    },
    "outputs": {"resource_rate": "resource units/day", "consumer_rate": "consumer units/day",
                "resource_later": "resource units after the given days", "consumers_later": "consumer units after the given days"},
    "domain": "Nonnegative quantities and rates, at most 1000 days and few enough steps to follow them. Well mixed, without "
              "chance events. Encounters take effect at once.",
    "example": {"resource": 10, "consumers": 2, "growth": 0.4, "contact": 0.1, "yield_factor": 0.5, "loss": 0.3, "handling": 0,
                "crowding": 0, "days": 0},
    "transfers": [{
        "target": "Attention and content creators",
        "mapping": "Unspent attention is a resource and encounters support new creators proportional "
                   "to attention spent.",
        "limit": "Hypothesis about local rates only. Replenishment, departure and conversion rates "
                 "require independent estimates.",
    }, {
        "target": "Predators that get full",
        "mapping": "Handling is the time spent on each catch. Its inverse is the most one consumer can take per day. "
                   "When estimating a missing intake, move the curve a quarter of the way toward the line between "
                   "the nearest measured densities, using the endpoint outside the measured interval.",
        "limit": "One kind of prey and consumers that ignore each other.",
    }],
    "sources": [
        "http://www.scholarpedia.org/article/Predator-prey_model",
        "https://oyc.yale.edu/ecology-and-evolutionary-biology/eeb-122",
    ],
}


@finite_inputs(SPEC)
def predict(resource, consumers, growth, contact, yield_factor, loss, handling=0, crowding=0, days=0):
    if min(resource, consumers, growth, contact, yield_factor, loss, handling, crowding, days) < 0 or days > 1000:
        raise ValueError(SPEC["domain"])

    def per_head(r, c):
        """Growth of each per unit, and the fastest rate at work."""
        caught = contact / (1 + contact * handling * r)
        gain = yield_factor * caught * r
        return (growth * (1 - crowding * r) - caught * c, gain - loss,
                growth * (1 + crowding * r) + caught * c + gain + loss)

    encounters = contact * resource * consumers / (1 + contact * handling * resource)
    later = [resource, consumers]
    left = days
    for _ in range(200_000):
        if not left:
            break
        # Steps in logarithms keep both above zero. Each covers a fiftieth of the fastest change.
        fastest = per_head(*later)[2]
        step = min(left, .02 / fastest) if fastest else left
        slopes = []
        for share in (0, .5, .5, 1):
            last = slopes[-1] if slopes else (0, 0)
            slopes.append(per_head(*(v * exp(share * step * s) for v, s in zip(later, last)))[:2])
        later = [v * exp(step * (a + 2 * b + 2 * c + d) / 6) for v, a, b, c, d in zip(later, *slopes)]
        left -= step
    else:
        raise ValueError(SPEC["domain"])
    return dict(resource_rate=growth * resource * (1 - crowding * resource) - encounters,
                consumer_rate=yield_factor * encounters - loss * consumers,
                resource_later=later[0], consumers_later=later[1])


def sample(r):
    return dict(resource=r.uniform(1, 20), consumers=r.uniform(.5, 10), growth=r.uniform(.1, 1), contact=r.uniform(.01, .2),
                yield_factor=r.uniform(.1, 1), loss=r.uniform(.1, 1), handling=r.choice([0, r.uniform(0, 1)]),
                crowding=r.choice([0, r.uniform(0, .05)]), days=r.choice([0, r.uniform(0, 12)]))


def own_test():
    base = SPEC["example"]

    def now(**change):
        return predict(**base | change)

    course = [now(days=d) for d in range(0, 61, 2)]
    # Both ups and downs, so the two keep each other going instead of settling or running off.
    turns = sum((a["resource_later"] < b["resource_later"]) != (b["resource_later"] < c["resource_later"])
                for a, b, c in zip(course, course[1:], course[2:]))
    top = [next(i for i in range(1, 30) if course[i - 1][name] < course[i][name] > course[i + 1][name])
           for name in ("resource_later", "consumers_later")]
    return [
        shows("More consumers slow the resource", now(consumers=6)["resource_rate"], "<", now()["resource_rate"]),
        shows("More resource feeds the consumers", now(resource=20)["consumer_rate"], ">", now()["consumer_rate"]),
        shows("Left alone with each other, they rise and fall in turn", turns, ">", 2),
        shows("The consumers peak after what they live on", top[1], ">", top[0]),
        shows("Busy consumers take less from the same resource", now(handling=1)["consumer_rate"], "<", now()["consumer_rate"]),
    ]


def invariants():
    def absent(x):
        no_food, no_one = predict(**x | dict(resource=0)), predict(**x | dict(consumers=0))
        return no_food["resource_later"] + no_food["resource_rate"] + no_one["consumers_later"] + no_one["consumer_rate"], 0

    def kept(x):
        x = x | dict(handling=0, crowding=0)
        out = predict(**x)

        def total(r, c):
            return x["contact"] * (x["yield_factor"] * r + c) - x["loss"] * log(r) - x["growth"] * log(c)

        return total(out["resource_later"], out["consumers_later"]), total(x["resource"], x["consumers"])

    def counted(x):
        dozens = x | dict(resource=x["resource"] / 12, yield_factor=12 * x["yield_factor"], handling=12 * x["handling"],
                          crowding=12 * x["crowding"])
        here, there = predict(**x), predict(**dozens)
        return here["consumers_later"] + here["resource_rate"], there["consumers_later"] + 12 * there["resource_rate"]

    return [holds("Each absent population stays absent", sample, absent),
            holds("Without handling or crowding one mix of both amounts never changes", sample, kept, rtol=1e-6),
            holds("Counting the resource in dozens changes nothing", sample, counted)]


def _intake(densities, eaten):
    """Contact and handling that come closest to the amounts eaten, over a grid of handling."""
    import numpy as np

    x, y = np.array(densities, float), np.array(eaten, float)
    busy = np.concatenate([[0], 1 / np.geomspace(x.min() / 10, x.max() * 30, 60)])[:, None]
    shape = x / (1 + busy * x)
    contact = (shape * y).sum(1) / (shape ** 2).sum(1)
    best = int(((y - contact[:, None] * shape) ** 2).sum(1).argmin())
    return float(contact[best]), float(busy[best, 0] / contact[best]) if contact[best] else 0


def evidence():
    """What predators eat at every other density, forecast from the densities between. Then whole cultures over time."""
    import numpy as np

    errors, data = {}, table("intake")
    for row in data["rows"]:
        pairs = list(zip(row["densities"], row["eaten"]))
        near, other = pairs[::2], pairs[1::2]
        if not max(e for _, e in near):
            continue
        contact, handling = _intake(*zip(*near))
        n, sx, sy = len(near), sum(d for d, _ in near), sum(e for _, e in near)
        slope = (n * sum(d * e for d, e in near) - sx * sy) / (n * sum(d * d for d, _ in near) - sx * sx)
        seen = sum(e for _, e in other) / len(other) or max(e for _, e in pairs)
        cases = errors.setdefault(row["paper"], [])
        for d, e in other:
            curve = -predict(d, 1, 0, contact, 1, 0, handling)["resource_rate"]
            local = float(np.interp(d, *zip(*near)))
            guesses = .75 * curve + .25 * local, curve, max(0, (sy - slope * sx) / n + slope * d), local
            cases.append([100 * abs(guess - e) / seen for guess in guesses])
    series, cultures = {}, table("cultures")
    for row in cultures["rows"]:
        squares = [0, 0, 0]
        for name, sign in (("prey", -1), ("predator", 1)):
            n, z, zz, y, yz, later, oo, ou, ov, uu, uv, vv = row[name]
            pull = (n * yz - z * y) / (n * zz - z * z)
            models = ((y - pull * z) / n, pull) if pull * sign > 0 else (y / n, 0), (y / n, 0), (0, 0)
            for i, (own, other) in enumerate(models):
                squares[i] += (oo - 2 * own * ou - 2 * other * ov + own ** 2 * uu + 2 * own * other * uv + other ** 2 * vv) / later
        # Connected bottles exchange populations. Keep each network design together on one side of the split.
        name = row["culture"]
        if name.startswith("green_") and "_isolated_" not in name:
            name = name.rsplit("_", 1)[0]
        series.setdefault(name, []).append([sqrt(max(s, 0) / 2) / log(10) for s in squares])
    return [versus(errors, rivals=["the handling curve alone", "an intake that grows in a straight line",
                                   "a straight line between the two nearest densities"],
                   unit="papers on feeding rates", error="% of mean intake off", source=data["source"], locator=data["locator"],
                   scope="Fit contact and handling on alternate densities, starting with the lowest. Give that curve three "
                         "quarters of the weight and linear interpolation one quarter, holding the last observation beyond "
                         "the fitted densities. Skip a fit with no feeding. All experiments in a paper count together."),
            versus(series, rivals=["each population keeping its own rate", "unchanged counts"], unit="culture series or networks",
                   error="orders of magnitude off the next count", source=cultures["source"], locator=cultures["locator"],
                   scope="Rates and coupling from the first half of each series. Connected bottles of one design in the same year "
                         "and medium count together. Isolated bottles and separate chemostats count individually.")]


def checks():
    return [
        compare("Resource balance", predict(10, 4, 0.4, 0.1, 0.5, 0.5)["resource_rate"], 0,
                method="four units replenished and four removed"),
        compare("Consumer balance", predict(10, 4, 0.4, 0.1, 0.5, 0.5)["consumer_rate"], 0,
                method="two units gained and two lost"),
        compare("No remaining attention", predict(0, 10, 1, 0.1, 0.5, 0.2)["consumer_rate"], -2,
                method="only departures remain"),
        compare("Half busy", predict(10, 4, 0, .1, .5, 0, handling=1)["consumer_rate"], 1,
                method="at ahR = 1 encounters halve from four to two per day"),
        compare("Resource alone under crowding", predict(10, 0, .4, 0, 0, 0, crowding=.01, days=5)["resource_later"],
                100 / (1 + 9 * exp(-2)), atol=1e-6, method="logistic growth toward 1/c"),
    ]
