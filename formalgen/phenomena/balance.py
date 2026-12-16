"""Accumulation and conservation."""

from math import expm1
from statistics import median

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Accumulation and conservation",
    "native": "Liquid enters and leaves a tank at constant rates, and a share of the stock may leak away. "
              "Reject an interval crossing either capacity limit.",
    "relation": "dV/dt = inflow − outflow − turnover × V. Without turnover V(t) = V(0) + (inflow − outflow)t.",
    "inputs": {"initial": "L", "inflow": "L/s", "outflow": "L/s", "duration": "s", "capacity": "L",
               "turnover": "1/s share of the stock lost"},
    "outputs": {"volume": "L", "change": "L", "lost": "L"},
    "domain": "Nonnegative volumes, rates, turnover and duration. Positive capacity. Both initial and final "
              "volumes must fit.",
    "example": {"initial": 12, "inflow": 3, "outflow": 2, "duration": 4, "capacity": 20, "turnover": 0},
    "transfers": [{
        "target": "Warehouse stock",
        "mapping": "Use items for liters and deliveries and shipments for the two rates.",
        "limit": "Continuous stock only. No lost shipments or intervening stockouts.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(initial, inflow, outflow, duration, capacity, turnover=0):
    if min(initial, inflow, outflow, duration, turnover) < 0 or capacity <= 0 or initial > capacity:
        raise ValueError(SPEC["domain"])
    net = (inflow - outflow) * duration
    z = turnover * duration
    # Integrate the loss exactly. The series keeps its digits where z is too small for expm1(−z)/z.
    late = z / 2 - z * z / 6 if z < 1e-5 else 1 + expm1(-z) / z
    lost = -initial * expm1(-z) + net * late if z else 0
    change = net - lost
    volume = min(capacity, max(0, initial + change))
    # Emptying or filling the tank exactly may miss the limit by rounding.
    if abs(initial + change - volume) > 1e-12 * (initial + (inflow + outflow) * duration):
        raise ValueError(SPEC["domain"])
    return dict(volume=volume, change=change, lost=lost)


def sample(r):
    while True:
        x = dict(initial=r.uniform(0, 60), inflow=r.uniform(0, 10), outflow=r.uniform(0, 10), duration=r.uniform(0, 5),
                 capacity=r.uniform(5, 100), turnover=r.choice([0, r.uniform(0, 1)]))
        try:
            predict(**x)
        except ValueError:
            continue
        return x


def own_test():
    closed = dict(initial=12, inflow=0, outflow=0, duration=30, capacity=20)
    return [
        shows("Every port closed, the stock stays fixed", predict(**closed)["change"], "=", 0),
        shows("A hidden loss gives itself away", predict(**closed, turnover=.01)["change"], "<", 0),
    ]


def invariants():
    def closed(x):
        y = predict(**x)
        return (x["inflow"] - x["outflow"]) * x["duration"], y["change"] + y["lost"]

    def split(x):
        half = x | dict(duration=x["duration"] / 2)
        return predict(**half | dict(initial=predict(**half)["volume"]))["volume"], predict(**x)["volume"]

    return [holds("Net inflow equals change in volume plus loss", sample, closed),
            holds("Two half intervals equal one whole interval", sample, split)]


def evidence():
    """Crude oil books. The first half of each country's months shows its usual gap, the rest is forecast."""
    errors, data = {}, table("balance")
    for row in data["rows"]:
        off = []
        for before, inflow, outflow, after in zip(row["stock"], row["inflow"][1:], row["outflow"][1:], row["stock"][1:]):
            # No more can leave than was there and came in.
            books = predict(before, inflow, min(outflow, before + inflow), 1, 1e12)["volume"]
            off.append([100 * (guess - after) / inflow for guess in (books, before)])
        half = len(off) // 2
        gaps = [median(past) for past in zip(*off[:half])]
        errors[row["country"]] = [[abs(e - gap) for e, gap in zip(month, gaps)] for month in off[half:]]
    return [versus(errors, rivals=["an unchanged stock"], unit="countries' oil stocks", error="% of monthly inflow off",
                   source=data["source"], locator=data["locator"], gives="volume", times=(.01, "inflow", "duration"),
                   scope="Crude oil stocks one month ahead from reported flows. Both allow for the country's usual gap.")]


def checks():
    return [
        compare("Closed vessel", predict(12, 0, 0, 30, 20)["volume"], 12,
                method="no boundary flow"),
        compare("Full after filling", predict(4, 3, 1, 3, 10)["volume"], 10,
                method="three increments of two liters"),
        compare("Stock after dispatch", predict(30, 1, 4, 10, 40)["change"], -30,
                method="ten deliveries less forty shipments"),
        compare("Leaking tank drains by half", predict(16, 0, 0, 2, 20, turnover=0.34657359027997264)["volume"], 8,
                method="one half-life of a pure loss"),
        compare("Inflow against a leak", predict(3, 5, 1, 1e6, 100, turnover=0.5)["volume"], 4 / 0.5,
                method="steady level where the loss equals net inflow"),
    ]
