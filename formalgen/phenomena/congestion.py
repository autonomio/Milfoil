"""Steady-state congestion at a single M/M/1 bottleneck."""

from math import fsum, isfinite

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Queueing and bottlenecks",
    "native": "Packets share one output link. The mean delay grows as spare capacity falls.",
    "relation": "For arrival rate λ and service rate μ, utilization ρ = λ/μ. Mean total time T = 1/(μ - λ), "
                "mean wait = ρT and mean number waiting = λρT. Service times whose spread is v times their mean make the wait "
                "(1 + v²)/2 times as long.",
    "inputs": {"arrival_rate": "packets/s", "service_rate": "packets/s when busy",
               "variability": "standard deviation over mean of service times, v"},
    "outputs": {"utilization": "fraction of time busy", "mean_wait_s": "s before service",
                "mean_total_s": "s including service", "mean_waiting": "packets excluding service"},
    "domain": "0 ≤ λ < μ and 0 ≤ v ≤ 1000. Steady state, Poisson arrivals, independent service times, exponential at v = 1, "
              "one FIFO server and unlimited buffer. At zero traffic, times refer to a single probe.",
    "example": {"arrival_rate": 750, "service_rate": 1000, "variability": 1},
    "transfers": [
        {"target": "Restaurant counter",
         "mapping": "Packets become customers. Convert arrivals to customers/s and invert mean service seconds for μ.",
         "limit": "Model only. One cashier under the same arrival and service assumptions. No abandonment or batching."},
        {"target": "Road travel time",
         "mapping": "Arrivals are vehicles per hour and the service rate is the road's capacity. Waiting adds to free travel time.",
         "limit": "Traffic is never steady for long, and a jammed road carries fewer vehicles than its capacity."},
    ],
    "sources": ["https://web.mit.edu/modiano/www/6.263/lec5-6.pdf#page=16",
                "https://web.mit.edu/modiano/www/6.263/lec8.pdf"],
}


@finite_inputs(SPEC)
def predict(arrival_rate, service_rate, variability=1):
    if not 0 <= arrival_rate < service_rate or not 0 <= variability <= 1000:
        raise ValueError(SPEC["domain"])
    spare = service_rate - arrival_rate
    utilization = arrival_rate / service_rate
    total = 1 / spare if spare > 0 else float("inf")
    if utilization >= 1 or not isfinite(total):
        raise ValueError("Spare capacity is too small to resolve a finite stable queue")
    spread = (1 + variability ** 2) / 2
    wait = spread * utilization * total
    return dict(utilization=utilization, mean_wait_s=wait, mean_total_s=total + (spread - 1) * utilization * total,
                mean_waiting=spread * utilization * (arrival_rate / spare))


def sample(r):
    rate = r.uniform(.1, 50)
    return dict(arrival_rate=rate * r.uniform(0, .97), service_rate=rate, variability=r.choice([1, r.uniform(0, 3)]))


def own_test():
    def wait(load, **more):
        return predict(1000 * load, 1000, **more)["mean_wait_s"]

    try:
        predict(1001, 1000)
        refused = 0
    except ValueError:
        refused = 1
    return [
        shows("From half to nine tenths of capacity the wait grows ninefold", wait(.9) / wait(.5), "=", 9),
        shows("From nine tenths to 99 % it grows elevenfold again", wait(.99) / wait(.9), "=", 11),
        shows("Perfectly regular service halves the wait, and no more", wait(.9, variability=0), "=", wait(.9) / 2),
        shows("Above capacity a steady mean is refused", refused, "=", 1),
    ]


def invariants():
    def little(x):
        out = predict(**x)
        return out["mean_waiting"], x["arrival_rate"] * out["mean_wait_s"]

    def inside(x):
        out = predict(**x)
        return out["mean_waiting"] + out["utilization"], x["arrival_rate"] * out["mean_total_s"]

    def faster(x):
        twice = predict(2 * x["arrival_rate"], 2 * x["service_rate"], x["variability"])
        return 2 * twice["mean_total_s"], predict(**x)["mean_total_s"]

    return [holds("Mean queue length equals arrival rate times mean wait", sample, little),
            holds("The same holds with those in service counted", sample, inside),
            holds("Doubling both rates halves every time", sample, faster)]


def _curve(loads, times):
    """Free time, scale and capacity of the waiting curve, closest to the mean times at given loads."""
    import numpy as np

    loads, times = np.array(loads, float), np.array(times, float)
    capacity = loads.max() * np.geomspace(1.005, 20, 240)[:, None]
    shape = loads / capacity / (capacity - loads)
    centered = shape - shape.mean(1, keepdims=True)
    scale = np.maximum((centered * (times - times.mean())).sum(1) / (centered ** 2).sum(1), 0)
    free = times.mean() - scale * shape.mean(1)
    best = int(((free[:, None] + scale[:, None] * shape - times) ** 2).sum(1).argmin())
    top = float(capacity[best, 0])
    return lambda load: float(free[best] + scale[best] * predict(min(load, .995 * top), top)["mean_wait_s"])


def evidence():
    """Time per mile on motorways and from gate to take-off at airports, at ten levels of load. One period sets the curve,
    the next one tests it."""
    def line(loads, times):
        n, x, y = len(loads), sum(loads) / len(loads), sum(times) / len(times)
        slope = (sum(a * b for a, b in zip(loads, times)) - n * x * y) / (sum(a * a for a in loads) - n * x * x)
        return lambda load: y + slope * (load - x)

    def off(first, later, keep):
        curve, straight = (fit(*zip(*first)) for fit in (_curve, line))
        errors = []
        for load, seen in later:
            near, previous = min(first, key=lambda p: abs(p[0] - load))
            # Keep the repeatable part of the site's error at this load, not a reading from the test period.
            raw = curve(load)
            adjusted = raw + keep * (previous - curve(near))
            errors.append([100 * abs(guess / seen - 1) for guess in (adjusted, raw, straight(load), previous)])
        return errors

    roads, data = {}, table("motorways")
    for row in data["rows"]:
        levels = [(k + .5) / 10 * row["busiest_per_h"] for k in range(10)]
        parts = [[(load, v) for load, v in zip(levels, row[half]) if v is not None] for half in ("first", "later")]
        roads.setdefault(row["road"], []).extend(off(*parts, keep=.8))
    flights = table("airports")
    airports = {row["airport"]: off(row["first"], row["later"], keep=.6) for row in flights["rows"]}
    rivals = ["the queue curve alone", "a delay that grows in a straight line with the load", "the first two months over again"]
    return [versus(roads, rivals=rivals, unit="English roads", error="% off the time per mile",
                   source=data["source"], locator=data["locator"],
                   scope="Fit free time, scale and capacity on the first two months. Keep 80 % of the site's deviation from the "
                         "curve at the nearest load, a share chosen on development roads."),
            versus(airports, rivals=rivals, unit="U.S. airports", error="% off the time from gate to take-off",
                   source=flights["source"], locator=flights["locator"],
                   scope="January and February forecast March and April. Keep 60 % of the local deviation from the curve, "
                         "chosen on development airports. The scale of the wait is fitted separately at each airport.")]


def checks():
    # Enumerate occupancy by local balance. At half load, omitted mass is 2**-64.
    packets = predict(500, 1000)
    weights = [1.0]
    for _ in range(63):
        weights.append(weights[-1] * 500 / 1000)
    ahead = fsum(n * w for n, w in enumerate(weights)) / fsum(weights)
    queued = fsum((n - 1) * w for n, w in enumerate(weights) if n) / fsum(weights)
    # Modiano, slide 20, gives a worked example with 100 customers/h and 30 s mean service.
    counter = predict(100 / 3600, 1 / 30)
    return [
        compare("Packets waiting", packets["mean_waiting"], queued, method="64-state local balance"),
        compare("Packet wait in s", packets["mean_wait_s"], ahead / 1000,
                method="mean service time per packet seen on arrival", atol=1e-14),
        compare("Cashier utilization", counter["utilization"], 5 / 6, method="MIT slide 20"),
        compare("Customer wait in minutes", counter["mean_wait_s"] / 60, 2.5, method="MIT slide 20"),
        compare("Customer total in minutes", counter["mean_total_s"] / 60, 3, method="MIT slide 20"),
        compare("Two kinds of service time", predict(.25, 1 / 2, variability=.5)["mean_wait_s"], .25 * 5 / (2 * .5),
                method="λE[S²]/(2(1 − ρ)) with service of 1 or 3 s, E[S²] = 5"),
    ]
