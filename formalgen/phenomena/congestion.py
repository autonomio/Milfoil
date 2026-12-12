"""Steady-state congestion at a single M/M/1 bottleneck."""

from math import fsum, isfinite

from . import compare, finite_inputs


SPEC = {
    "title": "Queueing and bottlenecks",
    "native": "Packets share one output link. The mean delay grows as spare capacity falls.",
    "relation": "For arrival rate λ and service rate μ, utilization ρ = λ/μ. Mean total time T = 1/(μ - λ), "
                "mean wait = ρT and mean number waiting = λρT.",
    "inputs": {"arrival_rate": "packets/s", "service_rate": "packets/s when busy"},
    "outputs": {"utilization": "fraction of time busy", "mean_wait_s": "s before service",
                "mean_total_s": "s including service", "mean_waiting": "packets excluding service"},
    "domain": "0 ≤ λ < μ. Steady state, Poisson arrivals, independent exponential service times, "
              "one FIFO server and unlimited buffer. At zero traffic, times refer to a single probe.",
    "example": {"arrival_rate": 750, "service_rate": 1000},
    "transfers": [
        {"target": "Restaurant counter",
         "mapping": "Packets become customers. Convert arrivals to customers/s and invert mean service seconds for μ.",
         "limit": "Model only. One cashier under the same arrival and service assumptions. No abandonment or batching."},
    ],
    "sources": ["https://web.mit.edu/modiano/www/6.263/lec5-6.pdf#page=16"],
}


@finite_inputs(SPEC)
def predict(arrival_rate, service_rate):
    if not 0 <= arrival_rate < service_rate:
        raise ValueError(SPEC["domain"])
    spare = service_rate - arrival_rate
    utilization = arrival_rate / service_rate
    total = 1 / spare if spare > 0 else float("inf")
    if utilization >= 1 or not isfinite(total):
        raise ValueError("Spare capacity is too small to resolve a finite stable queue")
    return dict(utilization=utilization, mean_wait_s=utilization * total, mean_total_s=total,
                mean_waiting=utilization * (arrival_rate / spare))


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
    ]
