"""Routing and flow bottlenecks."""

from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Routing and flow bottlenecks",
    "native": "Two parallel routes from source to sink have one directed crossover from the upper "
              "route to the lower, and can have one back.",
    "relation": "Send each direct route up to its bottleneck, then transfer unused input on one side into "
                "spare output on the other.",
    "inputs": {
        "top_in": "units/s",
        "top_out": "units/s",
        "bottom_in": "units/s",
        "bottom_out": "units/s",
        "bridge": "units/s top to bottom",
        "reverse": "units/s bottom to top",
    },
    "outputs": {"throughput": "maximum units/s", "crossing": "units/s through the bridge in a direct-first optimum",
                "returning": "units/s from bottom to top in the same optimum"},
    "domain": "Nonnegative capacities. One divisible conserved commodity, steady flow and no other edges.",
    "example": {"top_in": 5, "top_out": 2, "bottom_in": 1, "bottom_out": 6, "bridge": 2, "reverse": 0},
    "transfers": [{
        "target": "Data transfer between two processing pipelines",
        "mapping": "Use sustainable input, output and handoff capacities in bytes per second.",
        "limit": "No losses, buffers, feedback or path-dependent penalties. A capacity bound gives no "
                 "latency guarantee.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/18-200-principles-of-discrete-applied-mathematics-spring-2024/mit18_200_s24_lec11-12.pdf#page=4",
    ],
}


@finite_inputs(SPEC)
def predict(top_in, top_out, bottom_in, bottom_out, bridge, reverse=0):
    if min(top_in, top_out, bottom_in, bottom_out, bridge, reverse) < 0:
        raise ValueError(SPEC["domain"])
    top = min(top_in, top_out)
    bottom = min(bottom_in, bottom_out)
    cross = min(top_in - top, bottom_out - bottom, bridge)
    back = min(bottom_in - bottom, top_out - top, reverse)
    return dict(throughput=top + bottom + cross + back, crossing=cross, returning=back)


def sample(r):
    return {name: r.uniform(0, 10) for name in SPEC["inputs"]} | dict(reverse=r.choice([0, r.uniform(0, 10)]))


def own_test():
    def flow(**change):
        return predict(**SPEC["example"] | change)["throughput"]

    return [
        shows("Widening a link off the smallest cut changes nothing", flow(top_in=8), "=", flow()),
        shows("Widening one on it adds what it adds", flow(bridge=3), "=", flow() + 1),
        shows("Widening it further stops helping once another cut is smaller", flow(bridge=9), "=", flow(bridge=4)),
        shows("A way back that leads to a full route changes nothing", flow(reverse=5), "=", flow()),
    ]


def invariants():
    def cut(x):
        # Every way to part the source from the sink, with the middle nodes on either side.
        cuts = (x["top_in"] + x["bottom_in"], x["top_out"] + x["bottom_out"],
                x["top_out"] + x["bridge"] + x["bottom_in"], x["top_in"] + x["reverse"] + x["bottom_out"])
        return predict(**x)["throughput"], min(cuts)

    def mirrored(x):
        there = predict(x["bottom_in"], x["bottom_out"], x["top_in"], x["top_out"], x["reverse"], x["bridge"])
        here = predict(**x)
        return here["throughput"] + here["crossing"], there["throughput"] + there["returning"]

    def reversed_(x):
        there = predict(x["top_out"], x["top_in"], x["bottom_out"], x["bottom_in"], x["reverse"], x["bridge"])
        return predict(**x)["throughput"], there["throughput"]

    return [holds("The largest flow equals the smallest cut", sample, cut),
            holds("Swapping the two routes changes nothing", sample, mirrored),
            holds("Running every link backwards gives the same flow", sample, reversed_)]


def evidence():
    """Routes measured one at a time and then together. The largest flow measured on them stands for the maximum."""
    sets, data = {}, table("routes")
    for row in data["rows"]:
        most, flow = max(row["alone"] + row["together"]), 0
        for rate in row["alone"]:
            # No crossover. What the routes so far carry together counts as one route.
            flow = predict(flow, flow, rate, rate, 0)["throughput"]
        sets.setdefault(row["system"], []).append([value / most for value in (flow, max(row["alone"]))])
    gain = {system: mean(1 / best for _, best in each) for system, each in sets.items()}
    errors = {system: [[100 * abs(guess - 1) for guess in (flow, best, best * usual(gain, system))] for flow, best in each]
              for system, each in sets.items()}
    return [versus(errors, rivals=["the best route alone", "the usual gain from more routes elsewhere"], unit="papers and test beds",
                   error="% of the largest flow off", source=data["source"], locator=data["locator"], gives="throughput",
                   scope="Two to four routes side by side, in networks, over satellites and in memory. Says nothing about crossovers or "
                         "links in a row, because no paper was found that measures each of those links alone. Two systems emulate "
                         "their links. The rule gives the most that can flow. With a poor way of sharing the load the routes "
                         "together can carry less than the best one alone.")]


def checks():
    return [
        compare("Cut through bridge", predict(5, 2, 1, 6, 2)["throughput"], 5,
                method="minimum cut has capacities 2, 1 and 2"),
        compare("No reverse route", predict(1, 5, 5, 1, 9)["throughput"], 2,
                method="cut separates the lower middle node from the upper one"),
        compare("Pipeline input cut", predict(5, 2, 1, 6, 8)["throughput"], 6,
                method="both inputs saturate with three bytes per second transferred"),
        compare("Way back", predict(1, 5, 5, 1, 9, 3)["throughput"], 5,
                method="cut through both routes and the way back has capacities 1, 1 and 3"),
    ]
