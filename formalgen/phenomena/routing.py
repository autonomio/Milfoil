"""Routing and flow bottlenecks."""

from . import compare, finite_inputs


SPEC = {
    "title": "Routing and flow bottlenecks",
    "native": "Two parallel routes from source to sink have one directed crossover from the upper "
              "route to the lower.",
    "relation": "Send each direct route up to its bottleneck, then transfer unused upper input into "
                "spare lower output.",
    "inputs": {
        "top_in": "units/s",
        "top_out": "units/s",
        "bottom_in": "units/s",
        "bottom_out": "units/s",
        "bridge": "units/s top to bottom",
    },
    "outputs": {"throughput": "maximum units/s", "crossing": "units/s through the bridge in a direct-first optimum"},
    "domain": "Nonnegative capacities. One divisible conserved commodity, steady flow and no other edges.",
    "example": {"top_in": 5, "top_out": 2, "bottom_in": 1, "bottom_out": 6, "bridge": 2},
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
def predict(top_in, top_out, bottom_in, bottom_out, bridge):
    if min(top_in, top_out, bottom_in, bottom_out, bridge) < 0:
        raise ValueError(SPEC["domain"])
    top = min(top_in, top_out)
    bottom = min(bottom_in, bottom_out)
    cross = min(top_in - top, bottom_out - bottom, bridge)
    return dict(throughput=top + bottom + cross, crossing=cross)


def checks():
    return [
        compare("Cut through bridge", predict(5, 2, 1, 6, 2)["throughput"], 5,
                method="minimum cut has capacities 2, 1 and 2"),
        compare("No reverse route", predict(1, 5, 5, 1, 9)["throughput"], 2,
                method="cut separates the lower middle node from the upper one"),
        compare("Pipeline input cut", predict(5, 2, 1, 6, 8)["throughput"], 6,
                method="both inputs saturate with three bytes per second transferred"),
    ]
