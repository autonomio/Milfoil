"""Routing and flow bottlenecks."""

from bisect import bisect_right
from itertools import accumulate
from math import isfinite
from statistics import mean, median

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
    }, {
        "target": "Recover peak output of parallel generators",
        "mapping": "Convert each simultaneous heat input to MW on that unit's solo curve, then limit that route to its "
                   "rating or observed solo peak, whichever is larger. Take the best hour including solo operation.",
        "limit": "Needs measured heat during joint operation. Reconstructs peak gross output, not future availability. "
                 "Adding separate capacities alone still overstates throughput in networks.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/18-200-principles-of-discrete-applied-mathematics-spring-2024/mit18_200_s24_lec11-12.pdf#page=4",
        "https://zenodo.org/records/24051909",
        "https://zenodo.org/records/17582121",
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


_THERMAL = 1 / 3.412  # MW of heat per million Btu/hour


def _curve(points, heat, peak, bands=10):
    """Monotone solo response. Coarser controls merge neighboring bands before interpolation."""
    if bands < len(points):
        size, extra = divmod(len(points), bands)
        ends = list(accumulate((size + (i < extra) for i in range(bands)), initial=0))
        points = [tuple(map(median, zip(*points[i:j]))) for i, j in zip(ends, ends[1:])]
    inputs, outputs = [0], [0]
    for h, p in [*points, (heat, peak)]:
        if not (inputs[-1] <= h <= heat and h > 0 and 0 <= p <= peak):
            raise ValueError("Solo input bands must be ordered and within the solo maxima.")
        if h == inputs[-1]:
            outputs[-1] = max(p, outputs[-1])
        else:
            inputs.append(h)
            outputs.append(max(p, outputs[-1]))
    # Above solo heat, continue the slope from the first band to the peak, bounded by thermal input.
    slope = peak / heat
    if inputs[1] < heat:
        slope = max(slope, (peak - outputs[1]) / (heat - inputs[1]))

    rates = {"slope": min(_THERMAL, slope), "ratio": peak / heat, "flat": 0}

    def convert(amount, extension="slope"):
        if amount > heat:
            return peak + rates[extension] * (amount - heat)
        j = bisect_right(inputs, amount)
        if j == len(inputs):
            return peak
        share = (amount - inputs[j - 1]) / (inputs[j] - inputs[j - 1])
        return outputs[j - 1] + share * (outputs[j] - outputs[j - 1])
    return convert


def _peak(floor, inputs, limits):
    return max(floor, max(sum(map(min, row, limits)) for row in inputs))


def peak_output(rated, alone, heat, curves, joint_heat):
    """Recover peak gross MW including solo hours. Heat is in million Btu/hour.

    Each route has a rating, separate maxima for solo output and solo heat, and a list of
    (median heat, median output) pairs in increasing heat bands. Each joint row is one hour.
    """
    n = len(alone)
    if (not 2 <= n <= 4 or any(len(v) != n for v in (rated, heat, curves)) or not len(joint_heat)
            or any(not isfinite(x) or x <= 0 for v in (rated, alone, heat) for x in v)
            or any(not 1 <= len(g) <= 10 for g in curves)
            or any(len(row) != n or any(not isfinite(h) or h < 0 for h in row) for row in joint_heat)):
        raise ValueError("Need positive ratings and solo maxima, one to ten bands and simultaneous nonnegative inputs.")
    functions = [_curve(*v) for v in zip(curves, heat, alone)]
    inputs = ([min(h * _THERMAL, f(h)) for f, h in zip(functions, row)] for row in joint_heat)
    return _peak(max(alone), inputs, list(map(max, rated, alone)))


def _alternatives(row):
    alone, rated, heat = row["alone"], row["rated"], row["heat"]
    joint, floor = row["joint_heat"], max(alone)
    limits = list(map(max, rated, alone))
    guesses = {"adding solo peaks": sum(alone), "adding ratings": sum(rated)}

    def compare_limits(label, inputs, *, original=False):
        totals = max(map(sum, inputs))
        if not original:
            guesses[label] = _peak(floor, inputs, limits)
        guesses[label + ", one shared limit"] = max(floor, min(totals, sum(limits)))
        guesses[label + ", no output limits"] = max(floor, totals)

    for bands in (1, 2, 3, 5, 10):
        functions = [_curve(*v, bands) for v in zip(row["curves"], heat, alone)]
        for extension in ("slope", "ratio", "flat"):
            inputs = [[min(h * _THERMAL, f(h, extension)) for f, h in zip(functions, values)] for values in joint]
            compare_limits(f"{bands} heat band{'s' if bands > 1 else ''} with {extension} extension", inputs,
                           original=bands == 10 and extension == "slope")
    rates = dict(zip(("high load", "peak load", "average"), zip(*row["rates"])))
    rates["separate peaks"] = [p / h for p, h in zip(alone, heat)]
    rates["fixed"] = [.1] * len(heat)
    for label, factors in rates.items():
        inputs = [[h * min(_THERMAL, f) for h, f in zip(values, factors)] for values in joint]
        compare_limits(label + " conversion", inputs)
        for bound, caps in (("rating", rated), ("solo peak", alone)):
            guesses[f"{label} conversion capped at {bound}"] = _peak(floor, inputs, caps)
            guesses[f"{label} conversion capped at total {bound}"] = max(floor, min(max(map(sum, inputs)), sum(caps)))
    return guesses


def evidence():
    """Same target in both settings. Only the generators have separate input measurements."""
    data, plants = table("routes"), table("generators")
    errors, names = {}, ()
    for records, key, detailed in ((plants["rows"], "site", True), (data["rows"], "system", False)):
        grouped = {}
        for row in records:
            most = max(max(row["alone"]), row["joint_peak"] if detailed else max(row["together"]))
            grouped.setdefault(row[key], []).append((row, most))
        gain = {k: mean(m / max(r["alone"]) for r, m in cases) for k, cases in grouped.items()}
        for k, cases in grouped.items():
            multiplier = usual(gain, k)
            errors[k] = []
            for row, most in cases:
                if detailed:
                    estimate = peak_output(row["rated"], row["alone"], row["heat"], row["curves"], row["joint_heat"])
                    others = _alternatives(row)
                    names = others.keys()
                else:
                    # Preserve the original no-crossover forecast for every method needing unavailable heat data.
                    estimate = sum(row["alone"])
                    others = dict.fromkeys(names, estimate)
                best = max(row["alone"])
                guesses = (estimate, best, best * multiplier, *others.values())
                errors[k].append([100 * abs(guess / most - 1) for guess in guesses])
    return [versus(errors, rivals=["the best route alone", "the typical multiplier on the best route", *names],
                   unit="systems", error="% off peak output (gain only with generator heat inputs)",
                   source=plants["source"], locator=plants["locator"] + " " + data["source"] + " " + data["locator"],
                   scope="Reconstruct peak output from solo curves and simultaneous heat inputs. Limit each path separately, "
                         "then add. Each facility counts once across years. Networks, satellites and memory lack these inputs. "
                         "Adding their solo rates still gives no clear gain. No crossover or advance prediction is tested.")]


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
