"""Delay and transit time."""

from math import atan, cos, hypot, tau
from statistics import median

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Delay and transit time",
    "native": "A sinusoidal input appears at a downstream sensor after a transport delay, sharp or smoothed on the way by one "
              "well-mixed store.",
    "relation": "y(t) = K A cos(2πf(t − τ) − φ) with φ = atan(2πf × smoothing) and K = cos φ. Phase lag in cycles = fτ + φ/2π. "
                "Without smoothing K = 1 and φ = 0.",
    "inputs": {"amplitude": "signal units", "frequency": "Hz", "delay": "s", "time": "s relative to reference",
               "smoothing": "s, mean stay in the store"},
    "outputs": {"value": "signal units", "lag_cycles": "cycles, unwrapped", "kept": "share of the amplitude that arrives"},
    "domain": "Nonnegative amplitude, frequency, delay and smoothing. Steady periodic input at all times. At "
              "most one million cycles of phase.",
    "example": {"amplitude": 2, "frequency": 0.5, "delay": 0.5, "time": 0.5, "smoothing": 0},
    "transfers": [{
        "target": "Echo",
        "mapping": "Time delay is path length divided by propagation speed.",
        "limit": "One undistorted path. No attenuation, reflection phase shift or room reverberation.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(amplitude, frequency, delay, time, smoothing=0):
    cycles = frequency * (time - delay)
    lag = frequency * delay
    if min(amplitude, frequency, delay, smoothing) < 0 or max(abs(cycles), lag, frequency * smoothing) > 1e6:
        raise ValueError(SPEC["domain"])
    behind, kept = atan(tau * frequency * smoothing), 1 / hypot(1, tau * frequency * smoothing)
    return dict(value=amplitude * kept * cos(tau * (cycles % 1) - behind), lag_cycles=lag + behind / tau, kept=kept)


def sample(r):
    return dict(amplitude=r.uniform(0, 10), frequency=r.uniform(.01, 5), delay=r.uniform(0, 10), time=r.uniform(-10, 10),
                smoothing=r.choice([0, r.uniform(0, 3)]))


def own_test():
    slow, fast = (predict(1, f, .5, 0) for f in (1, 2))
    slow_mixed, fast_mixed = (predict(1, f, .5, 0, smoothing=.2) for f in (1, 2))
    return [
        shows("A pure delay keeps the size of both", slow["kept"], "=", fast["kept"]),
        shows("And lags twice as many cycles at twice the frequency", fast["lag_cycles"], "=", 2 * slow["lag_cycles"]),
        shows("Mixing on the way takes more from the fast one", fast_mixed["kept"], "<", slow_mixed["kept"]),
    ]


def invariants():
    def size(x):
        x = x | dict(smoothing=0)
        quarter = predict(**x | dict(time=x["time"] + 1 / (4 * x["frequency"])))["value"]
        return hypot(predict(**x)["value"], quarter), x["amplitude"]

    def later(x):
        return (predict(**x | dict(time=x["time"] + x["delay"]))["value"], predict(**x | dict(delay=0))["value"])

    def series(x):
        lags = [predict(**x | dict(delay=d, smoothing=0))["lag_cycles"] for d in (x["delay"], 1.7, x["delay"] + 1.7)]
        return lags[0] + lags[1], lags[2]

    return [holds("Amplitude preserved by a pure delay", sample, size),
            holds("The signal comes back unchanged one delay later", sample, later),
            holds("Delays in series add", sample, series)]


def evidence():
    """Flood crests passing two gauges of one river. The usual lag of the first half forecasts the rest."""
    errors, data = {}, table("delay")
    lags = {row["river"]: median(row["hours"][:len(row["hours"]) // 2]) for row in data["rows"]}
    pace = {row["river"]: lags[row["river"]] / row["km"] for row in data["rows"]}
    for row in data["rows"]:
        river = row["river"]
        errors[river] = [[abs(h - guess) for guess in (lags[river], 0, usual(pace, river) * row["km"])]
                         for h in row["hours"][len(row["hours"]) // 2:]]
    return [versus(errors, rivals=["a crest that passes both gauges at once", "the usual speed of other rivers"], unit="rivers",
                   error="hours off", source=data["source"], locator=data["locator"],
                   scope="Crests of one water year, at least six per river. The lag also changes with the size of a flood, which "
                         "a fixed delay leaves out.")]


def checks():
    return [
        compare("Half-period reversal", predict(2, 1, 0.5, 0)["value"], -2,
                method="cosine minimum"),
        compare("Frequency doubled", predict(2, 2, 0.5, 0)["lag_cycles"], 1,
                method="one full period of delay"),
        compare("Echo at the source maximum", predict(3, 20, 0.025, 0.025)["value"], 3,
                method="arrival of the crest emitted at zero"),
        compare("Mixed signal", predict(2, 1 / tau, 0, 0, smoothing=1)["value"], 1,
                method="y′ + y = 2 cos t has the steady solution cos t + sin t"),
        compare("Swing left after mixing", predict(2, 1 / tau, 0, 0, smoothing=1)["kept"], 2 ** -.5,
                method="cos t + sin t swings √2 where the source swings 2"),
    ]
