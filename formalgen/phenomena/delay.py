"""Delay and transit time."""

from math import cos, tau

from . import compare, finite_inputs


SPEC = {
    "title": "Delay and transit time",
    "native": "A sinusoidal input appears at a downstream sensor after a pure transport delay.",
    "relation": "y(t) = A cos(2πf(t − τ)), phase lag in cycles = fτ.",
    "inputs": {"amplitude": "signal units", "frequency": "Hz", "delay": "s", "time": "s relative to reference"},
    "outputs": {"value": "signal units", "lag_cycles": "cycles, unwrapped"},
    "domain": "Nonnegative amplitude, frequency and delay. Steady periodic input at all times. At "
              "most one million cycles of phase.",
    "example": {"amplitude": 2, "frequency": 0.5, "delay": 0.5, "time": 0.5},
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
def predict(amplitude, frequency, delay, time):
    cycles = frequency * (time - delay)
    lag = frequency * delay
    if min(amplitude, frequency, delay) < 0 or max(abs(cycles), lag) > 1e6:
        raise ValueError(SPEC["domain"])
    return dict(value=amplitude * cos(tau * (cycles % 1)), lag_cycles=lag)


def checks():
    return [
        compare("Half-period reversal", predict(2, 1, 0.5, 0)["value"], -2,
                method="cosine minimum"),
        compare("Frequency doubled", predict(2, 2, 0.5, 0)["lag_cycles"], 1,
                method="one full period of delay"),
        compare("Echo at the source maximum", predict(3, 20, 0.025, 0.025)["value"], 3,
                method="arrival of the crest emitted at zero"),
    ]
