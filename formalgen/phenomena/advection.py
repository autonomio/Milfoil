"""Advection by a moving medium."""

from math import exp

from . import compare, finite_inputs


SPEC = {
    "title": "Advection by a moving medium",
    "native": "A Gaussian tracer profile is carried by a spatially uniform flow.",
    "relation": "center(t) = center(0) + vt. Evaluate the original profile at x − vt.",
    "inputs": {"center": "m", "velocity": "m/s signed", "time": "s", "sigma": "m", "peak": "kg/m³", "x": "m"},
    "outputs": {"position": "m", "concentration": "kg/m³"},
    "domain": "Positive width. Nonnegative time and peak. Constant velocity on an unbounded line, no "
              "mixing or loss.",
    "example": {"center": 0, "velocity": 2, "time": 3, "sigma": 1, "peak": 4, "x": 6},
    "transfers": [{
        "target": "Conveyor loading",
        "mapping": "Replace flow velocity by belt speed and concentration by loading per meter.",
        "limit": "No belt slip, stretch or material redistribution.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/d5a72d6dea5a6c7bb24520939052812b_lec_08.pdf#page=4",
    ],
}


@finite_inputs(SPEC)
def predict(center, velocity, time, sigma, peak, x):
    if sigma <= 0 or min(time, peak) < 0:
        raise ValueError(SPEC["domain"])
    position = center + velocity * time
    z = (x - position) / sigma
    return dict(position=position, concentration=peak * exp(-0.5 * z * z))


def checks():
    return [
        compare("Preserved peak", predict(0, 2, 3, 1, 4, 6)["concentration"], 4,
                method="a parcel at the maximum keeps its value"),
        compare("Reverse motion", predict(1, -3, 2, 2, 1, 0)["position"], -5,
                method="two backward translations of 3 m"),
        compare("Belt loading one width away", predict(2, 3, 4, 1, 2, 15)["concentration"], 1.2130613194252668,
                method="initial loading at 3 m carried 12 m"),
    ]
