"""Advection by a moving medium."""

from math import exp, sqrt

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Advection by a moving medium",
    "native": "A Gaussian tracer profile is carried by a spatially uniform flow, which may also mix it lengthwise.",
    "relation": "center(t) = center(0) + vt, width² = sigma² + 2 × mixing × t. The peak falls as the width grows, "
                "and without mixing the original profile is only moved.",
    "inputs": {"center": "m", "velocity": "m/s signed", "time": "s", "sigma": "m", "peak": "kg/m³", "x": "m",
               "mixing": "m²/s"},
    "outputs": {"position": "m", "concentration": "kg/m³", "width": "m"},
    "domain": "Positive width. Nonnegative time, peak and mixing. Constant velocity on an unbounded line, no loss.",
    "example": {"center": 0, "velocity": 2, "time": 3, "sigma": 1, "peak": 4, "x": 6, "mixing": 0},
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


def _position(center, velocity, time):
    return center + velocity * time


@finite_inputs(SPEC)
def predict(center, velocity, time, sigma, peak, x, mixing=0):
    if sigma <= 0 or min(time, peak, mixing) < 0:
        raise ValueError(SPEC["domain"])
    position = _position(center, velocity, time)
    width = sqrt(sigma * sigma + 2 * mixing * time) if mixing else sigma
    z = (x - position) / width
    return dict(position=position, concentration=peak * (sigma / width) * exp(-0.5 * z * z), width=width)


def sample(r):
    return dict(center=r.uniform(-5, 5), velocity=r.uniform(-3, 3), time=r.uniform(0, 5), sigma=r.uniform(.5, 3),
                peak=r.uniform(.1, 5), x=r.uniform(-10, 10), mixing=r.choice([0, r.uniform(0, 2)]))


def there_and_back(mixing):
    """Run the flow forward, reverse it for the same time, and read the pulse where it started."""
    pulse = dict(time=3, mixing=mixing)
    out = predict(center=0, velocity=2, sigma=1, peak=4, x=6, **pulse)
    return predict(center=out["position"], velocity=-2, sigma=out["width"], peak=out["concentration"], x=0, **pulse)


def own_test():
    return [
        shows("A reversed flow brings the pulse back", there_and_back(0)["position"], "=", 0),
        shows("It returns as sharp as it left", there_and_back(0)["concentration"], "=", 4),
        shows("With mixing it returns blurred", there_and_back(.5)["concentration"], "<", 4),
    ]


def invariants():
    def content(x):
        top = predict(**x | dict(x=predict(**x)["position"]))
        return top["concentration"] * top["width"], x["peak"] * x["sigma"]

    def alongside(x):
        # Riding with the flow must show the same pulse as standing still in a flow that does not move.
        still = predict(**x | dict(velocity=0, x=x["x"] - x["velocity"] * x["time"]))
        return predict(**x)["concentration"], still["concentration"]

    return [holds("Peak times width preserved, each alone without mixing", sample, content),
            holds("Moving along with the flow changes nothing", sample, alongside)]


def _drift(latitude, before, shift, after, *, rotation=True, tide=True):
    """Condition the hourly velocity field on both flanks and the integral through the gap."""
    import numpy as np

    # East + i north. The inertial component turns clockwise north of the equator.
    h = np.arange(36)
    lag = h[:, None] - h
    cov = np.exp(-abs(lag) / 72) + .002 * np.eye(36)
    if tide:
        cov += .125 * np.cos(2 * np.pi * lag / 12.42)
    if rotation:
        rate = 2 * np.pi * np.sin(np.radians(latitude)) / 11.967
        cov = cov + .5 * np.exp(-abs(lag) / 24 - 1j * rate * lag)
    # One row per observed hour, then one for the entire missing half day.
    obs = np.vstack((np.eye(36)[h // 12 != 1], h // 12 == 1))
    cross = cov @ obs.T
    weights = np.linalg.solve(obs @ cross, np.r_[before, after, shift])
    return cross[12:24] @ weights


def _crossing(steps, shift):
    """Project onto the chord and take the first crossing, including when the current reverses."""
    x = 0.
    for hour, velocity in enumerate((steps / shift).real):
        end = _position(x, velocity, 1)
        if end >= .5:
            return float(hour + (.5 - x) / velocity)
        x = end
    raise ValueError("The track does not reach the midpoint")


def drifter_crossing(latitude, before, shift, after):
    """Hours to cross the perpendicular bisector of a 12 h gap. Supply east/north displacements in meters.

    Both flanks are 12 hourly steps in time order. Only the net displacement is known inside the gap.
    """
    import numpy as np

    steps = np.asarray([*before, shift, *after], dtype=float)
    if (len(before) != 12 or len(after) != 12 or steps.shape != (25, 2) or not np.isfinite(steps).all()
            or not -90 < latitude < 90 or not steps[12].any()):
        raise ValueError("Need a latitude, two 12-hour tracks and a nonzero displacement between them")
    track = steps[:, 0] + 1j * steps[:, 1]
    d = track[12]
    return _crossing(_drift(latitude, track[:12], d, track[13:]), d)


def _at_sea(row):
    import numpy as np

    dm = np.column_stack((row["east_dm"], row["north_dm"]))
    steps = dm / 10
    for i in range(12, 60, 12):
        left, hidden, right = steps[i - 12:i], steps[i:i + 12], steps[i + 12:i + 24]
        shift = dm[i:i + 12].sum(axis=0) / 10
        if not shift.any():  # No perpendicular bisector.
            continue
        lat = row["latitude"] + steps[:i, 1].sum() / 111195
        d = complex(*shift)
        a, b = (s[:, 0] + 1j * s[:, 1] for s in (left, right))
        actual = _crossing(hidden[:, 0] + 1j * hidden[:, 1], d)
        t = np.arange(13) / 12
        cubic = d * t**2 * (3 - 2 * t) + 12 * t * (1 - t) * ((1 - t) * a[-1] - t * b[0])
        # All three advance river rules correspond to steady motion between the two GPS fixes.
        guesses = (drifter_crossing(lat, left, shift, right), 6, 6, 6,
                   _crossing(np.diff(cubic), d), _crossing(_drift(lat, a, d, b, rotation=False), d),
                   _crossing(_drift(lat, a, d, b, tide=False), d))
        yield [100 * abs(guess / actual - 1) for guess in guesses]


def evidence():
    """Recover arrival from surrounding observations. Keep the upstream-only dye forecasts for comparison."""
    from .diffusion import data_by_dye

    arrival, length, data = {}, {}, table("rivers")
    for river, dye in data_by_dye(data["rows"]).items():
        arrival[river], length[river] = [], []
        for stations in dye:
            (a, b), c = stations[:2], stations[-1]
            hours = b["peak_h"] - a["peak_h"]
            speed = (b["km"] - a["km"]) / hours
            root = (b["km"] ** 2 - a["km"] ** 2) / hours
            upstream = b["peak_h"] + (c["km"] - b["km"]) / speed
            first, second, third = (s["last_h"] - s["first_h"] for s in (a, b, c))
            # At the second station measure the rise time to the peak. Scale its width from the
            # observed passage and, with less weight, from diffusive spreading in transit.
            start = c["first_h"]
            rise = b["peak_h"] - b["first_h"]
            fraction = start + rise * third / second
            spread = start + rise * sqrt(start / b["first_h"])
            prev = stations[-2]
            recent = start + third * (prev["peak_h"] - prev["first_h"]) / (prev["last_h"] - prev["first_h"])
            guesses = (.75 * fraction + .25 * spread, upstream, b["peak_h"] + (c["km"]**2 - b["km"]**2) / root,
                       b["peak_h"] * c["km"] / b["km"], spread, fraction, recent)
            arrival[river].append([100 * abs(guess / c["peak_h"] - 1) for guess in guesses])
            mixing = max(0, (second ** 2 - first ** 2) / (2 * hours))
            wide = predict(0, speed, c["peak_h"] - b["peak_h"], second, 1, 0, mixing=mixing)["width"]
            length[river].append([100 * abs(guess / third - 1) for guess in (wide, second)])
    head = dict(unit="rivers", source=data["source"], locator=data["locator"])
    tracks = table("drifters")
    for row in tracks["rows"]:
        arrival.setdefault(row["cell"], []).extend(_at_sea(row))
    return [
        versus(arrival, rivals=["upstream speed or steady drift", "root of time or steady drift",
                               "speed since release or steady drift", "diffusive rise or a cubic track",
                               "second rise fraction or drift without rotation", "last rise fraction or drift without tides"],
               unit="rivers and ocean regions", error="% of arrival time off", source=tracks["source"],
               locator=tracks["locator"] + " Rivers: " + data["source"] + " " + data["locator"],
               scope="Reconstruct the dye peak from both edges or the first halfway crossing from both sides of "
                     "a 12-hour GPS gap. The gain needs ocean tracks. No advance warning."),
        versus(length, rivals=["a pulse that never broadens"], error="% of passing time off", gives="width",
               scope="How long the cloud takes to pass the last station.", **head),
    ]


def checks():
    return [
        compare("Preserved peak", predict(0, 2, 3, 1, 4, 6)["concentration"], 4,
                method="a parcel at the maximum keeps its value"),
        compare("Reverse motion", predict(1, -3, 2, 2, 1, 0)["position"], -5,
                method="two backward translations of 3 m"),
        compare("Belt loading one width away", predict(2, 3, 4, 1, 2, 15)["concentration"], 1.2130613194252668,
                method="initial loading at 3 m carried 12 m"),
        compare("Peak halved by mixing", predict(0, 2, 3, 1, 4, 6, mixing=0.5)["concentration"], 2,
                method="width doubled from 1 to 2 m at fixed content"),
    ]
