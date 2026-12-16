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


@finite_inputs(SPEC)
def predict(center, velocity, time, sigma, peak, x, mixing=0):
    if sigma <= 0 or min(time, peak, mixing) < 0:
        raise ValueError(SPEC["domain"])
    position = center + velocity * time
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


def evidence():
    """Dye clouds in rivers. The first two stations set speed and mixing, and the last one is forecast."""
    from .diffusion import data_by_dye

    arrival, length, data = {}, {}, table("rivers")
    for river, dye in data_by_dye(data["rows"]).items():
        arrival[river], length[river] = [], []
        for stations in dye:
            (a, b), c = stations[:2], stations[-1]
            hours = b["peak_h"] - a["peak_h"]
            speed = (b["km"] - a["km"]) / hours
            root = (b["km"] ** 2 - a["km"] ** 2) / hours
            lens = b["peak_h"] + (c["km"] - b["km"]) / speed
            arrival[river].append([100 * abs(guess / c["peak_h"] - 1) for guess in (
                lens, b["peak_h"] + (c["km"] ** 2 - b["km"] ** 2) / root, b["peak_h"] * c["km"] / b["km"])])
            first, second, third = (s["last_h"] - s["first_h"] for s in (a, b, c))
            mixing = max(0, (second ** 2 - first ** 2) / (2 * hours))
            wide = predict(0, speed, c["peak_h"] - b["peak_h"], second, 1, 0, mixing=mixing)["width"]
            length[river].append([100 * abs(guess / third - 1) for guess in (wide, second)])
    head = dict(unit="rivers", source=data["source"], locator=data["locator"])
    return [
        versus(arrival, rivals=["distance growing as the root of time", "the same speed since the start"],
               error="% of arrival time off",
               scope="When the peak of a dye cloud reaches the last station.", **head),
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
