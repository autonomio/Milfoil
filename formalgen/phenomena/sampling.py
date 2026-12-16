"""Sensing, sampling and observation."""

from math import cos, pi, remainder, sin, tau

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Sensing, sampling and observation",
    "native": "A sensor reads a sinusoid at a fixed rate and averages over the time it stays open. Find the lowest "
              "indistinguishable nonnegative frequency and what is left of the swing.",
    "relation": "Fold frequency f modulo sample rate into [0, sample_rate/2] and evaluate the sampled cosine. Averaging over an "
                "exposure T leaves sin(πfT)/(πfT) of the swing.",
    "inputs": {"frequency": "Hz", "sample_rate": "samples/s", "index": "zero-based sample number",
               "phase": "cycles already passed at sample zero", "exposure": "seconds each reading averages over, centered on it"},
    "outputs": {"alias": "Hz", "sample": "reading of a cosine with unit amplitude",
                "swing": "signed share of the amplitude left after averaging",
                "backwards": "1 if the slow copy runs the other way, else 0"},
    "domain": "Nonnegative frequency and exposure, positive sample rate, ratio at most 1000000, integer sample "
              "number 0 to 1000000. Uniform noiseless samples.",
    "example": {"frequency": 7, "sample_rate": 10, "index": 2, "phase": 0, "exposure": 0},
    "transfers": [{
        "target": "Spoke motion under a strobe",
        "mapping": "Replace cycles per second by spoke passages per second and sampling by flash frequency.",
        "limit": "Observable is one cosine projection, so a single sensor cannot tell the direction. Exposure is the length of "
                 "a flash.",
    }, {
        "target": "Tides read once a day",
        "mapping": "One reading per day folds the half-day tide of the moon to a slow swing of 14.8 days.",
        "limit": "Other tides fold too. The sun's half-day tide folds to a standstill.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(frequency, sample_rate, index, phase=0, exposure=0):
    if (frequency < 0 or sample_rate <= 0 or exposure < 0 or frequency / sample_rate > 1e6
            or not 0 <= index <= 1_000_000 or int(index) != index):
        raise ValueError(SPEC["domain"])
    folded = remainder(frequency, sample_rate)
    blur = frequency * exposure
    # A whole number of cycles averages to zero exactly.
    swing = 1.0 if not blur else 0.0 if blur == int(blur) else sin(pi * remainder(blur, 2)) / (pi * blur)
    return dict(alias=abs(folded), sample=swing * cos(tau * ((folded / sample_rate * index + phase) % 1)), swing=swing,
                backwards=int(-sample_rate / 2 < folded < 0))


def sample(r):
    return dict(frequency=r.uniform(0, 40), sample_rate=r.uniform(1, 20), index=r.randint(0, 200), phase=r.choice([0, r.random()]),
                exposure=r.choice([0, r.uniform(0, .2)]))


def own_test():
    def gap(rate):
        return max(abs(predict(7, rate, i)["sample"] - predict(3, rate, i)["sample"]) for i in range(40))

    return [
        shows("At ten readings a second 7 Hz and 3 Hz give the same record", gap(10) + 1, "=", 1),
        shows("At twenty readings a second the two differ", gap(20), ">", 1),
        shows("A sensor open for a whole cycle sees no swing at all", predict(5, 100, 3, exposure=.2)["swing"], "=", 0),
        shows("Read ten times in nine turns, a wheel seems to run backwards", predict(9, 10, 0)["backwards"], "=", 1),
    ]


def invariants():
    def shifted(x):
        x = x | dict(exposure=0)
        return (predict(**x)["sample"],
                predict(**x | dict(frequency=x["frequency"] + 3 * x["sample_rate"]))["sample"])

    def thinned(x):
        return (predict(**x | dict(index=2 * x["index"]))["sample"],
                predict(**x | dict(sample_rate=x["sample_rate"] / 2))["sample"])

    def later(x):
        turned = x["phase"] + x["frequency"] / x["sample_rate"]
        return (predict(**x | dict(index=x["index"] + 1))["sample"], predict(**x | dict(phase=turned))["sample"])

    return [holds("Integer sample-rate shifts give identical samples", sample, shifted),
            holds("Every second reading is the record of half the rate", sample, thinned),
            holds("Starting one reading later only moves the phase", sample, later)]


def evidence():
    """Water level at midnight. Folding the moon's tide gives its slow swing, whose size is read off the first 29 days."""
    import numpy as np

    errors, data = {}, table("tides")
    moon = 24 / 12.4206012  # Cycles per day of the main lunar tide.
    for row in data["rows"]:
        level = np.array(row["midnight_cm"])
        waves = np.array([[1, *(predict(moon, 1, day, phase)["sample"] for phase in (0, -.25))] for day in range(len(level))])
        fitted = waves @ np.linalg.lstsq(waves[:29], level[:29], rcond=None)[0]
        average = level[:29].mean()
        errors[row["station"]] = [[abs(guess - level[day]) for guess in (fitted[day], average, level[14 + (day - 29) % 15])]
                                  for day in range(29, len(level))]
    return [versus(errors, rivals=["a level that stays at its average", "the last 15 days over again"], unit="tide gauges",
                   error="cm off", source=data["source"], locator=data["locator"],
                   scope="Tells that the slow swing seen once a day is the folded tide. Weather and the smaller tides stay in "
                         "the error.")]


def checks():
    return [
        compare("Above Nyquist", predict(7, 10, 1)["alias"], 3,
                method="seven and negative three differ by one sampling rate"),
        compare("Nyquist samples", predict(5, 10, 3)["sample"], -1,
                method="alternating sequence starts with positive one"),
        compare("Frozen wheel", predict(30, 10, 7)["sample"], 1,
                method="three complete spoke cycles per flash"),
        compare("Half a cycle of exposure", predict(2, 10, 0, exposure=.25)["swing"], 2 / pi,
                method="mean of a cosine over its upper half"),
        compare("Average over the opening", predict(3, 7, 4, .2, .11)["sample"],
                sum(cos(tau * (3 * (4 / 7 + (k + .5) / 1000 * .11 - .055) + .2)) for k in range(1000)) / 1000, atol=1e-6,
                method="mean of 1000 readings inside the opening"),
    ]
