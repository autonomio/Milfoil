"""Wave propagation and interference."""

from math import cos, pi, sqrt

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Wave propagation and interference",
    "native": "Two plane waves travel different distances in one medium. The second can be weaker or only partly coherent.",
    "relation": "Phase difference = 2π ΔL/λ. Intensity relative to the first path = 1 + ρ² + 2ργ cos(2π ΔL/λ), which is "
                "4 cos²(π ΔL/λ) for equal coherent waves.",
    "inputs": {"wavelength": "m", "difference": "m signed path difference", "ratio": "amplitude of the second wave over the first",
               "coherence": "share γ of steady phase relation between them"},
    "outputs": {"relative_intensity": "ratio to one path", "fringe_order": "signed path difference in wavelengths"},
    "domain": "Positive wavelength and at most one million wavelengths of path difference. Nonnegative ratio, coherence in "
              "[0,1]. Equal source phase.",
    "example": {"wavelength": 0.5, "difference": 0.25, "ratio": 1, "coherence": 1},
    "transfers": [{
        "target": "Acoustic interference",
        "mapping": "Use sound wavelength and distance difference from two synchronized speakers.",
        "limit": "Same pressure amplitude at the receiver. Ignore reflections and average over whole periods.",
    }, {
        "target": "Spring and neap tides",
        "mapping": "The moon's and the sun's tide are the two waves. Days since spring tide play the path difference and 14.77 "
                   "days the wavelength.",
        "limit": "Only the two strongest twice-daily tides. Others add changes of their own over the month.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/8-03sc-physics-iii-vibrations-and-waves-fall-2016/resources/lecture-videos/",
    ],
}


@finite_inputs(SPEC)
def predict(wavelength, difference, ratio=1, coherence=1):
    if wavelength <= 0 or abs(difference / wavelength) > 1e6 or ratio < 0 or not 0 <= coherence <= 1:
        raise ValueError(SPEC["domain"])
    order = difference / wavelength
    # Written so that equal coherent waves cancel exactly.
    return dict(relative_intensity=(1 - ratio) ** 2 + 2 * ratio * (1 - coherence)
                + 4 * ratio * coherence * cos(pi * (order % 1)) ** 2, fringe_order=order)


def sample(r):
    return dict(wavelength=r.uniform(.1, 10), difference=r.uniform(-50, 50), ratio=r.choice([1, r.uniform(0, 3)]),
                coherence=r.choice([1, r.random()]))


def own_test():
    together, half = (predict(1, d)["relative_intensity"] for d in (0, .5))
    unrelated = [predict(1, d, coherence=0)["relative_intensity"] for d in (0, .5)]
    return [
        shows("Half a wavelength more on one path and coherent waves cancel", half, "=", 0),
        shows("In step they give four times one path", together, "=", 4),
        shows("Waves without a steady phase relation do not notice", unrelated[0], "=", unrelated[1]),
    ]


def invariants():
    def whole(x):
        return (predict(**x)["relative_intensity"],
                predict(**x | dict(difference=x["difference"] + 3 * x["wavelength"]))["relative_intensity"])

    def shared(x):
        here, there = (predict(**x | dict(difference=x["difference"] + d))["relative_intensity"] for d in (0, x["wavelength"] / 2))
        return (here + there) / 2, 1 + x["ratio"] ** 2

    def rescaled(x):
        return (predict(**x)["relative_intensity"],
                predict(**x | dict(wavelength=3 * x["wavelength"], difference=3 * x["difference"]))["relative_intensity"])

    return [holds("Integer-wavelength shifts preserve intensity", sample, whole),
            holds("Interference only moves energy: points half a wavelength apart average to the sum of both", sample, shared),
            holds("Only the path difference in wavelengths matters", sample, rescaled)]


CYCLE = 14.7652942  # Days between spring tides, from the periods of the M2 and S2 tides.


def evidence():
    """The moon's and the sun's tide interfere. Published sizes of both and 20 days of heights set the date of spring tide."""
    errors, data = {}, table("tides")
    for row in data["rows"]:
        moon, sun, seen = row["m2_cm"], row["s2_cm"], row["daily_cm"]

        def tide(day, first):
            return moon * sqrt(predict(CYCLE, day - first, sun / moon)["relative_intensity"])

        first = min((i * CYCLE / 300 for i in range(300)),
                    key=lambda f: sum(abs(tide(day, f) - seen[day]) for day in range(20)))
        errors[row["station"]] = [
            [100 / moon * abs(guess - seen[day])
             for guess in (tide(day, first), sqrt(moon ** 2 + sun ** 2), seen[5 + (day - 20) % 15])]
            for day in range(20, len(seen))]
    return [versus(errors, rivals=["waves that add in power, the same tide every day", "the last 15 days over again"],
                   unit="tide gauges", error="% of the moon's tide off", source=data["source"], locator=data["locator"],
                   scope="Size of the twice-daily tide over the following 37 days. Neighboring gauges share the ocean's tide and "
                         "are not fully independent.")]


def checks():
    return [
        compare("Constructive peak", predict(2, 2)["relative_intensity"], 4,
                method="sum two equal amplitudes before squaring"),
        compare("Destructive minimum", predict(2, -1)["relative_intensity"], 0,
                method="opposite signed waveforms cancel"),
        compare("Speakers in quadrature", predict(4, 1)["relative_intensity"], 2,
                method="sum squared orthogonal pressure components"),
        compare("Wavelengths in the path difference", predict(2, 3)["fringe_order"], 1.5, method="three meters over two"),
        compare("Weaker second wave at its minimum", predict(2, 1, ratio=.5)["relative_intensity"], .25,
                method="one minus one half, squared"),
        compare("Half coherent at the maximum", predict(2, 0, coherence=.5)["relative_intensity"], 3,
                method="halfway between adding in amplitude and in power"),
    ]
