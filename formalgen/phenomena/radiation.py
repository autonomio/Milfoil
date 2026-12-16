"""Emission, absorption and scattering."""

from math import exp, expm1, log, sqrt
from statistics import mean, median

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Emission, absorption and scattering",
    "native": "A monochromatic beam crosses a uniform layer that absorbs, emits with a constant source function and "
              "may scatter light back.",
    "relation": "Two streams, dI₊/dz = −(κ+β)I₊ + βI₋ + κS and the mirror image for I₋, with no light entering from "
                "behind. Without scattering I(L) = I₀ exp(−κL) + S(1 − exp(−κL)).",
    "inputs": {"incident": "W/(m² sr)", "source": "W/(m² sr)", "absorption": "1/m", "length": "m",
               "scattering": "1/m sent backward"},
    "outputs": {"radiance": "W/(m² sr)", "transmission": "dimensionless fraction", "reflected": "W/(m² sr)"},
    "domain": "Nonnegative inputs. Constant monochromatic source function S. No stimulated gain or surface "
              "reflections. Scattering sends light straight back.",
    "example": {"incident": 4, "source": 1, "absorption": 0.3, "length": 2, "scattering": 0},
    "transfers": [{
        "target": "Optical depth in a filter stack",
        "mapping": "Set the source to zero. Add absorption coefficient times length across layers.",
        "limit": "Serial layers without reflections or coherent interference. Transmission applies to "
                 "intensity.",
    }, {
        "target": "Daylight below the sea surface",
        "mapping": "With no source or backscatter, use the measured fall through one layer to estimate effective "
                   "absorption in the next. The comparison adjusts for depth and typical transmission at that depth.",
        "limit": "Broadband light in ten-meter layers. The comparison does not test the scattering term or forecast "
                 "an entire profile from a single surface reading.",
    }],
    "sources": [
        "https://goldbook.iupac.org/terms/view/B00626",
        "https://www.atmos.washington.edu/academic/Courses.html",
    ],
}


@finite_inputs(SPEC)
def predict(incident, source, absorption, length, scattering=0):
    if min(incident, source, absorption, length, scattering) < 0:
        raise ValueError(SPEC["domain"])
    if not scattering:
        depth = absorption * length
        transmission = exp(-depth)
        return dict(radiance=incident * transmission - source * expm1(-depth), transmission=transmission, reflected=0)
    both = absorption + scattering
    decay = sqrt(absorption * (absorption + 2 * scattering))
    if decay:
        back = -expm1(-2 * decay * length)
        # (both − decay) written without cancellation.
        bottom = 2 * decay + scattering * scattering / (both + decay) * back
        transmission, reflection = 2 * decay * exp(-decay * length) / bottom, scattering * back / bottom
    else:
        transmission = 1 / (1 + scattering * length)
        reflection = scattering * length * transmission
    emitted = source * (1 - transmission - reflection)
    return dict(radiance=incident * transmission + emitted, transmission=transmission,
                reflected=incident * reflection + emitted)


def sample(r):
    return dict(incident=r.uniform(0, 10), source=r.uniform(0, 10), absorption=r.choice([0, r.uniform(0, 3)]),
                length=r.uniform(0, 5), scattering=r.choice([0, r.uniform(0, 3)]))


def own_test():
    def through(length, scattering):
        return predict(1, 0, .3, length, scattering=scattering)["transmission"]

    return [
        shows("Two equal layers multiply their transmissions", through(4, 0), "=", through(2, 0) ** 2),
        shows("Light bouncing between scattering layers breaks the rule", through(4, .5), ">", through(2, .5) ** 2),
    ]


def invariants():
    def enclosed(x):
        # Lit equally from both sides, a layer at the source radiance sends out exactly that.
        y = predict(**x | dict(incident=x["source"]))
        return y["radiance"] + x["source"] * reflectance(x), x["source"]

    def reflectance(x):
        return predict(**x | dict(incident=1, source=0))["reflected"]

    def stack(x):
        # Rays bouncing between two thinner layers add up to the thicker one.
        parts = [x | dict(length=x["length"] * share) for share in (.3, .7)]
        (a, r), (b, q) = ((predict(**p)["transmission"], reflectance(p)) for p in parts)
        return a * b / (1 - r * q), predict(**x)["transmission"]

    return [holds("Radiance equal to source stays fixed", sample, enclosed),
            holds("Two layers stacked equal one layer of their joint length", sample, stack)]


def _layer(a, b, index, typical, shift, first_shift):
    """Reduce effective absorption most at the first forecast. Halve the correction at each step down."""
    local, other = log(a / b) / 10, -log(typical) / 10
    correction = .5 ** index
    adjusted = local * (1 - .25 * correction)

    def through(rate):
        return predict(b, 0, rate, 10)["radiance"]

    def shifted(delta):
        return b * min(1, max(0, b / a + delta))

    return (through(.75 * adjusted + .25 * other), max(0, 2 * b - a), b * typical, through(local),
            through(.75 * local + .25 * other), through(adjusted), shifted(shift), shifted(first_shift * correction),
            through(.75 * local), shifted(first_shift), b)


def evidence():
    """Use two readings per forecast. Each cruise has one vote regardless of its depth or number of casts."""
    layers, errors, data = {}, {}, table("radiation")
    for row in data["rows"]:
        light = row["light"]
        for i, (a, b, c) in enumerate(zip(light, light[1:], light[2:])):
            if a > b > .5:
                layers.setdefault(i, {}).setdefault(row["cruise"], []).append((a, b, c))
    shifts = {i: {name: median(c / b - b / a for a, b, c in casts) for name, casts in cruises.items()}
              for i, cruises in layers.items()}
    for i, cruises in layers.items():
        left = {name: mean(c / b for _, b, c in casts) for name, casts in cruises.items()}
        for name, casts in cruises.items():
            references = usual(left, name, mean), usual(shifts[i], name), usual(shifts[0], name)
            for a, b, c in casts:
                guesses = _layer(a, b, i, *references)
                errors.setdefault(name, []).append([100 * abs(guess - c) / a for guess in guesses])
    return [versus(errors, rivals=["the same loss every meter", "the usual transmission at this depth",
                                   "absorption from the preceding layer", "pooled absorption without a depth correction",
                                   "a depth correction alone", "the usual change in transmission", "a change halving at each step",
                                   "a fixed reduction in absorption", "a fixed change in transmission", "no loss"],
                   unit="cruises", error="% of the first reading off", source=data["source"], locator=data["locator"],
                   scope="Daylight from 5 to 105 m in 351 northeast Atlantic casts. Forecast ten meters ahead from a falling "
                         "pair of readings. Development cruises suggest reducing absorption by 25% for the first forecast "
                         "and halving that correction at each step. Give absorption inferred from typical transmission at "
                         "that depth one quarter of the weight. The 25 m forecasts alone are inconclusive.")]


def checks():
    return [
        compare("Equilibrium beam", predict(4, 4, 0.7, 3)["radiance"], 4,
                method="equal absorption and emission"),
        compare("Half an optical transmission", predict(0, 6, log(2), 1)["radiance"], 3,
                method="half of the source radiance reaches the exit"),
        compare("Two half-transmitting filters", predict(10, 0, log(2), 2)["radiance"], 2.5,
                method="two successive halvings of intensity"),
        compare("Pure scatterer", predict(6, 0, 0, 2, scattering=1)["transmission"], 1 / 3,
                method="one of three equal steps for a random walk between the faces"),
        compare("Deep scattering layer", predict(1, 0, 1, 1e3, scattering=1.5)["reflected"], 1 / 3,
                method="root of βR² − 2(κ+β)R + β = 0"),
    ]
