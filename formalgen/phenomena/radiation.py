"""Emission, absorption and scattering."""

from math import exp, expm1, log

from . import compare, finite_inputs


SPEC = {
    "title": "Emission, absorption and scattering",
    "native": "A monochromatic beam crosses a uniform layer with absorption and a constant source function.",
    "relation": "I(L) = I₀ exp(−κL) + S(1 − exp(−κL)).",
    "inputs": {"incident": "W/(m² sr)", "source": "W/(m² sr)", "absorption": "1/m", "length": "m"},
    "outputs": {"radiance": "W/(m² sr)", "transmission": "dimensionless fraction"},
    "domain": "Nonnegative inputs. Constant monochromatic source function S. No scattering, "
              "stimulated gain or surface reflections.",
    "example": {"incident": 4, "source": 1, "absorption": 0.3, "length": 2},
    "transfers": [{
        "target": "Optical depth in a filter stack",
        "mapping": "Set the source to zero. Add absorption coefficient times length across layers.",
        "limit": "Serial layers without reflections or coherent interference. Transmission applies to "
                 "intensity.",
    }],
    "sources": [
        "https://goldbook.iupac.org/terms/view/B00626",
        "https://www.atmos.washington.edu/academic/Courses.html",
    ],
}


@finite_inputs(SPEC)
def predict(incident, source, absorption, length):
    if min(incident, source, absorption, length) < 0:
        raise ValueError(SPEC["domain"])
    depth = absorption * length
    transmission = exp(-depth)
    return dict(radiance=incident * transmission - source * expm1(-depth), transmission=transmission)


def checks():
    return [
        compare("Equilibrium beam", predict(4, 4, 0.7, 3)["radiance"], 4,
                method="equal absorption and emission"),
        compare("Half an optical transmission", predict(0, 6, log(2), 1)["radiance"], 3,
                method="half of the source radiance reaches the exit"),
        compare("Two half-transmitting filters", predict(10, 0, log(2), 2)["radiance"], 2.5,
                method="two successive halvings of intensity"),
    ]
