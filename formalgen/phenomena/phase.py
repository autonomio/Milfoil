"""Phase change and coexistence."""

from math import isfinite, ulp

from . import compare


SPEC = {
    "title": "Phase change and coexistence",
    "native": "An equilibrium mixture absorbs heat at its transition temperature and fixed pressure.",
    "relation": "At coexistence the high-enthalpy fraction changes by Q/(mL).",
    "inputs": {
        "mass": "kg",
        "latent_heat": "J/kg",
        "initial_fraction": "high-enthalpy mass fraction",
        "energy": "J signed",
    },
    "outputs": {"fraction": "high-enthalpy mass fraction", "converted_mass": "kg signed"},
    "domain": "Positive mass and latent heat. Both fractions in [0,1]. Reject heat beyond "
              "coexistence. No sensible heating or supercooling.",
    "example": {"mass": 2, "latent_heat": 334000, "initial_fraction": 0.25, "energy": 167000},
    "transfers": [{
        "target": "Vapor quality in a boiler",
        "mapping": "Replace the latent heat of fusion with the enthalpy of vaporization at the chosen "
                   "pressure.",
        "limit": "One pure substance at equilibrium. Heat exchange with the surroundings must be "
                 "included in net energy.",
    }],
    "sources": [
        "https://coolprop.org/coolprop/HighLevelAPI",
    ],
}


def predict(mass, latent_heat, initial_fraction, energy):
    if min(mass, latent_heat) <= 0 or not 0 <= initial_fraction <= 1:
        raise ValueError(SPEC["domain"])
    capacity = mass * latent_heat
    if not isfinite(capacity) or capacity == 0:
        raise ValueError(SPEC["domain"])
    # Allow one rounding step at a coexistence endpoint, never extrapolate a phase fraction.
    delta = energy / capacity
    fraction = initial_fraction + delta
    if not -ulp(initial_fraction) <= fraction <= 1 + ulp(1.0):
        raise ValueError(SPEC["domain"])
    return dict(fraction=min(1, max(0, fraction)), converted_mass=energy / latent_heat)


def checks():
    return [
        compare("Half melted", predict(2, 334000, 0.25, 167000)["fraction"], 0.5,
                method="an extra half kilogram melts into the initial half kilogram"),
        compare("Return to the lower phase", predict(2, 334000, 0.25, -167000)["fraction"], 0,
                method="withdraw all stored latent energy"),
        compare("Vaporized mass", predict(4, 2000000, 0, 1000000)["converted_mass"], 0.5,
                method="half the energy required for one kilogram"),
    ]
