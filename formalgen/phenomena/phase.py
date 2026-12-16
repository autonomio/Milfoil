"""Phase change and coexistence."""

from math import isfinite, log, ulp

from . import compare
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Phase change and coexistence",
    "native": "An equilibrium mixture absorbs heat at its transition temperature. The pressure sets that temperature.",
    "relation": "At coexistence the high-enthalpy fraction changes by Q/(mL) while the temperature stays at T, where "
                "1/T = 1/T₀ − (R/L) ln(p/p₀).",
    "inputs": {
        "mass": "kg",
        "latent_heat": "J/kg",
        "initial_fraction": "high-enthalpy mass fraction",
        "energy": "J signed",
        "reference_K": "K transition temperature at the reference pressure",
        "pressure": "ratio to the reference pressure",
        "gas": "J/(kg K) gas constant of the vapor, zero for melting",
    },
    "outputs": {"fraction": "high-enthalpy mass fraction", "converted_mass": "kg signed", "transition_K": "K"},
    "domain": "Positive mass, latent heat, temperature and pressure. Nonnegative gas constant. Both fractions in [0,1]. "
              "Reject heat beyond coexistence. Latent heat constant, vapor ideal. No sensible heating or supercooling.",
    "example": {"mass": 2, "latent_heat": 334000, "initial_fraction": 0.25, "energy": 167000, "reference_K": 273.15,
                "pressure": 1, "gas": 0},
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


def predict(mass, latent_heat, initial_fraction, energy, reference_K=273.15, pressure=1, gas=0):
    if not all(map(isfinite, (mass, latent_heat, energy, reference_K, pressure, gas))) or gas < 0 or min(
            mass, latent_heat, reference_K, pressure) <= 0 or not 0 <= initial_fraction <= 1:
        raise ValueError(SPEC["domain"])
    capacity = mass * latent_heat
    cold = 1 / reference_K - gas / latent_heat * log(pressure)
    if not isfinite(capacity) or capacity == 0 or cold <= 0:
        raise ValueError(SPEC["domain"])
    # Allow one rounding step at a coexistence endpoint, never extrapolate a phase fraction.
    delta = energy / capacity
    fraction = initial_fraction + delta
    if not -ulp(initial_fraction) <= fraction <= 1 + ulp(1.0):
        raise ValueError(SPEC["domain"])
    return dict(fraction=min(1, max(0, fraction)), converted_mass=energy / latent_heat, transition_K=1 / cold)


def sample(r):
    mass, latent, start = r.uniform(.1, 5), r.uniform(1e5, 3e6), r.uniform(0, 1)
    return dict(mass=mass, latent_heat=latent, initial_fraction=start, energy=mass * latent * (r.uniform(0, 1) - start),
                reference_K=r.uniform(200, 600), pressure=10 ** r.uniform(-1, .5), gas=r.choice([0, r.uniform(50, 300)]))


def own_test():
    water = dict(mass=1, latent_heat=2.257e6, initial_fraction=.2, reference_K=373.15, gas=461.5)
    cool, hot = (predict(**water, energy=q) for q in (0, 1e6))
    return [
        shows("Heat during coexistence changes the fraction", hot["fraction"], ">", cool["fraction"]),
        shows("It does not change the temperature", hot["transition_K"], "=", cool["transition_K"]),
        shows("Lower pressure does", predict(**water, energy=1e6, pressure=.5)["transition_K"], "<", hot["transition_K"]),
    ]


def invariants():
    def energy(x):
        y = predict(**x)
        return x["energy"] / 1e6, x["latent_heat"] * x["mass"] * (y["fraction"] - x["initial_fraction"]) / 1e6

    def steps(x):
        step = x | dict(pressure=x["pressure"] ** .5)
        return predict(**step | dict(reference_K=predict(**step)["transition_K"]))["transition_K"], predict(**x)["transition_K"]

    return [holds("Net energy equals latent heat times converted mass", sample, energy),
            holds("Two pressure steps move the temperature as one", sample, steps)]


def evidence():
    """Liquids boiling under reduced pressure, forecast from a latent heat measured in a calorimeter."""
    errors, data, R = {}, table("phase"), 8.314462618
    # Share of the boiling point lost for each fall of the pressure by a factor of e.
    fall = {row["liquid"]: (1 - row["boiling_there_K"] / row["boiling_K"]) / log(1.01325 / row["pressure_bar"]) for row in data["rows"]}
    for row in data["rows"]:
        top, seen, pressure = row["boiling_K"], row["boiling_there_K"], row["pressure_bar"] / 1.01325
        guesses = (*(predict(1, latent, 0, 0, reference_K=top, pressure=pressure, gas=R)["transition_K"]
                     for latent in (1000 * row["latent_kJ_per_mol"], 101 * top)),
                   top * (1 + usual(fall, row["liquid"]) * log(pressure)))
        errors[row["liquid"]] = [[100 * abs(guess - seen) / (top - seen) for guess in guesses]]
    return [versus(errors, rivals=["one latent heat per degree of boiling point for all liquids", "the usual fall of other liquids"],
                   unit="liquids",
                   error="% of the fall in boiling point off", source=data["source"], locator=data["locator"],
                   scope="Boiling point at 0.1 to 0.5 bar from the one at normal pressure. One guess takes 101 J/(mol K), the "
                         "best single value on the liquids used for choices.")]


def checks():
    return [
        compare("Half melted", predict(2, 334000, 0.25, 167000)["fraction"], 0.5,
                method="an extra half kilogram melts into the initial half kilogram"),
        compare("Return to the lower phase", predict(2, 334000, 0.25, -167000)["fraction"], 0,
                method="withdraw all stored latent energy"),
        compare("Vaporized mass", predict(4, 2000000, 0, 1000000)["converted_mass"], 0.5,
                method="half the energy required for one kilogram"),
        compare("Boiling point at a lower pressure", predict(1, 2e6, 0, 0, reference_K=400, pressure=0.36787944117144233,
                                                             gas=500)["transition_K"], 1 / 0.00275,
                method="one unit of log pressure adds 0.00025 to the inverse temperature"),
    ]
