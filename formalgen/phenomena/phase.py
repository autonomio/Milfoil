"""Phase change and coexistence."""

from math import isfinite, log, log1p, ulp

from . import compare
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Phase change and coexistence",
    "native": "An equilibrium mixture absorbs heat at its transition temperature. The pressure sets that temperature.",
    "relation": "At coexistence the high-enthalpy fraction changes by Q/(mL(T)) while temperature stays at T. "
                "Integrate d ln p/dT = L(T)/(R T²) with L(T) = L₀ + c(T − T₀). At c = 0, 1/T = 1/T₀ − (R/L₀) ln(p/p₀).",
    "inputs": {
        "mass": "kg",
        "latent_heat": "J/kg at the reference temperature",
        "initial_fraction": "high-enthalpy mass fraction",
        "energy": "J signed",
        "reference_K": "K transition temperature at the reference pressure",
        "pressure": "ratio to the reference pressure",
        "gas": "J/(kg K) gas constant of the vapor, zero for melting",
        "latent_slope": "change c in latent heat per kelvin, J/(kg K)",
    },
    "outputs": {"fraction": "high-enthalpy mass fraction", "converted_mass": "kg signed", "transition_K": "K"},
    "domain": "Positive mass, latent heat, temperature and pressure. Nonnegative gas constant. Both fractions in [0,1]. "
              "Reject heat beyond coexistence. A negative slope is allowed for an ideal vapor at or below reference pressure. "
              "No sensible heating or supercooling.",
    "example": {"mass": 2, "latent_heat": 334000, "initial_fraction": 0.25, "energy": 167000, "reference_K": 273.15,
                "pressure": 1, "gas": 0, "latent_slope": 0},
    "transfers": [{
        "target": "Vapor quality in a boiler",
        "mapping": "Use the enthalpy of vaporization at reference pressure. The slope approximates the difference between "
                   "the vapor and liquid heat capacities.",
        "limit": "One pure substance at equilibrium. Heat exchange with the surroundings must be "
                 "included in net energy.",
    }],
    "sources": [
        "https://coolprop.org/coolprop/HighLevelAPI",
        "https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Thermodynamics_and_Chemical_"
        "Equilibrium_%28Ellgen%29/12%3A_Applications_of_the_Thermodynamic_Criteria_for_Change/12.09%3A_The_Clausius-Clapeyron_Equation",
    ],
}


def predict(mass, latent_heat, initial_fraction, energy, reference_K=273.15, pressure=1, gas=0, latent_slope=0):
    if not all(map(isfinite, (mass, latent_heat, energy, reference_K, pressure, gas, latent_slope))) or gas < 0 or min(
            mass, latent_heat, reference_K, pressure) <= 0 or not 0 <= initial_fraction <= 1:
        raise ValueError(SPEC["domain"])
    if latent_slope > 0 or (latent_slope and (not gas or pressure > 1)):
        raise ValueError(SPEC["domain"])
    cold = 1 / reference_K - gas / latent_heat * log(pressure)
    if latent_slope and pressure < 1:
        # z = T₀/T − 1. Increasing latent heat on cooling bounds z by its constant-heat solution.
        drop = -gas * log(pressure)
        lo, hi = 0., drop * reference_K / latent_heat
        for _ in range(60):
            z = (lo + hi) / 2
            if latent_heat / reference_K * z - latent_slope * (z - log1p(z)) < drop:
                lo = z
            else:
                hi = z
        cold = (1 + z) / reference_K
        latent_heat -= latent_slope * reference_K * (z / (1 + z))
    capacity = mass * latent_heat
    if not isfinite(capacity) or capacity == 0 or not isfinite(cold) or cold <= 0:
        raise ValueError(SPEC["domain"])
    # Allow one rounding step at a coexistence endpoint, never extrapolate a phase fraction.
    delta = energy / capacity
    fraction = initial_fraction + delta
    if not -ulp(initial_fraction) <= fraction <= 1 + ulp(1.0):
        raise ValueError(SPEC["domain"])
    return dict(fraction=min(1, max(0, fraction)), converted_mass=energy / latent_heat, transition_K=1 / cold)


def sample(r):
    mass, latent, start = r.uniform(.1, 5), r.uniform(1e5, 3e6), r.uniform(0, 1)
    slope = r.choice([0, r.uniform(-2000, -100)])
    return dict(mass=mass, latent_heat=latent, initial_fraction=start, energy=mass * latent * (r.uniform(0, 1) - start),
                reference_K=r.uniform(200, 600), pressure=10 ** r.uniform(-1, 0 if slope else .5),
                gas=r.uniform(50, 300) if slope else r.choice([0, r.uniform(50, 300)]), latent_slope=slope)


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
        latent = x["latent_heat"] + x["latent_slope"] * (y["transition_K"] - x["reference_K"])
        return x["energy"] / 1e6, latent * x["mass"] * (y["fraction"] - x["initial_fraction"]) / 1e6

    def steps(x):
        step = x | dict(pressure=x["pressure"] ** .5)
        halfway = predict(**step)["transition_K"]
        latent = x["latent_heat"] + x["latent_slope"] * (halfway - x["reference_K"])
        return predict(**step | dict(reference_K=halfway, latent_heat=latent))["transition_K"], predict(**x)["transition_K"]

    return [holds("Net energy equals latent heat times converted mass", sample, energy),
            holds("Two pressure steps move the temperature as one", sample, steps)]


def evidence():
    """Liquids boiling under reduced pressure, forecast from a latent heat measured in a calorimeter."""
    errors, data, R = {}, table("phase"), 8.314462618
    # Share of the boiling point lost for each fall of the pressure by a factor of e.
    fall = {row["liquid"]: (1 - row["boiling_there_K"] / row["boiling_K"]) / log(1.01325 / row["pressure_bar"]) for row in data["rows"]}
    for row in data["rows"]:
        top, seen, pressure = row["boiling_K"], row["boiling_there_K"], row["pressure_bar"] / 1.01325
        latent = 1000 * row["latent_kJ_per_mol"]
        guesses = (predict(1, latent, 0, 0, top, pressure, R, latent_slope=-55)["transition_K"],
                   *(predict(1, latent, 0, 0, reference_K=top, pressure=pressure, gas=R)["transition_K"]
                     for latent in (1000 * row["latent_kJ_per_mol"], 101 * top)),
                   top * (1 + usual(fall, row["liquid"]) * log(pressure)))
        errors[row["liquid"]] = [[100 * abs(guess - seen) / (top - seen) for guess in guesses]]
    return [versus(errors, rivals=["constant latent heat", "one latent heat per degree of boiling point for all liquids",
                                   "the usual fall of other liquids"],
                   unit="liquids",
                   error="% of the fall in boiling point off", source=data["source"], locator=data["locator"],
                   scope="Boiling point at 0.1 to 0.5 bar from the one at normal pressure. The slope of −55 J/(mol K) and the "
                         "rival's 101 J/(mol K) per degree of boiling point were chosen on development liquids.")]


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
