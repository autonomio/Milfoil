"""One thermal mass coupled to a constant-temperature reservoir."""

import csv
from fractions import Fraction
from importlib.resources import files
from math import exp, expm1
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus
from ..equation_catalog import check_equation, lookup
from ..unit_catalog import check_dimensions


CONDUCTOR = "modelica-standard-library/thermal-conductor-heat-flow"
SLAB = "srsd-feynman/feynman-ii.2.42"
STUDY = "https://doi.org/10.6028/NIST.TN.2059"
SPEC = {
    "title": "Heat transfer",
    "basis": "law",
    "native": "Heat flows out of a uniform body into a fixed bath. Positive heater power enters the body.",
    "relation": "C dx/dt = P - G x, x = T - T_bath. With P = 0 and G > 0 the excess decays exponentially.",
    "inputs": {"initial_K": "K", "bath_K": "K", "G": "W/K", "C": "J/K", "power_W": "W", "time_s": "s"},
    "outputs": {"temperature_K": "K", "outflow_W": "W"},
    "domain": "Absolute temperatures, time, heater power and conductance nonnegative. Constant C > 0.",
    "example": {"initial_K": 320, "bath_K": 300, "G": 2, "C": 20, "power_W": 0, "time_s": 10},
    "transfers": [
        {"target": "RC circuit", "mapping": "Excess temperature to voltage, heat rate to current, G to 1/R.",
         "limit": "Linear one-capacitor circuit with constant parameters and a constant current source."},
        {"target": "Paired satisfaction scores", "mapping": "Test shrinkage toward the partner's previous score.",
         "limit": "Predictive hypothesis only. No conservation law or causal influence assumed."},
    ],
    "sources": [CONDUCTOR, "modelica-standard-library/heat-capacitor-heat-flow", SLAB, STUDY,
                "https://web.mit.edu/snively/www/2_005%20Coursenotes-1.pdf#page=255"],
}


@finite_inputs(SPEC)
def predict(initial_K, bath_K, G, C, power_W, time_s):
    if min(initial_K, bath_K, G, power_W, time_s) < 0 or C <= 0:
        raise ValueError(SPEC["domain"])
    elapsed = time_s / C
    z = G * elapsed
    # expm1 avoids cancellation at short times. G = 0 leaves only the heater.
    if not G:
        return {"temperature_K": initial_K + (power_W * elapsed if power_W else 0), "outflow_W": 0}
    gain, decay = -expm1(-z), exp(-z)
    temperature = initial_K * decay + bath_K * gain + power_W * (gain / G if z else elapsed)
    # Retain small fluxes even when the final temperature rounds to the bath value.
    outflow = G * ((initial_K - bath_K) * decay) + power_W * gain
    return {"temperature_K": temperature, "outflow_W": outflow}


def sample(r):
    return dict(initial_K=r.uniform(250, 400), bath_K=r.uniform(250, 350), G=r.choice([0, r.uniform(.1, 10)]),
                C=r.uniform(10, 50), power_W=r.uniform(0, 100), time_s=r.uniform(0, 15))


def own_test():
    body = dict(initial_K=320, bath_K=300, G=2, power_W=0)
    left = predict(**body, C=20, time_s=10)["temperature_K"]
    return [
        shows("Twice the capacity takes twice the time", predict(**body, C=40, time_s=20)["temperature_K"], "=", left),
        shows("Twice the capacity is still warmer at the old time", predict(**body, C=40, time_s=10)["temperature_K"], ">", left),
        shows("Without a conductor nothing relaxes", predict(**body | dict(G=0), C=20, time_s=10)["temperature_K"], "=", 320),
    ]


def invariants():
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(24)

    def energy(x):
        out = sum(w * predict(**x | dict(time_s=x["time_s"] * (1 + n) / 2))["outflow_W"] for n, w in zip(nodes, weights))
        stored = x["C"] * (predict(**x)["temperature_K"] - x["initial_K"])
        return stored, x["power_W"] * x["time_s"] - out * x["time_s"] / 2

    def warmer(x):
        shift = predict(**x | dict(initial_K=x["initial_K"] + 25, bath_K=x["bath_K"] + 25))
        return shift["outflow_W"], predict(**x)["outflow_W"]

    return [holds("Stored energy changes by net heat input", sample, energy, rtol=1e-8),
            holds("Only temperature differences drive the flow", sample, warmer)]


def evidence():
    """Gas burned by whole countries follows the temperature drop. One year calibrates, the next is forecast."""
    data, years = table("heat"), {}
    for row in data["rows"]:
        years.setdefault(row["country"], {})[row["year"]] = row["gas_TJ_per_day"], row["degrees_below_18C"]
    errors = {}
    for country, seen in years.items():
        off = []
        for year in sorted(seen.keys() & {y + 1 for y in seen}):
            (gas, cold), (actual, now) = seen[year - 1], seen[year]
            g, c = mean(gas), mean(cold)
            spread = sum((b - c) ** 2 for b in cold)
            G = max(0, sum((a - g) * (b - c) for a, b in zip(gas, cold)) / spread) if spread else 0
            rest = g - G * c
            lens = [rest + predict(291.15, 291.15 - d, G, 1, 0, 0)["outflow_W"] for d in now]
            earlier = [mean(month) for month in zip(*(seen[y][0] for y in seen if y < year))]
            off.append([[100 * abs(guess - found) / mean(actual) for guess in guesses]
                        for *guesses, found in zip(lens, gas, earlier, actual)])
        if len(off) >= 3:
            errors[country] = sum(off, [])
    return [versus(errors, rivals=["the same month a year earlier", "the same month in all earlier years"], unit="countries",
                   error="% of gas use off",
                   source=data["source"], locator=data["locator"],
                   scope="Monthly gas use from outdoor temperature alone, a steady loss through the same walls. "
                         "Other gas uses are one constant per year.")]


def conductance(power, drop):
    if drop == 0:
        raise ValueError("Inconsistent nonzero flow" if power else "Unidentified conductance")
    if power / drop < 0:
        raise ValueError("A passive conductor cannot have negative conductance")
    return power / drop


def checks():
    from scipy.integrate import solve_ivp

    law = lookup(CONDUCTOR)
    box = {"G": [2, 2], "T_a": [310, 320], "T_b": [295, 300]}
    valid = check_equation(law, box, [20, 50])["checks"]
    false = check_equation(law, box, [20, 49])["checks"]
    cases = [
        compare("Conductor dimensions", int(check_dimensions(law)["status"] == "supported"), 1, method="QUDT"),
        compare("20 to 50 W for the entire box", sum(c["status"] == "supported" for c in valid), 3,
                method="interval and Z3 lower and upper bounds"),
        compare("49 W ceiling refuted", int(false[-1]["status"] == "counterexample"), 1, method="Z3"),
        compare("Infer conductance in W/K", conductance(50, 25), 2, method="inverse"),
    ]
    # Same heat rate through both layers at the calculated interface temperature.
    surface = (2 * 330 + 4 * 300) / (2 + 4)
    for G, a, b in ((2, 330, surface), (4, surface, 300)):
        rate = predict(a, b, G, 1, 0, 0)["outflow_W"]
        cases.append(compare(f"Series wall at {G} W/K, flow in W", rate, 30 / (1/2 + 1/4),
                             method="resistances in series"))
    for current in (0, 3):
        # Independent numerical RC solution with R = 0.5 ohm and C = 20 F.
        times = [0, 1, 10, 50]
        rc = solve_ivp(lambda t, v: (current - v / 0.5) / 20, (0, 50), [20.0],
                       t_eval=times, rtol=1e-11, atol=1e-13)
        if not rc.success:
            raise ValueError(rc.message)
        for t, voltage in zip(times, rc.y[0], strict=True):
            excess = predict(320, 300, 2, 20, current, t)["temperature_K"] - 300
            cases.append(compare(f"RC at {t} s, {current} A", excess, float(voltage),
                                 method="closed form vs SciPy RC integration"))
    return cases


def observations():
    """NIST-only fit, evaluated against NPL fluxes from the same publication."""
    def k(temp_C):
        return Fraction("0.03803") + Fraction("0.0001227") * temp_C

    def power(law, values):
        box = {name: [str(x)] * 2 for name, x in values.items()}
        check = check_equation(law, box, [-100, 100])["checks"][0]
        if check["status"] != "supported":
            raise ValueError(f"Unable to enclose {law['id']} on this fixture")
        return Fraction(check["details"]["enclosure"][0])

    conductor, slab = lookup(CONDUCTOR), lookup(SLAB)
    cases = []
    with files(__package__).joinpath("npl.csv").open("r", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            index, nominal, mm, hot, cold, area, flux = map(Fraction, record.values())
            length = mm / 1000
            a, b = hot + Fraction("273.15"), cold + Fraction("273.15")
            conductivity = k((hot + cold) / 2)
            g = conductivity * area / length
            direct = power(slab, dict(x0=conductivity, x1=a, x2=b, x3=area, x4=length))
            via_g = power(conductor, dict(G=g, T_a=a, T_b=b))
            predicted = direct / area
            baseline = k(90) * (a - b) / length
            cases.append(dict(test=int(index), nominal_C=float(nominal), observed_W_m2=float(flux), predicted_W_m2=float(predicted),
                              baseline_W_m2=float(baseline),
                              forms_agree=direct == via_g, error_pct=float(100 * (predicted / flux - 1)),
                              baseline_error_pct=float(100 * (baseline / flux - 1))))
    return dict(kind="comparison", source=STUDY, locator="Table 7 NIST coefficients and Appendix C Fig. 24 NPL measurements",
                comparison=dict(index="test", unit="W/m²", observed="observed_W_m2",
                                baseline="fixed", split={"field": "nominal_C", "from": 140},
                                models=dict(variable="predicted_W_m2", fixed="baseline_W_m2")),
                scope="Retrospective comparison on fibrous glass. Baseline fixes the same fit at 90 °C.",
                mean_absolute_pct=mean(abs(c["error_pct"]) for c in cases),
                baseline_mean_absolute_pct=mean(abs(c["baseline_error_pct"]) for c in cases),
                mean_signed_pct=mean(c["error_pct"] for c in cases), cases=cases)
