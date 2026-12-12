"""Logistic growth toward a fixed carrying capacity."""

from math import exp, log
from statistics import mean

from . import compare, finite_inputs


ONS = ("https://www.ons.gov.uk/peoplepopulationandcommunity/householdcharacteristics/"
       "homeinternetandsocialmediausage/bulletins/internetaccesshouseholdsandindividuals/2015-08-06/pdf#page=40")
SPEC = {
    "title": "Growth and saturation",
    "native": "A closed population grows more slowly per individual as it approaches capacity.",
    "relation": "dN/dt = r N (1 - N/K), with N(0) = initial and K = capacity.",
    "inputs": {"initial": "individuals", "capacity": "individuals", "rate_per_year": "1/year", "years": "years"},
    "outputs": {"population": "individuals", "saturation": "fraction of capacity (dimensionless)"},
    "domain": "Continuous population from zero to capacity inclusive. Fixed positive capacity, nonnegative rate and time.",
    "example": {"initial": 25, "capacity": 100, "rate_per_year": 0.4, "years": 5},
    "transfers": [
        {"target": "Household internet adoption",
         "mapping": "N counts connected households, K all households and r is the annual imitation coefficient.",
         "limit": "Seeded Bass model with no external adoption or churn. Survey shares cannot establish imitation."},
    ],
    "sources": ["https://userpages.umbc.edu/~rostamia/math481/1838-Verhulst.pdf",
                "https://doi.org/10.1287/mnsc.15.5.215", ONS],
}


@finite_inputs(SPEC)
def predict(initial, capacity, rate_per_year, years):
    if capacity <= 0 or not 0 <= initial <= capacity or min(rate_per_year, years) < 0:
        raise ValueError(SPEC["domain"])
    size = initial
    if 0 < initial < capacity and rate_per_year and years:
        # Inverse log odds. Both branches exponentiate only within floating-point range.
        z = log(capacity - initial) - log(initial) - float(rate_per_year) * years
        if z > 0:
            size = exp(log(capacity) - z) / (1 + exp(-z))
        else:
            size = capacity / (1 + exp(z))
        size = max(initial, size)
    return {"population": size, "saturation": size / capacity}


def checks():
    from scipy.integrate import solve_ivp

    def adoption(t, state):
        connected, remaining = state
        new = 0.4 * connected / 1000 * remaining
        return new, -new

    solution = solve_ivp(adoption, (0, 7), [120, 880], rtol=1e-12, atol=1e-13)
    if not solution.success:
        raise ValueError(solution.message)
    return [
        compare("Population after two years", predict(25, 100, log(3), 2)["population"], 75,
                method="Odds triple each year from 1/3 to 3"),
        compare("Connected share after seven years", predict(120, 1000, 0.4, 7)["saturation"],
                float(solution.y[0, -1]) / 1000, method="SciPy integration of connected and remaining households"),
    ]


def observations():
    """Compare two forecasts anchored at the same two ONS survey estimates."""
    first, last = 57, 73
    rate = log((last / (100 - last)) / (first / (100 - first))) / 4
    cases = []
    for years, observed in enumerate((77, 80, 83, 84, 86), 1):
        predicted = predict(last, 100, rate, years)["population"]
        linear = last + (last - first) * years / 4
        cases.append(dict(year=2010 + years, observed_pct=observed, predicted_pct=predicted,
                          linear_pct=linear, error_pp=predicted - observed, linear_error_pp=linear - observed))
    return dict(kind="comparison", source=ONS, locator="ONS Table 24, households with internet access in Great Britain",
                comparison=dict(index="year", unit="percentage points", observed="observed_pct",
                                baseline="linear", split={"field": "year", "from": 2014},
                                models=dict(logistic="predicted_pct", linear="linear_pct")),
                scope="Retrospective fit to 2006 and 2010 shares with a 100% ceiling. Linear trend uses the same years.",
                rate_per_year=rate, mean_absolute_pp=mean(abs(c["error_pp"]) for c in cases),
                linear_mean_absolute_pp=mean(abs(c["linear_error_pp"]) for c in cases), cases=cases)
