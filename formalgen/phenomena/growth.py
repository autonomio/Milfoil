"""Logistic growth toward a fixed carrying capacity."""

from math import exp, log
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


ONS = ("https://www.ons.gov.uk/peoplepopulationandcommunity/householdcharacteristics/"
       "homeinternetandsocialmediausage/bulletins/internetaccesshouseholdsandindividuals/2015-08-06/pdf#page=40")
SPEC = {
    "basis": "model",
    "title": "Growth and saturation",
    "native": "A closed population grows more slowly per individual as it approaches capacity. Arrivals from outside can add to "
              "it, in proportion to the room left.",
    "relation": "dN/dt = (p K + r N) (1 - N/K), with N(0) = initial, K = capacity and p = external rate. Without arrivals p = 0.",
    "inputs": {"initial": "individuals", "capacity": "individuals", "rate_per_year": "1/year", "years": "years",
               "external_per_year": "arrivals from outside per place left, 1/year"},
    "outputs": {"population": "individuals", "saturation": "fraction of capacity (dimensionless)"},
    "domain": "Continuous population from zero to capacity inclusive. Fixed positive capacity, nonnegative rates and time.",
    "example": {"initial": 25, "capacity": 100, "rate_per_year": 0.4, "years": 5, "external_per_year": 0},
    "transfers": [
        {"target": "Household internet adoption",
         "mapping": "N counts connected households, K all households and r is the annual imitation coefficient.",
         "limit": "Bass model without churn. External adoption counts those persuaded by something other than users. Survey "
                  "shares cannot establish imitation."},
    ],
    "sources": ["https://userpages.umbc.edu/~rostamia/math481/1838-Verhulst.pdf",
                "https://doi.org/10.1287/mnsc.15.5.215", ONS],
}


@finite_inputs(SPEC)
def predict(initial, capacity, rate_per_year, years, external_per_year=0):
    if capacity <= 0 or not 0 <= initial <= capacity or min(rate_per_year, years, external_per_year) < 0:
        raise ValueError(SPEC["domain"])
    size = initial
    if external_per_year and initial < capacity:
        # u = (p + r x)/(1 - x) grows by exp((p + r) t), where x is the filled share.
        filled = initial / capacity
        start = (external_per_year + rate_per_year * filled) / (1 - filled)
        rest = exp(-(external_per_year + rate_per_year) * years) / start
        size = min(capacity, max(initial, capacity * (1 - external_per_year * rest) / (1 + rate_per_year * rest)))
    elif 0 < initial < capacity and rate_per_year and years:
        # Inverse log odds. Both branches exponentiate only within floating-point range.
        z = log(capacity - initial) - log(initial) - float(rate_per_year) * years
        if z > 0:
            size = exp(log(capacity) - z) / (1 + exp(-z))
        else:
            size = capacity / (1 + exp(z))
        size = max(initial, size)
    return {"population": size, "saturation": size / capacity}


def sample(r):
    capacity = r.uniform(10, 1000)
    return dict(initial=capacity * r.random(), capacity=capacity, rate_per_year=r.uniform(0, 2), years=r.uniform(0, 10),
                external_per_year=r.choice([0, r.uniform(0, .5)]))


def own_test():
    def per_head(size):
        return (predict(size, 100, .4, .01)["population"] / size - 1) / .01

    low, middle, high = map(per_head, (1, 50, 90))
    early = predict(1, 100, .4, 3)["population"]
    steady, real = early * (early / 1) ** 4, predict(1, 100, .4, 15)["population"]
    half = predict(50, 100, .4, 1)["population"] - 50
    return [
        shows("Near zero each individual adds almost the full rate", low, ">", .39),
        shows("At half of capacity each adds about half as much", abs(middle - .2), "<", .001),
        shows("Near capacity almost nothing", high, "<", .05),
        shows("A steady rate fitted early runs far past capacity", steady, ">", 3 * real),
        shows("A straight line from the middle runs past it too", 50 + 10 * half, ">", predict(50, 100, .4, 10)["population"] + 40),
    ]


def invariants():
    def fixed(x):
        x = x | dict(external_per_year=0)
        return (predict(**x | dict(initial=0))["population"] + predict(**x | dict(initial=x["capacity"]))["population"],
                x["capacity"])

    def chained(x):
        there = predict(**x)["population"]
        return predict(**x | dict(years=x["years"] + 2))["population"], predict(**x | dict(initial=there, years=2))["population"]

    def counted(x):
        return (12 * predict(**x)["population"],
                predict(**x | dict(initial=12 * x["initial"], capacity=12 * x["capacity"]))["population"])

    return [holds("Zero and capacity are fixed points", sample, fixed),
            holds("Looking ahead in two stretches gives the same as in one", sample, chained),
            holds("Counting in dozens changes nothing else", sample, counted)]


def evidence():
    """Spread of technologies. The years until half have it set the rate, the curve then forecasts the years after."""
    def trend(x, y):
        middle, height = mean(x), mean(y)
        slope = sum((a - middle) * (b - height) for a, b in zip(x, y)) / sum((a - middle) ** 2 for a in x)
        return slope, height - slope * middle

    def off(series):
        parts, errors = {}, {}
        for name, points in series.items():
            half = next((i for i, (_, share) in enumerate(points) if share >= 50), 0)
            early, later = [p for p in points[:half + 1] if p[1] >= 5], points[half + 1:]
            if half and len(early) >= 3 and len(later) >= 3:
                parts[name] = early, [(year - early[-1][0], share) for year, share in later]
        for name, (early, later) in parts.items():
            years, shares = [y - early[-1][0] for y, _ in early], [min(s, 99.9) for _, s in early]
            rate, level = trend(years, [log(s / (100 - s)) for s in shares])
            slope, base = trend(years, shares)
            start, errors[name] = 100 / (1 + exp(-level)), []
            for ahead, found in later:
                elsewhere = {other: min(path, key=lambda p: abs(p[0] - ahead))[1] for other, (_, path) in parts.items()}
                errors[name].append([abs(guess - found) for guess in (
                    predict(start, 100, max(rate, 0), ahead)["population"], min(100, max(0, base + slope * ahead)),
                    early[-1][1], usual(elsewhere, name))])
        return errors

    homes, net = table("technologies"), table("internet")
    technologies = off({row["technology"]: row["shares"] for row in homes["rows"]})
    countries = off({row["country"]: [(row["first_year"] + i, s) for i, s in enumerate(row["shares"]) if s is not None]
                     for row in net["rows"]})
    common = dict(rivals=["a straight line that stops at 100 %", "the share in the year half had it",
                          "the usual path elsewhere"],
                  error="points off the later share", gives="population", times=(.01, "capacity"))
    return [versus(technologies, unit="technologies in the U.S.", source=homes["source"],
                   locator=homes["locator"], **common,
                   scope="Ceiling taken as 100 %, rate fitted from 5 % until half have it. Fitted from the first third alone, the "
                         "curve is no better than the line."),
            versus(countries, unit="countries going online", source=net["source"],
                   locator=net["locator"], **common,
                   scope="The same test on one technology, internet use. Many countries settle below 100 %, or estimates change "
                         "method, which a fixed ceiling misses.")]


def checks():
    from scipy.integrate import solve_ivp

    def adoption(t, state):
        connected, remaining = state
        new = 0.4 * connected / 1000 * remaining
        return new, -new

    solution = solve_ivp(adoption, (0, 7), [120, 880], rtol=1e-12, atol=1e-13)
    outside = solve_ivp(lambda t, n: (2 + .5 * n) * (1 - n / 100), (0, 6), [0], rtol=1e-12, atol=1e-13)
    if not solution.success or not outside.success:
        raise ValueError(solution.message + outside.message)
    return [
        compare("Population after two years", predict(25, 100, log(3), 2)["population"], 75,
                method="Odds triple each year from 1/3 to 3"),
        compare("Connected share after seven years", predict(120, 1000, 0.4, 7)["saturation"],
                float(solution.y[0, -1]) / 1000, method="SciPy integration of connected and remaining households"),
        compare("Start from nobody with outside adoption", predict(0, 100, .5, 6, .02)["population"], float(outside.y[0, -1]),
                method="SciPy integration of (2 + 0.5 N)(1 - N/100)"),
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
