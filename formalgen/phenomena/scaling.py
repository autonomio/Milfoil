"""Scaling with size."""

from math import exp, log
from statistics import linear_regression, mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Scaling with size",
    "native": "The same kind of thing comes in many sizes. Some amount grows with size, but not in proportion, so a large one is not a "
              "small one multiplied.",
    "relation": "Y₂ = Y₁(M₂/M₁)^b. Surfaces of one shape follow its volume with b = 2/3, metabolism follows body mass with b near 3/4, "
                "and the output of cities follows their people with b near 1.15. At b = 1 size does not matter per unit.",
    "inputs": {
        "amount": "amount at the known size",
        "size": "size units",
        "new_size": "size units",
        "exponent": "dimensionless",
    },
    "outputs": {"new_amount": "amount at the new size", "per_unit": "amount per unit of size, new over known",
                "per_doubling": "factor on the amount for every doubling of size"},
    "domain": "Positive finite amount and sizes, exponent in [−5,5]. One exponent over the whole range, things of one kind.",
    "example": {"amount": 6, "size": 1, "new_size": 8, "exponent": 2 / 3},
    "transfers": [{
        "target": "Cost of a larger plant",
        "mapping": "Size is capacity and the amount is building cost. An exponent near 0.6 is the engineers' rule of thumb.",
        "limit": "The exponent needs plants of the same design. A change of technology, site or material breaks the line.",
    }, {
        "target": "Support work in a growing company",
        "mapping": "Size is customers and the amount is requests. Compare the fitted exponent with 1.",
        "limit": "Differences between companies of different size are not the path of one company as it grows.",
    }],
    "sources": [
        "https://doi.org/10.1126/science.276.5309.122",
        "https://doi.org/10.1073/pnas.0610172104",
        "https://en.wikipedia.org/wiki/Square%E2%80%93cube_law",
    ],
}


@finite_inputs(SPEC)
def predict(amount, size, new_size, exponent):
    if min(amount, size, new_size) <= 0 or abs(exponent) > 5:
        raise ValueError(SPEC["domain"])
    steps = log(new_size) - log(size)
    if abs(steps * exponent) + abs(steps) + abs(log(amount)) > 600:
        raise ValueError(SPEC["domain"])
    return dict(new_amount=amount * exp(exponent * steps), per_unit=exp((exponent - 1) * steps), per_doubling=2 ** exponent)


def sample(r):
    return dict(amount=r.uniform(.1, 10), size=10 ** r.uniform(-2, 3), new_size=10 ** r.uniform(-2, 3), exponent=r.uniform(-.5, 1.5))


def own_test():
    small, large = predict(6, 1, 8, 2 / 3), predict(6, 1, 8, 1)
    return [
        shows("Eight times the volume has less surface for each unit", small["per_unit"], "<", 1),
        shows("In proportion, size makes no difference for each unit", large["per_unit"], "=", 1),
        shows("Above one, each unit brings more in a larger whole", predict(6, 1, 8, 1.15)["per_unit"], ">", 1),
    ]


def invariants():
    def units(x):
        return predict(**x)["new_amount"], predict(**x | dict(size=1000 * x["size"], new_size=1000 * x["new_size"]))["new_amount"]

    def in_steps(x):
        half = (x["size"] * x["new_size"]) ** .5
        way = predict(**x | dict(new_size=half))["new_amount"]
        return predict(way, half, x["new_size"], x["exponent"])["new_amount"], predict(**x)["new_amount"]

    def shares(x):
        y = predict(**x)
        return y["per_unit"] * x["amount"] / x["size"], y["new_amount"] / x["new_size"]

    def doubled(x):
        y = predict(**x | dict(new_size=2 * x["size"]))
        return y["new_amount"], x["amount"] * y["per_doubling"]

    return [holds("Only the ratio of the sizes matters", sample, units),
            holds("Two steps in size give what one step gives", sample, in_steps),
            holds("Amount per unit is the amount over the size", sample, shares),
            holds("Every doubling multiplies the amount alike", sample, doubled)]


def _larger_half(sizes, amounts, exponent):
    """Forecast the larger half from the smaller, both as geometric means. Returns forecast over found."""
    half = len(sizes) // 2
    (m, y), (big, found) = ([exp(mean(map(log, v[part]))) for v in (sizes, amounts)] for part in (slice(half), slice(half, None)))
    return predict(y, m, big, exponent)["new_amount"] / found


def _components(sizes, amounts, larger_sizes, overall, larger):
    from math import isfinite

    if (len(sizes) == 0 or len(sizes) != len(amounts) or len(larger_sizes) < 2
            or not all(isfinite(x) and x > 0 for group in (sizes, amounts, larger_sizes) for x in group)
            or not isfinite(overall) or not isfinite(larger)):
        raise ValueError("Supply paired positive sizes and amounts, at least two larger sizes and finite slopes.")
    x, y, z = (list(map(log, group)) for group in (sizes, amounts, larger_sizes))
    a, b, c = mean(x), mean(y), mean(z)
    if max(sizes) > min(larger_sizes) or c <= a or max(z) == min(z):
        raise ValueError("Order the groups by size. The larger group needs at least two distinct sizes.")
    # In a regression with an intercept, slope times centered sum of squares is the cross-product.
    # Subtract both within-group cross-products to isolate the difference between group means.
    left = sum((v - a) ** 2 for v in x)
    right = sum((v - c) ** 2 for v in z)
    cross = sum((v - a) * (w - b) for v, w in zip(x, y))
    weight = len(x) * len(z) / (len(x) + len(z))
    return b, c - a, weight, left, right, cross


def group_amount(sizes, amounts, larger_sizes, overall_slope, larger_slope):
    """Recover the geometric mean amount for the larger group from two log-log regressions.

    Give sizes and amounts for the smaller group, then only sizes for the larger one. Both slopes must
    be unweighted least-squares fits of log amount on log size with intercepts. The first uses everyone,
    the second only the larger group. Rounded slopes make this an estimate. Close group means magnify errors.
    """
    base, gap, weight, left, right, cross = _components(sizes, amounts, larger_sizes, overall_slope, larger_slope)
    extra = overall_slope * left - cross + (overall_slope - larger_slope) * right
    value = base + overall_slope * gap + extra / (weight * gap)
    if not -700 <= value <= 700:
        raise ValueError("The slopes and group sizes imply an amount outside the supported numeric range.")
    return exp(value)


def _groups(data, city):
    key, size, amount = ("country", "people", "gdp_million_euro") if city else ("family", "mass_g", "basal_rate")
    slopes = {r[key]: linear_regression(*(list(map(log, r[c])) for c in (size, amount))).slope for r in data["rows"]}
    errors = {}
    for row in data["rows"]:
        name, x, y = row[key], row[size], row[amount]
        fixed, typical = 1.15 if city else .75, usual(slopes, name)
        overall = round(slopes[name], 2)
        for i in range(1, len(x) - 1):
            # Simulate receiving two rounded slopes. The individual larger amounts stay outside the helper.
            upper = round(linear_regression(list(map(log, x[i:])), list(map(log, y[i:]))).slope, 2)
            args = x[:i], y[:i], x[i:], overall, upper
            estimate = group_amount(*args)
            base, gap, weight, left, right, cross = _components(*args)
            lower = cross / left if left else overall
            original = [1, typical, fixed] if city else [1, 2 / 3, typical, fixed]
            powers = [*original, overall, upper, lower, (upper + overall) / 2, (upper + lower) / 2,
                      2 * overall - upper, 2 * overall - lower]
            lo, hi = overall * left - cross, (overall - upper) * right
            # Keep either within-group correction alone and substitute a common slope in either or both groups.
            deltas = [lo, hi, (overall - lower) * (left + right), (overall - upper) * (left + right),
                      (overall - fixed) * left + hi, lo + (overall - fixed) * right, (overall - fixed) * (left + right)]
            powers.extend(delta / (weight * gap ** 2) + overall for delta in deltas)
            for w in (len(x) / 4, weight + .5, weight + (left + right) / gap ** 2):
                powers.append(overall + (lo + hi) / (w * gap ** 2))
            found = exp(mean(map(log, y[i:])))
            guesses = [estimate, *(exp(base + power * gap) for power in powers)]
            errors.setdefault(name, []).append([100 * abs(v / found - 1) if city else abs(log(v / found, 2))
                                                for v in guesses])
    return errors


def _forecasts():
    """The exponents 3/4 and 1.15 were published before these data were put together. Nothing is fitted here."""
    animals, cities = table("metabolism"), table("cities")

    def ratios(data, key, size, amount, *powers):
        """Forecast over found for each source, with the given exponents and then the usual one of the others."""
        slopes = {row[key]: linear_regression(*(list(map(log, row[c])) for c in (size, amount))).slope
                  for row in data["rows"] if len(row[size]) > 2}
        return {row[key]: [_larger_half(row[size], row[amount], b) for b in (*powers, usual(slopes, row[key]))] for row in data["rows"]}

    families = ratios(animals, "family", "mass_g", "basal_rate", 3 / 4, 1, 2 / 3)
    countries = ratios(cities, "country", "people", "gdp_million_euro", 1.15, 1)
    return [
        versus({name: [[abs(log(ratio, 2)) for ratio in each]] for name, each in families.items()},
               rivals=["metabolism in proportion to mass", "metabolism in proportion to surface",
                       "the usual exponent elsewhere"], unit="families of mammals", error="doublings off",
               source=animals["source"], locator=animals["locator"],
               scope="Basal metabolic rate of the heavier half of the species of a family from the lighter half, with exponent 3/4."),
        versus({name: [[100 * abs(ratio - 1) for ratio in each]] for name, each in countries.items()},
               rivals=["output in proportion to people", "the usual exponent elsewhere"], unit="countries",
               error="% off the output of the larger cities",
               source=cities["source"], locator=cities["locator"],
               scope="GDP of the larger half of the metropolitan regions of a country from the smaller half, with exponent 1.15."),
    ]


def evidence():
    """Recover group averages from rounded fitted slopes. Keep every original forecast and rival."""
    animals, cities = table("metabolism"), table("cities")
    rivals = ["the usual exponent elsewhere", "the original fixed power", "the overall slope", "the larger-group slope",
              "the smaller-group slope", "averaging the overall and larger slopes", "averaging the two group slopes",
              "reflecting the larger slope about the overall slope", "reflecting the smaller slope about the overall slope",
              "correcting only for the smaller group", "correcting only for the larger group",
              "the smaller slope within both groups", "the larger slope within both groups",
              "a fixed slope within the smaller group", "a fixed slope within the larger group",
              "a fixed slope within both groups", "weighting as if the two groups were equal in size",
              "adding half a unit to the between-group weight", "correcting by the total variation in log size"]
    scope = ("Reconstruct a geometric mean from overall and larger-group log-log slopes computed from the same "
             "amounts and rounded to two decimals. Every split leaving at least one smaller and two larger observations "
             "counts, including the original half split. The half split alone and forecasting from smaller observations "
             "alone remain inconclusive.")
    studies = [
        versus(_groups(animals, False), rivals=["metabolism in proportion to mass", "metabolism in proportion to surface", *rivals],
               unit="families of mammals", error="doublings off",
               source=animals["source"], locator=animals["locator"], scope=scope),
        versus(_groups(cities, True), rivals=["output in proportion to people", *rivals], unit="countries",
               error="% off the output of the larger cities", source=cities["source"], locator=cities["locator"], scope=scope),
    ]
    for study, forecast in zip(studies, _forecasts(), strict=True):
        study.update(cases="reconstructions", reconstruction="two slopes fitted using the larger amounts", forecast=forecast)
    return studies


def checks():
    return [
        compare("Surface of a larger cube", predict(6, 1, 8, 2 / 3)["new_amount"], 24, method="a side of two has six faces of four"),
        compare("Surface per volume", predict(6, 1, 8, 2 / 3)["per_unit"], .5, method="24/8 against 6/1"),
        compare("Sixteen times the mass", predict(1, 1, 16, 3 / 4)["new_amount"], 8, method="the fourth root of sixteen, cubed"),
        compare("A doubling", predict(5, 3, 7, 2)["per_doubling"], 4, method="two squared"),
    ]
