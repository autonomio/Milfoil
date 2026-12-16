"""Pooling of risks."""

from itertools import combinations
from math import log, sqrt
from statistics import fmean, stdev

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Pooling of risks",
    "native": "Many uncertain losses are shared out evenly. What differs between them cancels. What they have in common stays.",
    "relation": "Spread of the average of n risks = σ√(ρ + (1−ρ)/n). It falls as 1/√n only while ρ = 0 and never below σ√ρ.",
    "inputs": {
        "risks": "number of risks shared",
        "spread": "standard deviation of one risk, loss units",
        "correlation": "mean correlation between two of them",
    },
    "outputs": {"average_spread": "standard deviation of each share, loss units", "total_spread": "standard deviation of the sum, loss units",
                "floor": "spread that no number of risks removes, loss units",
                "worth_of": "number of independent risks that would do as well"},
    "domain": "Whole number of risks from 1 to 10⁹, spread at least 0, correlation in [0,1]. Equal shares and finite variances. "
              "Risks that offset each other are out of scope.",
    "example": {"risks": 100, "spread": 10, "correlation": 0},
    "transfers": [{
        "target": "Safety stock held in one warehouse",
        "mapping": "Risks are the demands of separate regions. Correlation is how much they move together.",
        "limit": "The gain shrinks to nothing if demand is driven by one common cause. Transport costs are left out.",
    }, {
        "target": "Averaging several forecasts",
        "mapping": "Spread is the error of one forecaster and correlation how alike the errors are.",
        "limit": "A bias they share is not a spread, and averaging leaves it whole.",
    }],
    "sources": [
        "https://en.wikipedia.org/wiki/Variance#Sum_of_correlated_variables",
        "https://en.wikipedia.org/wiki/Diversification_(finance)#Diversification_with_correlated_returns_via_an_equally_weighted_portfolio",
        "https://doi.org/10.2307/1975974",
    ],
}


@finite_inputs(SPEC)
def predict(risks, spread, correlation):
    if not 1 <= risks <= 10**9 or int(risks) != risks or spread < 0 or not 0 <= correlation <= 1:
        raise ValueError(SPEC["domain"])
    left = correlation + (1 - correlation) / risks
    return dict(average_spread=spread * sqrt(left), total_spread=risks * spread * sqrt(left), floor=spread * sqrt(correlation),
                worth_of=1 / left)


def sample(r):
    return dict(risks=r.randint(1, 60), spread=r.uniform(0, 10), correlation=r.choice([0, r.uniform(0, 1)]))


def own_test():
    few, many, shared, more = (predict(n, 10, rho)["average_spread"] for n, rho in ((100, 0), (400, 0), (100, .25), (10**6, .25)))
    return [
        shows("Four times as many separate risks halve the spread", many, "=", few / 2),
        shows("With a common part they do not", predict(400, 10, .25)["average_spread"], ">", shared / 2),
        shows("Even a million do not go below the common part", more, ">", predict(1, 10, .25)["floor"]),
    ]


def invariants():
    def add_up(x):
        y = predict(**x)
        n, v = x["risks"], x["spread"] ** 2
        return y["total_spread"] ** 2, n * v + n * (n - 1) * x["correlation"] * v

    def groups(x):
        # Pool in four groups, then pool the groups. Two groups share the covariance of their members.
        n, common = x["risks"], x["correlation"] * x["spread"] ** 2
        inner = predict(**x)["average_spread"]
        between = min(1, common / inner ** 2) if inner else 0
        return predict(4, inner, between)["average_spread"], predict(**x | dict(risks=4 * n))["average_spread"]

    def independent(x):
        y = predict(**x)
        return x["spread"] / sqrt(y["worth_of"]), y["average_spread"]

    def parts(x):
        y = predict(**x)
        own = predict(**x | dict(correlation=0))["average_spread"] ** 2 * (1 - x["correlation"])
        return y["average_spread"] ** 2, y["floor"] ** 2 + own

    return [holds("The variance of the sum counts every pair once each way", sample, add_up),
            holds("Pooling in groups and then the groups changes nothing", sample, groups),
            holds("As many independent risks as stated give the same spread", sample, independent),
            holds("Common and separate parts add up", sample, parts)]


def _alike(changes):
    """Mean variance of the regions, and their mean covariance over that."""
    n = len(changes[0])
    off = [[c - fmean(v) for c in v] for v in changes]
    variance = fmean(sum(c * c for c in v) / (n - 1) for v in off)
    return variance, fmean(sum(a * b for a, b in zip(u, v)) / (n - 1) for u, v in combinations(off, 2)) / variance


def evidence():
    """Barley harvests. The earlier years of a country tell how alike its regions are, the later ones how far their average moves."""
    data, countries, found = table("harvests"), {}, {}
    for row in data["rows"]:
        countries.setdefault(row["country"], []).append([log(b / a) for a, b in zip(row["tonnes_per_ha"], row["tonnes_per_ha"][1:])])
    for country, changes in countries.items():
        half = len(changes[0]) // 2
        later = [v[half:] for v in changes]
        alike = min(1, max(0, _alike([v[:half] for v in changes])[1]))
        one = sqrt(_alike(later)[0])
        found[country] = (stdev(fmean(year) for year in zip(*later)), one,
                          *(predict(len(later), one, rho)["average_spread"] for rho in (alike, 0)))
    left = {country: average / one for country, (average, one, *_) in found.items()}
    errors = {country: [[100 * abs(guess / average - 1) for guess in (*guesses, one * usual(left, country))]]
              for country, (average, one, *guesses) in found.items()}
    return [versus(errors, rivals=["regions with nothing in common", "the usual share of one region's spread"], unit="countries' barley harvests",
                   error="% off the spread of the average", source=data["source"], locator=data["locator"], gives="average_spread",
                   scope="Yearly change in barley yield, averaged over the regions of a country. Both sides are given the spread of a single "
                         "region in the later years. The correlation comes from the earlier years.")]


def checks():
    return [
        compare("A hundred separate risks", predict(100, 10, 0)["average_spread"], 1, method="ten over the root of a hundred"),
        compare("Two alike", predict(2, 3, 1)["total_spread"], 6, method="the same loss twice"),
        compare("A common quarter", predict(7, 4, .25)["floor"], 2, method="four times the root of a quarter"),
        compare("Three half alike", predict(3, 1, .5)["worth_of"], 1.5, method="(1 + 2×0.5)/3 = 2/3 of one variance"),
    ]
