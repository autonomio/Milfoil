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
        "target": "Regional harvests",
        "mapping": "Use the root mean square of the regional spreads. For correlation use mean pair covariance divided by "
                   "that squared spread. Estimate pair covariance from the ranks of the years and the two spreads.",
        "limit": "Equal weights. The measured range uses the same years for ranks and average risk. It cannot be used "
                 "with correlations estimated from a different period.",
    }, {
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
        "https://biblio.ugent.be/publication/8600229",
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


def _scores(values, normal):
    """Standardize the midranks, optionally replacing each by the normal quantile at the middle of its bin."""
    from statistics import NormalDist

    ordered = sorted(values)
    ranks = [ordered.index(v) + ordered.count(v) / 2 for v in values]
    if normal:
        quantile = NormalDist().inv_cdf
        ranks = [quantile(r / len(values)) for r in ranks]
    center, spread = fmean(ranks), stdev(ranks)
    return [(v - center) / spread if spread else 0 for v in ranks]


def _pooled(covariance, one, scale=1):
    """Mean off-diagonal covariance relative to mean variance. Only nonnegative dependence is modeled."""
    n = len(covariance)
    off = (float(covariance.sum()) - float(covariance.trace())) / (n * (n - 1))
    rho = min(1, max(0, off / scale)) if scale else 0
    return predict(n, one, rho)["average_spread"]


def _pools(changes):
    """Every consecutive group in region code order, up to and including the original full pool."""
    import numpy as np

    half = len(changes[0]) // 2
    past, later = np.split(np.array(changes), [half], axis=1)
    spreads = later.std(axis=1, ddof=1)
    weights = np.outer(spreads, spreads)
    # The estimate sees only one spread and the order of the years in each region.
    normal, ranks = (np.cov([_scores(row, flag) for row in later]) for flag in (True, False))
    # For Gaussian pairs, invert the population relation between rank and linear correlation.
    adjusted = 2 * np.sin(np.pi * ranks / 6)
    weighted = [scores * weights for scores in (normal, ranks, adjusted)]
    previous, actual = np.cov(past), np.cov(later)
    for start, stop in combinations(range(len(changes) + 1), 2):
        n = stop - start
        if n < 2:
            continue
        part = slice(start, stop)
        one = sqrt(fmean(spreads[part] ** 2))

        earlier = previous[part, part]
        estimate, plain, sine = (_pooled(cov[part, part], one, one ** 2) for cov in weighted)
        yield (n, one, sqrt(actual[part, part].mean()), estimate,
               _pooled(earlier, one, earlier.trace() / n),
               _pooled(normal[part, part], one), _pooled(ranks[part, part], one), plain, sine)


def evidence():
    """Recover the spread of regional averages from local spreads and ranks of years within regions."""
    data, groups = table("harvests"), {}
    for row in data["rows"]:
        amounts = row["tonnes_per_ha"]
        groups.setdefault((row["country"], row["crop"]), []).append([log(b / a) for a, b in zip(amounts, amounts[1:])])
    shares = {}
    for (country, crop), changes in groups.items():
        later = [v[len(v) // 2:] for v in changes]
        one = sqrt(fmean(stdev(v) ** 2 for v in later))
        shares.setdefault(crop, {})[country] = stdev(map(fmean, zip(*later))) / one
    errors = {}
    for (country, crop), changes in groups.items():
        typical = usual(shares[crop], country)
        for n, one, actual, estimate, historical, *alternatives in _pools(changes):
            guesses = (estimate, historical, one / sqrt(n), one * typical, one, *alternatives)
            errors.setdefault(country, []).append([100 * abs(guess / actual - 1) for guess in guesses])
    previous = "correlation from earlier years"
    return [versus(errors, rivals=[previous, "regions with nothing in common",
                                   "the usual share of one region's spread for this crop", "no gain from pooling",
                                   "normal scores with equal spreads", "rank correlation with equal spreads",
                                   "rank correlation with local spreads", "sine-adjusted rank correlation with local spreads"],
                   unit="countries", error="% off the spread of the average", source=data["source"], locator=data["locator"],
                   gives="average_spread", variants={previous: {}},
                   scope="Annual log changes in cereal yields. Use each region's spread and ordering of years in the later half "
                         "to estimate the spread of their average over the same years. Use normal scores, weight each pair by its "
                         "two spreads and floor mean covariance at zero. All consecutive sets of two or more regions in code order "
                         "count, including the full country. The result does not establish a gain on full countries alone or "
                         "predict future years. The direct equation keeps the range for earlier correlations.")]


def checks():
    return [
        compare("A hundred separate risks", predict(100, 10, 0)["average_spread"], 1, method="ten over the root of a hundred"),
        compare("Two alike", predict(2, 3, 1)["total_spread"], 6, method="the same loss twice"),
        compare("A common quarter", predict(7, 4, .25)["floor"], 2, method="four times the root of a quarter"),
        compare("Three half alike", predict(3, 1, .5)["worth_of"], 1.5, method="(1 + 2×0.5)/3 = 2/3 of one variance"),
    ]
