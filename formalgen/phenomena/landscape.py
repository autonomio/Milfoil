"""Search on a rugged landscape."""

from functools import lru_cache
from math import comb, exp, isfinite, pi, sqrt
from statistics import fmean, mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "model",
    "title": "Search on a rugged landscape",
    "native": "A design has several traits, each in one of two states, and is improved by changing one trait at a time. Where traits "
              "interact, the climb can end on a peak that is not the best.",
    "relation": "Worth falls by `slope` with every trait away from the favored design and has a random part of its own for each design, with a "
                "Gumbel distribution of scale one. A design d traits away is a peak with probability 1/(1 + d e^slope + (n−d) e^−slope). "
                "The expected number of peaks is Σ C(n,d) times that.",
    "inputs": {"traits": "number of traits with two states", "slope": "worth of one favored trait over the scale of the random part"},
    "outputs": {"peaks": "expected number of designs that no single change improves",
                "favored_peak": "probability that the design with every favored trait is one",
                "of_chance": "expected peaks over those of a landscape without any slope"},
    "domain": "Whole number of traits from 1 to 60, slope in [0,50]. Every trait matters alike and the random parts are independent.",
    "example": {"traits": 10, "slope": 1},
    "transfers": [{
        "target": "Counting local peaks from a summary",
        "mapping": "With three to seven binary options, summarize ranks by single and pair effects and the remaining spread. "
                   "Use peaks_from_effects to estimate the count on that same table.",
        "limit": "The advantage over independent noise is confined to three free options. The comparison does not "
                 "calibrate the one-slope equation or locate a best design.",
    }, {
        "target": "Tuning a product one change at a time",
        "mapping": "Traits are options that can be on or off. Slope compares what options bring on average with what their combinations do.",
        "limit": "Needs options of two states and a measure without noise. Bigger jumps escape peaks that single changes do not.",
    }],
    "sources": [
        "https://doi.org/10.1534/genetics.114.167668",
        "https://doi.org/10.1016/S0022-5193(87)80029-2",
        "https://en.wikipedia.org/wiki/Fitness_landscape",
        "https://arxiv.org/abs/2110.01515",
        "https://www.cs.cmu.edu/~odonnell/papers/Analysis-of-Boolean-Functions-by-Ryan-ODonnell.pdf#page=25",
    ],
}


@finite_inputs(SPEC)
def predict(traits, slope):
    if not 1 <= traits <= 60 or int(traits) != traits or not 0 <= slope <= 50:
        raise ValueError(SPEC["domain"])
    n, up, down = int(traits), exp(slope), exp(-slope)
    peaks = sum(comb(n, d) / (1 + d * up + (n - d) * down) for d in range(n + 1))
    return dict(peaks=peaks, favored_peak=1 / (1 + n * down), of_chance=peaks * (n + 1) / 2 ** n)


def sample(r):
    return dict(traits=r.randint(1, 14), slope=r.choice([0, r.uniform(0, 6)]))


def own_test():
    rough, smooth = predict(10, 0), predict(10, 20)
    return [
        shows("Where traits only interact, a climb can end in many places", rough["peaks"], ">", 90),
        shows("Where they simply add up, it ends in one", round(smooth["peaks"], 6), "=", 1),
        shows("More traits make more peaks", predict(12, 1)["peaks"], ">", predict(10, 1)["peaks"]),
    ]


def _peak_chance(slope, n, d):
    """Integrate over the random part of one design: each neighbor has to fall below it."""
    size, width = 4000, 45
    total = 0
    for k in range(size):
        x = -5 + width * (k + .5) / size
        below = d * exp(-(x - slope)) + (n - d) * exp(-(x + slope))
        total += exp(-x - exp(-x) - below)
    return total * width / size


def invariants():
    def small(r):
        return dict(traits=r.randint(1, 8), slope=r.uniform(0, 2))

    def one_trait(x):
        return predict(**x | dict(traits=1))["peaks"], 1

    def chance(x):
        y = predict(**x | dict(slope=0))
        return y["peaks"] * (x["traits"] + 1), 2 ** x["traits"]

    def counted(x):
        n = x["traits"]
        return predict(**x)["peaks"], sum(comb(n, d) * _peak_chance(x["slope"], n, d) for d in range(n + 1))

    def best(x):
        return predict(**x)["favored_peak"], _peak_chance(x["slope"], x["traits"], 0)

    def relative(x):
        y = predict(**x)
        return y["of_chance"] * predict(**x | dict(slope=0))["peaks"], y["peaks"]

    return [holds("One trait alone always has exactly one peak", sample, one_trait),
            holds("Without a slope one design in n+1 is a peak", sample, chance),
            holds("Peaks add up over the distance from the favored design", small, counted, settings=12, rtol=1e-6),
            holds("The favored design is a peak when it beats all its neighbors", small, best, settings=12, rtol=1e-6),
            holds("Relative to chance, a landscape without slope has one", sample, relative)]


def _slope(values, n):
    """Mean effect of a trait over the scale of what the effects leave unexplained."""
    middle = fmean(values)
    effects = [2 * fmean((v - middle) * (1 if k >> i & 1 else -1) for k, v in enumerate(values)) for i in range(n)]
    left = [v - middle - sum(e / 2 * (1 if k >> i & 1 else -1) for i, e in enumerate(effects)) for k, v in enumerate(values)]
    scale = sqrt(sum(u * u for u in left) / (len(values) - n - 1)) * sqrt(6) / pi
    step = fmean(map(abs, effects))
    return min(50, step / scale) if scale > 1e-12 * max(step, 1e-300) else 50


def _peaks(values, n):
    return max(1, sum(all(v > values[k ^ 1 << i] for i in range(n)) for k, v in enumerate(values)))


def _faces(values, n):
    """Leave at least three switches free. Fix all other switches each possible way."""
    from itertools import combinations

    for size in range(n, 2, -1):
        for free in combinations(range(n), size):
            offsets = [0]
            for i in free:
                offsets += [k + (1 << i) for k in offsets]
            for fixed in range(1 << n):
                if not fixed & offsets[-1]:
                    yield [values[fixed + k] for k in offsets], size


@lru_cache(maxsize=5)
def _cube(n):
    """Walsh columns for single and paired effects, and the n neighbors of each design."""
    import numpy as np

    index = np.arange(1 << n)
    bits = 1 << np.arange(n)
    singles = 1 - 2 * ((index[:, None] & bits) > 0).astype(int)
    pairs = [singles[:, i] * singles[:, j] for i in range(n) for j in range(i)]
    return np.column_stack([singles, *pairs]), index[:, None] ^ bits


def _expected_count(levels, neighbors, scale):
    """Sum the probabilities of beating all neighbors with independent Gumbel noise."""
    import numpy as np

    gaps = levels[neighbors] - levels[:, None]
    if not scale:
        return max(1, int((gaps < 0).all(axis=1).sum()))
    # Above 700 the probability of winning is already negligible.
    with np.errstate(over="ignore"):
        return float((1 / (1 + np.exp(np.minimum(700, gaps / scale)).sum(axis=1))).sum())


def peaks_from_effects(singles, pairs, residual_rms):
    """Estimate the count from Walsh coefficients for 3–7 binary switches.

    Each coefficient is the mean of the score times a sign (+1 or −1 for a switch, the product for a pair).
    Pairs follow the lower triangle row by row. The remaining spread is the root mean square after removing
    the constant and these terms. Use midranks as scores for the measured application.
    """
    import numpy as np

    n = len(singles)
    if not 3 <= n <= 7 or len(pairs) != n * (n - 1) // 2 or not isfinite(residual_rms) or residual_rms < 0:
        raise ValueError("Supply 3–7 single effects, every pair effect and a nonnegative residual spread.")
    effects = np.asarray([*singles, *pairs], float)
    if effects.ndim != 1 or not np.isfinite(effects).all():
        raise ValueError("Each effect must be a finite number.")
    # A common power-of-two rescaling leaves comparisons unchanged and prevents overflow in sums.
    largest = max(abs(effects).max(), residual_rms)
    if largest:
        _, exponent = np.frexp(largest)
        effects = np.ldexp(effects, -exponent)
        residual_rms = np.ldexp(float(residual_rms), -exponent)
    columns, neighbors = _cube(n)
    levels = columns @ effects
    if n == 3:
        # Only the three-way interaction remains. Its magnitude is the residual RMS.
        # Both signs respect the same summaries. Give them equal weight.
        parity = columns[:, :n].prod(axis=1)
        return fmean(_expected_count(levels + sign * residual_rms * parity, neighbors, 0) for sign in (-1, 1))
    return _expected_count(levels, neighbors, residual_rms * sqrt(6) / pi)


def _counts(values, n):
    """Compare the summary with dropping pairs, omitting noise and treating the remainder as independent."""
    import numpy as np

    columns, neighbors = _cube(n)
    centered = np.asarray(values) - fmean(values)
    effects = centered @ columns / len(values)
    singles = columns[:, :n] @ effects[:n]
    pairs = columns @ effects
    rms = sqrt(fmean((centered - pairs) ** 2))
    estimate = peaks_from_effects(effects[:n], effects[n:], rms)
    independent = _expected_count(pairs, neighbors, rms * sqrt(6) / pi)
    single_scale = sqrt(sum((centered - singles) ** 2) / (len(values) - n - 1)) * sqrt(6) / pi
    return (estimate, independent, _expected_count(pairs, neighbors, 0),
            _expected_count(singles, neighbors, single_scale), _expected_count(singles, neighbors, single_scale / 2))


def evidence():
    """Estimate aggregate peak counts from a summary of the same designs. Each paper counts once."""
    from bisect import bisect_left, bisect_right
    from math import log, log2

    data = table("landscapes")
    whole, by_size, cases = {}, {}, {}
    for row in data["rows"]:
        paper = row["paper"]
        for values, n in _faces(row["values"], row["traits"]):
            observed = log2(_peaks(values, n))
            if n == row["traits"]:
                whole.setdefault(paper, []).append(observed)
            by_size.setdefault(n, {}).setdefault(paper, []).append(observed)
            ordered = sorted(values)
            ranks = [(bisect_left(ordered, v) + bisect_right(ordered, v)) / 2 for v in values]
            logs = [log(v) for v in values] if min(values) > 0 else values
            single = [predict(n, _slope(series, n))["peaks"] for series in (values, logs, ranks)]
            estimate, independent, direct, *unequal = _counts(ranks, n)
            raw, _, raw_direct, *raw_unequal = _counts(values, n)
            guesses = (estimate, *single, 1, predict(n, 0)["peaks"], independent, direct, *unequal, raw, raw_direct, *raw_unequal)
            cases.setdefault(paper, []).append((n, observed, list(map(log2, guesses))))
    average = {paper: mean(values) for paper, values in whole.items()}
    sizes = {n: {paper: mean(values) for paper, values in groups.items()} for n, groups in by_size.items()}
    errors = {}
    for paper, results in cases.items():
        typical = usual(average, paper)
        size = {n: usual(group, paper) if any(k != paper and not held_back(k) for k in group) else typical
                for n, group in sizes.items()}
        errors[paper] = [[abs(guess - seen) for guess in (*guesses, typical, size[n])] for n, seen, guesses in results]
    return [versus(errors, rivals=["one slope on the published scale", "one slope on the log scale", "one slope on ranks",
                                   "a single peak everywhere", "peaks by chance alone", "pair effects with independent noise at every size",
                                   "rank pairs without noise", "unequal single effects on ranks", "unequal rank effects with half the noise",
                                   "pairs on the published scale", "pairs without noise on the published scale",
                                   "unequal single effects on the published scale", "unequal published effects with half the noise",
                                   "the usual number of peaks elsewhere", "the usual count with this many free switches"],
                   unit="papers", error="doublings off the number of peaks", source=data["source"], locator=data["locator"],
                   scope="All complete tables with three to seven switches and every restriction leaving at least three free. "
                         "Estimate counts from single and paired rank effects and total spread on those same designs. The gain "
                         "over independent noise comes from three free switches only. The full tables alone are inconclusive. "
                         "This comparison cannot predict the count on unmeasured designs or calibrate the one-slope equation.")]


def checks():
    return [
        compare("Two traits by chance", predict(2, 0)["peaks"], 4 / 3, method="each of four designs beats two neighbors one time in three"),
        compare("Three traits and e^slope = 2", predict(3, 0.6931471805599453)["peaks"], 2 / 5 + 3 / 4 + 6 / 11 + 1 / 7,
                method="one, three, three and one designs at distances 0 to 3"),
        compare("The favored design", predict(6, 1.0986122886681098)["favored_peak"], 1 / 3, method="six neighbors that each count a third"),
        compare("Against chance", predict(3, 0)["of_chance"], 1, method="no slope at all"),
    ]
