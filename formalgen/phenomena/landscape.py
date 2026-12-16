"""Search on a rugged landscape."""

from math import comb, exp, pi, sqrt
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
        "target": "Tuning a product one change at a time",
        "mapping": "Traits are options that can be on or off. Slope compares what options bring on average with what their combinations do.",
        "limit": "Needs options of two states and a measure without noise. Bigger jumps escape peaks that single changes do not.",
    }],
    "sources": [
        "https://doi.org/10.1534/genetics.114.167668",
        "https://doi.org/10.1016/S0022-5193(87)80029-2",
        "https://en.wikipedia.org/wiki/Fitness_landscape",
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


def evidence():
    """Every combination of a few mutations was measured. Effects of single traits forecast the number of peaks."""
    from math import log, log2

    data, papers = table("landscapes"), {}
    for row in data["rows"]:
        values, n = row["values"], row["traits"]
        found = _peaks(values, n)
        logs = [log(v) for v in values] if min(values) > 0 else values
        guesses = (*(predict(n, slope)["peaks"] for slope in (_slope(values, n), _slope(logs, n), 0)), 1)
        papers.setdefault(row["paper"], []).append([log2(peaks) for peaks in (found, *guesses)])
    average = {paper: mean(case[0] for case in cases) for paper, cases in papers.items()}

    def off(form):
        return {paper: [[abs(guess - found) for guess in ((raw, logs)[form], one, chance, usual(average, paper))]
                        for found, raw, logs, chance, one in cases] for paper, cases in papers.items()}
    form = min((0, 1), key=lambda i: sum(mean(case[0] for case in cases) for paper, cases in off(i).items() if not held_back(paper)))
    return [versus(off(form), rivals=["a single peak everywhere", "peaks by chance alone", "the usual number of peaks elsewhere"],
                   unit="papers", error="doublings off the number of peaks", source=data["source"], locator=data["locator"],
                   scope="Complete landscapes of three to seven mutations, "
                         f"{('values as published', 'logarithms where all are positive')[form]}, chosen on the papers not held back.")]


def checks():
    return [
        compare("Two traits by chance", predict(2, 0)["peaks"], 4 / 3, method="each of four designs beats two neighbors one time in three"),
        compare("Three traits and e^slope = 2", predict(3, 0.6931471805599453)["peaks"], 2 / 5 + 3 / 4 + 6 / 11 + 1 / 7,
                method="one, three, three and one designs at distances 0 to 3"),
        compare("The favored design", predict(6, 1.0986122886681098)["favored_peak"], 1 / 3, method="six neighbors that each count a third"),
        compare("Against chance", predict(3, 0)["of_chance"], 1, method="no slope at all"),
    ]
