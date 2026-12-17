"""Cause and association."""

from math import isfinite
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Cause and association",
    "native": "People of two kinds take a treatment or not. The kind affects both who takes it and how they fare, so those who took it "
              "and those who did not differ before anything is done.",
    "relation": "Association: E[y | treated] − E[y | untreated], as found. Effect: Σ share × (treated − untreated), each kind compared "
                "with itself and weighted by its share. Bias is association minus effect.",
    "inputs": {
        "share_a": "share of people who are of kind A",
        "treated_a": "share of kind A that is treated",
        "treated_b": "share of kind B that is treated",
        "with_a": "mean outcome of kind A when treated",
        "without_a": "mean outcome of kind A when not treated",
        "with_b": "mean outcome of kind B when treated",
        "without_b": "mean outcome of kind B when not treated",
    },
    "outputs": {"association": "outcome units, treated minus untreated as found",
                "effect": "outcome units, if everyone were treated minus if nobody were",
                "effect_on_treated": "outcome units, among those who took the treatment",
                "bias": "outcome units, association minus effect"},
    "domain": "Share of kind A in [0,1]. Some of each kind treated and some not, so both treated shares lie strictly between 0 and 1. "
              "Finite outcomes. The kind is the only common cause, and nobody's treatment affects anyone else.",
    "example": {"share_a": 0.5, "treated_a": 0.8, "treated_b": 0.2, "with_a": 0.5, "without_a": 0.4, "with_b": 0.9, "without_b": 0.8},
    "transfers": [{
        "target": "Does a reminder help people practice?",
        "mapping": "Separate regular and occasional practitioners before offering support. Compare the observed "
                   "difference with the difference standardized to the same mix of practitioners.",
        "limit": "Both groups need exposed and unexposed people. Baseline practice must suffice for adjustment. "
                 "Do not stratify on noticing the reminder or an urge measured after assignment.",
    }, {
        "target": "A product feature and whether customers stay",
        "mapping": "Kinds are heavy and light users. Treatment is turning the feature on, the outcome is the share that stays.",
        "limit": "Valid only if use is all that makes both the feature and staying more likely. An unmeasured cause leaves a bias that "
                 "no reweighting removes. A random trial does not need the assumption.",
    }],
    "sources": [
        "https://ftp.cs.ucla.edu/pub/stat_ser/r350.pdf",
        "https://en.wikipedia.org/wiki/Confounding",
        "https://doi.org/10.1136/bmj.292.6524.879",
    ],
}


@finite_inputs(SPEC)
def predict(share_a, treated_a, treated_b, with_a, without_a, with_b, without_b):
    if not 0 <= share_a <= 1 or not (0 < treated_a < 1 and 0 < treated_b < 1):
        raise ValueError(SPEC["domain"])
    a, b = share_a, 1 - share_a
    taken, left = a * treated_a + b * treated_b, a * (1 - treated_a) + b * (1 - treated_b)
    # Share of kind A among the treated and among the rest.
    among, rest = a * treated_a / taken, a * (1 - treated_a) / left
    association = (among * with_a + (1 - among) * with_b) - (rest * without_a + (1 - rest) * without_b)
    gain_a, gain_b = with_a - without_a, with_b - without_b
    effect = a * gain_a + b * gain_b
    return dict(association=association, effect=effect, effect_on_treated=among * gain_a + (1 - among) * gain_b,
                bias=association - effect)


def sample(r):
    return dict(share_a=r.uniform(.05, .95), treated_a=r.uniform(.05, .95), treated_b=r.uniform(.05, .95),
                **{k: r.uniform(0, 1) for k in ("with_a", "without_a", "with_b", "without_b")})


def own_test():
    found = predict(**SPEC["example"])
    assigned = predict(**SPEC["example"] | dict(treated_a=.5, treated_b=.5))
    return [
        shows("Where the kinds choose differently, the treated fare worse", found["association"], "<", 0),
        shows("The treatment helps each kind all the same", found["effect"], ">", 0),
        shows("Assigned alike to both kinds, the difference found is the effect", assigned["association"], "=", assigned["effect"]),
    ]


def invariants():
    def alike(x):
        y = predict(**x | dict(treated_b=x["treated_a"]))
        return y["association"], y["effect"]

    def harmless(x):
        y = predict(**x | dict(without_a=x["without_b"], with_a=x["with_b"]))
        return y["bias"], 0

    def renamed(x):
        swapped = {k[:-1] + ("b" if k[-1] == "a" else "a"): v for k, v in x.items() if k != "share_a"}
        return predict(**x)["association"], predict(1 - x["share_a"], **swapped)["association"]

    def who_chose(x):
        return predict(**x)["effect"], predict(**x | dict(treated_a=1 - x["treated_a"]))["effect"]

    def averaged(x):
        # The effect on everyone is the mean of the effects on the treated and on the rest.
        taken = x["share_a"] * x["treated_a"] + (1 - x["share_a"]) * x["treated_b"]
        rest = predict(**x | {k: 1 - x[k] for k in ("treated_a", "treated_b")})["effect_on_treated"]
        y = predict(**x)
        return taken * y["effect_on_treated"] + (1 - taken) * rest, y["effect"]

    return [holds("Treating both kinds equally often makes association equal effect", sample, alike),
            holds("A kind that does not matter for the outcome causes no bias", sample, harmless),
            holds("Exchanging the names of the kinds changes nothing", sample, renamed),
            holds("Who chooses treatment does not change its effect", sample, who_chose),
            holds("The effect is the mean over the treated and the rest", sample, averaged)]


def _two_kinds(row):
    """The last kind against the others put together."""
    cells = []
    for people, worth in (("takers", "takers_mean"), ("others", "others_mean")):
        first, rest = row[people][-1], sum(row[people][:-1])
        cells.append((first, row[worth][-1], rest, sum(n * y for n, y in zip(row[people][:-1], row[worth][:-1])) / rest))
    (ta, with_a, tb, with_b), (ua, without_a, ub, without_b) = cells
    everyone = ta + ua + tb + ub
    return min(ta, ua, tb, ub), dict(share_a=(ta + ua) / everyone, treated_a=ta / (ta + ua), treated_b=tb / (tb + ub), with_a=with_a,
                                     without_a=without_a, with_b=with_b, without_b=without_b)


def selection_sensitivity(strata, reference):
    """Predict an offer trial's effect on takers. This sensitivity scenario does not identify a causal effect.

    Each baseline stratum gives taker count and mean, then non-taker count and mean.
    Reference is an external effect in the same outcome units. Assume remaining selection
    is as large and in the same direction as the selection removed by standardizing.
    The bounded scenario allows the second correction only toward zero and stops there.
    """
    rows = list(strata)
    if not rows or not isfinite(reference) or any(
        not all(map(isfinite, (n, y, m, z))) or min(n, m) <= 0 for n, y, m, z in rows
    ):
        raise ValueError("Need a finite reference and both groups in every baseline stratum.")
    taken = sum(n for n, _, _, _ in rows)
    others = sum(m for _, _, m, _ in rows)
    observed = sum(n / taken * y for n, y, _, _ in rows) - sum(m / others * z for _, _, m, z in rows)
    standardized = sum(n / taken * (y - z) for n, y, _, z in rows)
    selection = observed - standardized
    correction = min(max(selection, min(standardized, 0)), max(standardized, 0))
    return dict(standardized=standardized, selection=selection, reference=reference,
                bounded=(standardized - correction + reference) / 2,
                forecast=(standardized - selection + reference) / 2)


def evidence():
    """Trials in which many people did not take what they were offered. The random offer gives the effect on those who did."""
    data, extra, trials = table("causation"), table("canvassing"), {}
    for row in data["rows"] + extra["rows"]:
        fewest, kinds = _two_kinds(row)
        if fewest < 20:
            continue
        guess, others = predict(**kinds), row["others"]
        outcome = sum(n * y for n, y in zip(others, row["others_mean"])) / sum(others)
        trial, channel = row["trial"].split(", ", 1)
        strata = list(zip(row["takers"], row["takers_mean"], others, row["others_mean"], strict=True))
        trials.setdefault(trial, []).append((channel, strata, outcome, row["effect"] / outcome,
                                              guess["effect_on_treated"] / outcome, guess["association"] / outcome))
    average = {trial: mean(case[3] for case in cases) for trial, cases in trials.items()}
    errors = {}
    for trial, cases in trials.items():
        prior = usual(average, trial, mean)
        errors[trial] = []
        for channel, strata, outcome, effect, previous, association in cases:
            alike = [mean(c[3] for c in group if c[0] == channel) for name, group in trials.items()
                     if name != trial and not held_back(name) and any(c[0] == channel for c in group)]
            reference = mean(alike) if alike else prior
            fit = selection_sensitivity(strata, reference * outcome)
            bounded = fit if alike else selection_sensitivity(strata, 0)
            guesses = (previous, association, 0, prior, reference, fit["standardized"] / outcome,
                       fit["forecast"] / outcome, bounded["bounded"] / outcome)
            errors[trial].append([100 * abs(value - effect) for value in guesses])
    return [versus(errors, rivals=["the difference as found", "no effect at all",
                                   "the usual effect elsewhere", "other trials of the same offer when available",
                                   "adjusting for all recorded kinds", "repeating the selection correction and pooling",
                                   "limiting the correction toward zero and pooling"], unit="trials",
                   error="% of the usual outcome off the effect", source=data["source"],
                   locator=" ".join([data["locator"], extra["source"], extra["locator"]]),
                   scope="Predict the random-offer estimate from takers and others in two baseline groups, at least 20 per cell. "
                         "The sensitivity rival repeats the observed selection correction and averages with other development "
                         "trials, matching the offer when possible. The bounded variant uses zero for unmatched offers. "
                         "One team ran twelve trials.")]


def checks():
    # Charig et al. 1986: open surgery against the newer method for kidney stones, small stones and large ones.
    stones = predict(357 / 700, 87 / 357, 263 / 343, 81 / 87, 234 / 270,
                     192 / 263, 55 / 80)
    return [
        compare("Kidney stones as found", stones["association"], 273 / 350 - 289 / 350, method="cured in each group of 350, not split by size"),
        compare("Kidney stones by size", stones["effect"], 0.0536712,
                method="357 small and 343 large stones, 0.0644 and 0.0425 better with surgery", atol=1e-6),
        compare("Example as found", predict(**SPEC["example"])["association"], -0.14, method="0.8×0.5 + 0.2×0.9 against 0.2×0.4 + 0.8×0.8"),
        compare("Effect on the treated", predict(.5, .8, .2, 1, 0, 3, 0)["effect_on_treated"], 1.4,
                method="four in five of the treated gain one, the fifth gains three"),
        compare("Bias", predict(**SPEC["example"])["bias"], -0.24, method="0.14 worse as found, 0.10 better in truth"),
    ]
