"""Communication through a noisy channel."""

from math import comb, exp, fsum, log

from ..equation_catalog import lookup
from ..information import calculate

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Communication through a noisy channel",
    "native": "Symmetric bit flips corrupt a binary message. Compare the output fraction, the best achievable "
              "rate for independent bits, and majority votes when copies of one bit can share a source of error.",
    "relation": "Pr(output 1) = (1−p)q + p(1−q). Capacity is 1 − H₂(p) bits per channel use. For independent copies a majority is wrong "
                "with probability Σ C(n,k) pᵏ(1−p)ⁿ⁻ᵏ over k > n/2, at 1/n bits per use. For correlation ρ between 0 and 1, "
                "average this probability over a beta law of mean p and concentration (1−ρ)/ρ. At 1 all flips coincide.",
    "inputs": {"input_one": "probability of input one", "flip": "probability of bit flip",
               "repeats": "times each bit is sent, an odd number",
               "correlation": "correlation of two flip indicators on copies of the same bit"},
    "outputs": {"output_one": "probability of output one", "capacity": "bits per channel use",
                "vote_wrong": "probability that the majority of the copies is wrong", "vote_rate": "bits per use when repeating"},
    "domain": "Probabilities and correlation in [0,1]. Odd integer repeats up to 999. Each distinct bit draws a new error rate. "
              "Capacity is for independent single uses. Only the vote depends on correlation.",
    "example": {"input_one": 0.2, "flip": 0.1, "repeats": 3, "correlation": 0},
    "transfers": [{
        "target": "Noisy binary reports",
        "mapping": "Interpret the input as a true yes or no and flip probability as a symmetric "
                   "reporting error.",
        "limit": "For a vote, estimate the correlation as (s − p²)/(p(1 − p)) from the rate s at which two are both wrong. "
                 "This assumes independent answers given the difficulty of the item. It does not cover coordination.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-441-information-theory-spring-2010/pages/lecture-notes/",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC5736152/",
    ],
}


def _shared_vote(p, rho, n):
    """Beta-binomial majority. Log ratios of adjacent masses avoid large beta parameters at small correlations."""
    if n == 1 or p in (0, .5, 1) or rho == 1:
        return p

    def factor(q, i):
        return log(q * (1 - rho) + i * rho) if i else log(q) + log(1 - rho)

    weights = [0.]
    for k in range(n):
        change = log((n - k) / (k + 1)) + factor(p, k) - factor(1 - p, n - 1 - k)
        weights.append(weights[-1] + change)
    center = max(weights)
    mass = [exp(t - center) for t in weights]
    return fsum(mass[n // 2 + 1:]) / fsum(mass)


@finite_inputs(SPEC)
def predict(input_one, flip, repeats=1, correlation=0):
    if (not 0 <= input_one <= 1 or not 0 <= flip <= 1 or not 0 <= correlation <= 1 or
            int(repeats) != repeats or not 1 <= repeats <= 999 or repeats % 2 == 0):
        raise ValueError(SPEC["domain"])
    record = lookup("information/binary-symmetric-capacity")
    bits = calculate(record, dict(probability=flip, unit="bits"))["value"]
    output = input_one * (1 - flip) + (1 - input_one) * flip
    n = int(repeats)
    wrong = _shared_vote(flip, correlation, n) if correlation else sum(
        comb(n, k) * flip ** k * (1 - flip) ** (n - k) for k in range(n // 2 + 1, n + 1))
    return dict(output_one=output, capacity=max(0.0, bits), vote_wrong=min(1.0, wrong), vote_rate=1 / n)


def sample(r):
    return dict(input_one=r.random(), flip=r.choice([r.random(), r.uniform(0, .2)]), repeats=2 * r.randint(0, 12) + 1,
                correlation=r.choice([0, r.random(), 1]))


def own_test():
    from .compression import predict as compress

    source = compress(0, 1, ones=.2)["rate"]
    quiet, noisy = predict(.2, .02), predict(.2, .1)
    return [
        shows("With little noise the channel carries the source", quiet["capacity"], ">", source),
        shows("With more noise the same source no longer fits", noisy["capacity"], "<", source),
        shows("Sending every bit five times cuts the errors", predict(.2, .1, 5)["vote_wrong"], "<", .01),
        shows("at a far lower rate than the limit allows", predict(.2, .1, 5)["vote_rate"], "<", noisy["capacity"] / 2),
    ]


def invariants():
    def relabeled(x):
        other = predict(**x | dict(input_one=1 - x["input_one"]))
        here = predict(**x)
        return here["capacity"] + here["output_one"], other["capacity"] + 1 - other["output_one"]

    def mirrored(x):
        here, other = predict(**x), predict(**x | dict(flip=1 - x["flip"]))
        return here["capacity"] + here["vote_wrong"], other["capacity"] + 1 - other["vote_wrong"]

    def relayed(x):
        first = predict(**x)["output_one"]
        both = x["flip"] * .7 + (1 - x["flip"]) * .3
        return predict(first, .3)["output_one"], predict(x["input_one"], both)["output_one"]

    def common(x):
        return predict(**x | dict(correlation=1))["vote_wrong"], x["flip"]

    return [holds("Simultaneous relabeling preserves capacity", sample, relabeled),
            holds("A channel that always lies is as good as one that never does", sample, mirrored),
            holds("Two channels in a row act as one", sample, relayed),
            holds("Perfectly shared errors survive any number of copies", sample, common)]


def _panel(items, copies):
    """Only one- and two-person error rates enter the forecast. Count the observed majority without replacement."""
    eligible = [(n, w, count) for n, w, count in items if n >= copies]
    size = sum(count for _, _, count in eligible)
    if size < 20:
        return None
    single = sum(count * w / n for n, w, count in eligible) / size
    pair = sum(count * comb(w, 2) / comb(n, 2) for n, w, count in eligible) / size
    wrong = sum(count * sum(comb(w, j) * comb(n - w, copies - j) for j in range(copies // 2 + 1, copies + 1))
                / comb(n, copies) for n, w, count in eligible) / size
    return single, pair, wrong


def evidence():
    """Relate one- and two-person error rates to majority errors on the same questions."""
    errors, data = {}, table("crowds")
    independent = "independent errors"
    sizes = (3, 5, 7, 9)
    for copies in sizes:
        panels = {row["collection"]: scores for row in data["rows"] if (scores := _panel(row["items"], copies))}
        gain = {name: wrong / single for name, (single, _, wrong) in panels.items() if single}
        for name, (p, pair, wrong) in panels.items():
            rho = min(1, max(0, (pair - p * p) / (p * (1 - p)))) if 0 < p < 1 else 0
            raw = predict(.5, p, copies)["vote_wrong"]
            shared = predict(.5, p, copies, rho)["vote_wrong"]
            # In a two-level alternative, easy questions have no errors, hard ones have rate pair / p.
            hard = min(1, pair / p) if p else 0
            two = p / hard * predict(.5, hard, copies)["vote_wrong"] if hard else 0
            guesses = (shared, p, p * usual(gain, name), raw, rho * p + (1 - rho) * raw, two,
                       (p + pair) / 2, min(p, 2 * pair))
            errors.setdefault(name, []).append([100 * abs(guess - wrong) for guess in guesses])
    return [versus(errors, rivals=["a vote no better than one answer", "the usual gain from a vote elsewhere", independent,
                                   "identical errors on a fraction of questions and independent errors otherwise",
                                   "two levels of difficulty", "the midpoint of single and paired error rates",
                                   "twice the paired rate, capped at the single rate"],
                   variants={"lens": [dict(repeats=n) for n in sizes],
                             independent: [dict(repeats=n, correlation=0) for n in sizes]},
                   unit="collections of crowd answers", error="points off the errors of the vote", source=data["source"],
                   locator=data["locator"], gives="vote_wrong", times=(.01,),
                   scope="Majority wrong on panels of 3, 5, 7 or 9, with at least 20 eligible items per size. Single and paired "
                         "error rates come from those same items. The comparison tests how these rates constrain majority "
                         "errors. It does not establish accuracy on new questions, capacity or the identity of a winning label.")]


def checks():
    return [
        compare("Uninformative flips", predict(0.1, 0.5)["capacity"], 0,
                method="output independent of either input"),
        compare("Invertible channel", predict(0.2, 1)["capacity"], 1,
                method="receiver can complement every bit"),
        compare("Noisy survey", predict(0.2, 0.1)["output_one"], 0.26,
                method="18 true and 8 false affirmative reports per 100 in expectation"),
        compare("Vote of three", predict(0.2, 0.1, 3)["vote_wrong"], 0.028, method="3p² − 2p³"),
        compare("Correlated vote of three", predict(.5, .2, 3, .5)["vote_wrong"], .184,
                method="For beta(.2, .8) the second and third moments give 3 × .12 − 2 × .088"),
        compare("Rate of a vote of three", predict(0.2, 0.1, 3)["vote_rate"], 1 / 3, method="one new bit for every three sent"),
    ]
