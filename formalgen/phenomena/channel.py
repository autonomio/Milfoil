"""Communication through a noisy channel."""

from math import comb
from statistics import mean

from ..equation_catalog import lookup
from ..information import calculate

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "theorem",
    "title": "Communication through a noisy channel",
    "native": "Independent symmetric bit flips corrupt a binary message. Compare the output fraction, the best achievable "
              "rate, and what sending every bit several times buys.",
    "relation": "Pr(output 1) = (1−p)q + p(1−q). Capacity is 1 − H₂(p) bits per channel use. The majority of n copies is wrong "
                "with probability Σ C(n,k) pᵏ(1−p)ⁿ⁻ᵏ over k > n/2, at 1/n bits per use.",
    "inputs": {"input_one": "probability of input one", "flip": "probability of bit flip",
               "repeats": "times each bit is sent, an odd number"},
    "outputs": {"output_one": "probability of output one", "capacity": "bits per channel use",
                "vote_wrong": "probability that the majority of the copies is wrong", "vote_rate": "bits per use when repeating"},
    "domain": "Both probabilities in [0,1]. Odd integer repeats up to 999. Independent memoryless flips. Capacity optimizes over "
              "inputs, regardless of the supplied fraction.",
    "example": {"input_one": 0.2, "flip": 0.1, "repeats": 1},
    "transfers": [{
        "target": "Noisy binary reports",
        "mapping": "Interpret the input as a true yes or no and flip probability as a symmetric "
                   "reporting error.",
        "limit": "No incentives, dependence or unequal error rates. Capacity is an asymptotic coding limit. Asking several "
                 "people is repeating only if they err independently.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-441-information-theory-spring-2010/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(input_one, flip, repeats=1):
    if (not 0 <= input_one <= 1 or not 0 <= flip <= 1 or int(repeats) != repeats or not 1 <= repeats <= 999
            or repeats % 2 == 0):
        raise ValueError(SPEC["domain"])
    record = lookup("information/binary-symmetric-capacity")
    bits = calculate(record, dict(probability=flip, unit="bits"))["value"]
    output = input_one * (1 - flip) + (1 - input_one) * flip
    n = int(repeats)
    wrong = sum(comb(n, k) * flip ** k * (1 - flip) ** (n - k) for k in range(n // 2 + 1, n + 1))
    return dict(output_one=output, capacity=max(0.0, bits), vote_wrong=min(1.0, wrong), vote_rate=1 / n)


def sample(r):
    return dict(input_one=r.random(), flip=r.choice([r.random(), r.uniform(0, .2)]), repeats=2 * r.randint(0, 12) + 1)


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

    return [holds("Simultaneous relabeling preserves capacity", sample, relabeled),
            holds("A channel that always lies is as good as one that never does", sample, mirrored),
            holds("Two channels in a row act as one", sample, relayed)]


def evidence():
    """Answers of crowd workers with known truth. The error of single answers forecasts that of a vote of three."""
    found, data = {}, table("crowds")
    for row in data["rows"]:
        items = [(answers, wrong) for answers, wrong, times in row["items"] for _ in range(times)]
        alone = mean(wrong / answers for answers, wrong in items)
        voted = mean((comb(wrong, 2) * (answers - wrong) + comb(wrong, 3)) / comb(answers, 3) for answers, wrong in items)
        found[row["collection"]] = alone, voted
    gain = {name: voted / alone for name, (alone, voted) in found.items() if alone}
    errors = {name: [[100 * abs(guess - voted) for guess in (predict(.5, alone, 3)["vote_wrong"], alone, alone * usual(gain, name))]]
              for name, (alone, voted) in found.items()}
    return [versus(errors, rivals=["three answers that are no better than one", "the usual gain from a vote elsewhere"],
                   unit="collections of crowd answers", error="points off the errors of the vote", source=data["source"],
                   locator=data["locator"], gives="vote_wrong", times=(.01,),
                   scope="Tests that errors of different people are independent. Where a question is hard for everybody they are not, "
                         "and a vote helps less than forecast.")]


def checks():
    return [
        compare("Uninformative flips", predict(0.1, 0.5)["capacity"], 0,
                method="output independent of either input"),
        compare("Invertible channel", predict(0.2, 1)["capacity"], 1,
                method="receiver can complement every bit"),
        compare("Noisy survey", predict(0.2, 0.1)["output_one"], 0.26,
                method="18 true and 8 false affirmative reports per 100 in expectation"),
        compare("Vote of three", predict(0.2, 0.1, 3)["vote_wrong"], 0.028, method="3p² − 2p³"),
        compare("Rate of a vote of three", predict(0.2, 0.1, 3)["vote_rate"], 1 / 3, method="one new bit for every three sent"),
    ]
