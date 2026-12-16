"""Compression and information loss."""

from math import log2
from statistics import mean

from . import compare, finite_inputs
from .evidence import held_back, holds, shows, table, versus


SPEC = {
    "basis": "theorem",
    "title": "Compression and information loss",
    "native": "An independent binary source, fair or biased, is represented with a permitted average fraction of "
              "bit errors.",
    "relation": "R(D) = H₂(q) − H₂(D) while D is below the rarer symbol's share, else 0. H₂ is the binary entropy and q the share "
                "of ones. Multiply by symbol rate for required bit rate.",
    "inputs": {"distortion": "maximum mean Hamming error per bit", "symbol_rate": "source symbols per second",
               "ones": "share of ones in the source"},
    "outputs": {"rate": "bits per source symbol", "bit_rate": "bits per second",
                "naive_rate": "bits per symbol if a share of symbols is kept exactly and the rest is guessed"},
    "domain": "Distortion and share in [0,1], nonnegative source rate. Asymptotic memoryless source, binary "
              "reconstructions and no side information.",
    "example": {"distortion": 0.25, "symbol_rate": 100, "ones": 0.5},
    "transfers": [{
        "target": "Retention of independent binary decisions",
        "mapping": "Read distortion as an allowed fraction of wrong recalls. Multiply by the rate of "
                   "independent decisions.",
        "limit": "Only a lower bound for uncorrelated bits with equal costs.",
    }, {
        "target": "Letters of a text",
        "mapping": "Ask one yes or no question per letter, the likeliest first. Each question is a biased bit, and its rate is the "
                   "share of letters that get that far.",
        "limit": "Counts single letters only. Real compressors gain more from letters that go together.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-441-information-theory-spring-2010/pages/lecture-notes/",
    ],
}


def _entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p) if 0 < p < 1 else 0.0


@finite_inputs(SPEC)
def predict(distortion, symbol_rate, ones=0.5):
    if not 0 <= distortion <= 1 or not 0 <= ones <= 1 or symbol_rate < 0:
        raise ValueError(SPEC["domain"])
    rarer = min(ones, 1 - ones)
    rate = naive = 0.0
    if distortion < rarer:
        rate = max(0.0, _entropy(ones) - _entropy(distortion))
        naive = _entropy(ones) * (1 - distortion / rarer)
    return dict(rate=rate, bit_rate=rate * symbol_rate, naive_rate=naive)


def sample(r):
    return dict(distortion=r.uniform(0, .5), symbol_rate=r.uniform(0, 100), ones=r.random())


def own_test():
    def errors(kind, budget=.5):
        """Fewest errors that fit the budget."""
        low, high = 0, .5
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if predict(middle, 1)[kind] > budget else (low, middle)
        return high

    return [
        shows("On half a bit per symbol, keeping every second symbol gets a quarter wrong", errors("naive_rate"), "=", .25),
        shows("On the same budget the ideal encoding gets half as many wrong", errors("rate"), "<", .125),
        shows("A source that is mostly zeros needs less than half", predict(0, 1, ones=.1)["rate"], "<", .5),
    ]


def invariants():
    def swapped(x):
        other = predict(**x | dict(ones=1 - x["ones"]))
        here = predict(**x)
        return here["rate"] + here["naive_rate"], other["rate"] + other["naive_rate"]

    def grouped(x):
        # Three letters with shares a, b and the rest, told apart by two questions in either order.
        a, b = x["ones"] / 2, x["distortion"]
        one, other = (predict(0, 1, ones=p)["rate"] + predict(0, 1 - p, ones=q / (1 - p))["bit_rate"] for p, q in ((a, b), (b, a)))
        return one, other

    return [holds("Complementing both bit labels preserves distortion", sample, swapped),
            holds("Telling letters apart costs the same in whichever order one asks", sample, grouped)]


def _letters(counts):
    """Bits per character of a text whose letters are drawn with these counts, one question per letter."""
    total = left = sum(count * kinds for count, kinds in counts)
    bits = 0
    for count, kinds in counts:
        for _ in range(kinds):
            bits += predict(0, left / total, ones=min(1, count / left))["bit_rate"]
            left -= count
    return bits


def evidence():
    """One text in many languages. Letter counts of its first half forecast how far bzip2 shrinks the second."""
    data = table("languages")
    need = {row["language"]: _letters(row["counts"]) for row in data["rows"]}
    real = {row["language"]: row["bits"] for row in data["rows"]}
    other = [k for k in need if not held_back(k)]
    share, flat = mean(real[k] / need[k] for k in other), mean(real[k] for k in other)
    errors = {k: [[100 * abs(guess / real[k] - 1) for guess in (share * need[k], flat)]] for k in need}
    return [versus(errors, rivals=["the same bits per character for every language"], unit="languages",
                   error="% off the compressed size", source=data["source"], locator=data["locator"],
                   scope="Only the lossless end, D = 0. One share for all languages stands for what bzip2 gains from letters that go "
                         "together. It was set on the languages not held back, like the rival's one number.")]


def checks():
    return [
        compare("Lossless fair bit", predict(0, 10)["rate"], 1,
                method="two equiprobable messages need one bit"),
        compare("Quarter distortion", predict(0.25, 1)["rate"], 0.18872187554,
                method="lower endpoint of Milfoil information/rate-distortion numerical example"),
        compare("Constant recall", predict(0.5, 50)["bit_rate"], 0,
                method="constant guess attains half error with no stored bits"),
        compare("One in four", predict(0, 1, ones=.25)["rate"], 2 - .75 * log2(3), method="entropy of shares 1/4 and 3/4"),
    ]
