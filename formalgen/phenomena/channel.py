"""Communication through a noisy channel."""

from ..equation_catalog import lookup
from ..information import calculate

from . import compare


SPEC = {
    "title": "Communication through a noisy channel",
    "native": "Independent symmetric bit flips corrupt a binary message. Compare the output fraction "
              "and best achievable rate.",
    "relation": "Pr(output 1) = (1−p)q + p(1−q). Capacity is 1 − H₂(p) bits per channel use.",
    "inputs": {"input_one": "probability of input one", "flip": "probability of bit flip"},
    "outputs": {"output_one": "probability of output one", "capacity": "bits per channel use"},
    "domain": "Both probabilities in [0,1]. Independent memoryless flips. Capacity optimizes over "
              "inputs, regardless of the supplied fraction.",
    "example": {"input_one": 0.2, "flip": 0.1},
    "transfers": [{
        "target": "Noisy binary reports",
        "mapping": "Interpret the input as a true yes or no and flip probability as a symmetric "
                   "reporting error.",
        "limit": "No incentives, dependence or unequal error rates. Capacity is an asymptotic coding limit.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-441-information-theory-spring-2010/pages/lecture-notes/",
    ],
}


def predict(input_one, flip):
    if not 0 <= input_one <= 1 or not 0 <= flip <= 1:
        raise ValueError(SPEC["domain"])
    record = lookup("information/binary-symmetric-capacity")
    bits = calculate(record, dict(probability=flip, unit="bits"))["value"]
    output = input_one * (1 - flip) + (1 - input_one) * flip
    return dict(output_one=output, capacity=max(0.0, bits))


def checks():
    return [
        compare("Uninformative flips", predict(0.1, 0.5)["capacity"], 0,
                method="output independent of either input"),
        compare("Invertible channel", predict(0.2, 1)["capacity"], 1,
                method="receiver can complement every bit"),
        compare("Noisy survey", predict(0.2, 0.1)["output_one"], 0.26,
                method="18 true and 8 false affirmative reports per 100 in expectation"),
    ]
