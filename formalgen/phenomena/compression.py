"""Compression and information loss."""

from math import log2

from . import compare, finite_inputs


SPEC = {
    "title": "Compression and information loss",
    "native": "A fair independent binary source is represented with a permitted average fraction of "
              "bit errors.",
    "relation": "R(D) = 1 − H₂(D) below D = 1/2, else 0. Multiply by symbol rate for required bit rate.",
    "inputs": {"distortion": "maximum mean Hamming error per bit", "symbol_rate": "source symbols per second"},
    "outputs": {"rate": "bits per source symbol", "bit_rate": "bits per second"},
    "domain": "Distortion in [0,1], nonnegative source rate. Asymptotic memoryless source, binary "
              "reconstructions and no side information.",
    "example": {"distortion": 0.25, "symbol_rate": 100},
    "transfers": [{
        "target": "Retention of independent binary decisions",
        "mapping": "Read distortion as an allowed fraction of wrong recalls. Multiply by the rate of "
                   "independent decisions.",
        "limit": "Only a lower bound for fair uncorrelated bits with equal costs. No mapping between "
                 "arbitrary text tokens and bits.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/6-441-information-theory-spring-2010/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(distortion, symbol_rate):
    if not 0 <= distortion <= 1 or symbol_rate < 0:
        raise ValueError(SPEC["domain"])
    rate = 1.0
    if distortion >= 0.5:
        rate = 0.0
    elif distortion:
        rate = max(0.0, 1 + distortion * log2(distortion) + (1 - distortion) * log2(1 - distortion))
    return dict(rate=rate, bit_rate=rate * symbol_rate)


def checks():
    return [
        compare("Lossless fair bit", predict(0, 10)["rate"], 1,
                method="two equiprobable messages need one bit"),
        compare("Quarter distortion", predict(0.25, 1)["rate"], 0.18872187554,
                method="lower endpoint of SolverGen information/rate-distortion numerical example"),
        compare("Constant recall", predict(0.5, 50)["bit_rate"], 0,
                method="constant guess attains half error with no stored bits"),
    ]
