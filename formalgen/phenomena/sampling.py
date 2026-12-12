"""Sensing, sampling and observation."""

from math import cos, remainder, tau

from . import compare, finite_inputs


SPEC = {
    "title": "Sensing, sampling and observation",
    "native": "A zero-phase sinusoid is sampled at a fixed rate. Find the lowest indistinguishable "
              "nonnegative frequency.",
    "relation": "Fold frequency modulo sample rate into [0, sample_rate/2] and evaluate the sampled cosine.",
    "inputs": {"frequency": "Hz", "sample_rate": "samples/s", "index": "zero-based sample number"},
    "outputs": {"alias": "Hz", "sample": "unit amplitude cosine value"},
    "domain": "Nonnegative frequency, positive sample rate, ratio at most 1000000, integer sample "
              "number 0 to 1000000. Uniform noiseless samples.",
    "example": {"frequency": 7, "sample_rate": 10, "index": 2},
    "transfers": [{
        "target": "Spoke motion under a strobe",
        "mapping": "Replace cycles per second by spoke passages per second and sampling by flash frequency.",
        "limit": "Observable is one cosine projection. Travel direction cannot be inferred. No exposure blur.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(frequency, sample_rate, index):
    if (frequency < 0 or sample_rate <= 0 or frequency / sample_rate > 1e6
            or not 0 <= index <= 1_000_000 or int(index) != index):
        raise ValueError(SPEC["domain"])
    alias = abs(remainder(frequency, sample_rate))
    return dict(alias=alias, sample=cos(tau * ((alias / sample_rate * index) % 1)))


def checks():
    return [
        compare("Above Nyquist", predict(7, 10, 1)["alias"], 3,
                method="seven and negative three differ by one sampling rate"),
        compare("Nyquist samples", predict(5, 10, 3)["sample"], -1,
                method="alternating sequence starts with positive one"),
        compare("Frozen wheel", predict(30, 10, 7)["sample"], 1,
                method="three complete spoke cycles per flash"),
    ]
