"""Extremes and rare events."""

from .. import numerics
from . import compare


SPEC = {
    "title": "Extremes and rare events",
    "native": "Track the largest of a fixed number of independent draws against a given threshold.",
    "relation": "If each draw exceeds the threshold with probability p, then Pr(max exceeds) = 1 − (1 − p)ⁿ.",
    "inputs": {"tail": "one-draw exceedance probability", "draws": "number of observations"},
    "outputs": {"exceedance": "probability at least one observation exceeds the threshold"},
    "domain": "Probability in [0,1], integer draws from 1 to 1000000000. Identically distributed "
              "independent draws.",
    "example": {"tail": 0.001, "draws": 1000},
    "transfers": [{
        "target": "Latency across parallel requests",
        "mapping": "A batch exceeds its time limit if any required request exceeds that limit.",
        "limit": "No retries, shared slowdowns or correlated requests. Tail probability must come "
                 "from an appropriate distribution.",
    }],
    "sources": [
        "https://www.itl.nist.gov/div898/handbook/eda/section3/eda366g.htm",
        "https://ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes/",
    ],
}


def validate(tail, draws):
    if not 0 <= tail <= 1 or not 1 <= draws <= 1_000_000_000 or int(draws) != draws:
        raise ValueError(SPEC["domain"])


def predict(tail, draws):
    validate(tail, draws)
    return dict(exceedance=1 if tail == 1 else numerics.any_success(tail, draws))


def checks():
    return [
        compare("Two independent draws", predict(0.5, 2)["exceedance"], 0.75,
                method="three of four configurations contain an exceedance"),
        compare("Impossible event", predict(0, 1000)["exceedance"], 0,
                method="empty tail"),
        compare("Batch deadline", predict(0.1, 3)["exceedance"], 0.271,
                method="exactly one, two or three misses contribute 0.243, 0.027 and 0.001"),
    ]
