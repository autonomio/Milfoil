"""Sequential choice and exploration."""

from math import isfinite

from . import compare


SPEC = {
    "title": "Sequential choice and exploration",
    "native": "Choose between a known payoff and a Bernoulli option with a Beta belief. Only the "
              "unknown option reveals evidence.",
    "relation": "For two plays, compare known payoff plus the best current mean with the unknown mean "
                "plus optimal expected payoff after observing it.",
    "inputs": {
        "sure": "known payoff per play",
        "alpha": "positive Beta success parameter",
        "beta": "positive Beta failure parameter",
        "plays": "remaining decisions, one or two",
    },
    "outputs": {
        "try_unknown": "1 if strictly better to sample, else 0",
        "value": "expected total reward",
        "advantage": "reward difference, unknown first minus known first",
    },
    "domain": "Sure payoff in [0,1]. Positive finite Beta parameters with finite sum. One or two "
              "undiscounted plays. Fixed unknown probability.",
    "example": {"sure": 0.55, "alpha": 1, "beta": 1, "plays": 2},
    "transfers": [{
        "target": "Trial of a new provider",
        "mapping": "Use a fixed expected utility for the incumbent and observe success or failure "
                   "when the new provider is tried.",
        "limit": "No switching cost, shared risks or learning about the incumbent. A tie favors the incumbent.",
    }],
    "sources": [
        "https://web.stanford.edu/class/msande235a/files/lectures/syllabus.pdf#page=1",
        "https://web.stanford.edu/class/cs234/index.html",
    ],
}


def predict(sure, alpha, beta, plays):
    total = alpha + beta
    if (not 0 <= sure <= 1 or min(alpha, beta) <= 0 or not isfinite(total) or plays not in (1, 2)):
        raise ValueError(SPEC["domain"])
    mean = alpha / total
    known, trial = sure, mean
    if plays == 2:
        known += max(sure, mean)
        success = max(sure, (alpha + 1) / (total + 1))
        failure = max(sure, alpha / (total + 1))
        trial += mean * success + (1 - mean) * failure
    return dict(try_unknown=int(trial > known), value=max(known, trial), advantage=trial - known)


def checks():
    return [
        compare("One decision", predict(0.55, 1, 1, 1)["try_unknown"], 0,
                method="choose 0.55 over one half"),
        compare("Value of information", predict(0.55, 1, 1, 2)["value"], 133 / 120,
                method="half the sum of success branch 1+2/3 and failure branch 11/20"),
        compare("Provider trial", predict(0.55, 1, 1, 2)["try_unknown"], 1,
                method="trial yields 133/120 versus incumbent value 132/120"),
    ]
