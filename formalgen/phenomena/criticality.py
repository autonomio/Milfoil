"""Collective criticality."""

from math import exp, log, log1p, tanh

from . import compare


SPEC = {
    "title": "Collective criticality",
    "native": "An infinite one-dimensional zero-field Ising chain has a diverging correlation length "
              "only at zero temperature.",
    "relation": "For K = J/(kBT), correlation at separation r is tanh(K)^r and ξ = −1/log(tanh K).",
    "inputs": {"coupling": "K dimensionless positive reduced coupling", "separation": "integer lattice spacings"},
    "outputs": {"correlation": "dimensionless", "length": "lattice spacings"},
    "domain": "0 < K ≤ 15 and integer 0 ≤ separation ≤ 1000000. Nearest-neighbor ferromagnet in "
              "equilibrium. No finite-temperature singularity.",
    "example": {"coupling": 1, "separation": 3},
    "transfers": [{
        "target": "Binary persistence",
        "mapping": "For a stationary symmetric two-state chain, use stay probability (1 + tanh K)/2.",
        "limit": "The equality concerns two-point correlations. A time series does not by itself "
                 "establish collective criticality.",
    }],
    "sources": [
        "https://assets.press.princeton.edu/chapters/s5_9634.pdf#page=17",
        "https://ocw.mit.edu/courses/8-334-statistical-mechanics-ii-statistical-physics-of-fields-spring-2014/pages/syllabus/",
    ],
}


def predict(coupling, separation):
    if not 0 < coupling <= 15 or not 0 <= separation <= 1_000_000 or int(separation) != separation:
        raise ValueError(SPEC["domain"])
    # Preserve the small negative logarithm at strong coupling.
    log_corr = (log(tanh(coupling)) if coupling < 1
                else log1p(-2 / (exp(2 * coupling) + 1)))
    return dict(correlation=exp(separation * log_corr), length=-1 / log_corr)


def checks():
    return [
        compare("Unit self-correlation", predict(1, 0)["correlation"], 1,
                method="each spin squared equals one"),
        compare("Length at tanh K = 1/2", predict(log(3) / 2, 1)["length"], 1 / log(2),
                method="correlations halve per site"),
        compare("Two-step binary persistence", predict(log(3) / 2, 2)["correlation"], 0.25,
                method="two transitions with stay probability 3/4 give agreement 5/8"),
    ]
