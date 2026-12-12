"""Quantum evolution and measurement."""

from math import sin, cos, pi

from . import compare, finite_inputs


SPEC = {
    "title": "Quantum evolution and measurement",
    "native": "A qubit starting at zero passes through a Hadamard, a phase shift and a second "
              "Hadamard before measurement.",
    "relation": "With off-diagonal terms scaled by visibility V, Pr(1) = (1 − V cos φ)/2.",
    "inputs": {"phase": "rad", "visibility": "coherence fraction"},
    "outputs": {"zero": "probability", "one": "probability"},
    "domain": "Phase magnitude at most one million radians, visibility in [0,1]. Ideal preparation "
              "and readout. Pure dephasing only.",
    "example": {"phase": 1.2, "visibility": 0.9},
    "transfers": [{
        "target": "Two-port interferometer",
        "mapping": "Relative phase and visibility set the two normalized output intensities.",
        "limit": "A balanced lossless splitter is assumed. The same intensity fringe can be classical.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/pages/video-lectures/part-1/",
        "https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms/phase-estimation-and-factoring/phase-estimation-procedure",
    ],
}


@finite_inputs(SPEC)
def predict(phase, visibility):
    if abs(phase) > 1e6 or not 0 <= visibility <= 1:
        raise ValueError(SPEC["domain"])
    base = (1 - visibility) / 2
    return dict(zero=base + visibility * cos(phase / 2)**2, one=base + visibility * sin(phase / 2)**2)


def checks():
    return [
        compare("Two Hadamards", predict(0, 1)["zero"], 1,
                method="two identical Hadamard gates cancel"),
        compare("Phase inversion", predict(pi, 1)["one"], 1,
                method="conjugating a sign flip by Hadamards gives a bit flip"),
        compare("Dephased ports", predict(1, 0)["zero"], 0.5,
                method="path intensities add without a cross term"),
    ]
