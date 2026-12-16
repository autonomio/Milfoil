"""Quantum evolution and measurement."""

from math import cos, pi, sin, sqrt, tau
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Quantum evolution and measurement",
    "native": "A qubit starting at zero passes through a Hadamard, a phase shift and a second "
              "Hadamard before measurement. A marker can record which of the two paths it took.",
    "relation": "With off-diagonal terms scaled by visibility V and a marker that tells the paths apart to degree D, "
                "Pr(1) = (1 − V sqrt(1 − D²) cos φ)/2.",
    "inputs": {"phase": "rad", "visibility": "coherence fraction",
               "path_knowledge": "D from 0, paths unknown, to 1, path recorded"},
    "outputs": {"zero": "probability", "one": "probability"},
    "domain": "Phase magnitude at most one million radians, visibility and path knowledge in [0,1]. Ideal preparation "
              "and readout. Pure dephasing only.",
    "example": {"phase": 1.2, "visibility": 0.9, "path_knowledge": 0},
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
def predict(phase, visibility, path_knowledge=0):
    if abs(phase) > 1e6 or not 0 <= visibility <= 1 or not 0 <= path_knowledge <= 1:
        raise ValueError(SPEC["domain"])
    visibility *= sqrt(1 - path_knowledge ** 2)
    base = (1 - visibility) / 2
    return dict(zero=base + visibility * cos(phase / 2)**2, one=base + visibility * sin(phase / 2)**2)


def sample(r):
    return dict(phase=r.uniform(-10, 10), visibility=r.random(), path_knowledge=r.choice([0, r.random()]))


def _three_looks(phase, visibility=1):
    """Leggett and Garg's sum for one property looked at three times, `phase` apart. At most 1 if it has a value all along."""
    def agreement(turned):
        seen = predict(turned, visibility)
        return seen["zero"] - seen["one"]
    return 2 * agreement(phase) - agreement(2 * phase)


def own_test():
    fringe, marked = ([predict(phase, .9, knowledge)["one"] for phase in (0, pi)] for knowledge in (0, 1))
    return [
        shows("With the paths equally filled, phase alone moves the outcome", fringe[0], "<", fringe[1]),
        shows("Once the path is recorded the phase makes no difference", marked[0], "=", marked[1]),
        shows("Three looks agree in a way no fixed property allows", _three_looks(pi / 3), ">", 1),
        shows("Without coherence they do not", _three_looks(pi / 3, 0), "<", 1),
    ]


def invariants():
    def whole(x):
        seen = predict(**x)
        return seen["zero"] + seen["one"], 1

    def turn(x):
        return predict(**x)["one"], predict(**x | dict(phase=x["phase"] + tau))["one"]

    def traded(x):
        low, high = (predict(**x | dict(phase=phase))["one"] for phase in (0, pi))
        return (high - low) ** 2 + (x["visibility"] * x["path_knowledge"]) ** 2, x["visibility"] ** 2

    return [holds("Outcome probabilities sum to one", sample, whole),
            holds("A full turn of phase changes nothing", sample, turn),
            holds("Path knowledge and fringe contrast trade off as squares", sample, traded)]


def evidence():
    """One property looked at three times. If it had a value all along, the sum of agreements could not pass one."""
    data, found = table("quantum"), {}
    for row in data["rows"]:
        found.setdefault(row["source"], []).append(row["largest_sum"])
    average = {source: mean(sums) for source, sums in found.items()}
    errors = {source: [[abs(guess - seen) for guess in (_three_looks(pi / 3), 1, usual(average, source, mean))] for seen in sums]
              for source, sums in found.items()}
    return [versus(errors, rivals=["a property that has a value all along", "the usual sum elsewhere"], unit="experiments",
                   error="off the measured sum",
                   source=data["source"], locator=data["locator"],
                   scope="Photons, neutrons, atoms, nuclear spins and circuits at the setting with the largest excess, assuming "
                         "full contrast. Experiments are published because they pass one, so this shows that it happens, not "
                         "how often.")]


def _by_matrices(phase, visibility, path_knowledge):
    """The same circuit with a marker qubit, worked out on the density matrix."""
    import numpy as np

    gate = np.array([[1, 1], [1, -1]]) / sqrt(2)
    state = gate @ np.array([1, 0])
    state = np.outer(state, state).astype(complex)
    marks = np.array([[1, 0], [sqrt(1 - path_knowledge ** 2), path_knowledge]])
    state *= np.exp(1j * phase * np.subtract.outer([0, 1], [0, 1])) * (marks @ marks.T)
    state *= np.array([[1, visibility], [visibility, 1]])
    return float((gate @ state @ gate)[1, 1].real)


def checks():
    return [
        compare("Two Hadamards", predict(0, 1)["zero"], 1,
                method="two identical Hadamard gates cancel"),
        compare("Phase inversion", predict(pi, 1)["one"], 1,
                method="conjugating a sign flip by Hadamards gives a bit flip"),
        compare("Dephased ports", predict(1, 0)["zero"], 0.5,
                method="path intensities add without a cross term"),
        compare("Partly marked paths", predict(1.2, .9, .6)["one"], _by_matrices(1.2, .9, .6),
                method="density matrix with a marker qubit traced out"),
    ]
