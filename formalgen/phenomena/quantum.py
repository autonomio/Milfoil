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


def _scan(x, y, period):
    import numpy as np

    def fit(rate):
        angle = tau * rate * (x - x[0])
        basis = np.column_stack((np.ones(len(x)), np.cos(angle), np.sin(angle)))
        mid, a, b = np.linalg.lstsq(basis, y, rcond=None)[0]
        residual = y - (mid + a * basis[:, 1] + b * basis[:, 2])
        return residual @ residual, mid, np.hypot(a, b), np.arctan2(b, a), rate

    if period is not None:
        return fit(1 / period)
    # Estimate the period on the calibration interval. Require at least half a turn and
    # at least four readings per turn on average.
    span = x[-1] - x[0]
    best = min(fit(cycles / span) for cycles in np.arange(.5, (len(x) - 1) / 4 + .001, .05))
    for step in (1e-3, 1e-5, 1e-7, 1e-9):
        best = min(fit(best[-1] + delta / span) for delta in np.arange(-50, 51) * step
                   if .5 <= best[-1] * span + delta <= (len(x) - 1) / 4)
    return best


def _response(x, y, target, period, marked):
    if marked:
        return [float(y.mean())] * len(target), 0
    _, mid, gain, shift, rate = _scan(x, y, period)
    readings = [float(mid + gain * (2 * predict((tau * rate * (p - x[0]) - shift) % tau, 1)["zero"] - 1))
                for p in target]
    return readings, rate


def fringe_scan(readings, positions, period=None, marked=False):
    """Estimate detector readings on a balanced two-path scan. Phase advances linearly.

    Supply (position, reading) pairs in increasing order and a full turn in position units,
    or leave the period to be estimated. A full path record removes the phase dependence.
    Values use the same gain and offset as the calibration readings.
    """
    import numpy as np

    data = np.asarray(readings, float)
    target = np.asarray(positions, float)
    if (data.ndim != 2 or data.shape[1] != 2 or len(data) < 6 or not np.isfinite(data).all()
            or np.any(np.diff(data[:, 0]) <= 0) or target.ndim != 1 or not np.isfinite(target).all()
            or period is not None and not 0 < period < float("inf")):
        raise ValueError("Give at least six ordered finite pairs, finite positions and a positive period if known.")
    return _response(*data.T, target, period, marked)[0]


def _fringe_errors(points, turns, marked, fraction=2 / 3):
    import numpy as np

    cut = int(len(points) * fraction)
    x, y = np.array(points[:cut]).T
    target, actual = np.array(points[cut:]).T
    estimate, rate = _response(x, y, target, 1 if turns else None, marked)
    # Compare with copying the nearest turn, and with straight sides between peaks and troughs.
    phase = (x - x[0]) * rate
    test = (target - x[0]) * rate
    repeated = np.interp(test, phase, y, period=1)

    def triangle(offset):
        z = 4 * abs((phase + offset) % 1 - .5) - 1
        a, b = np.linalg.lstsq(np.column_stack((z, np.ones(len(x)))), y, rcond=None)[0]
        return sum((y - a * z - b) ** 2), offset, a, b

    _, offset, a, b = min(triangle(i / 100) for i in range(50))
    other = a * (4 * abs((test + offset) % 1 - .5) - 1) + b
    line = np.polyval(np.polyfit(x, y, 1), target)
    if marked:
        repeated = other = np.full_like(target, y.mean())
    forecasts = np.column_stack((estimate, np.full_like(target, y.mean()), np.full_like(target, y[-1]), line,
                                 repeated, other))
    return (100 * abs(forecasts - actual[:, None])).tolist()


def _fringes():
    data = table("fringes")
    errors = {}
    for row in data["rows"]:
        cases = _fringe_errors(row["points"], row["turns"], row["marked"])
        errors.setdefault(row["arxiv"], []).extend(cases)
    return versus(errors, rivals=["the calibration mean", "the latest reading", "a straight trend",
                                  "repeating the measured shape", "a triangular fringe"],
                  unit="interference papers", error="% of the plotted scale", source=data["source"], locator=data["locator"],
                  scope="Predict the final third in scan order after calibrating on the first two thirds. Each paper counts once. "
                        "A fully recorded path gives a constant level. This tests the fringe shape, also possible with classical "
                        "waves. It cannot distinguish interpretations of quantum physics.") | dict(cases="readings")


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
                         "how often."), _fringes()]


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
