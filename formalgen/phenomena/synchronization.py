"""Synchronization and entrainment."""

from math import sqrt

from . import compare, finite_inputs


SPEC = {
    "title": "Synchronization and entrainment",
    "native": "Two oscillators interact through a sinusoidal phase difference. Test stable locking in "
              "the reduced phase model.",
    "relation": "δ′ = Δω − K sin δ. Strict locking requires |Δω| < K. Otherwise mean slip is signed "
                "sqrt(Δω² − K²).",
    "inputs": {"detuning": "rad/s signed", "coupling": "rad/s"},
    "outputs": {"locked": "1 for a stable locked phase, else 0", "mean_slip": "rad/s signed"},
    "domain": "Nonnegative coupling, fixed frequencies, no noise. Equality at the threshold is "
              "marginal, with zero mean slip.",
    "example": {"detuning": 5, "coupling": 3},
    "transfers": [{
        "target": "Injection locking",
        "mapping": "Detuning is the free oscillator rate relative to an external reference. Coupling "
                   "sets the pull toward it.",
        "limit": "Phase reduction only. No amplitude dynamics or frequency drift.",
    }],
    "sources": [
        "https://www.scholarpedia.org/article/Arnold_tongue",
    ],
}


@finite_inputs(SPEC)
def predict(detuning, coupling):
    if coupling < 0:
        raise ValueError(SPEC["domain"])
    gap = abs(detuning)
    if gap <= coupling:
        return dict(locked=int(gap < coupling), mean_slip=0)
    ratio = coupling / gap
    return dict(locked=0, mean_slip=detuning * sqrt((1 - ratio) * (1 + ratio)))


def checks():
    return [
        compare("Stable phase", predict(1, 2)["locked"], 1,
                method="phase π/6 has zero drift and a negative slope"),
        compare("Marginal phase", predict(2, 2)["locked"], 0,
                method="slope vanishes at π/2"),
        compare("Uncoupled reference", predict(-3, 0)["mean_slip"], -3,
                method="free phase drift"),
        compare("Drifting source", predict(5, 3)["mean_slip"], 4,
                method="one phase cycle takes π/2 seconds by integration"),
    ]
