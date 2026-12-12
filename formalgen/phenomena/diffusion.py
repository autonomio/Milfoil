"""Spatial diffusion."""

from math import exp, pi, sqrt

from . import compare, finite_inputs


SPEC = {
    "title": "Spatial diffusion",
    "native": "A Gaussian pulse spreads along an unbounded line with no sources or drift.",
    "relation": "Variance s² = s₀² + 2Dt. Density = mass × exp(−x²/(2s²)) / sqrt(2πs²).",
    "inputs": {"mass": "kg", "sigma": "m initial standard deviation", "D": "m²/s", "time": "s", "x": "m from center"},
    "outputs": {"variance": "m²", "density": "kg/m"},
    "domain": "Nonnegative mass, time and constant diffusivity. Positive initial width. One spatial dimension.",
    "example": {"mass": 2, "sigma": 1, "D": 0.5, "time": 3, "x": 0},
    "transfers": [{
        "target": "Thermal pulse in a uniform rod",
        "mapping": "Replace mass by deposited energy and density by excess energy per unit length.",
        "limit": "Constant material properties. Boundaries and heat loss must be negligible.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/1-061-transport-processes-in-the-environment-fall-2008/d5a72d6dea5a6c7bb24520939052812b_lec_08.pdf#page=4",
    ],
}


@finite_inputs(SPEC)
def predict(mass, sigma, D, time, x):
    if min(mass, D, time) < 0 or sigma <= 0:
        raise ValueError(SPEC["domain"])
    variance = sigma * sigma + 2 * D * time
    if variance <= 0:
        raise ValueError(SPEC["domain"])
    z = x / sqrt(variance)
    density = mass * exp(-0.5 * z * z) / (sqrt(2 * pi) * sqrt(variance))
    return dict(variance=variance, density=density)


def checks():
    return [
        compare("Second moment", predict(1, 3, 2, 4, 1)["variance"], 25,
                method="add independent displacements with variances 9 and 16"),
        compare("Initial peak", predict(1, 1, 0.2, 0, 0)["density"], 0.3989422804014327,
                method="unit normal density at the origin"),
        compare("Rod energy at 2 m", predict(2, 1, 0.5, 3, 2)["density"], 0.24197072451914337,
                method="width doubled and evaluated one standard deviation from center"),
    ]
