"""Spatial pattern formation."""

from math import sqrt

from . import compare, finite_inputs


SPEC = {
    "title": "Spatial pattern formation",
    "native": "Two coupled fields are linearized about a uniform stationary state. Compare uniform "
              "and spatial perturbations.",
    "relation": "The largest real part of an eigenvalue of J − k² diag(D₁,D₂) determines the mode growth rate.",
    "inputs": {
        "a": "J11 in 1/s",
        "b": "J12 in 1/s",
        "c": "J21 in 1/s",
        "d": "J22 in 1/s",
        "diff_a": "m²/s",
        "diff_b": "m²/s",
        "wave_number": "rad/m",
    },
    "outputs": {
        "uniform_rate": "1/s",
        "mode_rate": "1/s",
        "unstable_mode": "1 if uniform mode decays and this mode grows, else 0",
    },
    "domain": "Nonnegative diffusivities and wave number. Normalized fields. Linear onset only. The "
              "geometry must admit the mode.",
    "example": {"a": 1, "b": -2, "c": 2, "d": -3, "diff_a": 0.1, "diff_b": 10, "wave_number": 1},
    "transfers": [{
        "target": "Network pattern formation",
        "mapping": "Use a nonnegative graph Laplacian eigenvalue for k² and per-edge mixing rates for "
                   "the diffusivities.",
        "limit": "Both fields must use the same symmetric graph. This test cannot determine the final "
                 "nonlinear pattern.",
    }],
    "sources": [
        "https://neurophysics.ucsd.edu/courses/physics_173_273/BZ_Epstein_Review.pdf#page=14",
        "https://polymathic-ai.org/the_well/datasets_overview/",
    ],
}


@finite_inputs(SPEC)
def predict(a, b, c, d, diff_a, diff_b, wave_number):
    if min(diff_a, diff_b, wave_number) < 0:
        raise ValueError(SPEC["domain"])

    def rate(x, y):
        # The real part is half the trace for a complex pair.
        discriminant = ((x - y) / 2) ** 2 + b * c
        half_trace = (x + y) / 2
        if discriminant <= 0:
            return half_trace
        root = sqrt(discriminant)
        if half_trace < 0:
            return (x * y - b * c) / (half_trace - root)
        return half_trace + root

    uniform = rate(a, d)
    mode = rate(a - diff_a * wave_number**2, d - diff_b * wave_number**2)
    return dict(uniform_rate=uniform, mode_rate=mode, unstable_mode=int(uniform < 0 < mode))


def checks():
    return [
        compare("Uniform decay", predict(1, -2, 2, -3, 0.1, 10, 1)["uniform_rate"], -1,
                method="characteristic polynomial (λ+1)²"),
        compare("Spatial instability", predict(1, -2, 2, -3, 0.1, 10, 1)["unstable_mode"], 1,
                method="negative mode determinant −7.7 with stable uniform dynamics"),
        compare("Equal network mixing", predict(1, -2, 2, -3, 1, 1, 2)["mode_rate"], -5,
                method="Laplacian eigenvalue four shifts both roots down by four"),
        compare("Rotating decay", predict(-1, 1, -1, -1, 0, 0, 0)["mode_rate"], -1,
                method="complex conjugate roots −1 ± i"),
    ]
