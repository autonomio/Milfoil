"""Elastic deformation and load sharing."""

from math import isfinite

from . import compare, finite_inputs


SPEC = {
    "title": "Elastic deformation and load sharing",
    "native": "Two linearly elastic axial bars in parallel share one load under identical extension.",
    "relation": "kᵢ = EᵢAᵢ/L, u = F/(k₁+k₂), Fᵢ = kᵢu.",
    "inputs": {"modulus_a": "Pa", "area_a": "m²", "modulus_b": "Pa", "area_b": "m²", "length": "m", "load": "N signed"},
    "outputs": {"extension": "m", "force_a": "N", "force_b": "N"},
    "domain": "Positive moduli, areas and common length. Rigid end plates, small strain, purely axial "
              "response and no buckling.",
    "example": {
        "modulus_a": 2000000000.0,
        "area_a": 0.001,
        "modulus_b": 1000000000.0,
        "area_b": 0.001,
        "length": 2,
        "load": 300,
    },
    "transfers": [{
        "target": "Parallel conductors",
        "mapping": "Axial stiffness becomes conductance, load becomes current and extension becomes "
                   "voltage drop.",
        "limit": "Linear branches between identical nodes, no leakage or contact resistance.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/3-032-mechanical-behavior-of-materials-fall-2007/pages/lecture-notes/",
    ],
}


@finite_inputs(SPEC)
def predict(modulus_a, area_a, modulus_b, area_b, length, load):
    if min(modulus_a, area_a, modulus_b, area_b, length) <= 0:
        raise ValueError(SPEC["domain"])
    a, b = modulus_a * area_a / length, modulus_b * area_b / length
    if min(a, b) <= 0 or not isfinite(a + b):
        raise ValueError(SPEC["domain"])
    extension = load / (a + b)
    return dict(extension=extension, force_a=a * extension, force_b=b * extension)


def checks():
    return [
        compare("Equal bars", predict(1000, 1, 1000, 1, 1, 2)["force_a"], 1,
                method="symmetry and force balance"),
        compare("Stiffer pair", predict(2000, 1, 2000, 1, 1, 2)["extension"], 0.0005,
                method="doubling both stiffnesses halves displacement"),
        compare("Current division", predict(2, 1, 1, 1, 1, 3)["force_b"], 1,
                method="one siemens carrying current at one volt"),
    ]
