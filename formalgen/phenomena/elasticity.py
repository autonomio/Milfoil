"""Elastic deformation and load sharing."""

from math import copysign, exp, isfinite
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Elastic deformation and load sharing",
    "native": "Two linearly elastic axial bars in parallel share one load under identical extension. Bar a may flow "
              "once its force reaches a limit, and an earlier load may have made it flow.",
    "relation": "kᵢ = EᵢAᵢ/L, u = F/(k₁+k₂), Fᵢ = kᵢu. Where bar a would exceed its limit it carries just the limit "
                "and keeps the extra stretch.",
    "inputs": {"modulus_a": "Pa", "area_a": "m²", "modulus_b": "Pa", "area_b": "m²", "length": "m", "load": "N signed",
               "peak": "N signed, an earlier load", "yielding": "1/N inverse of the force at which bar a flows"},
    "outputs": {"extension": "m", "force_a": "N", "force_b": "N", "permanent": "m left once the load is removed"},
    "domain": "Positive moduli, areas and common length. Nonnegative yielding, where zero means bar a never flows. "
              "Rigid end plates, small strain, purely axial response, no hardening and no buckling.",
    "example": {
        "modulus_a": 2000000000.0,
        "area_a": 0.001,
        "modulus_b": 1000000000.0,
        "area_b": 0.001,
        "length": 2,
        "load": 300,
        "peak": 0,
        "yielding": 0,
    },
    "transfers": [{
        "target": "Spring back under repeated loading",
        "mapping": "Divide the previous peak stress by the strain recovered on unloading. Use that stiffness for both "
                   "halves of a unit bar and subtract the predicted extension from the next peak strain.",
        "limit": "Same specimen and direction. The comparison covers cycles together. It does not establish a first-load "
                 "advantage or test how much strain a new peak will produce.",
    }, {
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
def predict(modulus_a, area_a, modulus_b, area_b, length, load, peak=0, yielding=0):
    if min(modulus_a, area_a, modulus_b, area_b, length) <= 0 or yielding < 0:
        raise ValueError(SPEC["domain"])
    a, b = modulus_a * area_a / length, modulus_b * area_b / length
    if min(a, b) <= 0 or not isfinite(a + b):
        raise ValueError(SPEC["domain"])
    if not yielding:
        extension = load / (a + b)
        return dict(extension=extension, force_a=a * extension, force_b=b * extension, permanent=0)
    limit = 1 / yielding

    def move(slip, force):
        """Load the pair to one force, starting from the extra stretch bar a already has."""
        extension = force / (a + b) + slip * (a / (a + b))
        part = a * (extension - slip)
        if abs(part) > limit:
            part = copysign(limit, part)
            extension = (force - part) / b
        return extension, part, extension - part / a

    slip = move(0, peak)[2]
    extension, part, slip = move(slip, load)
    return dict(extension=extension, force_a=part, force_b=b * extension, permanent=move(slip, 0)[0])


def sample(r):
    load = r.uniform(-500, 500)
    return dict(modulus_a=r.uniform(1e8, 5e9), area_a=r.uniform(1e-4, 5e-3), modulus_b=r.uniform(1e8, 5e9),
                area_b=r.uniform(1e-4, 5e-3), length=r.uniform(.5, 5), load=load, peak=r.choice([0, r.uniform(-900, 900)]),
                yielding=r.choice([0, r.uniform(1 / 400, 1 / 20)]))


def own_test():
    bars = SPEC["example"] | dict(yielding=1 / 250)
    soft = predict(**bars)
    return [
        shows("The stiffer bar carries more of the load", soft["force_a"], ">", soft["force_b"]),
        shows("Unloaded below the limit, nothing remains", soft["permanent"], "=", 0),
        shows("Unloaded from beyond it, a stretch remains", predict(**bars | dict(peak=900))["permanent"], ">", 0),
    ]


def invariants():
    def forces(x):
        y = predict(**x)
        return y["force_a"] + y["force_b"], x["load"]

    def sums(x):
        loads = [predict(**x | dict(yielding=0, load=x["load"] * part))["extension"] for part in (.3, .7, 1)]
        return 1e4 * (loads[0] + loads[1]), 1e4 * loads[2]

    return [holds("Branch forces sum to load", sample, forces, rtol=1e-8),
            holds("Below the limit, loads and extensions add up", sample, sums)]


def _unloadings(cycles, initial, typical):
    """Forecast at the peak. Only after unloading can this cycle supply the next stiffness."""
    modulus = previous = None
    for peak, stress, left in cycles:
        plastic = max(0, peak - stress / 200_000)
        first = 200_000 * (.85 + .15 * exp(-100 * plastic))
        stiffness = first if modulus is None else modulus
        half = stiffness, .5
        back = predict(*half, *half, 1, stress)["extension"]
        repeat = stress / first if previous is None else previous
        yield [100 * abs(peak - guess - left) / peak
               for guess in (back, 0, typical, stress / initial, stress / 200_000, stress / first, repeat)]
        previous = peak - left
        modulus = stress / previous if previous > 0 else None


def evidence():
    """Keep cycles in order within a coupon and all coupons of a material in the same split."""
    recoveries, errors, data = {}, {}, table("elasticity")
    for row in data["rows"]:
        peak, _, left = row["cycles"][0]
        recoveries.setdefault(row["steel"], []).append(peak - left)
    found = {name: mean(values) for name, values in recoveries.items()}
    for row in data["rows"]:
        name = row["steel"]
        errors.setdefault(name, []).extend(_unloadings(row["cycles"], row["modulus_MPa"], usual(found, name)))
    return [versus(errors, rivals=["no spring back at all", "the usual spring back", "the initial loading stiffness",
                                   "a fixed stiffness of 200 GPa", "a fresh estimate at every peak", "the previous spring back"],
                   unit="material groups", error="% of the peak strain off", source=data["source"], locator=data["locator"],
                   scope="Strain left at zero stress across repeated stretches beyond 0.4%. Use the last unloading stiffness "
                         "of this coupon. At the first peak both the lens and the repeat guess start at 200 GPa with a loss "
                         "of up to 15% as plastic strain increases, set on development groups. First loads alone remain inconclusive.")]


def checks():
    return [
        compare("Equal bars", predict(1000, 1, 1000, 1, 1, 2)["force_a"], 1,
                method="symmetry and force balance"),
        compare("Stiffer pair", predict(2000, 1, 2000, 1, 1, 2)["extension"], 0.0005,
                method="doubling both stiffnesses halves displacement"),
        compare("Current division", predict(2, 1, 1, 1, 1, 3)["force_b"], 1,
                method="one siemens carrying current at one volt"),
        compare("Stretch left by an overload", predict(3, 1, 1, 1, 1, 0, peak=5, yielding=0.5)["permanent"], 1.75,
                method="bar a flows at two, bar b stretches by three, and the extra 7/3 settles at three to one"),
        compare("Bar a flows back", predict(3, 1, 1, 1, 1, 0, peak=10, yielding=0.5)["permanent"], 2,
                method="bar a pushes back with its limit of two on a unit spring"),
    ]
