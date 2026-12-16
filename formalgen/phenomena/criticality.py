"""Collective criticality."""

from itertools import product
from math import asinh, cos, exp, expm1, fsum, log, log1p, pi, sinh, sqrt, tanh
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus

CRITICAL = asinh(1) / 2  # Coupling at which an infinite square lattice orders, log(1 + sqrt(2)) / 2.


SPEC = {
    "basis": "theorem",
    "title": "Collective criticality",
    "native": "Binary spins on an endless strip, each pulled toward its neighbors, with no outside field. A chain has a "
              "diverging correlation length only at zero temperature. The wider the strip, the closer it comes to the sharp "
              "transition of a plane at K = log(1 + √2)/2.",
    "relation": "For K = J/(kBT), a chain has correlation tanh(K)^r at separation r and ξ = −1/log(tanh K). A strip L spins around "
                "has 1/ξ = ½ Σ (γ₂ᵣ₊₁ − γ₂ᵣ) over r < L, with cosh γᵣ = cosh 2K coth 2K − cos(πr/L) and γ₀ = 2K + log tanh K. "
                "An infinite plane orders to (1 − sinh(2K)⁻⁴)^⅛ above the transition.",
    "inputs": {"coupling": "K dimensionless positive reduced coupling", "separation": "integer lattice spacings",
               "width": "integer spins around the strip, 1 for a chain"},
    "outputs": {"correlation": "dimensionless, exact for a chain and the long-distance decay on a strip",
                "length": "lattice spacings", "order": "share of spins that line up in an infinite plane at this coupling"},
    "domain": "0 < K ≤ 15, integer 0 ≤ separation ≤ 1000000 and integer 1 ≤ width ≤ 512. Nearest-neighbor ferromagnet in "
              "equilibrium. A chain has no finite-temperature singularity. Strips with correlations beyond a million spacings "
              "are out of numerical range.",
    "example": {"coupling": 0.44, "separation": 3, "width": 8},
    "transfers": [{
        "target": "Binary persistence",
        "mapping": "For a stationary symmetric two-state chain, use stay probability (1 + tanh K)/2.",
        "limit": "The equality concerns two-point correlations. A time series does not by itself "
                 "establish collective criticality.",
    }, {
        "target": "Layered magnets",
        "mapping": "Order is the magnetization left as the material warms toward its critical temperature.",
        "limit": "The order equation assumes one axis. A layered structure alone does not establish spin symmetry. "
                 "Check the easy direction and the applied field independently.",
    }],
    "sources": [
        "https://doi.org/10.1103/PhysRev.65.117",
        "https://doi.org/10.1103/PhysRev.85.808",
        "https://assets.press.princeton.edu/chapters/s5_9634.pdf#page=17",
        "https://ocw.mit.edu/courses/8-334-statistical-mechanics-ii-statistical-physics-of-fields-spring-2014/pages/syllabus/",
    ],
}


def _log_tanh(coupling):
    # Preserve the small negative logarithm at strong coupling.
    return log(tanh(coupling)) if coupling < 1 else log1p(-2 / (exp(2 * coupling) + 1))


@finite_inputs(SPEC)
def predict(coupling, separation, width=1):
    if (not 0 < coupling <= 15 or not 0 <= separation <= 1_000_000 or int(separation) != separation
            or not 1 <= width <= 512 or int(width) != width):
        raise ValueError(SPEC["domain"])
    log_corr, double = _log_tanh(coupling), 2 * coupling
    if width > 1:
        # cosh γ − 1 = 2 sinh²(γ/2) keeps digits where γ is small.
        base = (sinh(double) - 1) ** 2 / sinh(double)
        levels = [double + log_corr] + [2 * asinh(sqrt((base + 1 - cos(pi * r / width)) / 2)) for r in range(1, 2 * width)]
        log_corr = -fsum(level if r % 2 else -level for r, level in enumerate(levels)) / 2
        if log_corr > -1e-6:
            raise ValueError(SPEC["domain"])
    order = (-expm1(-4 * log(sinh(double)))) ** .125 if coupling > CRITICAL else 0
    return dict(correlation=exp(separation * log_corr), length=-1 / log_corr, order=order)


def sample(r):
    return dict(coupling=r.uniform(.05, .6), separation=r.randint(0, 8), width=r.choice([1, 1, 2, 3, 5, 8]))


def own_test():
    def spread(coupling, width):
        """Correlation length in strip widths."""
        return predict(coupling, 0, width)["length"] / width

    at, warm = ([spread(k, width) for width in (32, 64)] for k in (CRITICAL, .35))
    near = [spread(CRITICAL - 2 / width, width) for width in (256, 512)]
    return [
        shows("At the transition the correlation length grows with the strip", abs(at[1] / at[0] - 1), "<", .001),
        shows("Away from it a wider strip adds nothing", abs(warm[0] / (2 * warm[1]) - 1), "<", .001),
        shows("Closer to the transition in step with width, strips look the same", abs(near[1] / near[0] - 1), "<", .01),
        shows("A plane has no order just below the transition", predict(CRITICAL - .001, 0)["order"], "=", 0),
        shows("And is mostly ordered just above", predict(CRITICAL + .001, 0)["order"], ">", .4),
    ]


def invariants():
    def reversed_spins(x):
        """Average of the end spins' product in an open chain, weighing every state and reading all its spins reversed."""
        total = agreement = 0
        for spins in product((-1, 1), repeat=x["separation"] + 1):
            weight = exp(x["coupling"] * sum(a * b for a, b in zip(spins, spins[1:])))
            total, agreement = total + weight, agreement + weight * -spins[0] * -spins[-1]
        return predict(x["coupling"], x["separation"])["correlation"], agreement / total

    def chained(x):
        one, rest, both = (predict(**x | dict(separation=r))["correlation"] for r in (3, x["separation"], x["separation"] + 3))
        return both, one * rest

    def dual(x):
        # Weak coupling K* with sinh 2K · sinh 2K* = 1.
        other = asinh(1 / sinh(2 * x["coupling"])) / 2
        here, there = (1 / predict(**x | dict(coupling=k))["length"] for k in (x["coupling"], other))
        return there - here, 2 * x["coupling"] + _log_tanh(x["coupling"])

    return [holds("Global spin reversal preserves pair products", sample, reversed_spins),
            holds("Correlation over two stretches is the product of both", sample, chained),
            holds("Strong and weak coupling mirror each other (Kramers and Wannier)", sample, dual)]


# Evidence for the spin constraints is listed in docs/phenomena.md. Match the field setting as well as the material.
# An absent entry means we have no assignment. Never infer one from the measured exponent.
_SPINS = {
    "axis": ("K2 CoF4", "Rb2 CoF4", "ErBa2 Cu3 O7", "CsDy(MoO4 )2", "Fe(NCS)2 (pyrazine)2"),
    "weak axis": ("K2 NiF4", "Rb2 MnF4", "K2 MnF4", "Rb2 MnCl4 (B < 5.8 T)", "(CH3 NH3 )2 MnCl4", "K3 Mn2 F7",
                  "Cr2 Si2 Te6", "MnPS3"),
    "plane": ("Rb2 MnCl4 (B > 5.8 T)", "Rb2 CrCl4", "K2 CuF4", "K2 FeF4", "BaNi2 (AsO4 )2", "BaNi2 (PO4 )2",
              "Sr2 CuO2 Cl2", "La2 NiO4", "YBa2 Cu3 O6+x"),
}


def order_exponent(spins):
    """Estimate the exponent for layered magnets. Only the one-axis value follows from the theorem."""
    if spins not in _SPINS:
        raise ValueError("Specify axis, weak axis or plane from independent evidence.")
    near, far = (log(predict(CRITICAL * (1 + x), 0)["order"]) for x in (1e-9, 1e-6))
    axis = (far - near) / log(1e3)
    return {"axis": axis, "weak axis": .75 * axis + .25 * .23, "plane": .23}[spins]


def evidence():
    """Estimate the order exponent using spin constraints where documented."""
    data = table("criticality")
    estimates = {group: order_exponent(group) for group in _SPINS}
    groups = {magnet: group for group, magnets in _SPINS.items() for magnet in magnets}
    found, by_group = {}, {}
    for row in data["rows"]:
        group = groups.get(row["magnet"])
        name = row["magnet"].partition(" (B ")[0]
        found.setdefault(name, []).append((group, row["exponent"]))
        by_group.setdefault(group, {})[name] = row["exponent"]
    averages = {name: mean(y for _, y in pairs) for name, pairs in found.items()}
    errors = {}
    for name, pairs in found.items():
        typical = usual(averages, name)
        errors[name] = [[abs(guess - seen) for guess in (
            estimates.get(group, typical), estimates["axis"], .5, typical, .23, usual(by_group[group], name))]
            for group, seen in pairs]
    return [versus(errors, rivals=["one axis for every magnet", "spins that feel only the average of all others, exponent one half",
                                   "the usual exponent of other magnets", "spins free to turn in a plane, exponent 0.23",
                                   "the median for the same spin group elsewhere"],
                   unit="layered magnets", error="off the measured exponent",
                   source=data["source"], locator=data["locator"],
                   scope="Use one eighth for one axis and 0.23 for a plane. For a weak axis move a quarter of the way from "
                         "one eighth toward 0.23, a development estimate. For the 31 unassigned settings use the median "
                         "of other development magnets. Both fields on one material count together. Only the one-axis "
                         "exponent follows from the theorem.")]


def _strip(coupling, width):
    """Correlation length from the two largest eigenvalues of the full transfer matrix."""
    import numpy as np

    states = np.array(list(product((-1, 1), repeat=width)))
    around = (states * np.roll(states, 1, axis=1)).sum(1)
    matrix = np.exp(coupling * (states @ states.T + (around[:, None] + around) / 2))
    values = np.sort(np.linalg.eigvalsh(matrix))
    return 1 / log(values[-1] / values[-2])


def checks():
    return [
        *(compare(f"Strip {width} spins around at K = {k}", predict(k, 1, width)["length"], _strip(k, width), atol=1e-8,
                  method=f"eigenvalues of the {2 ** width} by {2 ** width} transfer matrix")
          for k, width in ((.3, 3), (.5, 4), (.44, 6))),
        compare("Length at the transition in widths", predict(CRITICAL, 0, 512)["length"] / 512, 4 / pi, atol=1e-4,
                method="conformal invariance with correlations falling as distance to the power −1/4"),
        compare("Unit self-correlation", predict(1, 0)["correlation"], 1,
                method="each spin squared equals one"),
        compare("Length at tanh K = 1/2", predict(log(3) / 2, 1)["length"], 1 / log(2),
                method="correlations halve per site"),
        compare("Two-step binary persistence", predict(log(3) / 2, 2)["correlation"], 0.25,
                method="two transitions with stay probability 3/4 give agreement 5/8"),
    ]
