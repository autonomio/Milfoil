"""Continuous selection between two strategies under random matching."""

from math import ceil, exp, log

from . import compare, finite_inputs


SPEC = {
    "title": "Competition and selection",
    "native": "Two strategies compete in a well-mixed population without mutation or drift.",
    "relation": "For A frequency x, dx/dt = x (1 - x) [x gap_vs_A + (1 - x) gap_vs_B].",
    "inputs": {"initial_A": "initial fraction using A (dimensionless)",
               "gap_vs_A": "payoff of A minus B against A, per generation",
               "gap_vs_B": "payoff of A minus B against B, per generation",
               "generations": "elapsed generations (continuous)"},
    "outputs": {"frequency_A": "final fraction using A (dimensionless)"},
    "domain": "Initial fraction in [0, 1]. Nonnegative time. Each absolute payoff gap times time at most 24.",
    "example": {"initial_A": 0.25, "gap_vs_A": -1, "gap_vs_B": 1, "generations": 2},
    "transfers": [
        {"target": "Route choice",
         "mapping": "x is route A's traffic share. Gaps are cost B minus cost A times the switching rate "
                    "when everyone uses A or B respectively. Time counts adjustment periods.",
         "limit": "Model only. Two routes, fixed demand, affine costs and no exploration of unused routes."},
    ],
    "sources": ["https://doi.org/10.1016/0025-5564(78)90077-9", "https://doi.org/10.1109/OJCSYS.2024.3397270"],
}


@finite_inputs(SPEC)
def predict(initial_A, gap_vs_A, gap_vs_B, generations):
    a, b = gap_vs_A * generations, gap_vs_B * generations
    scale = max(abs(a), abs(b))
    if not 0 <= initial_A <= 1 or generations < 0 or scale > 24:
        raise ValueError(SPEC["domain"])
    if initial_A in (0, 1) or scale == 0:
        return {"frequency_A": initial_A}

    # Integrate the change in log odds to preserve the frequency bounds.
    def share(z):
        weight = initial_A * exp(z)
        return weight / (weight + (1 - initial_A))

    steps = ceil(256 * scale)

    def step(z):
        x = share(z)
        return (a * x + b * (1 - x)) / steps

    z = 0.0
    for _ in range(steps):
        k1 = step(z)
        k2 = step(z + k1 / 2)
        k3 = step(z + k2 / 2)
        k4 = step(z + k3)
        z += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return {"frequency_A": share(z)}


def checks():
    from . import growth

    return [
        compare("Rare strategy advantage", predict(0.25, -1, 1, log(5))["frequency_A"], 0.375,
                method="For y = 1 - 2x, y²/(1 - y²) decays from 1/3 to 1/15"),
        compare("Constant advantage", predict(0.3, 0.4, 0.4, 6)["frequency_A"],
                growth.predict(30, 100, 0.4, 6)["saturation"], method="Closed-form logistic growth"),
        compare("Route A share with costs 1 + 2x and 2 - x", predict(0.5, -2, 1, log(12) / 2)["frequency_A"],
                0.4, method="At unit switching rate, separation gives x²(1 - x)/(3x - 1)³ = exp(2t)"),
    ]
