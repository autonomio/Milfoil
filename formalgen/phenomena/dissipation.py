"""Friction and dissipation."""

from . import compare, finite_inputs


SPEC = {
    "title": "Friction and dissipation",
    "native": "Viscous drag opposes steady motion. External work maintains the prescribed velocity.",
    "relation": "F = −bv, dissipated power = bv², heat = bv²t.",
    "inputs": {"drag": "N s/m", "velocity": "m/s signed", "time": "s"},
    "outputs": {"force": "N signed", "power": "W dissipated", "heat": "J"},
    "domain": "Nonnegative drag coefficient and duration. Fixed signed speed and no energy recovery.",
    "example": {"drag": 2, "velocity": -3, "time": 4},
    "transfers": [{
        "target": "Joule heating",
        "mapping": "Use electrical resistance for drag, current for velocity and the opposing voltage "
                   "for force.",
        "limit": "Constant current and resistance, no reactive components.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/12-006j-nonlinear-dynamics-chaos-fall-2022/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/8-012-physics-i-classical-mechanics-fall-2008/pages/readings/",
    ],
}


@finite_inputs(SPEC)
def predict(drag, velocity, time):
    if min(drag, time) < 0:
        raise ValueError(SPEC["domain"])
    force = -drag * velocity
    power = -force * velocity
    return dict(force=force, power=power, heat=power * time)


def checks():
    return [
        compare("Opposing drag", predict(2, -3, 4)["force"], 6,
                method="backward velocity requires a forward drag force"),
        compare("Work over twelve meters", predict(2, 3, 4)["heat"], 72,
                method="six newtons times the distance traveled"),
        compare("Resistor loss", predict(4, -2, 1)["power"], 16,
                method="eight volts times two amperes"),
    ]
