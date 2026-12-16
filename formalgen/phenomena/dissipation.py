"""Friction and dissipation."""

from math import copysign
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, usual, versus


SPEC = {
    "basis": "law",
    "title": "Friction and dissipation",
    "native": "Friction opposes steady motion. It may be dry, viscous or turbulent, and external work maintains the "
              "prescribed velocity.",
    "relation": "F opposes v with size dry + b|v| + cv². Dissipated power = |F||v|, heat = power × t. Viscous drag alone "
                "gives F = −bv and power bv².",
    "inputs": {"drag": "N s/m", "velocity": "m/s signed", "time": "s", "dry": "N at any speed", "quadratic": "N s²/m²"},
    "outputs": {"force": "N signed", "power": "W dissipated", "heat": "J"},
    "domain": "Nonnegative coefficients and duration. Fixed signed speed and no energy recovery.",
    "example": {"drag": 2, "velocity": -3, "time": 4, "dry": 0, "quadratic": 0},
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
def predict(drag, velocity, time, dry=0, quadratic=0):
    if min(drag, time, dry, quadratic) < 0:
        raise ValueError(SPEC["domain"])
    force = -drag * velocity
    if velocity and (dry or quadratic):
        force -= copysign(dry + quadratic * velocity * velocity, velocity)
    power = -force * velocity
    return dict(force=force, power=power, heat=power * time)


def sample(r):
    return dict(drag=r.uniform(0, 5), velocity=r.uniform(-10, 10), time=r.uniform(0, 20),
                dry=r.choice([0, r.uniform(0, 30)]), quadratic=r.choice([0, r.uniform(0, 2)]))


def own_test():
    ways = [predict(2, v, 4, dry=5, quadratic=.5) for v in (3, -3)]
    viscous, turbulent = (predict(b, 6, 1, quadratic=c)["force"] for b, c in ((2, 0), (0, .5)))
    return [
        shows("Turning around turns the force around", ways[0]["force"], "=", -ways[1]["force"]),
        shows("Energy is lost either way", min(way["power"] for way in ways), ">", 0),
        shows("Twice the speed doubles a viscous force", viscous, "=", 2 * predict(2, 3, 1)["force"]),
        shows("Twice the speed makes a turbulent force four times as large", turbulent, "=",
              4 * predict(0, 3, 1, quadratic=.5)["force"]),
    ]


def invariants():
    def turned(x):
        return predict(**x)["power"], predict(**x | dict(velocity=-x["velocity"]))["power"]

    def work(x):
        y = predict(**x)
        return y["heat"], abs(y["force"]) * abs(x["velocity"] * x["time"])

    return [holds("Dissipation unchanged by velocity reversal", sample, turned),
            holds("Heat equals force times distance", sample, work)]


def evidence():
    """Electric cars at two speeds. Use at 90 km/h fixes both coefficients, and use at 120 km/h is forecast."""
    makers, data = {}, table("dissipation")
    for row in data["rows"]:
        makers.setdefault(row["maker"], []).append((row["Wh_per_km_90"], row["Wh_per_km_120"]))
    more, errors, v = {maker: mean(fast / slow for slow, fast in cars) for maker, cars in makers.items()}, {}, 120 / 90
    for maker, cars in makers.items():
        errors[maker] = []
        for slow, fast in cars:
            # Energy per distance is a force. At 90 km/h half of it is rolling and half is air.
            lens = -predict(0, v, 1, dry=slow / 2, quadratic=slow / 2)["force"]
            errors[maker].append([100 * abs(guess / fast - 1) for guess in (lens, slow * v, slow * usual(more, maker))])
    return [versus(errors, rivals=["drag in proportion to speed", "the usual ratio of other makers"], unit="car makers",
                   error="% of energy use off", source=data["source"], locator=data["locator"], gives="force",
                   scope="Energy use of electric cars at 120 km/h from their use at 90 km/h on the same day, taking half of "
                         "the resistance at 90 as rolling and half as air.")]


def checks():
    return [
        compare("Opposing drag", predict(2, -3, 4)["force"], 6,
                method="backward velocity requires a forward drag force"),
        compare("Work over twelve meters", predict(2, 3, 4)["heat"], 72,
                method="six newtons times the distance traveled"),
        compare("Resistor loss", predict(4, -2, 1)["power"], 16,
                method="eight volts times two amperes"),
        compare("Three kinds of friction together", predict(2, 3, 1, dry=5, quadratic=1)["force"], -20,
                method="five dry, six viscous and nine turbulent newtons"),
    ]
