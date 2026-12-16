"""Inertia and motion."""

from math import exp, expm1
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Inertia and motion",
    "native": "A constant force moves a body along one axis from a given initial velocity, against drag that may "
              "grow with its speed.",
    "relation": "m dv/dt = F − drag × v. Without drag v = v₀ + Ft/m and displacement = (v₀ + v)t/2.",
    "inputs": {"mass": "kg", "velocity": "m/s signed", "force": "N signed", "time": "s", "drag": "kg/s"},
    "outputs": {"velocity": "m/s signed", "displacement": "m signed", "impulse": "N s net of drag"},
    "domain": "Positive constant mass, nonnegative time and drag, inertial frame and nonrelativistic speeds.",
    "example": {"mass": 2, "velocity": 1, "force": 4, "time": 3, "drag": 0},
    "transfers": [{
        "target": "Rotary drive",
        "mapping": "Replace mass with moment of inertia, force with torque and position with angle.",
        "limit": "Fixed axis, constant inertia and torque. No slip or change of axis.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/8-012-physics-i-classical-mechanics-fall-2008/pages/readings/",
        "https://openstax.org/books/university-physics-volume-1/pages/9-2-impulse-and-collisions",
    ],
}


@finite_inputs(SPEC)
def predict(mass, velocity, force, time, drag=0):
    if mass <= 0 or min(time, drag) < 0:
        raise ValueError(SPEC["domain"])
    impulse = force * time
    z = drag * time / mass
    if not z:
        final = velocity + impulse / mass
        return dict(velocity=final, displacement=(velocity / 2 + final / 2) * time, impulse=impulse)
    lasting = -expm1(-z) / z
    # The series keeps its digits where drag has hardly acted yet.
    late = .5 - z / 6 + z * z / 24 - z ** 3 / 120 if z < 1e-3 else (1 - lasting) / z
    displacement = (velocity * lasting + impulse / mass * late) * time
    return dict(velocity=velocity * exp(-z) + impulse / mass * lasting, displacement=displacement,
                impulse=impulse - drag * displacement)


def sample(r):
    return dict(mass=r.uniform(.5, 20), velocity=r.uniform(-10, 10), force=r.uniform(-30, 30), time=r.uniform(0, 10),
                drag=r.choice([0, r.uniform(0, 5)]))


def own_test():
    coasting = dict(mass=2, velocity=7, force=0, time=1000)
    return [
        shows("Once the push ends the speed persists", predict(**coasting)["velocity"], "=", 7),
        shows("Drag gives itself away as a falling speed", predict(**coasting, drag=.001)["velocity"], "<", 7),
    ]


def invariants():
    def momentum(x):
        y = predict(**x)
        return x["mass"] * (y["velocity"] - x["velocity"]), y["impulse"]

    def split(x):
        half = x | dict(time=x["time"] / 2)
        first = predict(**half)
        second = predict(**half | dict(velocity=first["velocity"]))
        return first["displacement"] + second["displacement"], predict(**x)["displacement"]

    return [holds("Momentum change equals impulse", sample, momentum),
            holds("Two half intervals equal one whole interval", sample, split)]


def evidence():
    """Jumps on force plates. The push before takeoff gives the speed, and gravity must then take it back."""
    squads, data, g = {}, table("inertia"), 9.81
    for row in data["rows"]:
        squads.setdefault(row["squad"], []).append(row)
    errors = {}
    for players in squads.values():
        for row in players:
            rise = predict(row["weight_N"] / g, 0, row["impulse_Ns"], 1)["velocity"]
            others = mean(p["flight_s"] for p in players if p is not row)
            errors[row["player"]] = [[100 * abs(guess / row["flight_s"] - 1) for guess in (2 * rise / g, others)]]
    return [versus(errors, rivals=["the average of the squad"], unit="players' jumps", error="% of the time in the air off",
                   source=data["source"], locator=data["locator"], gives="velocity",
                   scope="Time in the air from the push on the ground and the player's weight. No constant is fitted.")]


def checks():
    return [
        compare("Coasting", predict(3, -2, 0, 4)["displacement"], -8,
                method="four seconds at negative two meters per second"),
        compare("Stopping", predict(2, 3, -2, 3)["velocity"], 0,
                method="initial momentum of six canceled by the impulse"),
        compare("Rotor angle", predict(2, 0, 4, 3)["displacement"], 9,
                method="triangular area under the angular velocity ramp"),
        compare("Drag balances the push", predict(2, 0, 4, 1e4, drag=0.5)["velocity"], 8,
                method="steady speed where drag equals the force"),
        compare("Coasting to rest", predict(2, 6, 0, 1e4, drag=0.5)["displacement"], 24,
                method="twelve units of momentum spent at half a unit per meter"),
    ]
