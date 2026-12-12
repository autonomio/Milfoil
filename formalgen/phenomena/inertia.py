"""Inertia and motion."""

from . import compare, finite_inputs


SPEC = {
    "title": "Inertia and motion",
    "native": "A constant net force moves a body along one axis from a given initial velocity.",
    "relation": "v = v₀ + Ft/m and displacement = (v₀ + v)t/2.",
    "inputs": {"mass": "kg", "velocity": "m/s signed", "force": "N signed", "time": "s"},
    "outputs": {"velocity": "m/s signed", "displacement": "m signed", "impulse": "N s"},
    "domain": "Positive constant mass, nonnegative time, inertial frame and nonrelativistic speeds.",
    "example": {"mass": 2, "velocity": 1, "force": 4, "time": 3},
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
def predict(mass, velocity, force, time):
    if mass <= 0 or time < 0:
        raise ValueError(SPEC["domain"])
    impulse = force * time
    final = velocity + impulse / mass
    return dict(velocity=final, displacement=(velocity / 2 + final / 2) * time, impulse=impulse)


def checks():
    return [
        compare("Coasting", predict(3, -2, 0, 4)["displacement"], -8,
                method="four seconds at negative two meters per second"),
        compare("Stopping", predict(2, 3, -2, 3)["velocity"], 0,
                method="initial momentum of six canceled by the impulse"),
        compare("Rotor angle", predict(2, 0, 4, 3)["displacement"], 9,
                method="triangular area under the angular velocity ramp"),
    ]
