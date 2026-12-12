"""Contact, exclusion and collisions."""

from . import compare, finite_inputs


SPEC = {
    "title": "Contact, exclusion and collisions",
    "native": "Two masses meet in a one-dimensional impact, with the left mass catching the right one.",
    "relation": "Impulse J = (1 + e)(u₁ − u₂)/(1/m₁ + 1/m₂). Momentum changes by −J and +J.",
    "inputs": {
        "left_mass": "kg",
        "right_mass": "kg",
        "left_speed": "m/s signed",
        "right_speed": "m/s signed",
        "restitution": "dimensionless",
    },
    "outputs": {"left_after": "m/s signed", "right_after": "m/s signed", "impulse": "N s magnitude"},
    "domain": "Positive masses, initial contact with left_speed ≥ right_speed, restitution in [0,1], "
              "no external impulse.",
    "example": {"left_mass": 2, "right_mass": 1, "left_speed": 3, "right_speed": 0, "restitution": 0.5},
    "transfers": [{
        "target": "Docking carts",
        "mapping": "Use restitution zero for two carts that latch together upon contact.",
        "limit": "One dimension with negligible rolling impulse and no rebound. The model starts at contact.",
    }],
    "sources": [
        "https://openstax.org/books/university-physics-volume-1/pages/9-2-impulse-and-collisions",
        "https://ocw.mit.edu/courses/8-012-physics-i-classical-mechanics-fall-2008/pages/readings/",
    ],
}


@finite_inputs(SPEC)
def predict(left_mass, right_mass, left_speed, right_speed, restitution):
    if min(left_mass, right_mass) <= 0 or left_speed < right_speed or not 0 <= restitution <= 1:
        raise ValueError(SPEC["domain"])
    impulse = (1 + restitution) * (left_speed - right_speed) / (1 / left_mass + 1 / right_mass)
    return dict(left_after=left_speed - impulse / left_mass,
                right_after=right_speed + impulse / right_mass, impulse=impulse)


def checks():
    return [
        compare("Equal mass exchange", predict(1, 1, 3, 0, 1)["right_after"], 3,
                method="elastic exchange of velocities"),
        compare("Rebound from a heavier mass", predict(1, 3, 4, 0, 1)["left_after"], -2,
                method="momentum four and kinetic energy eight require outgoing speeds −2 and 2"),
        compare("Latched carts", predict(2, 1, 3, 0, 0)["left_after"], 2,
                method="six units of momentum shared by three kilograms"),
    ]
