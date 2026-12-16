"""Contact, exclusion and collisions."""

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Contact, exclusion and collisions",
    "native": "Two masses move along one line. They may touch, close a gap between them or move apart.",
    "relation": "On impact J = (1 + e)(u₁ − u₂)/(1/m₁ + 1/m₂), and momentum changes by −J and +J. Without contact J = 0.",
    "inputs": {
        "left_mass": "kg",
        "right_mass": "kg",
        "left_speed": "m/s signed",
        "right_speed": "m/s signed",
        "restitution": "dimensionless",
        "gap": "m between the masses at the start",
        "time": "s watched",
    },
    "outputs": {"left_after": "m/s signed", "right_after": "m/s signed", "impulse": "N s magnitude",
                "apart": "m between the masses at the end"},
    "domain": "Positive masses, nonnegative gap and time, restitution in [0,1], no external impulse. Masses that start "
              "together and approach each other collide at once.",
    "example": {"left_mass": 2, "right_mass": 1, "left_speed": 3, "right_speed": 0, "restitution": 0.5, "gap": 0, "time": 0},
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
def predict(left_mass, right_mass, left_speed, right_speed, restitution, gap=0, time=0):
    if min(left_mass, right_mass) <= 0 or min(gap, time) < 0 or not 0 <= restitution <= 1:
        raise ValueError(SPEC["domain"])
    closing = left_speed - right_speed
    if closing <= 0 or gap > closing * time:
        return dict(left_after=left_speed, right_after=right_speed, impulse=0, apart=gap - closing * time)
    impulse = (1 + restitution) * closing / (1 / left_mass + 1 / right_mass)
    return dict(left_after=left_speed - impulse / left_mass, right_after=right_speed + impulse / right_mass,
                impulse=impulse, apart=restitution * (closing * time - gap))


def sample(r):
    return dict(left_mass=r.uniform(.1, 10), right_mass=r.uniform(.1, 10), left_speed=r.uniform(-10, 10),
                right_speed=r.uniform(-10, 10), restitution=r.uniform(0, 1), gap=r.choice([0, r.uniform(0, 5)]),
                time=r.uniform(0, 2))


def own_test():
    meet = dict(left_mass=2, right_mass=1, left_speed=3, right_speed=0, restitution=.5)
    return [
        shows("Touching and approaching, they push", predict(**meet)["impulse"], ">", 0),
        shows("Behind an open gap they do not", predict(**meet, gap=1, time=.1)["impulse"], "=", 0),
        shows("Moving apart they do not", predict(**meet | dict(left_speed=-1))["impulse"], "=", 0),
    ]


def invariants():
    def momentum(x):
        y = predict(**x)
        return (x["left_mass"] * x["left_speed"] + x["right_mass"] * x["right_speed"],
                x["left_mass"] * y["left_after"] + x["right_mass"] * y["right_after"])

    def energy(x):
        y = predict(**x)
        a, b, closing = x["left_mass"], x["right_mass"], x["left_speed"] - x["right_speed"]
        lost = (a * x["left_speed"] ** 2 + b * x["right_speed"] ** 2 - a * y["left_after"] ** 2 - b * y["right_after"] ** 2) / 2
        share = 1 - x["restitution"] ** 2 if y["impulse"] else 0
        return lost, share * a * b / (a + b) * closing ** 2 / 2

    return [holds("Total momentum conserved", sample, momentum),
            holds("Energy lost is a fixed share of the closing energy", sample, energy)]


def evidence():
    """Real two-car crashes, with the change of speed recorded aboard each car."""
    errors, data = {}, table("contact")
    for row in data["rows"]:
        total = row["change_a"] + row["change_b"]
        lens = 1 - predict(row["mass_a_kg"], row["mass_b_kg"], 1, 0, 0)["left_after"]
        errors[row["crash"]] = [[100 * abs(guess - row["change_a"] / total) for guess in (lens, .5)]]
    return [versus(errors, rivals=["an equal change for both cars"], unit="crashes", error="points of the total change of speed off",
                   source=data["source"], locator=data["locator"],
                   scope="How two cars share their total change of speed in head-on and rear-end crashes, from curb weights "
                         "alone. Cargo and passengers are left out.")]


def checks():
    return [
        compare("Equal mass exchange", predict(1, 1, 3, 0, 1)["right_after"], 3,
                method="elastic exchange of velocities"),
        compare("Rebound from a heavier mass", predict(1, 3, 4, 0, 1)["left_after"], -2,
                method="momentum four and kinetic energy eight require outgoing speeds −2 and 2"),
        compare("Latched carts", predict(2, 1, 3, 0, 0)["left_after"], 2,
                method="six units of momentum shared by three kilograms"),
        compare("A gap still open", predict(2, 1, 3, 0, 0.5, gap=6, time=1)["apart"], 3,
                method="six meters less one second of approach at three"),
        compare("Rebound after a gap", predict(1, 1, 3, 0, 1, gap=6, time=3)["apart"], 3,
                method="contact at two seconds, then one second of parting at three"),
    ]
