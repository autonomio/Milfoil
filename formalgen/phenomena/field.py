"""Fields and long-range interaction."""

from math import atan2, cos, hypot, pi, sin, sqrt
from statistics import mean

from . import compare, finite_inputs
from .evidence import holds, shows, table, versus


SPEC = {
    "basis": "law",
    "title": "Fields and long-range interaction",
    "native": "One or two spherically symmetric sources produce an exterior inverse-square field.",
    "relation": "Each source adds a potential −μ/distance relative to infinity and an inward pull μ/distance². A single "
                "source gives φ = −μ/r and a radial acceleration −μ/r².",
    "inputs": {"mu": "gravitational parameter in m³/s²", "radius": "m from center", "mu_b": "m³/s² of a second source",
               "distance_b": "m from the first source to the second", "angle": "rad between the probe and the second source"},
    "outputs": {"potential": "J/kg", "acceleration": "m/s² radially outward", "transverse": "m/s² toward larger angle"},
    "domain": "Nonnegative source strengths, positive radius and distance, and a probe away from both centers. "
              "Newtonian point sources or the exterior of spheres.",
    "example": {"mu": 12, "radius": 2, "mu_b": 0, "distance_b": 1, "angle": 0},
    "transfers": [{
        "target": "Electrostatic attraction",
        "mapping": "For a negative point charge use μ = k times charge magnitude. Interpret outputs "
                   "as volts and radial V/m.",
        "limit": "Homogeneous dielectric and no other charges. The sign convention represents "
                 "attraction for a positive probe.",
    }],
    "sources": [
        "https://ocw.mit.edu/courses/8-012-physics-i-classical-mechanics-fall-2008/pages/readings/",
        "https://openstax.org/books/physics/pages/18-2-coulombs-law",
    ],
}


@finite_inputs(SPEC)
def predict(mu, radius, mu_b=0, distance_b=1, angle=0):
    if min(mu, mu_b) < 0 or min(radius, distance_b) <= 0:
        raise ValueError(SPEC["domain"])
    potential = -mu / radius
    if not mu_b:
        return dict(potential=potential, acceleration=potential / radius, transverse=0)
    away = sqrt((radius - distance_b) ** 2 + 4 * radius * distance_b * sin(angle / 2) ** 2)
    if away <= 1e-12 * radius:
        raise ValueError(SPEC["domain"])
    pull = mu_b / away ** 3
    return dict(potential=potential - mu_b / away,
                acceleration=potential / radius - pull * (radius - distance_b * cos(angle)),
                transverse=-pull * distance_b * sin(angle))


def sample(r):
    radius = r.uniform(.5, 10)
    return dict(mu=r.uniform(0, 20), radius=radius, mu_b=r.choice([0, r.uniform(0, 20)]),
                distance_b=radius * r.choice([r.uniform(.1, .7), r.uniform(1.5, 5)]), angle=r.uniform(-pi, pi))


def own_test():
    near, far = (predict(12, r)["acceleration"] for r in (2, 4))
    pair = [predict(12, r, mu_b=12)["acceleration"] for r in (2, 4)]
    return [
        shows("Twice as far from one source, a quarter of the pull", far, "=", near / 4),
        shows("A second source beside it changes the fall-off", pair[1], ">", pair[0] / 4),
    ]


def invariants():
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(64)

    def turned(x):
        # Read the same place with the two sources in each other's role, which turns the whole scene around.
        here = predict(**x)
        r, d, a = x["radius"], x["distance_b"], x["angle"]
        other = predict(mu=x["mu_b"], radius=hypot(d - r * cos(a), r * sin(a)), mu_b=x["mu"], distance_b=d,
                        angle=atan2(r * sin(a), d - r * cos(a)))
        return hypot(here["acceleration"], here["transverse"]), hypot(other["acceleration"], other["transverse"])

    def flux(x):
        pull = sum(w * predict(**x | dict(angle=atan2(sqrt(1 - c * c), c)))["acceleration"] for c, w in zip(nodes, weights))
        inside = x["mu"] + (x["mu_b"] if x["distance_b"] < x["radius"] else 0)
        return 2 * pi * x["radius"] ** 2 * pull, -4 * pi * inside

    return [holds("Invariance under rotation", sample, turned),
            holds("Flux through a sphere counts the sources inside it", sample, flux)]


def evidence():
    """Planets crossing their star. The innermost crossing sets the scale for all others of that star."""
    errors, data = {}, table("field")
    for row in data["rows"]:
        speed = []
        for period in row["period_days"]:
            orbit = (period / (2 * pi)) ** (2 / 3)  # Where one turn takes this long when μ = 1.
            speed.append(sqrt(-predict(1, orbit)["acceleration"] * orbit))
        first, *rest = row["crossing_hours"]
        errors[row["star"]] = [100 * mean(abs(g / t - 1) for g, t in zip(guess, rest)) for guess in
                               ([first * speed[0] / v for v in speed[1:]], [first] * len(rest))]
    return [versus(errors, rival="every planet moving at the same speed", unit="stars", error="% of the crossing time off",
                   source=data["source"], locator=data["locator"],
                   scope="How long each planet takes to cross its star, from its period and the innermost planet's crossing. "
                         "Circular orbits across the middle of the star.")]


def checks():
    return [
        compare("Double the radius", predict(12, 4)["acceleration"], -0.75,
                method="one quarter of the inward field at two meters"),
        compare("Potential at two meters", predict(12, 2)["potential"], -6,
                method="work per mass integrated from infinity"),
        compare("Electric field on a unit sphere", predict(5, 1)["acceleration"], -5,
                method="Gauss flux divided by the unit sphere area"),
        compare("Halfway between equal sources", predict(8, 1, mu_b=8, distance_b=2)["acceleration"], 0,
                method="equal and opposite pulls"),
        compare("Beside a second source", predict(0, 3, mu_b=125, distance_b=4, angle=pi / 2)["acceleration"], -3,
                method="three fifths of a pull of five, in a 3-4-5 triangle"),
    ]
