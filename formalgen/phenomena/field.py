"""Fields and long-range interaction."""

from . import compare, finite_inputs


SPEC = {
    "title": "Fields and long-range interaction",
    "native": "A single spherically symmetric source produces an exterior inverse-square field.",
    "relation": "Potential φ = −μ/r relative to infinity. Radial acceleration = −μ/r².",
    "inputs": {"mu": "gravitational parameter in m³/s²", "radius": "m from center"},
    "outputs": {"potential": "J/kg", "acceleration": "m/s² radially outward"},
    "domain": "Nonnegative source strength and positive radius. Newtonian point source or exterior of "
              "a sphere.",
    "example": {"mu": 12, "radius": 2},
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
def predict(mu, radius):
    if mu < 0 or radius <= 0:
        raise ValueError(SPEC["domain"])
    potential = -mu / radius
    return dict(potential=potential, acceleration=potential / radius)


def checks():
    return [
        compare("Double the radius", predict(12, 4)["acceleration"], -0.75,
                method="one quarter of the inward field at two meters"),
        compare("Potential at two meters", predict(12, 2)["potential"], -6,
                method="work per mass integrated from infinity"),
        compare("Electric field on a unit sphere", predict(5, 1)["acceleration"], -5,
                method="Gauss flux divided by the unit sphere area"),
    ]
